"""The frames a hierarchy is serialized over: ``Transform.serialize_clip()``.

Read only: nothing here edits the scene, so no journal or undo rule applies. The timeline
is stepped by the API (``MAnimControl.setCurrentTime``, which no undo entry records) and
put back, with the viewports' refresh suspended meanwhile (``refresh -suspend``, not
undoable either): the graph evaluates on every frame and nothing is drawn.

Speed comes from reading little, once a frame:

* the plan (`_plan`) is made once: the plugs to read, as ``MPlug`` objects. By default only
  what has an input (a key, a constraint, any connection), and the rotate and translate of
  the joints an ikHandle turns, which the solver writes with no connection;
* a frame is one time change, then one data handle per channel of three (``asDouble3``,
  no command, no string) and one ``asDouble`` per number, into numpy rows;
* the clip is built once, each channel written as one (F, N, 3) block. What does not
  change along the frames stays one static value (cgmath's rule).

Measured on a game skeleton (220 joints, 479 driven channels, 149 frames, mayapy 2025):
about 9 ms a frame, against 675 ms for ``serialize_hierarchy()`` on each frame.

Evaluation. With the evaluation manager off (DG), a time change dirties what depends on
time and a read pulls it: a stepped read is the frame's value. With it on (serial,
parallel) a stepped read is what the manager computed, which Maya's own correctness tests
compare with DG. Measured on that skeleton in mayapy 2025:

* the first time change after the evaluation graph is invalidated evaluates nothing: every
  read is the value of the frame before (off by up to 87 degrees);
* in serial mode 4 of the 479 channels (two joints) lag one frame behind on 50 of 149
  frames, on every pass; in parallel mode none does;
* a read at a time context (``plug.asDouble(MDGContext)``) was DG's value in every case,
  and ten times slower.

So, with the manager on, the timeline takes one throwaway change first, and what is read is
checked against a time context (`_suspects`) on the first frame and on up to three more,
picked where the most channels move (a channel that lags is wrong where it moves). A first
frame that fails has the frames stepped once more, the graph being built by then. A
channel that still fails is read at a time context on every frame, and one warning names
it. A time context costs little per channel on one frame and a whole evaluation per new
frame, so the check is a few frames' worth; it samples, so a channel that lags only on
frames that are not checked passes. A hierarchy that depends on its own history (a
simulation) has no value at a time context: it is recorded with the evaluation manager off.

Values are Maya's internal ones (centimetres, radians), turned into the scene's units once
at the end, as ``getAttr`` gives them.
"""

from __future__ import annotations

import logging
import math
import numbers
from typing import Any, Callable

import numpy as np
from maya import cmds
from maya.api import OpenMaya, OpenMayaAnim

LOGGER = logging.getLogger(__name__)

# the channels of three a clip holds frame by frame that rig serializes, as (the clip's
# member, Maya's attribute, its unit); a transform has no joint orient
_THREES = (
    ("scale",        "scale",       None),
    ("rotate",       "rotate",      "angle"),
    ("translate",    "translate",   "linear"),
    ("rotate_axis",  "rotateAxis",  "angle"),
    ("joint_orient", "jointOrient", "angle"),
)

# what ``channels=[...]`` calls them: the clip's spelling or Maya's
_BUILT_IN = {
    "scale":        "scale",
    "rotate":       "rotate",
    "translate":    "translate",
    "rotate_axis":  "rotate_axis",
    "rotateAxis":   "rotate_axis",
    "joint_orient": "joint_orient",
    "jointOrient":  "joint_orient",
    "visibility":   "visibility",
}

# what an IK solver writes on the joints of its chain with no connection: their rotate, and
# the translate of a spline handle's start joint (its root on the curve)
_SOLVED_BY_IK = ("rotate", "translate")

# the user defined attributes a clip can hold frame by frame, by their addAttr type (cgmath's
# rule: a number, a bool or an enum, or a double3 / float3 of three of the first four)
_FLOATS = ("double", "float", "doubleAngle", "doubleLinear")
_WHOLE  = ("long", "short", "byte", "char", "bool", "enum")
_UNITS  = {"doubleAngle": "angle", "doubleLinear": "linear"}

# a stepped read and a read at a time context agree to this: a stale one is degrees off
_AGREE = 1e-6

# a channel moves from one frame to the next by more than this (of 1 + its value): a lag
# there shows well above `_AGREE`
_MOVES = 1e-5

# the frames checked against a time context past the first one, at most
_CHECKED = 3


class _Plan:
    """What is read on every frame, made once: the plugs, and where each lands."""

    __slots__ = ("threes", "three_place", "three_unit", "scalars", "scalar_unit", "visible", "users")

    def __init__(self):
        self.threes      = []  # MPlug, a compound of three doubles
        self.three_place = []  # (index in _THREES, node) per plug of `threes`
        self.three_unit  = []  # "angle", "linear" or None per plug of `threes`
        self.scalars     = []  # MPlug, one number
        self.scalar_unit = []  # the same per plug of `scalars`
        self.visible     = []  # (column of `scalars`, node): a node's visibility
        self.users       = []  # (node, name, leaves, columns of `scalars`): a user attribute


# --------------------------------------------------------------------------------------- #
#  The arguments
# --------------------------------------------------------------------------------------- #


def frame_range(method: str, start: Any, end: Any) -> tuple[int, int]:
    """The first and the last frame recorded, whole frames. None is the playback range's
    end on that side, taken inward to a whole frame (a range of 1.25 to 150 starts at 2). A
    TypeError for a frame that is no whole number, a ValueError for a range that holds no
    frame, both before anything is read."""
    given = []
    for name, value in (("start", start), ("end", end)):
        if value is None:
            given.append(None)
            continue
        whole = isinstance(value, numbers.Integral) or (isinstance(value, numbers.Real) and float(value).is_integer())
        if isinstance(value, bool) or not whole:
            raise TypeError(f"{method}: {name}= takes a whole frame or None (the playback range), not {value!r}")
        given.append(int(value))
    first, last = given
    if first is None:
        first = math.ceil(cmds.playbackOptions(query=True, minTime=True) - 1e-9)
    if last is None:
        last = math.floor(cmds.playbackOptions(query=True, maxTime=True) + 1e-9)
    if last < first:
        raise ValueError(f"{method}: no whole frame from {first} to {last}")
    return first, last


def channel_choice(method: str, channels: Any) -> tuple[str, tuple]:
    """What ``channels=`` says, as ``(mode, names)``: ``("driven", ())``, ``("all", ())`` or
    ``("names", the names)``, a built-in channel under the clip's name. A TypeError for
    anything that is no str and no list of them, before anything is read."""
    if isinstance(channels, str) and channels in ("driven", "all"):
        return channels, ()
    given = (channels,) if isinstance(channels, str) else channels
    if not isinstance(given, (list, tuple)) or not given or not all(isinstance(name, str) for name in given):
        raise TypeError(
            f"{method}: channels= takes 'driven', 'all' or a list of channel names "
            f"(['rotate', 'flash']), not {channels!r}"
        )
    return "names", tuple(_BUILT_IN.get(name, name) for name in given)


# --------------------------------------------------------------------------------------- #
#  The plan
# --------------------------------------------------------------------------------------- #


def _driven(plug: OpenMaya.MPlug) -> bool:
    """True when `plug` or one of its children has an input: a key, a constraint, any
    connection."""
    if plug.isDestination:
        return True
    return plug.isCompound and any(plug.child(axis).isDestination for axis in range(plug.numChildren()))


def _ik_joints() -> set:
    """The joints an ikHandle of the scene turns, by ``MObjectHandle.hashCode()``: from the
    joint its end effector sits under up to its start joint. A handle that is not whole (no
    start joint, an effector that is not under it) gives none."""
    found   = set()
    handles = OpenMaya.MItDependencyNodes(OpenMaya.MFn.kIkHandle)
    while not handles.isDone():
        handle = OpenMaya.MFnDependencyNode(handles.thisNode())
        start  = handle.findPlug("startJoint", False).source()
        tip    = handle.findPlug("endEffector", False).source()
        if not start.isNull and not tip.isNull and tip.node().hasFn(OpenMaya.MFn.kDagNode):
            first = start.node()
            chain = []
            path  = OpenMaya.MFnDagNode(tip.node()).getPath()
            while path.length() > 1:
                path.pop()
                chain.append(OpenMaya.MObjectHandle(path.node()).hashCode())
                if path.node() == first:
                    found.update(chain)
                    break
        handles.next()
    return found


def holds_any_user_attribute() -> bool:
    """True when this cgmath's clip holds a numeric user attribute frame by frame whatever
    its ``keyable`` says, and lists the ones it animates: its ``ClipData`` has
    ``user_channels`` (cgmath of 2026-12-11 on). An older cgmath's clip holds a keyable one
    only, and refuses rows for another."""
    from cgmath.hierarchy import ClipData

    return hasattr(ClipData, "user_channels")


def _user_candidates(attrs: dict) -> dict:
    """``{name: the names of its numbers}`` of the user defined attributes `attrs` (a
    TransformData's specs) a clip can hold frame by frame, keyable or not: a number, a bool
    or an enum is its own one number, a double3 / float3 its three children. Text, arrays,
    multis, the children themselves and compounds of other kinds are left out."""
    found = {}
    for name, spec in attrs.items():
        if spec.get("multi") or "parent" in spec:
            continue
        kind = spec.get("attributeType")
        if kind in _FLOATS + _WHOLE and "numberOfChildren" not in spec:
            if spec.get("value") is not None:
                found[name] = (name,)
        elif kind in ("double3", "float3"):
            leaves = tuple(leaf for leaf, held in attrs.items() if held.get("parent") == name)
            if len(leaves) == 3 and all(
                attrs[leaf].get("attributeType") in _FLOATS
                and not attrs[leaf].get("multi")
                and attrs[leaf].get("value") is not None
                for leaf in leaves
            ):
                found[name] = leaves
    return found


def _plan(method: str, objs: list, tree: list, mode: str, names: tuple) -> _Plan:
    """The plugs read on every frame for the nodes `objs` (their MObjects) and `tree` (their
    TransformData, read once), by `mode` (`channel_choice`): what is driven, everything a
    clip holds frame by frame, or the channels named. A name no node answers to is a
    ValueError."""
    plan   = _Plan()
    solved = _ik_joints() if mode == "driven" else set()
    asked  = set(names)
    met    = set()
    for index, (obj, data) in enumerate(zip(objs, tree)):
        node  = OpenMaya.MFnDependencyNode(obj)
        by_ik = OpenMaya.MObjectHandle(obj).hashCode() in solved
        for channel, (member, attr, unit) in enumerate(_THREES):
            if attr == "jointOrient" and not obj.hasFn(OpenMaya.MFn.kJoint):
                continue
            plug = node.findPlug(attr, False)
            if mode == "names":
                taken = member in asked
            else:
                taken = mode == "all" or _driven(plug) or (by_ik and member in _SOLVED_BY_IK)
            if taken:
                met.add(member)
                plan.threes.append(plug)
                plan.three_place.append((channel, index))
                plan.three_unit.append(unit)

        plug = node.findPlug("visibility", False)
        if "visibility" in asked if mode == "names" else (mode == "all" or plug.isDestination):
            met.add("visibility")
            plan.visible.append((len(plan.scalars), index))
            plan.scalars.append(plug)
            plan.scalar_unit.append(None)

        attrs = data.user_defined_attributes or {}
        for name, leaves in _user_candidates(attrs).items():
            if mode == "names" and name not in asked:
                continue
            try:
                plugs = [node.findPlug(leaf, False) for leaf in leaves]
                whole = node.findPlug(name, False)
            except RuntimeError:  # the node no longer has it
                continue
            if mode == "driven" and not _driven(whole):
                continue
            met.add(name)
            columns = list(range(len(plan.scalars), len(plan.scalars) + len(plugs)))
            plan.users.append((index, name, leaves, columns))
            plan.scalars.extend(plugs)
            plan.scalar_unit.extend(_UNITS.get(attrs[leaf].get("attributeType")) for leaf in leaves)

    unknown = [name for name in names if name not in met]
    if unknown:
        raise ValueError(
            f"{method}: channels= names {', '.join(map(repr, unknown))}, which no node recorded has as a channel "
            f"a clip holds frame by frame ({', '.join(sorted(set(_BUILT_IN)))}, or a user defined number, bool, "
            f"enum, double3 or float3)"
        )
    return plan


# --------------------------------------------------------------------------------------- #
#  The frames
# --------------------------------------------------------------------------------------- #


def _stepped(plan: _Plan, frames: range, unit: int) -> tuple[np.ndarray, np.ndarray]:
    """Every frame of `frames` read off the timeline, one time change each: ``(threes,
    ones)``, (F, the plan's channels of three, 3) and (F, its numbers), Maya's internal
    values."""
    threes   = np.empty((len(frames), len(plan.threes), 3))
    ones     = np.empty((len(frames), len(plan.scalars)))
    set_time = OpenMayaAnim.MAnimControl.setCurrentTime
    for row, frame in enumerate(frames):
        set_time(OpenMaya.MTime(frame, unit))
        for column, plug in enumerate(plan.threes):
            handle              = plug.asMDataHandle()
            threes[row, column] = handle.asDouble3()
            plug.destructHandle(handle)
        for column, plug in enumerate(plan.scalars):
            ones[row, column] = plug.asDouble()
    return threes, ones


def _timed(plug: OpenMaya.MPlug, context: OpenMaya.MDGContext, three: bool) -> list:
    """`plug` read at the time context `context`, the timeline left where it is: DG's value
    whatever the evaluation manager did, and ten times slower than a stepped read. A
    channel of three is read child by child."""
    if three:
        return [plug.child(axis).asDouble(context) for axis in range(3)]
    return [plug.asDouble(context)]


def _contexts(frames: range, unit: int) -> Callable[[int], OpenMaya.MDGContext]:
    """Gives the time context of a row of `frames`, each made once and held for as long as
    it is read with."""
    held = {}

    def context(row: int) -> OpenMaya.MDGContext:
        if row not in held:
            held[row] = OpenMaya.MDGContext(OpenMaya.MTime(frames[row], unit))
        return held[row]

    return context


def _checked_rows(threes: np.ndarray, ones: np.ndarray) -> list:
    """The rows of a stepped read that are checked against a time context: the first, and up
    to `_CHECKED` more, picked so that between them as many channels as possible change from
    the row before (a channel that lags one frame is wrong where it moves). The row that
    sees the most channels move first, then the one that sees the most of the rest. Mid
    range when nothing moves."""
    count = len(threes)
    if count < 2:
        return [0]
    held  = np.concatenate([threes.reshape(count, -1), ones.reshape(count, -1)], axis=1)
    moves = np.abs(np.diff(held, axis=0)) > _MOVES * (1.0 + np.abs(held[1:]))
    left  = moves.any(axis=0)
    rows  = [0]
    for _ in range(_CHECKED):
        if not left.any():
            break
        row = int((moves & left).sum(axis=1).argmax())
        rows.append(row + 1)
        left = left & ~moves[row]
    if len(rows) == 1:
        rows.append(count // 2)
    return sorted(set(rows))


def _suspects(plan: _Plan, frames: range, unit: int, threes: np.ndarray, ones: np.ndarray) -> tuple[list, list, bool]:
    """The channels of a stepped read that are not what a time context gives on the rows
    checked (`_checked_rows`): ``(columns of threes, columns of ones, whether one fails on
    the first frame)``. Every channel is read on each of those rows: a time context costs
    little per channel on one frame, and a whole evaluation per new frame."""
    context = _contexts(frames, unit)
    found   = (set(), set())
    early   = False
    for row in _checked_rows(threes, ones):
        for kind, (plugs, held) in enumerate(((plan.threes, threes), (plan.scalars, ones))):
            for column, plug in enumerate(plugs):
                timed = _timed(plug, context(row), kind == 0)
                if not np.allclose(held[row, column], timed, rtol=_AGREE, atol=_AGREE, equal_nan=True):
                    found[kind].add(column)
                    early = early or row == 0
    return sorted(found[0]), sorted(found[1]), early


def _reread(plan: _Plan, frames: range, unit: int, threes: np.ndarray, ones: np.ndarray, suspects: tuple) -> None:
    """Reads the channels `suspects` (`_suspects`) at a time context on every frame, into
    `threes` and `ones`."""
    context = _contexts(frames, unit)
    for row in range(len(frames)):
        for column in suspects[0]:
            threes[row, column] = _timed(plan.threes[column], context(row), True)
        for column in suspects[1]:
            ones[row, column] = _timed(plan.scalars[column], context(row), False)[0]


def record(
    method:    str,
    objs:      list,
    read_rest: Callable[[], list],
    first:     int,
    last:      int,
    mode:      str,
    names:     tuple,
) -> Any:
    """The ClipData of the nodes `objs` (their MObjects, root first, parents first) from
    frame `first` to `last`: `read_rest` gives their TransformData, and is called with the
    timeline on `first`, so what is not recorded holds its value there. The timeline and the
    viewports' refresh are put back whatever happens."""
    unit    = OpenMaya.MTime.uiUnit()
    frames  = range(first, last + 1)
    control = OpenMayaAnim.MAnimControl
    before  = control.currentTime()
    managed = cmds.evaluationManager(query=True, mode=True)[0]
    managed = None if managed == "off" else managed
    drawn   = not cmds.about(batch=True)
    if drawn:
        cmds.refresh(suspend=True)
    try:
        if managed:
            # the first time change after the evaluation graph is invalidated evaluates
            # nothing: one that is thrown away, to a frame the timeline is not on
            away = first - 1 if abs(before.asUnits(unit) - (first - 1)) > 1e-9 else first + 1
            control.setCurrentTime(OpenMaya.MTime(away, unit))
        control.setCurrentTime(OpenMaya.MTime(first, unit))
        tree = read_rest()
        plan = _plan(method, objs, tree, mode, names)
        if not plan.threes and not plan.scalars:
            threes, ones = np.empty((len(frames), 0, 3)), np.empty((len(frames), 0))
        else:
            threes, ones = _stepped(plan, frames, unit)
            if managed:
                suspects = _suspects(plan, frames, unit, threes, ones)
                if suspects[2]:
                    threes, ones = _stepped(plan, frames, unit)  # the evaluation graph is built by now
                    suspects = _suspects(plan, frames, unit, threes, ones)
                if suspects[0] or suspects[1]:
                    _reread(plan, frames, unit, threes, ones, suspects)
                    LOGGER.warning(_lagging(method, managed, tree, plan, suspects))
    finally:
        control.setCurrentTime(before)
        if drawn:
            cmds.refresh(suspend=False)
    return _clip(method, tree, plan, threes, ones, first)


def _lagging(method: str, managed: str, tree: list, plan: _Plan, suspects: tuple) -> str:
    """The warning for the channels read at a time context (`_reread`), a few by name."""
    names = [f"{tree[plan.three_place[column][1]].name}.{_THREES[plan.three_place[column][0]][1]}" for column in suspects[0]]
    for index, name, _, columns in plan.users:
        if set(columns).intersection(suspects[1]):
            names.append(f"{tree[index].name}.{name}")
    names += [f"{tree[index].name}.visibility" for column, index in plan.visible if column in suspects[1]]
    shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
    return (
        f"{method}: under {managed} evaluation {len(names)} channel(s) read off the timeline were not their "
        f"frame's value ({shown}): they are read at a time context instead, as DG evaluates them. A hierarchy "
        f"that depends on its own history (a simulation) has no value there: record it with the evaluation "
        f"manager off"
    )


# --------------------------------------------------------------------------------------- #
#  The clip
# --------------------------------------------------------------------------------------- #


def _scale(units: list) -> np.ndarray:
    """What turns Maya's internal value into the scene's unit, per plug of `units`."""
    by_unit = {
        "angle":  OpenMaya.MAngle.internalToUI(1.0),
        "linear": OpenMaya.MDistance.internalToUI(1.0),
        None:     1.0,
    }
    return np.array([by_unit[unit] for unit in units], dtype=float)


def _clip(method: str, tree: list, plan: _Plan, threes: np.ndarray, ones: np.ndarray, first: int) -> Any:
    """The ClipData of `tree` (the nodes at the first frame) and what was read (`_stepped`):
    each channel one block, a node's visibility, then the user attributes that change,
    keyable or not. An older cgmath's clip holds a keyable one only
    (`holds_any_user_attribute`): there, one that changes and is not keyable is keyable in
    the data, named in one warning."""
    from cgmath.hierarchy import ClipData, HierarchyData

    count  = len(threes)
    threes = threes * _scale(plan.three_unit)[None, :, None]
    ones   = ones * _scale(plan.scalar_unit)[None, :]
    either = holds_any_user_attribute()

    moving, marked = [], []
    for index, name, leaves, columns in plan.users:
        rows = ones[:, columns]
        if count < 2 or not np.any(rows != rows[:1]):
            continue
        attrs = tree[index].user_defined_attributes
        if not either and not attrs[name].get("keyable"):
            for held in {name, *leaves}:
                attrs[held]["keyable"] = True
            marked.append(f"{tree[index].name}.{name}")
        moving.append((index, name, rows))

    fps   = OpenMaya.MTime(1.0, OpenMaya.MTime.kSeconds).asUnits(OpenMaya.MTime.uiUnit())
    clip  = ClipData(HierarchyData(tree), frames=count, start_frame=first, fps=fps)
    place = {node.uuid: column for column, node in enumerate(clip.list)}
    place = [place[node.uuid] for node in tree]  # a node of `tree` to its column of the clip

    for channel, (member, _, _) in enumerate(_THREES):
        columns = [column for column, (held, _) in enumerate(plan.three_place) if held == channel]
        if not columns:
            continue
        nodes           = [place[plan.three_place[column][1]] for column in columns]
        block           = np.array(getattr(clip, member), dtype=float)
        block[:, nodes] = threes[:, columns]
        setattr(clip, member, block)

    if plan.visible:
        shown = np.array(clip.visibility, dtype=bool)
        for column, index in plan.visible:
            shown[:, place[index]] = ones[:, column] != 0.0
        clip.visibility = shown

    for index, name, rows in moving:
        setattr(clip[place[index]], name, rows)

    if marked:
        LOGGER.warning(
            f"{method}: {len(marked)} user attribute(s) change along the frames and are not keyable; this "
            f"cgmath's clip holds a keyable one frame by frame only (a cgmath of 2026-12-11 on holds either), so "
            f"they are keyable in the clip: {', '.join(marked)}"
        )
    return clip
