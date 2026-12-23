"""The frames a hierarchy is serialized over: ``Transform.serialize_clip()``.

Nothing here edits a node, so no undo rule applies. The timeline is stepped by the API
(``MAnimControl.setCurrentTime``, which no undo entry records) and put back, with the
viewports' refresh suspended meanwhile (``refresh -suspend``, not undoable either): the
graph evaluates on every frame and nothing is drawn. The one thing changed and put back
besides is the evaluation mode: for the frames, when ``evaluation=`` names another one than
the session's (`record`), and when the check below is asked for and fails (`_unmanaged`).
No undo entry records that either (measured).

Speed comes from reading little, once a sample:

* the plan (`_plan`) is made once: the plugs to read, as ``MPlug`` objects. By default only
  what has an input (a key, a constraint, any connection), and the rotate and translate of
  the joints an ikHandle turns, which the solver writes with no connection;
* a sample is one time change, then one call per channel of three, no command, no string:
  a transform's or a joint's scale, rotate and translate through its ``MFnTransform``
  (``scale()``, ``rotation()``, ``translation(kTransform)``: the plug's values to the
  bit, pulled as a read of the plug pulls them, at a quarter to a third of a data
  handle's cost; measured in DG and parallel, keyed, constrained, by IK, past limits and
  turns, every rotate order), any other one through its data handle (``asDouble3``);
  then one ``asDouble`` per number. Each kind goes into its numpy row at once;
* the clip is built once, each channel written as one (F, N, 3) block. What does not
  change along the frames stays one static value (cgmath's rule).

Measured on a skeleton (220 joints, 479 driven channels, 149 frames, mayapy 2025):
about 9 ms a frame, against 675 ms for ``serialize_hierarchy()`` on each frame.

Samples. ``step=`` is the distance between two of them, in frames: 1 a frame, 0.5 two a
frame, 2 every other one. The timeline takes a time that is no whole frame, and a read
there is what ``getAttr -time`` gives (measured, DG and parallel). A sample is a row of
the clip on the frame it was read on (``clip.frame_numbers``), the clip at the scene's
rate. An older cgmath's clip holds a row a frame only (`holds_frame_numbers`): there a
sample is one frame of a clip at the scene's rate divided by ``step``, and one warning
says so.

Offsets. A node moved by its ``offsetParentMatrix`` is read as every other one, and the
offset is put into its scale, rotate and translate once the clip is built
(`rig.nodetypes._offsets`). An offset that is set is one matrix, read once; one with an
input is one more read a sample, whatever ``channels=`` says.

Evaluation. With the evaluation manager off (DG), a time change dirties what depends on
time and a read pulls it: a stepped read is the frame's value. With it on (serial,
parallel) a stepped read is what the manager computed, which Maya's own correctness tests
compare with DG. Measured on that skeleton in Maya 2025, in mayapy and in a session with
viewports alike:

* the first time change after the evaluation graph is invalidated evaluates nothing: every
  read is the value of the frame before (off by up to 87 degrees);
* in parallel mode every channel is DG's value on every frame, with cached playback too;
* in serial mode 4 of the 479 channels (two joints, each in a cycle with its constraint)
  lag one frame behind on 49 of 149 frames, on every pass;
* in parallel mode, once the ``invisibility`` evaluator is switched off, 17 channels of 9
  joints stay frozen on every frame until the graph is invalidated
  (``evaluationManager -invalidate``, or a change of mode);
* a read at a time context (``plug.asDouble(MDGContext)``) was DG's value in every case,
  and ten times slower.

So, with the manager on, the timeline takes one throwaway change first, and what is read
is what the clip holds: nothing is checked unless asked. ``verify_evaluation=True`` checks
what is read against a time context (`_suspects`) on the first sample and on up to three
more, picked where the most channels move (a channel that lags is wrong where it moves).
A first sample that fails has the samples stepped once more, the graph being built by
then. When a channel still fails, every sample is stepped once more with the evaluation
manager off (`_unmanaged`), the mode is put back and one warning names the channels. A
time context costs little per channel on one frame and a whole evaluation per new frame,
so the check is a few frames' worth; it samples, so a channel that lags only on frames
that are not checked passes.

A simulation (a nucleus, a rigid body) has no value at a time context, so its channels
fail the check whatever the manager did: it is then recorded with the manager off, which
is right (measured: DG's stepped values are the simulation's, and so are parallel's,
which is what the clip holds when nothing is checked).

``evaluation=`` (`evaluation_mode`) names the mode the frames are read in, ``"dg"`` (the
manager off) or ``"parallel"``, where the session is in another one. It is set once the
plan says the timeline is stepped, so never for a hierarchy read off its curves, and what
is read once (``read_rest``) is read in the session's mode before it. One time change is
thrown away after the change, as above; the session's mode is put back after the frames,
whatever happens, and one more change is thrown away before the timeline goes back. The
check follows the mode set: none with the manager off. Serial evaluation is not taken: it
lags on a cycle (above). A change of mode and back is paid on every call (the graph is
built again on every change), and it empties the cache of cached playback, which the
frames played after it fill again. Which mode is the faster depends on the scene.
Measured in a Maya 2025 with viewports, a whole call: 300 frames of 200 joints a parent
and a scale constraint move, in a scene that holds nothing else, take 3.5 s in a DG
session and 0.8 s with ``"parallel"`` asked there, the values the same to the bit. A
scene that holds much else to evaluate (meshes a skin deforms) has all of it computed on
every frame under parallel evaluation, and there DG can be the faster.

Values are Maya's internal ones (centimetres, radians), turned into the scene's units once
at the end, as ``getAttr`` gives them.

Curves. A channel that one animation curve alone drives (`_clip_curves.plain_curve`) comes
across with that curve's keys beside its rows (``clip.curves``, cgmath 4.2 on), where it
holds few keys and the rows are what it plays: the clip then reads the curve between two
rows, and `key_hierarchy` keys it back as it is. When every channel recorded is such a
curve, or one of its axes with no input, nothing needs the timeline (`_curve_read`): each
row is the curve's own value on that frame (``MFnAnimCurve.evaluate``, the plug's value bit
for bit, measured), a whole number channel is read at a time context, and what was read
is checked against a time context on a few rows (`_suspects`); a failure steps the timeline
as for any other hierarchy. The timeline still goes to the first frame, for what is not
recorded. Under the scene's time warp the timeline is stepped (`_time_warped`): it alone
plays the warp.

Euler filter. A rotate a constraint, an IK solver or a decomposition writes can jump from
one frame to the next by a whole turn, or to the other Euler angles of the same rotation:
the pose is right on every frame, and what reads between two rows turns the long way.
``euler_filter=True`` (`euler_filtering`) has each rotate row on the representation of its
rotation nearest the row before, in its node's rotate order (cgmath's ``euler_filter``),
once the clip is built, its offsets folded and its curves kept (`_filter_rotate`). The
values are those of Maya's Euler filter (``filterCurve``) wherever that one keeps the pose
within 0.000115 degree; on a row after one at gimbal lock (the middle angle at 90 or -90
degrees) Maya's can turn the pose further, and there the pose is kept and the values can
differ from Maya's from that row on. So every pose is as it was read, within 0.000115
degree on a row after one at gimbal lock and to rounding on any other. The first row stays
as read; a node that keeps the curve of a rotate axis is left alone, its rows being what
the curve plays; the filter works in radians and only a value it moves is turned into the
scene's unit again, so every other keeps its bits. Measured on 200 joints over 300 frames:
about 3 ms of the call.
"""

from __future__ import annotations

import functools
import logging
import math
import numbers
import os
from typing import Any, Callable

import numpy as np
from maya import cmds
from maya.api import OpenMaya, OpenMayaAnim
from rig._internal.journal import cmds_edit as _cmds_edit
from rig.nodetypes import _clip_curves, _offsets

LOGGER = logging.getLogger(__name__)

# the node types whose scale, rotate and translate a sample reads through their MFnTransform
_TRANSFORMS = ("transform", "joint")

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

# what ``evaluation=`` takes, and the evaluation manager's mode each one sets
_EVALUATIONS = {"dg": "off", "parallel": "parallel"}

# a node's rotate, axis by axis, as a clip names the curve of each: a node that keeps one is
# not filtered (`_filter_rotate`)
_ROTATE_AXES = ("rotate_x", "rotate_y", "rotate_z")


class _Plan:
    """What is read on every frame, made once: the plugs, and where each lands."""

    __slots__ = (
        "threes", "three_read", "three_place", "three_unit", "three_solved", "scalars", "scalar_unit", "visible",
        "users", "moved", "moved_node", "fixed",
    )

    def __init__(self):
        self.threes       = []  # MPlug, a compound of three doubles
        self.three_read   = []  # what reads it on a sample, per plug of `threes` (`_reader`)
        self.three_place  = []  # (index in _THREES, node) per plug of `threes`
        self.three_unit   = []  # "angle", "linear" or None per plug of `threes`
        self.three_solved = []  # True per plug of `threes` an IK solver writes
        self.scalars      = []  # MPlug, one number
        self.scalar_unit  = []  # the same per plug of `scalars`
        self.visible      = []  # (column of `scalars`, node): a node's visibility
        self.users        = []  # (node, name, leaves, columns of `scalars`): a user attribute
        self.moved        = []  # MPlug, an offsetParentMatrix with an input
        self.moved_node   = []  # the node per plug of `moved`
        self.fixed        = []  # (node, matrix): an offsetParentMatrix that is set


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


def step_size(method: str, step: Any) -> int | float:
    """What ``step=`` says: the distance between two samples, in frames. A TypeError for
    anything that is no number, a ValueError for one that is not above 0 or not finite, both
    before anything is read."""
    if isinstance(step, bool) or not isinstance(step, numbers.Real):
        raise TypeError(f"{method}: step= takes a number of frames (1, 0.5, 2), not {step!r}")
    if not math.isfinite(step) or step <= 0:
        raise ValueError(f"{method}: step= takes a number of frames above 0, not {step!r}")
    return int(step) if float(step).is_integer() else float(step)


def evaluation_mode(method: str, evaluation: Any) -> str | None:
    """What ``evaluation=`` says: None (the session's mode, as it is), or the evaluation
    manager's mode the timeline is stepped in, ``"off"`` for ``"dg"`` and ``"parallel"``.
    Serial evaluation is not taken: it lags one frame on a channel in a cycle (above). A
    TypeError for anything that is no str, a ValueError for another name, both before
    anything is read."""
    if evaluation is None:
        return None
    if not isinstance(evaluation, str) or evaluation not in _EVALUATIONS:
        error = ValueError if isinstance(evaluation, str) else TypeError
        raise error(f"{method}: evaluation= takes None (the session's mode), 'dg' or 'parallel', not {evaluation!r}")
    return _EVALUATIONS[evaluation]


def euler_filtering(method: str, euler_filter: Any) -> bool:
    """What ``euler_filter=`` says: whether the rotate rows are filtered (`_filter_rotate`).
    A TypeError for anything that is no bool, and for True an ImportError on a cgmath with no
    Euler filter (`holds_euler_filter`), both before anything is read."""
    if not isinstance(euler_filter, bool):
        raise TypeError(f"{method}: euler_filter= takes a bool, not {euler_filter!r}")
    if euler_filter and not holds_euler_filter():
        import cgmath

        raise ImportError(
            f"{method}: euler_filter=True needs a cgmath whose transforms hold euler_filter; this cgmath is "
            f"{getattr(cgmath, '__version__', '?')} at {os.path.dirname(cgmath.__file__)}"
        )
    return euler_filter


def sample_times(first: int, last: int, step: int | float) -> list:
    """The frames read: `first`, then every `step` up to `last`, each as a float."""
    count = int(math.floor((last - first) / step + 1e-9)) + 1
    return [float(first + at * step) for at in range(count)]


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
    ``user_channels``. An older cgmath's clip holds a keyable one only, and refuses rows
    for another."""
    from cgmath.hierarchy import ClipData

    return hasattr(ClipData, "user_channels")


def holds_frame_numbers() -> bool:
    """True when this cgmath's clip holds each row on a frame number of its own and reads
    between its rows: its ``ClipData`` has ``sample`` (``frame_numbers``,
    ``interpolation`` and the two infinities come with it). An older cgmath's clip holds a
    row a frame: whole frames one after the other from ``start_frame``."""
    from cgmath.hierarchy import ClipData

    return hasattr(ClipData, "sample")


def holds_euler_filter() -> bool:
    """True when this cgmath puts Euler angles sampled over time each on the representation of
    its rotation nearest the frame before: its ``cgmath.transforms`` has ``euler_filter``."""
    from cgmath import transforms

    return hasattr(transforms, "euler_filter")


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


def _reader(plug: OpenMaya.MPlug, channel: int, transform: OpenMaya.MFnTransform | None) -> Callable[[], Any]:
    """What reads the channel of three `plug`, `channel` its index in `_THREES`, on a sample:
    a call that gives its three numbers, Maya's internal values. The scale, rotate or
    translate of a transform or a joint is read through the node's `transform` (None for
    any other node type), anything else through the plug's data handle."""
    if transform is not None and channel == 0:
        return transform.scale
    if transform is not None and channel == 1:
        return transform.rotation
    if transform is not None and channel == 2:
        return functools.partial(transform.translation, OpenMaya.MSpace.kTransform)

    def read() -> list:
        handle = plug.asMDataHandle()
        values = handle.asDouble3()
        plug.destructHandle(handle)
        return values

    return read


def _plan(method: str, objs: list, tree: list, mode: str, names: tuple) -> _Plan:
    """The plugs read on every frame for the nodes `objs` (their MObjects) and `tree` (their
    TransformData, read once), by `mode` (`channel_choice`): what is driven, everything a
    clip holds frame by frame, or the channels named. A name no node answers to is a
    ValueError. A node's ``offsetParentMatrix`` is planned whatever `mode` is: its matrix
    when it is set, its plug when it has an input."""
    plan   = _Plan()
    solved = _ik_joints() if mode == "driven" else set()
    asked  = set(names)
    met    = set()
    for index, (obj, data) in enumerate(zip(objs, tree)):
        node  = OpenMaya.MFnDependencyNode(obj)
        by_ik = OpenMaya.MObjectHandle(obj).hashCode() in solved
        moves = OpenMaya.MFnTransform(obj) if node.typeName in _TRANSFORMS else None

        offset, matrix = _offsets.held(obj)
        if offset is not None:
            plan.moved.append(offset)
            plan.moved_node.append(index)
        elif matrix is not None:
            plan.fixed.append((index, matrix))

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
                plan.three_read.append(_reader(plug, channel, moves))
                plan.three_place.append((channel, index))
                plan.three_unit.append(unit)
                plan.three_solved.append(by_ik and member in _SOLVED_BY_IK)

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


def _stepped(plan: _Plan, times: list, unit: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every sample of `times` read off the timeline, one time change each: ``(threes, ones,
    moved)``. (F, the plan's channels of three, 3) and (F, its numbers) are Maya's internal
    values; (F, its driven offsets, 4, 4) is in the scene's unit (`_offsets.value`). On a
    sample the channels of three are read in the plan's order (`_reader`), then the numbers,
    then the offsets, each kind into its row at once."""
    threes   = np.empty((len(times), 3 * len(plan.threes)))
    ones     = np.empty((len(times), len(plan.scalars)))
    moved    = np.empty((len(times), len(plan.moved), 4, 4))
    set_time = OpenMayaAnim.MAnimControl.setCurrentTime
    for row, time in enumerate(times):
        set_time(OpenMaya.MTime(time, unit))
        values = []
        extend = values.extend
        for read in plan.three_read:
            extend(read())
        threes[row] = values
        ones[row]   = [plug.asDouble() for plug in plan.scalars]
        for column, plug in enumerate(plan.moved):
            moved[row, column] = _offsets.value(plug)
    return threes.reshape(len(times), len(plan.threes), 3), ones, moved


def _curves(plan: _Plan) -> tuple[list, list]:
    """The animation curve that alone drives each number the plan reads
    (`_clip_curves.plain_curve`), None where there is none: ``(three per plug of threes,
    one per plug of scalars)``."""
    threes = [
        [_clip_curves.plain_curve(plug.child(axis), unit) for axis in range(3)]
        for plug, unit in zip(plan.threes, plan.three_unit)
    ]
    ones = [_clip_curves.plain_curve(plug, unit) for plug, unit in zip(plan.scalars, plan.scalar_unit)]
    return threes, ones


def _time_warped() -> bool:
    """True when the scene's time warp is on (``time1.enableTimewarp``, with a warp to
    apply): the timeline then plays every curve on another time than the frame's own, which
    neither the curve itself nor a time context gives (measured), so only a stepped read is
    what Maya plays."""
    if not cmds.objExists("time1.enableTimewarp") or not cmds.getAttr("time1.enableTimewarp"):
        return False
    return bool(cmds.listConnections("time1.timewarpIn_Raw", source=True, destination=False))


def _whole_columns(plan: _Plan, tree: list) -> set:
    """The columns of the plan's numbers that hold a whole number: a node's visibility, and a
    user attribute that is a bool, an enum or an integer. Maya casts a curve's value onto
    one, so it is read off the plug."""
    whole = {column for column, _ in plan.visible}
    for index, _, leaves, columns in plan.users:
        attrs = tree[index].user_defined_attributes
        whole.update(column for leaf, column in zip(leaves, columns) if attrs[leaf].get("attributeType") in _WHOLE)
    return whole


def _curve_read(
    plan:   _Plan,
    curves: tuple,
    tree:   list,
    times:  list,
    unit:   int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Every sample of `times` read off the curves (`_curves`), the timeline left where it
    is, or None when the timeline has to be stepped: a channel has an input that is no
    curve of its own (a constraint, a connection onto the whole channel), an IK solver
    writes it, or an offset has an input. The same blocks as `_stepped` gives, in Maya's
    internal values: a number with a curve is ``MFnAnimCurve.evaluate`` on each time (the
    plug's value, measured bit for bit), one with no input its value as it is, and a
    whole number (`_whole_columns`) the plug's at a time context, where Maya casts it."""
    if plan.moved or any(plan.three_solved):
        return None
    for plug, fns in zip(plan.threes, curves[0]):
        if plug.isDestination or any(fn is None and plug.child(axis).isDestination for axis, fn in enumerate(fns)):
            return None
    if any(fn is None and plug.isDestination for plug, fn in zip(plan.scalars, curves[1])):
        return None
    moments = [OpenMaya.MTime(time, unit) for time in times]
    threes  = np.empty((len(times), len(plan.threes), 3))
    ones    = np.empty((len(times), len(plan.scalars)))
    for column, (plug, fns) in enumerate(zip(plan.threes, curves[0])):
        for axis, fn in enumerate(fns):
            if fn is None:
                threes[:, column, axis] = plug.child(axis).asDouble()
            else:
                threes[:, column, axis] = [fn.evaluate(moment) for moment in moments]
    whole   = _whole_columns(plan, tree)
    context = _contexts(times, unit)
    for column, (plug, fn) in enumerate(zip(plan.scalars, curves[1])):
        if fn is None:
            ones[:, column] = plug.asDouble()
        elif column in whole:
            ones[:, column] = [plug.asDouble(context(row)) for row in range(len(times))]
        else:
            ones[:, column] = [fn.evaluate(moment) for moment in moments]
    return threes, ones, np.empty((len(times), 0, 4, 4))


def _timed(plug: OpenMaya.MPlug, context: OpenMaya.MDGContext, three: bool) -> list:
    """`plug` read at the time context `context`, the timeline left where it is: DG's value
    whatever the evaluation manager did, and ten times slower than a stepped read. A
    channel of three is read child by child."""
    if three:
        return [plug.child(axis).asDouble(context) for axis in range(3)]
    return [plug.asDouble(context)]


def _contexts(times: list, unit: int) -> Callable[[int], OpenMaya.MDGContext]:
    """Gives the time context of a row of `times`, each made once and held for as long as
    it is read with."""
    held = {}

    def context(row: int) -> OpenMaya.MDGContext:
        if row not in held:
            held[row] = OpenMaya.MDGContext(OpenMaya.MTime(times[row], unit))
        return held[row]

    return context


def _checked_rows(threes: np.ndarray, ones: np.ndarray, moved: np.ndarray) -> list:
    """The rows of a stepped read that are checked against a time context: the first, and up
    to `_CHECKED` more, picked so that between them as many channels as possible change from
    the row before (a channel that lags one frame is wrong where it moves). The row that
    sees the most channels move first, then the one that sees the most of the rest. Mid
    range when nothing moves."""
    count = len(threes)
    if count < 2:
        return [0]
    held  = np.concatenate([block.reshape(count, -1) for block in (threes, ones, moved)], axis=1)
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


def _suspects(
    plan:   _Plan,
    times:  list,
    unit:   int,
    threes: np.ndarray,
    ones:   np.ndarray,
    moved:  np.ndarray,
) -> tuple[list, list, list, bool]:
    """The channels of a stepped read that are not what a time context gives on the rows
    checked (`_checked_rows`): ``(columns of threes, columns of ones, columns of moved,
    whether one fails on the first row)``. Every channel is read on each of those rows: a
    time context costs little per channel on one frame, and a whole evaluation per new
    frame."""
    context = _contexts(times, unit)
    found   = (set(), set(), set())
    early   = False
    for row in _checked_rows(threes, ones, moved):
        at = context(row)
        for kind, (plugs, held) in enumerate(((plan.threes, threes), (plan.scalars, ones), (plan.moved, moved))):
            for column, plug in enumerate(plugs):
                timed = _offsets.value(plug, at) if kind == 2 else _timed(plug, at, kind == 0)
                if not np.allclose(held[row, column], timed, rtol=_AGREE, atol=_AGREE, equal_nan=True):
                    found[kind].add(column)
                    early = early or row == 0
    return sorted(found[0]), sorted(found[1]), sorted(found[2]), early


def _unmanaged(plan: _Plan, times: list, unit: int, managed: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every sample of `times` stepped (`_stepped`) with the evaluation manager off, where a
    stepped read is the frame's value, a simulation's too. The mode `managed` is put back
    whatever happens: its graph is built again on the time changes that follow. No undo
    entry records a change of mode (measured: the queue is the same after two of them)."""
    _cmds_edit.evaluationManager(mode="off")
    try:
        return _stepped(plan, times, unit)
    finally:
        _cmds_edit.evaluationManager(mode=managed)


def record(
    method:       str,
    objs:         list,
    read_rest:    Callable[[], list],
    first:        int,
    last:         int,
    mode:         str,
    names:        tuple,
    verify:       bool                       = False,
    step:         int                | float = 1,
    evaluation:   str                | None  = None,
    euler_filter: bool                       = False,
) -> Any:
    """The ClipData of the nodes `objs` (their MObjects, root first, parents first) from
    frame `first` to `last`, a sample every `step` frames: `read_rest` gives their
    TransformData, and is called with the timeline on `first`, so what is not recorded holds
    its value there. With `evaluation` (`evaluation_mode`), the timeline is stepped in that
    mode when the session is in another one: the mode is set once the plan says the timeline
    is stepped, and put back after. With the evaluation manager on and `verify`, what is read
    is checked (`_suspects`), and read once more with the manager off when it fails. The
    timeline, the evaluation mode and the viewports' refresh are put back whatever happens.
    With `euler_filter`, the rotate rows of the clip built from the last read are filtered
    (`_clip`), once."""
    unit     = OpenMaya.MTime.uiUnit()
    times    = sample_times(first, last, step)
    control  = OpenMayaAnim.MAnimControl
    before   = control.currentTime()
    found    = cmds.evaluationManager(query=True, mode=True)[0]
    managed  = None if found == "off" else found
    drawn    = not cmds.about(batch=True)
    rebuilt  = False
    switched = False
    if drawn:
        cmds.refresh(suspend=True)
    try:
        if managed:
            # the first time change after the evaluation graph is invalidated evaluates
            # nothing: one that is thrown away, to a frame the timeline is not on
            away = first - 1 if abs(before.asUnits(unit) - (first - 1)) > 1e-9 else first + 1
            control.setCurrentTime(OpenMaya.MTime(away, unit))
        control.setCurrentTime(OpenMaya.MTime(first, unit))
        tree   = read_rest()
        plan   = _plan(method, objs, tree, mode, names)
        curves = _curves(plan) if _clip_curves.holds_curves() else None
        read   = None
        if not plan.threes and not plan.scalars and not plan.moved:
            read = np.empty((len(times), 0, 3)), np.empty((len(times), 0)), np.empty((len(times), 0, 4, 4))
        elif curves is not None and mode == "driven" and not _time_warped():
            # every channel a curve of its own: read off the curves, and checked on a few rows
            read = _curve_read(plan, curves, tree, times, unit)
            if read is not None and any(_suspects(plan, times, unit, *read)[:3]):
                read = None
        if read is None:
            if evaluation is not None and evaluation != found:
                # the mode asked for, put back below; the first time change after it is
                # thrown away, as above
                switched = True
                managed  = None if evaluation == "off" else evaluation
                _cmds_edit.evaluationManager(mode=evaluation)
                control.setCurrentTime(OpenMaya.MTime(first - 1, unit))
            read = _stepped(plan, times, unit)
            if managed and verify:
                suspects = _suspects(plan, times, unit, *read)
                if suspects[3]:
                    read     = _stepped(plan, times, unit)  # the evaluation graph is built by now
                    suspects = _suspects(plan, times, unit, *read)
                if suspects[0] or suspects[1] or suspects[2]:
                    rebuilt = True
                    read    = _unmanaged(plan, times, unit, managed)
                    LOGGER.warning(_failing(method, managed, tree, plan, suspects))
    finally:
        if switched:
            _cmds_edit.evaluationManager(mode=found)
        if rebuilt or switched:
            # the mode is back and its graph is not built: one more change that is thrown
            # away, to a frame that is neither the last one read nor the one to go back to
            control.setCurrentTime(OpenMaya.MTime(max(times[-1], before.asUnits(unit)) + 1.0, unit))
        control.setCurrentTime(before)
        if drawn:
            cmds.refresh(suspend=False)
    return _clip(method, tree, plan, *read, first, step, curves, euler_filter)


def _failing(method: str, managed: str, tree: list, plan: _Plan, suspects: tuple) -> str:
    """The warning for the channels that failed the check (`_suspects`), a few by name."""
    names = [f"{tree[plan.three_place[column][1]].name}.{_THREES[plan.three_place[column][0]][1]}" for column in suspects[0]]
    for index, name, _, columns in plan.users:
        if set(columns).intersection(suspects[1]):
            names.append(f"{tree[index].name}.{name}")
    names += [f"{tree[index].name}.visibility" for column, index in plan.visible if column in suspects[1]]
    names += [f"{tree[plan.moved_node[column]].name}.offsetParentMatrix" for column in suspects[2]]
    shown = ", ".join(names[:6]) + (f" and {len(names) - 6} more" if len(names) > 6 else "")
    return (
        f"{method}: under {managed} evaluation {len(names)} channel(s) read off the timeline were not what a "
        f"time context gives ({shown}): the manager lags on them, or they are simulated (a simulation has no "
        f"value at a time context). Every frame was read once more with the evaluation manager off, and the "
        f"mode put back"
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


def _filter_rotate(clip: Any, kept: set) -> None:
    """The rotate rows of `clip` along its frames, each on the representation of its
    rotation nearest the row before, in its node's rotate order (cgmath's ``euler_filter``):
    every pose as it was (within 0.000115 degree on a row after one at gimbal lock), no axis
    a half turn or more from the row before where the node turns less than that. The first
    row of each node is kept, and so is every node of `kept` (uuids: a node that keeps the
    curve of a rotate axis, whose rows are what it plays). The filter works in radians, and
    only a value it moves is turned back into the scene's unit: any other keeps its bits."""
    from cgmath.transforms import euler_filter

    columns = [column for column, node in enumerate(clip.list) if node.uuid not in kept]
    if not columns:
        return
    unit    = OpenMaya.MAngle.internalToUI(1.0)
    block   = np.array(clip.rotate, dtype=float)
    rows    = block[:, columns]
    radians = rows / unit
    turned  = euler_filter(radians, np.asarray(clip.rotate_order)[columns])
    moved   = turned != radians
    if moved.any():
        block[:, columns] = np.where(moved, turned * unit, rows)
        clip.rotate       = block


def _clip(
    method:       str,
    tree:         list,
    plan:         _Plan,
    threes:       np.ndarray,
    ones:         np.ndarray,
    moved:        np.ndarray,
    first:        int,
    step:         int        | float = 1,
    curves:       tuple      | None  = None,
    euler_filter: bool               = False,
) -> Any:
    """The ClipData of `tree` (the nodes at the first frame) and what was read (`_stepped`):
    each channel one block, a node's visibility, then the user attributes that change,
    keyable or not, the offsets, put into the channels (`_offsets.fold`), then the curves
    (`_curves`), each kept beside its channel's rows where the rows are what it plays
    (`_clip_curves.beside`, then ``clip.curves.attach`` for all of them in one call: the
    rows are never written), and last, with `euler_filter`, the rotate rows filtered
    (`_filter_rotate`): a rotate an offset was put into too, and none of a node that keeps
    the curve of a rotate axis. An older
    cgmath's clip holds a keyable user attribute only (`holds_any_user_attribute`): there,
    one that changes and is not keyable is keyable in the data, named in one warning.

    A sample is a row of the clip on its own frame, `first`, ``first + step`` and so on, at
    the scene's rate (``ClipData(rig, frames=[...])``). An older cgmath's clip holds a row
    a frame only (`holds_frame_numbers`): there, for a `step` other than 1, a sample is one
    frame of the clip, its rate the scene's divided by `step` and its first frame `first`
    in those frames (a whole number, the nearest), with one warning."""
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

    rate = OpenMaya.MTime(1.0, OpenMaya.MTime.kSeconds).asUnits(OpenMaya.MTime.uiUnit())
    if step == 1 or not count:
        clip = ClipData(HierarchyData(tree), frames=count, start_frame=first, fps=rate)
    elif holds_frame_numbers():
        clip = ClipData(HierarchyData(tree), frames=[float(first + at * step) for at in range(count)], fps=rate)
    else:
        start = int(math.floor(first / step + 0.5))
        clip  = ClipData(HierarchyData(tree), frames=count, start_frame=start, fps=rate / step)
        LOGGER.warning(
            f"{method}: step={step:g}, and this cgmath's clip holds a row a frame only (a later one holds "
            f"each sample on its own frame, at the scene's rate): the clip is at {rate / step:g} fps, a "
            f"sample a frame, from frame {start}"
        )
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

    # an offset that is driven and identity on every frame moves nothing: its node is left
    # as it was read, not solved
    offsets = {place[index]: matrix for index, matrix in plan.fixed}
    for column, index in enumerate(plan.moved_node):
        if np.any(moved[:, column] != np.eye(4)):
            offsets[place[index]] = moved[:, column]
    if offsets:
        _offsets.fold(clip, offsets, method)

    kept = {}  # {uuid: {channel: whether the clip keeps its curve}}
    if curves is not None and count > 1:
        numbers = np.asarray(clip.frame_numbers, dtype=float)
        scales  = _scale(plan.three_unit), _scale(plan.scalar_unit)
        found   = {}  # {uuid: {channel: keys}}: every curve read, for the clip to keep in one call

        def hold(index: int, channel: str, fn: Any, scale: float) -> None:
            keys = None if fn is None else _clip_curves.beside(fn, scale, numbers)
            if keys is not None:
                found.setdefault(tree[index].uuid, {})[channel] = keys

        for column, fns in enumerate(curves[0]):
            channel, index = plan.three_place[column]
            member = _THREES[channel][0]
            for axis, fn in enumerate(fns):
                hold(index, f"{member}_{'xyz'[axis]}", fn, scales[0][column])
        for column, index in plan.visible:
            hold(index, "visibility", curves[1][column], 1.0)
        animated = {(index, name) for index, name, _ in moving}
        for index, name, leaves, columns in plan.users:
            for leaf, column in zip(leaves, columns) if (index, name) in animated else ():
                hold(index, leaf, curves[1][column], scales[1][column])
        if found:
            kept = clip.curves.attach(found)

    if euler_filter and count > 1:
        _filter_rotate(clip, {uuid for uuid, held in kept.items() if any(held.get(axis) for axis in _ROTATE_AXES)})

    if marked:
        LOGGER.warning(
            f"{method}: {len(marked)} user attribute(s) change along the frames and are not keyable; this "
            f"cgmath's clip holds a keyable one frame by frame only (a cgmath of 2026-12-11 on holds either), so "
            f"they are keyable in the clip: {', '.join(marked)}"
        )
    return clip
