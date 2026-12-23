"""
Transform node class
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
from types import MappingProxyType as _MappingProxyType
from typing import Any, Union

import numpy as np
from maya import cmds
from maya.api import OpenMaya
from rig._internal.journal import barrier as _barrier, cmds_edit as _cmds_edit, statement as _statement
from rig._internal.undo import _undo_chunk
from rig.nodetypes import _files
from rig.nodetypes._base import _NODE_CLASS_DICT, _cast, _is_generic_slot, Attribute, _name_of
from rig.nodetypes.dag_node import DAGNode, _parent_path
from rig.nodetypes.dg_node import DGNode, _attribute_keywords, _got, _positional_name, _typed_creator

LOGGER = logging.getLogger(__name__)


_HIERARCHY_LOAD_DOC = """Loads a hierarchy from a cgmath file (a HierarchyData): it CREATES the nodes.

    ``Transform.load_hierarchy(hierarchy, *, parent=None, world_space=False,
    container=None)`` (and ``Joint.load_hierarchy``, the same), from the class,
    makes the file's transforms, joints and locators, as `create_hierarchy`
    does, always (a second load of one file makes ``root1``)::

        skel = Joint.load_hierarchy("skeleton.npz")        # List: the new nodes, typed, parents first
        arm  = Transform.load_hierarchy("arm.npz", parent="rig_grp")

    Args:
        hierarchy: The file (a str or os.PathLike, ``~`` expanded; a cgmath
            ``.npz`` / ``.json`` / ``.pkl``), or the HierarchyData itself. A
            ClipData, the object or a file that holds one, is built and keyed,
            no keyword, as `create_hierarchy` says; a plain HierarchyData
            (the pose of one frame of a clip is one: ``clip.frames[i]``) makes
            no keys. An asset (``.fbx``, ``.glb``) reads as one pose, no keys
            and no warning: a keyed one is ``ClipData.load_fbx`` or
            ``ClipData.load_glb``, then `create_hierarchy`.
        parent: An existing node to make the roots under (`create_hierarchy`'s
            ``parent``). None: the world.
        world_space: A bool (anything else is a TypeError, before the file is
            read). With `parent` (without, it changes nothing), as
            `create_hierarchy` takes it: False (the default), the roots' values
            from the file as local values under `parent` (the file holds local
            values: under the node it was saved under, it lands where it was,
            as far as the channels it holds place it); True, the roots' world
            matrices in the file (their values read as world values), on every
            frame of a clip.
        container: Inside ``with container()``, whether the new nodes join the
            scope (None: yes), as for every typed create.
        uuids: A bool or None (anything else is a TypeError, before the file
            is read), as `create_hierarchy` takes it: None (the default), as
            ``with rig.uuids():`` or ``rig.set_options(uuids=)`` says, False
            unless one does; False, the nodes keep the uuids Maya gives them,
            so a file loads any number of times; True, every node made takes
            its data's uuid, so a file loaded twice is a ValueError on the
            second load, before anything is made (give the data fresh uuids
            first, ``hierarchy.renew_uuids()``).

    Returns:
        A List of the new nodes, typed (``Joint`` / ``Transform``), parents first:
        ``nodes[0]`` is the first root. Maya renames a node whose name is taken.

    The file is read, and what it holds checked, before anything is made: a
    missing file is a FileNotFoundError, a file of another class a TypeError
    naming what it holds, a NaN or an infinity in a column of a clip that is
    keyed a ValueError, a missing undo plug-in, for a clip with keys, a
    RuntimeError.
    Constraints and other types derived from transform are skipped with a
    warning (`create_hierarchy`'s).

    From a node, ``Transform('root').load_hierarchy(...)`` is a TypeError: rig
    does not update a hierarchy in place (its transforms hold the rig's
    constraints, skins and children); ``Transform.load_hierarchy(path,
    parent='root')`` makes one under it.

    Each call is ONE undo step named ``rig.Transform.load_hierarchy`` (or
    ``rig.Joint.load_hierarchy``), a clip's curves and keys in it, and leaves
    the selection as it was.
    """

# what ``create_hierarchy``'s and ``load_hierarchy``'s world_space= says (`_files.space_flag`)
_HIERARCHY_SPACE = "how the roots' values read under parent: local, or world"

# what a difference across a clip's frames may be, per 1 of the value, and still be the round-off
# of a root's solve under a parent (`_clip_rows`): 2000 frames of a turning root leave 7e-16
_SOLVE_GRAIN = 1e-12

# the keywords ``Transform.create(transform_data)`` reads itself (`_create_from_data`):
# every other keyword is an attribute of the new node
_DATA_CREATE_FLAGS = frozenset({"name", "n", "parent", "p", "uuids"})

# how a hierarchy's data takes fresh uuids (`_files.free_uuids`' advice)
_RENEW = "hierarchy.renew_uuids()"

# the exact Maya node types serialize_hierarchy() captures,
# a locator is a "transform" holding a locator shape.
SERIALIZED_NODE_TYPES = ("transform", "joint")

# cmds.addAttr(dataType=...) names of the typed attribute data kinds (read-only)
TYPED_DATA_NAMES = _MappingProxyType({
    OpenMaya.MFnData.kString:      "string",
    OpenMaya.MFnData.kStringArray: "stringArray",
    OpenMaya.MFnData.kDoubleArray: "doubleArray",
    OpenMaya.MFnData.kFloatArray:  "floatArray",
    OpenMaya.MFnData.kIntArray:    "Int32Array",
    OpenMaya.MFnData.kVectorArray: "vectorArray",
    OpenMaya.MFnData.kPointArray:  "pointArray",
    OpenMaya.MFnData.kMatrix:      "matrix",
})

# the typed data that is geometry: a user attribute of these reads back an MFn set (None while it
# is empty), which no file takes and no cmds.setAttr() sets, so serialize() skips it
_GEOMETRY_DATA = frozenset({
    OpenMaya.MFnData.kMesh,
    OpenMaya.MFnData.kNurbsCurve,
    OpenMaya.MFnData.kNurbsSurface,
    OpenMaya.MFnData.kLattice,
    OpenMaya.MFnData.kSubdSurface,
    OpenMaya.MFnData.kSphere,
    OpenMaya.MFnData.kDynSweptGeometry,
    OpenMaya.MFnData.kPluginGeometry,
})

# array data types older serialized hierarchies stored under "attributeType",
# cmds.addAttr() only accepts them as "dataType".
# "matrix" is left out, it is valid as both.
LEGACY_DATA_TYPES = (
    "stringArray",
    "doubleArray",
    "floatArray",
    "Int32Array",
    "vectorArray",
    "pointArray",
)


def _loads_nothing(attribute: OpenMaya.MObject) -> bool:
    """True for an attribute (its MObject) nothing of which loads back: one of a
    `_GEOMETRY_DATA` type, a message attribute, or a compound whose children all are such,
    nested or not. A generic slot, of any data, is not: only the numbers it holds are written."""
    if attribute.hasFn(OpenMaya.MFn.kTypedAttribute):
        return OpenMaya.MFnTypedAttribute(attribute).attrType() in _GEOMETRY_DATA
    if attribute.hasFn(OpenMaya.MFn.kMessageAttribute):
        return True
    if not attribute.hasFn(OpenMaya.MFn.kCompoundAttribute):
        return False
    compound = OpenMaya.MFnCompoundAttribute(attribute)
    children = [compound.child(i) for i in range(compound.numChildren())]
    return bool(children) and all(_loads_nothing(child) for child in children)


def _is_message(attribute: OpenMaya.MObject) -> bool:
    """True for a message attribute (its MObject), a multi of them too, and for a compound
    whose children all are, nested or not: it holds connections and no value, and
    serialization carries no connection, so nothing of it is written."""
    if attribute.hasFn(OpenMaya.MFn.kMessageAttribute):
        return True
    if not attribute.hasFn(OpenMaya.MFn.kCompoundAttribute):
        return False
    compound = OpenMaya.MFnCompoundAttribute(attribute)
    children = [compound.child(i) for i in range(compound.numChildren())]
    return bool(children) and all(_is_message(child) for child in children)


def _create_nested(node_type: str, **kwargs) -> DAGNode:
    """A node of ``node_type`` made by `Transform.create_hierarchy`, a typed
    create, so the create is nested: a registered type runs its class's typed
    create, any other type is ``cmds.createNode``, cast. It takes neither
    ``Node.create``'s scope rules (the outer create registers every node the
    call made, under the hierarchy's own names) nor its ``skipSelect`` default."""
    node_cls = _NODE_CLASS_DICT.get(node_type)
    if node_cls is not None:
        return node_cls.create(**kwargs)
    return _cast(cmds.createNode(node_type, **kwargs))


def _make_from_data(data: TransformData, name: Any, parent: str | None) -> DAGNode:
    """The node one TransformData describes, made at identity, named `name`,
    under `parent` (a long name; None: the world): a joint or a transform by
    its class's typed create (nested, see `_create_nested`), a locator's
    transform by ``spaceLocator``. `create_hierarchy`'s per-node create, which
    ``Transform.create(data)`` shares (the values are `_set_values`'s)."""
    if data.node_type == "locator":
        obj = _cast(_cmds_edit.spaceLocator(name=name)[0])
    else:
        return _create_nested(data.node_type, name=name, parent=parent)
    if parent is not None:
        # relative: its values go on as local values, and a parent that kept its world
        # place would leave a shear under a non-uniformly scaled node, which no value undoes
        _cmds_edit.parent(type(obj).get_long_name(obj), parent, relative=True)
    return obj


def _set_values(node: DAGNode, data: TransformData) -> None:
    """Sets the values `data` holds for `node` (scale, rotate, translate,
    rotate order and axis, visibility; on a joint its orient, segment scale
    compensate, radius and draw style): what `create_hierarchy` and
    ``Transform.create(data)`` set once the node exists."""
    node.set_attrs(skip_missing=True, **data.to_attributes())


def _keyed_copy(hierarchy: HierarchyData | ClipData) -> HierarchyData | ClipData:
    """A copy of `hierarchy` for `create_hierarchy` and `key_hierarchy` to name and key: its
    ``copy()``. A clip that turns ``rotate`` along the shorter arc between rows set apart
    (``rotate_interpolation`` "quaternion", frame numbers that are not one frame after the
    other) is read on every whole frame first (``clip.sample()``, a clip of its own, the
    same nodes by uuid): a Maya curve runs one axis at a time, so a key a frame is what
    plays that arc, as cgmath's own fbx writers key such a clip."""
    from cgmath.hierarchy import ClipData
    from rig.nodetypes import _clip_sample

    if isinstance(hierarchy, ClipData) and hierarchy.frame_count > 1 and _clip_sample.holds_frame_numbers():
        apart = bool(np.any(np.diff(hierarchy.frame_numbers) != 1.0))
        if apart and hierarchy.rotate_interpolation == "quaternion" and hierarchy.interpolation != "step":
            return hierarchy.sample()
    return hierarchy.copy()


def _frame_values(hierarchy: HierarchyData | ClipData) -> list[tuple[dict, dict]]:
    """``(values, user attributes)`` per node of `hierarchy`, in the order of its ``.list``:
    the plain values a node takes (a TransformData's ``to_attributes()``) and its user-defined
    attributes. A HierarchyData's nodes hold them. A node of a ClipData answers for every
    frame, so a clip's are read off the pose of its first frame (``clip.frames[0]``): what a
    channel with no key takes, a node's visibility and its user attributes too, which a clip
    holds frame by frame (`_clip_rows` keys the ones that change). A clip of no frames holds
    the one pose its nodes do. Plain dicts, read once: a pose is never copied, as its nodes'
    names may hold their Maya nodes by then (a node does not copy)."""
    from cgmath.hierarchy import ClipData

    nodes = hierarchy.list
    if isinstance(hierarchy, ClipData) and hierarchy.frame_count:
        nodes = hierarchy.frames[0].list
    return [(node.to_attributes(), node.user_defined_attributes) for node in nodes]


def _changed_values(node: DAGNode, values: dict) -> dict:
    """The values of `values` (a TransformData's ``to_attributes()``) `node` does not hold
    already (to 1e-12), each a plug it has: what `key_hierarchy` sets, so a channel it leaves
    as it is may be locked (a skinCluster locks its mesh's transform)."""
    changed = {}
    for attr, value in values.items():
        plug = node.find_attr(attr, quiet=True)
        if plug is None:
            continue
        try:
            held = np.asarray(plug.get(), dtype=float).ravel()
            want = np.asarray(value, dtype=float).ravel()
            same = held.shape == want.shape and np.allclose(held, want, rtol=0.0, atol=1e-12)
        except (TypeError, ValueError):
            same = False
        if not same:
            changed[attr] = value
    return changed


def _free_values(node: DAGNode, changed: dict, rows: list[tuple]) -> tuple[dict, list, list]:
    """What the locks of `node` leave of `changed` (`_changed_values`) and of its key `rows`
    (`_clip_rows`): ``(values, rows left out, locked names)``. A locked scalar or compound is
    left out whole. A compound with a locked axis gives its free axes one by one (it takes no
    value while a child is locked), and the locked axis counts only where the data changes it.
    A key on a locked axis is left out too."""
    long_name = type(node).get_long_name(node)
    held      = set(cmds.listAttr(long_name, locked=True) or [])
    if not held:
        return changed, [], []
    free, locked = {}, []
    for attr, value in changed.items():
        if attr in held:  # a scalar, or the compound itself (its children are listed with it)
            locked.append(attr)
            continue
        children = cmds.attributeQuery(attr, node=long_name, listChildren=True) or []
        if held.isdisjoint(children):
            free[attr] = value
            continue
        axes = dict(zip(children, np.asarray(value, dtype=float).ravel().tolist()))
        for child, axis in _changed_values(node, axes).items():
            if child in held:
                locked.append(child)
            else:
                free[child] = axis
    left = [row for row in rows if row[1] in held]
    for _, attr, _ in left:
        above = cmds.attributeQuery(attr, node=long_name, listParent=True) or []
        if attr not in locked and not set(above).intersection(locked):
            locked.append(attr)
    return free, left, locked


def _key_plan(
    hierarchy: HierarchyData | ClipData,
    keyed:     set           | None     = None,
    strict:    bool          | None     = None,
    method:    str                      = "key_hierarchy",
) -> tuple[list, list, list]:
    """What `key_hierarchy` writes, checked before the first edit: ``(rows, changes, left)``.
    `hierarchy` is a copy whose nodes' names are the Maya nodes they key; with `keyed` (the
    ids of the nodes it paired) only those are read, the rest of the data keys nothing.
    ``rows`` are the keys (`_clip_rows`: a NaN, a missing plug-in) and ``changes`` the
    ``(node, values)`` to set, each a value its node does not hold already.

    `strict` says what a channel that cannot be written is. True: an attribute a joint's data
    sets and its node lacks (the node is no joint), and a locked channel the data changes or
    keys, are each a ValueError naming every one. False: they are left out, the node's other
    channels written (`_free_values`), and ``left`` describes them for the caller's one
    warning. None (``rig.create_scene``, whose nodes were made from the data): a lock is the
    ValueError, and an attribute a node lacks is left out, as `_set_values` leaves it."""
    rows = _clip_rows(hierarchy, {}, only=keyed)
    keys = {}
    for row in rows:
        keys.setdefault(id(row[0]), []).append(row)

    # a node by its own object (``.list``): a clip hands out a new one per node on every pass
    lacking, locked, changes, dropped = [], [], [], set()
    for data, (values, _) in zip(hierarchy.list, _frame_values(hierarchy)):
        if keyed is not None and id(data) not in keyed:
            continue
        node = data.name
        if strict is not None and data.node_type == "joint":  # a transform's data sets nothing a joint lacks
            absent = [attr for attr in values if node.find_attr(attr, quiet=True) is None]
            if absent:
                lacking.append(f"{node} ({', '.join(absent)})")
        free, left, held = _free_values(node, _changed_values(node, values), keys.get(id(data), []))
        changes.append((node, free))
        dropped.update(id(row) for row in left)
        locked.extend(f"{node}.{attr}" for attr in held)

    if strict is not False:
        hint = "strict=False skips them, " if strict else ""
        if lacking:
            raise ValueError(
                f"{method}: {len(lacking)} node(s) lack attributes their data sets (a joint's data, a node that "
                f"is no joint): {', '.join(lacking)}; {hint}nothing was keyed"
            )
        if locked:
            raise ValueError(
                f"{method}: the data changes {len(locked)} locked channel(s): {', '.join(locked)} "
                f"(a skinCluster locks its mesh's transform); {hint}nothing was keyed"
            )
    left = []
    if lacking:
        left.append(f"{len(lacking)} node(s) lacking attributes a joint's data sets: {', '.join(lacking)}")
    if locked:
        left.append(f"{len(locked)} locked channel(s): {', '.join(locked)}")
    return [row for row in rows if id(row) not in dropped], changes, left


def _key_options(clip: ClipData, count: int, stepped: bool = False, flat: bool = False) -> dict:
    """AnimCurve's options for a curve of `count` keys keyed from `clip` (`_clip_rows`): the
    clip defines them. Linear tangents, as a clip reads a straight line between two rows,
    with a step out for a clip whose ``interpolation`` is "step" and for a channel that
    holds a whole number (`stepped`); the clip's ``pre_infinity`` and ``post_infinity``,
    which are setInfinity's names but for ``cycle_relative``, which AnimCurve reads too.

    A linear infinity carries on the slope of the end rows. Maya's carries on the end key's
    outer tangent, and gives a linear one no slope (measured: the curve holds): that one
    tangent is a spline, which takes the slope of the end segment (measured against the
    clip 60 frames out: 5e-11). A curve that steps has no slope to carry on, and holds; one
    that cannot climb (`flat`: a visibility, a bool, an enum) cycles plainly where the
    clip's cycle is relative: both as the clip reads them. On a cgmath from before a clip
    held any of this: linear, a step where `stepped`, constant infinities.

    A channel the clip holds a curve of its own for takes none of these: it is keyed as that
    curve, with the curve's tangents and infinities (`_clip_curves.keys_of`)."""
    from rig.nodetypes import _clip_sample

    timed   = _clip_sample.holds_frame_numbers()
    stepped = stepped or (timed and clip.interpolation == "step")
    ins     = ["linear"] * count
    outs    = ["step" if stepped else "linear"] * count
    options = {"in_tangents": ins, "out_tangents": outs}
    for side, ends, end in (("pre_infinity", ins, 0), ("post_infinity", outs, -1)):
        kind = getattr(clip, side) if timed else "constant"
        if kind == "linear" and stepped:
            kind = "constant"
        elif kind == "linear":
            ends[end] = "spline"
        elif kind == "cycle_relative" and flat:
            kind = "cycle"
        options[side] = kind
    return options


def _clip_rows(hierarchy: HierarchyData | ClipData, solved: dict, only: set | None = None) -> list[tuple]:
    """The keys a ClipData needs, ``(node data, attribute, keys)`` per column of its (F, N, 3)
    blocks with any difference across the frames, each with a key on every row. A flat
    column has no row: `_set_values` sets it as a plain value (so a one-frame clip has
    none, and a plain HierarchyData none at all). `solved` holds the roots solved under a
    parent (`_build_hierarchy`), whose round-off is no difference: a turning root's scale, 1
    in the clip, comes back 1 give or take 1e-15 (`_SOLVE_GRAIN`). A joint that has to take
    out a scale no plug gives it (`_held_scale`) has its own rows, on ``inverseScale``. A
    shear's columns are Maya's ``shearXY``, ``shearXZ`` and ``shearYZ``.
    `only` (the ids of the nodes `key_hierarchy` paired) leaves every other node without a
    row, so a NaN in a node that takes no key is no error.

    A node's visibility and the user attributes the clip animates are keyed the same way,
    where they change along the frames (a double3 / float3 one child at a time): keyable or
    not where the clip lists them (``clip.user_channels``), the keyable ones on an older
    cgmath. What holds a whole number steps from key to key, as Maya keys it: the
    visibility, a bool, an enum, a long, short, byte or char.

    A row's key lands on the row's frame number (``clip.frame_numbers``: ``start_frame + k``
    for a clip with a row a frame, and on a cgmath from before frame numbers) whatever the
    scene's rate: another rate logs one warning, keys or none, and the scene's time unit and
    playback range are not touched. The tangents and the infinities are the clip's
    (`_key_options`): linear between two keys, as the clip reads between two rows, a step
    for a clip whose ``interpolation`` is "step". Read before any node is made, so a NaN
    (no key takes one) or a missing undo plug-in refuses with nothing made.

    A channel whose rows are baked from a curve of the clip's own (``clip.curves``, cgmath
    4.2 on) is keyed with that curve in place of a key a row, where the clip says a bridge
    keys it (`_clip_curves.sources`): its keys on their own frames, its tangents by name,
    its infinities. Such a row is a `_clip_curves.SourceRow`, which `_key_rows` checks
    once Maya holds the keys."""
    from cgmath.hierarchy import MAYA_ATTRIBUTE_MAP, ClipData
    from rig import plugins
    from rig.nodetypes import _clip_curves, _clip_sample
    from rig.nodetypes.anim_curve import AnimCurve

    if not isinstance(hierarchy, ClipData) or not hierarchy.frame_count:
        return []
    nodes  = hierarchy.list  # the clip's own node objects, one a column of its blocks
    frames = hierarchy.frames
    if _clip_sample.holds_frame_numbers():
        times = np.asarray(hierarchy.frame_numbers, dtype=float)
    else:
        times = hierarchy.start_frame + np.arange(hierarchy.frame_count)
    count    = len(times)
    tangents = _key_options(hierarchy, count)                           # a channel that runs between its keys
    stepped  = _key_options(hierarchy, count, stepped=True)             # one that holds a whole number
    flat     = _key_options(hierarchy, count, stepped=True, flat=True)  # and cannot climb: visibility, a bool, an enum
    grain    = np.array([_SOLVE_GRAIN if id(node) in solved else 0.0 for node in nodes])[:, None]
    sources  = _clip_curves.sources(hierarchy)
    rows     = []

    def row(data: Any, attr: str, values: np.ndarray, key: str, how: dict) -> tuple:
        """The row of one channel: keyed with its curve where the clip holds one to key
        (`key`, the channel as ``clip.curves`` names it), else with a key a row."""
        source = sources.get(data.uuid, {}).get(key)
        if source is None:
            return data, attr, AnimCurve(values, times=times, **how)
        made        = _clip_curves.SourceRow((data, attr, _clip_curves.keys_of(source)))
        made.source = source
        return made

    for channel in ClipData.FRAMED_CHANNELS:
        attr  = MAYA_ATTRIBUTE_MAP[channel]
        axes  = ("XY", "XZ", "YZ") if attr == "shear" else "XYZ"  # Maya's shearXY, shearXZ, shearYZ
        block = getattr(frames, channel.lstrip("_"))
        moved = ~(np.abs(block - block[0]) <= grain * (1.0 + np.abs(block[0])))
        for node, axis in np.argwhere(moved.any(axis=0)).tolist():
            if only is not None and id(nodes[node]) not in only:
                continue
            key = f"{channel.lstrip('_')}_{axes[axis].lower()}"
            rows.append(row(nodes[node], f"{attr}{axes[axis]}", block[:, node, axis], key, tangents))

    shown = np.asarray(frames.visibility, dtype=bool)
    for node in np.flatnonzero((shown != shown[:1]).any(axis=0)).tolist():
        if only is None or id(nodes[node]) in only:
            rows.append(row(nodes[node], "visibility", shown[:, node].astype(float), "visibility", flat))

    listed = hierarchy.user_channels if _clip_sample.holds_any_user_attribute() else None
    for place, node in enumerate(nodes):
        if only is not None and id(node) not in only:
            continue
        attrs  = node.user_defined_attributes or {}
        leaves = _clip_sample._user_candidates(attrs)
        if listed is None:  # an older cgmath: its clip holds a keyable one only, and lists none
            read = {name: getattr(hierarchy[place], name) for name in leaves if attrs[name].get("keyable")}
        else:
            read = {name: held for name, held in listed.get(node.uuid, {}).items() if name in leaves}
        for name, held in read.items():
            held = np.asarray(held, dtype=float).reshape(len(times), -1)
            for column in np.flatnonzero((held != held[:1]).any(axis=0)).tolist():
                leaf = leaves[name][column]
                kind = attrs[leaf].get("attributeType")
                how  = flat if kind in ("bool", "enum") else stepped if kind in _clip_sample._WHOLE else tangents
                rows.append(row(node, leaf, held[:, column], leaf, how))

    for node in nodes:
        if only is not None and id(node) not in only:
            continue
        held = _held_scale(node, solved)
        for axis in () if held is None else np.flatnonzero(np.ptp(held, axis=0)).tolist():
            keys = AnimCurve(held[:, axis], times=times, **tangents)
            rows.append((node, f"inverseScale{'XYZ'[axis]}", keys))
    if rows and not plugins._fast_path_ready():
        raise RuntimeError(
            f"rig needs its undo plug-in 'undoable_api_command' to key a clip, and it could "
            f"not be loaded ({plugins._plugin_whereabouts()}); nothing was made"
        )
    scene = OpenMaya.MTime(1.0, OpenMaya.MTime.kSeconds).asUnits(OpenMaya.MTime.uiUnit())
    if abs(hierarchy.fps - scene) > 1e-3:  # a clip's 23.976 is the scene's 24000 / 1001
        LOGGER.warning(
            f"The clip is at {hierarchy.fps:g} fps and the scene at {scene:g} fps: its frames "
            f"land frame for frame, on the clip's frame numbers, and play at the scene's rate"
        )
    return rows


def _key_rows(rows: list[tuple]) -> None:
    """Keys the channels of `rows` (`_clip_rows`, its nodes made) in one statement: every row
    planned, then every curve written. A channel the node has not (a transform's joint
    orient) is left out, as `_set_values` leaves out its value.

    A row keyed with a curve of the clip's own (a `_clip_curves.SourceRow`) names its
    tangents, and Maya works a named tangent out by itself: what it made of each is read
    back, and a curve with a side that is not the clip's is keyed once more, that side
    "fixed" with the clip's slope (`_clip_curves.settled`), in the same undo step."""
    from rig._internal.list import List
    from rig.nodetypes import _clip_curves

    found = [(row[0].name.find_attr(row[1], quiet=True), row) for row in rows]
    found = [pair for pair in found if pair[0] is not None]
    if not found:
        return
    List([plug for plug, _ in found]) << [row[2] for _, row in found]
    again = []
    for plug, row in found:
        source = getattr(row, "source", None)
        keys   = None if source is None else _clip_curves.settled(plug, source)
        if keys is not None:
            again.append((plug, keys))
    if again:
        List([plug for plug, _ in again]) << [keys for _, keys in again]


def _held_scale(node: Any, solved: dict) -> np.ndarray | None:
    """The (F, 3) scale in the clip of the parent of `node`, for a joint that compensates and
    whose parent's plug no longer holds it: a joint root that does not compensate, solved
    under a scaled node, takes that node's scale into its own (`_build_hierarchy`). None for
    any other node."""
    parent = node.get_parent()
    if id(parent) not in solved or parent.node_type != "joint":
        return None
    return solved[id(parent)][1] if node.node_type == "joint" and node.segment_scale_compensate else None


def _clip_inverse_scales(hierarchy: ClipData, solved: dict, only: set | None = None) -> None:
    """Makes the joints of a ClipData evaluate what its world matrices hold (its nodes made):
    cgmath takes the parent's scale out of a joint whose segment scale compensate is on, on
    every frame, and Maya only out of a joint whose ``inverseScale`` holds it. A joint under
    a joint of the clip is wired, ``parent.scale >> joint.inverseScale``, as ``cmds.parent``
    wires one, or takes `_held_scale` as its plain value (its keys are `_clip_rows`'). A root
    solved under a node outside the clip takes that node's world scale: the value its solve
    took out, which no plug of that node holds when the scale comes from above it. A joint
    under a transform of the clip is left as Maya leaves it, unwired.

    `only` (the ids of the nodes `key_hierarchy` paired, on nodes it did not make) leaves out a
    joint that is not keyed or whose node has no ``inverseScale`` (it is no joint), and wires
    one only to a keyed parent whose node is its parent in Maya."""
    for node in hierarchy.list:
        if node.node_type != "joint" or not node.segment_scale_compensate:
            continue
        if only is not None and id(node) not in only:
            continue
        inverse = node.name.find_attr("inverseScale", quiet=only is not None)
        if inverse is None:
            continue
        parent = node.get_parent()
        held   = _held_scale(node, solved)
        if id(node) in solved:
            inverse.set(*solved[id(node)][0].tolist())
        elif held is not None:
            inverse.set(*held[0].tolist())
        elif getattr(parent, "node_type", None) == "joint":
            if only is not None and (id(parent) not in only or not _is_parent(parent.name, node.name)):
                continue
            scale = parent.name.find_attr("scale")
            if not cmds.isConnected(str(scale), str(inverse)):  # a node key_hierarchy keys may be wired
                scale.connect(inverse)


def _is_parent(parent: DAGNode, child: DAGNode) -> bool:
    """True when `parent` is the node `child` sits under in Maya."""
    above = cmds.listRelatives(type(child).get_long_name(child), parent=True, fullPath=True) or []
    return above == [type(parent).get_long_name(parent)]


def _walk_hierarchy(root: DAGNode, kinds: tuple | None = None, exclude: tuple = ()) -> tuple[list, dict, dict]:
    """`root` and the transforms and joints below it, parents first, typed: the nodes
    `serialize_hierarchy` reads and `key_hierarchy` pairs by order, in the one order. With
    them, the count per type of the nodes left out: ``type="transform"`` also lists every
    type derived from it (constraints, ikHandles...), which no TransformData describes, so
    each is skipped with what is under it.

    `kinds` (`_node_kinds`: the node types the caller keeps) and `exclude` (`_name_patterns`:
    patterns of the names it leaves out) narrow the walk. A node they leave out goes with
    what is under it, `root` is kept whatever it is, and the third dict counts, per type,
    the nodes they would have kept under one they left out: the nodes the caller lost
    without naming them. A node no TransformData describes is not counted as skipped when
    the caller left it out: by its name, or, with `kinds`, by not asking for its type."""
    wanted  = SERIALIZED_NODE_TYPES if kinds is None else kinds
    nodes   = [root]
    skipped = {}
    lost    = {}

    def _named(name):
        short = name.rsplit("|", 1)[-1]
        return any(fnmatch.fnmatchcase(short, pattern) for pattern in exclude)

    def _recurse(leaf):
        # a hierarchy the way it should be, unlike listRelatives(ad=True), whose order is its own
        for child in leaf.get_children(c=True, noIntermediate=True, type="transform") or []:
            name      = _name_of(child)
            node_type = cmds.nodeType(name)
            named     = _named(name)
            if not named and node_type not in SERIALIZED_NODE_TYPES:
                if kinds is None:
                    below = cmds.listRelatives(name, ad=True, type="transform", f=True)
                    for under in [name] + (below or []):
                        under_type          = cmds.nodeType(under)
                        skipped[under_type] = skipped.get(under_type, 0) + 1
                continue
            if named or node_type not in wanted:
                for under in cmds.listRelatives(name, ad=True, type="transform", f=True) or []:
                    under_type = cmds.nodeType(under)
                    if under_type in wanted and not _named(under):
                        lost[under_type] = lost.get(under_type, 0) + 1
                continue
            nodes.append(child)
            _recurse(child)

    _recurse(root)
    return nodes, skipped, lost


def _node_kinds(method: str, kinds: Any) -> tuple | None:
    """What ``type=`` says: None (every type a TransformData describes), or the tuple of the
    node types kept. A TypeError for anything that is no str and no list of them, a
    ValueError for a type no TransformData describes, both before anything is read."""
    if kinds is None:
        return None
    given = (kinds,) if isinstance(kinds, str) else kinds
    if not isinstance(given, (list, tuple)) or not given or not all(isinstance(kind, str) for kind in given):
        raise TypeError(f"{method}: type= takes a node type or a list of them, {SERIALIZED_NODE_TYPES}, not {kinds!r}")
    unknown = [kind for kind in given if kind not in SERIALIZED_NODE_TYPES]
    if unknown:
        raise ValueError(
            f"{method}: type= takes the node types a TransformData describes, {SERIALIZED_NODE_TYPES}, "
            f"not {', '.join(map(repr, unknown))}"
        )
    return tuple(given)


def _name_patterns(method: str, exclude: Any) -> tuple:
    """What ``exclude=`` says: the tuple of the name patterns left out (none for None). A
    TypeError for anything that is no str and no list of them, before anything is read."""
    if exclude is None:
        return ()
    given = (exclude,) if isinstance(exclude, str) else exclude
    if not isinstance(given, (list, tuple)) or not all(isinstance(pattern, str) for pattern in given):
        raise TypeError(f"{method}: exclude= takes a name pattern or a list of them ('*helper__*'), not {exclude!r}")
    return tuple(given)


def _warn_left_out(method: str, skipped: dict, lost: dict) -> None:
    """The one warning of a walk (`_walk_hierarchy`): the nodes no TransformData describes,
    and the nodes the caller's own filter kept that sat under one it left out."""
    if skipped:
        counts = ", ".join(f"{v} {k}" for k, v in sorted(skipped.items()))
        LOGGER.warning(f"Skipped nodes that can't be serialized: {counts}")
    if lost:
        counts = ", ".join(f"{v} {k}" for k, v in sorted(lost.items()))
        LOGGER.warning(f"{method}: left out with the node above them, which type= or exclude= leaves out: {counts}")


def _serialize_hierarchy(
    root:     DAGNode,
    bindpose: bool    | str  | DGNode,
    kinds:    tuple   | None,
    exclude:  tuple,
) -> HierarchyData:
    """`Transform.serialize_hierarchy`, its ``type=`` and ``exclude=`` checked (`_node_kinds`,
    `_name_patterns`): the method's keyword ``type`` hides the builtin there."""
    from cgmath.hierarchy import HierarchyData
    from rig.nodetypes import _offsets

    # the argument is checked before the walk; bool before int (True is an int)
    if bindpose is not False:
        if isinstance(bindpose, bool):
            pass
        elif isinstance(bindpose, DGNode):
            bindpose = _name_of(bindpose)
        elif not isinstance(bindpose, str) or isinstance(bindpose, Attribute):
            raise TypeError(
                f"bindpose= takes False, True or a dagPose name, not {bindpose!r}"
            )

    # serialize the root: every node's channels as they are, the offsets go in last
    top = root._serialize_channels()
    _set_parent_uuid(top, None)

    # then the nodes below it, in the walk's order
    nodes, skipped, lost = _walk_hierarchy(root, kinds, exclude)
    tree = [top] + [node._serialize_channels() for node in nodes[1:]]
    objs = [type(node)._raw_get_mobject(node) for node in nodes]  # their MObjects, for the bind pose

    if bindpose is not False:
        from rig.nodetypes import _bindpose

        for index, entry in _bindpose.resolve(type(root).get_short_name(root), objs, bindpose).items():
            _bindpose.apply(tree[index], entry, objs[index])

    _warn_left_out("serialize_hierarchy", skipped, lost)
    data = HierarchyData(tree)

    # a node moved by its offsetParentMatrix: the offset goes into its channels, parents
    # first (a bind pose holds the channels only, and a restore leaves the offset where it is)
    offsets = _offsets.read(objs)
    if offsets:
        place = {node.uuid: at for at, node in enumerate(data.list)}
        _offsets.fold(data, {place[tree[index].uuid]: matrix for index, matrix in offsets.items()}, "serialize_hierarchy")
    return data


def _serialize_clip(
    root:         DAGNode,
    first:        int,
    last:         int,
    kinds:        tuple   | None,
    exclude:      tuple,
    mode:         str,
    names:        tuple,
    verify:       bool,
    step:         int     | float,
    evaluation:   str     | None,
    euler_filter: bool,
) -> ClipData:
    """`Transform.serialize_clip`, its arguments checked: the walk, then the frames
    (`rig.nodetypes._clip_sample`), which read the nodes once with the timeline on `first`,
    their channels as they are (the frames put the offsets in)."""
    from rig.nodetypes import _clip_sample

    nodes, skipped, lost = _walk_hierarchy(root, kinds, exclude)
    objs = [type(node)._raw_get_mobject(node) for node in nodes]

    def read_rest():
        tree = [node._serialize_channels() for node in nodes]
        _set_parent_uuid(tree[0], None)
        return tree

    clip = _clip_sample.record(
        "serialize_clip", objs, read_rest, first, last, mode, names, verify, step, evaluation, euler_filter
    )
    _warn_left_out("serialize_clip", skipped, lost)
    return clip


# what `key_hierarchy`'s flags say (`_key_flag`)
_KEY_FLAGS = _MappingProxyType({
    "uuids":  "True (a node of the data keys the node holding its uuid), False (by index) or None (the default: "
              "as rig.uuids() or rig.set_options(uuids=) says, else False)",
    "index":  "True (the default: node i of the data keys node i, in order) or False (the one node of its name)",
    "strict": "True (the default: what cannot be keyed is a ValueError) or False (it is skipped, with a warning)",
})


def _key_flag(method: str, flag: str, value: Any) -> bool:
    """A flag of `key_hierarchy` (`method`, ``"Joint.key_hierarchy"``) as a bool: anything but a
    bool (None, ``1``) is a TypeError naming it and what it says, before anything is read."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{method}: {flag}= is {_KEY_FLAGS[flag]}, not {value!r}")
    return bool(value)


def _own_rows(hierarchy: HierarchyData | ClipData, own: Any) -> list:
    """The nodes of `hierarchy` a node keys by uuid or by name: `own`, the node of the data
    that is the node itself, with the ones under it in the data, in the data's order; every
    one when the data does not hold the node (`own` None: a group above the skeleton). Each
    is the data's own node object (its ``.list``'s), `own` too."""
    if own is None:
        return list(hierarchy.list)
    below = {id(data) for data in own.get_branch().list} | {id(own)}
    return [data for data in hierarchy.list if id(data) in below]


def _pair_by_uuid(top: DAGNode, hierarchy: HierarchyData | ClipData) -> tuple[list, list]:
    """``key_hierarchy(uuids=True)``: ``(pairs, missed)``, a ``(node data, Maya node)`` per
    expected node of `hierarchy` (`_own_rows`) whose uuid one node at or below `top` holds,
    and the others described."""
    long_top = type(top).get_long_name(top)
    held     = type(top)._raw_get_uuid(top).upper()
    own      = next((data for data in hierarchy.list if data.uuid and str(data.uuid).upper() == held), None)
    pairs, missed = [], []
    for data in _own_rows(hierarchy, own):
        found = cmds.ls(str(data.uuid).upper(), long=True) if data.uuid else []
        found = [path for path in found if path == long_top or path.startswith(long_top + "|")]
        if len(found) == 1:
            pairs.append((data, _cast(found[0])))
        else:
            missed.append(f"{data.name!r} ({', '.join(sorted(found)) or 'none'})")
    return pairs, missed


def _pair_by_name(top: DAGNode, hierarchy: HierarchyData | ClipData) -> tuple[list, list]:
    """``key_hierarchy(index=False)``: ``(pairs, missed)``, a ``(node data, Maya node)`` per
    expected node of `hierarchy` (`_own_rows`: `top` is the one node of the data of its name,
    or none of them) whose name one node at or below `top` has, and the others described: no
    node, several, or a name several expected nodes of the data share."""
    long_top = type(top).get_long_name(top)
    named    = {}
    for path in [long_top] + (cmds.listRelatives(long_top, allDescendents=True, type="transform", fullPath=True) or []):
        named.setdefault(path.rsplit("|", 1)[-1], []).append(path)
    mine = [data for data in hierarchy.list if data.name == long_top.rsplit("|", 1)[-1]]
    rows = _own_rows(hierarchy, mine[0] if len(mine) == 1 else None)
    held = {}
    for data in rows:
        held[data.name] = held.get(data.name, 0) + 1
    pairs, missed = [], []
    for data in rows:
        found = named.get(data.name, [])
        if held[data.name] > 1:
            missed.append(f"{data.name!r} ({held[data.name]} nodes of the data have the name)")
        elif len(found) == 1:
            pairs.append((data, _cast(found[0])))
        else:
            missed.append(f"{data.name!r} ({', '.join(sorted(found)) or 'none'})")
    return pairs, missed


def _put_back_selection(before: list[str]) -> None:
    """Selects `before` again, in its order (``cmds.ls(orderedSelection=True,
    long=True)`` read before a create), or clears a selection a create made
    when it was empty."""
    if before:
        _cmds_edit.select(before[:-1], replace=True)
        _cmds_edit.select(before[-1], add=True)
    elif cmds.ls(selection=True):
        _cmds_edit.select(clear=True)


def _typed_nodes(names: list[str]) -> List:
    """The List of the typed nodes `names` name (`_build_hierarchy`'s, parents
    first): `create_hierarchy`'s and `load_hierarchy`'s result."""
    from rig._internal.list import List

    return List([_cast(name) for name in names])


def _set_parent_uuid(node: TransformData, uuid: str | None) -> None:
    """Sets the uuid of the parent of the TransformData `node` (None: a root):
    its ``parent_uuid`` since cgmath 2.0.0, its ``parent_node`` on 1.0.4
    (``parent_node`` is the 1.0.4 name: a deprecated alias that takes a uuid
    only on 2.0.0, gone on 3.0.0)."""
    field = "parent_uuid" if hasattr(type(node), "parent_uuid") else "parent_node"
    setattr(node, field, uuid)


def _compensated_inverse_scale(node: DAGNode) -> np.ndarray | None:
    """The inverse scale `Transform.set_matrix` takes out of the matrix of a
    joint whose segment scale compensate is on and whose inverse scale is not
    uniform and positive (a joint under a non-uniformly or negatively scaled
    parent joint): ``xform -m`` misplaces the first, and flips the scale and
    rotate of the second (which moves its compensated children, whose inverse
    scale is its scale). None for every other node (a uniform positive
    inverse scale, (2, 2, 2) say, ``xform -m`` sets exactly, its channels
    kept)."""
    if not type(node)._raw_get_mobject(node).hasFn(OpenMaya.MFn.kJoint):
        return None
    if not node.find_attr("segmentScaleCompensate").get():
        return None
    inverse_scale = node.find_attr("inverseScale").get()[0]
    if inverse_scale[0] == inverse_scale[1] == inverse_scale[2] > 0:
        return None
    return np.array(inverse_scale, dtype=float)


class Transform(DAGNode):
    """
    Transform node class
    """

    NATIVE_NODE_TYPE = "transform"
    FN_SET           = OpenMaya.MFnTransform

    # --- creation

    def duplicate_geometry(
        self,
        name:        str  | None             = None,
        parent:      str  | Transform | None = None,
        clean_sets:  bool                    = True,
        clean_xform: bool                    = True,
    ) -> Transform:
        """Duplicates the geometry under this node.

        Args:
            name: Name for the duplicated geometry.
                If None, use the input geometry name.
            parent: Parent of the duplicated geometry.
                If None, parent to world.
            clean_sets: If True, remove the duplicate from display layers and sets.
            clean_xform: If True, freezes the duplicate's xform channels and
                moves its pivots to its own origin (`set_pivots`' object
                space: under a moved parent, the parent's origin).

        Returns:
            The duplicated geometry name.
        """
        dup = self.duplicate(parentOnly=False)[0]
        dup.set_parent(parent or None)
        dup.rename(name or type(self).get_short_name(self))
        dup.delete(ch=True)
        dup.set_xform_attrs_locked(False)

        # clean shapes
        nodes = [dup]
        for each in dup.get_children(children=True) or []:
            if each.has_base_type("transform"):
                _cmds_edit.delete(each)
            elif each.find_attr("intermediateObject").get():
                _cmds_edit.delete(each)
            else:
                nodes.append(each)

        if clean_sets:
            # remove geom from all display layers
            _cmds_edit.editDisplayLayerMembers("defaultLayer", *nodes, noRecurse=True)
            # remove geom from all object sets
            for node in nodes:
                attrs = cmds.listConnections(
                    node,
                    source      = False,
                    destination = True,
                    connections = True,
                    plugs       = True,
                    type        = "objectSet",
                    exactType   = True,
                )
                if attrs:
                    for src, dst in zip(*[iter(attrs)] * 2):
                        _cmds_edit.disconnectAttr(src, dst)

        # clean xform
        if clean_xform:
            dup.freeze(t=True, r=True, s=True, a=True)
            dup.set_pivots((0, 0, 0))

        return dup

    # --- hierarchy

    def _search_regex(self, match_name, exact_match, _regex):
        # construct search regex, reused in recursions
        if _regex:
            return _regex
        elif match_name:
            names = [match_name] if isinstance(match_name, str) else match_name
            if exact_match:
                return re.compile(r"|".join([rf"^{_name_of(x)}$" for x in names])).match
            else:
                return re.compile(r"|".join([rf"{_name_of(x)}" for x in names])).search

    def iter_shapes(
        self,
        shape_type:   str       | list[str],
        match_name:   list[str] | str | None = None,
        exact_match:  bool                   = False,
        as_transform: bool                   = True,
        _regex:       str       | None       = None,
    ) -> "DAGNode":
        """A generator that traverse the hierarchy of this node and yields shapes
        nodes.

        Args:
            shape_type: The shape type.
            match_name: One or more of names to match, can be regex.
            exact_match: If True, match exact names, otherwise do partial match.
            as_transform: If True, returns the transform node instead of shape node.

        Yields:
            Transform nodes that meet criteria.
        """
        regex = self._search_regex(match_name, exact_match, _regex)
        found = set()
        for node in reversed(
            self.get_children(allDescendents=True, noIntermediate=True, type=shape_type)
        ):
            if as_transform:
                node = node.get_parent()
            if node not in found and (not regex or regex(type(node).get_short_name(node))):
                yield node

    def find_shape(self, shape_type: str, match_name: str, **kwargs) -> DAGNode:
        """Returns the first shape transform matching given criteria,
        or None if no match.

        Args:
            shape_type: The shape type.
            match_name: One or more of names to match, can be regex.
            kwargs: Keyword arguments passed to `iter_shape_xforms` method.
        """
        kwargs["match_name"] = match_name
        it                   = self.iter_shapes(shape_type, **kwargs)
        return next(it, None)

    def get_shapes(self, no_interm: bool = True) -> list[DAGNode]:
        """Returns the shape nodes under this transform.

        Args:
            no_interm: If True, skip intermediate objects.
        """
        return self.get_children(children=False, shapes=True, noIntermediate=no_interm)

    def get_shape(self) -> DAGNode | None:
        """Returns the first non-intermediate shape node under this transform."""
        shapes = self.get_shapes(no_interm=True)
        if shapes:
            return shapes[0]

    # --- transformation

    def iter_xform_attrs(self, axis_only: bool = False) -> Attribute:
        """Iterates over all transform attrs on this node.

        Args:
            axis_only: If True, only return attrs per axis.
                Otherwise also return their parent attrs: "t", "r", "s".

        Yields:
            Transform attributes.
        """
        for at in "trs":
            if not axis_only:
                yield self.find_attr(at)
            for attr in (at + ax for ax in "xyz"):
                yield self.find_attr(attr)

    def set_xform_attrs_locked(self, locked: bool) -> None:
        """Locks or Unlocks all transform attributes on this node."""
        for attr in self.iter_xform_attrs():
            if locked:
                type(attr).lock(attr)
            else:
                type(attr).unlock(attr)

    def freeze(self, *args, **kwargs) -> None:
        """Thin wrapper around cmds.makeIdentity() function."""
        kwargs["apply"] = kwargs.get("apply", kwargs.get("a", True))
        _cmds_edit.makeIdentity(_name_of(self), *args, **kwargs)

    def get_matrix(
        self, *, world_space: bool = False, as_transform_matrix: bool = False
    ) -> OpenMaya.MMatrix | OpenMaya.MTransformationMatrix:
        """Returns the matrix of this node: its local matrix by default, its
        world matrix with ``world_space=True``.

        The local matrix is ``.matrix`` (``xform -q -os -m``): the node's own
        channels (a joint's orient, rotate axis and inverse scale too), in its
        parent's space. It EXCLUDES ``offsetParentMatrix``: on a node with an
        offset it is not relative to the parent (``.dagLocalMatrix`` is
        ``.matrix`` times the offset). The world matrix is ``worldMatrix[0]``
        (``.matrix`` times ``.parentMatrix``, the offset included).

        Args:
            world_space: By keyword only. If True return the world matrix,
                otherwise the local one.
            as_transform_matrix: By keyword only. If True return an
                MTransformationMatrix.
        """
        if world_space:
            attr = self.find_attr("worldMatrix")[0]
        else:
            attr = self.find_attr("matrix")
        mat = OpenMaya.MFnMatrixData(attr._mplug.asMObject()).matrix()
        if as_transform_matrix:
            return OpenMaya.MTransformationMatrix(mat)
        return mat

    def set_matrix(
        self,
        matrix:      OpenMaya.MMatrix | OpenMaya.MTransformationMatrix | list[float],
        *,
        world_space: bool                                                            = False,
    ) -> None:
        """Sets the matrix of this node, the inverse of `get_matrix`: its local
        matrix by default (``xform -os -m``, so ``.matrix``, the offset parent
        matrix left as it is), its world matrix with ``world_space=True``,
        taken into the parent's space first (the offset parent matrix
        included) and set as the local one: placed as ``xform -ws -m`` places
        it, and redone exactly (Maya's redo of ``xform -ws -m`` takes the
        parent's matrix out twice).

        The matrix is exact, not every channel: a transform with pivots gets
        its translate and pivot translates rewritten, and a negative scale can
        come back on another axis, its rotate solved again (the node is placed
        exactly, but a joint's segment scale compensated children, whose
        inverse scale is its scale, move). A joint keeps its orient and rotate
        axis: its rotate, scale and translate are solved. A joint holds no
        shear, so a matrix that needs one (a world matrix under a non-uniformly
        scaled parent, say) lands near, not on. A joint whose segment scale
        compensate is on, under a non-uniformly or negatively scaled parent
        joint (its inverse scale wired, as ``cmds.parent`` and the joint tools
        leave it), is set exactly as well: ``xform -m`` alone misplaces it
        (2.24 world units for its own matrix) or flips its scale and rotate;
        its segment scale compensate is turned off for the set and back on,
        also when the set fails, in one undo step (locked or driven, it is
        Maya's RuntimeError, nothing set).

        Args:
            matrix: The matrix to set (16 numbers, an MMatrix or an
                MTransformationMatrix).
            world_space: By keyword only. If True set the world matrix,
                otherwise the local one.
        """
        if isinstance(matrix, OpenMaya.MTransformationMatrix):
            matrix = matrix.asMatrix()
        if world_space:
            # into the parent's space, its offset parent matrix included: the local matrix
            to_local = np.array(type(self).get_mdagpath(self).exclusiveMatrixInverse()).reshape(4, 4)
            matrix   = (np.array(matrix, dtype=float).reshape(4, 4) @ to_local).ravel().tolist()

        inverse_scale = _compensated_inverse_scale(self)
        if inverse_scale is None:
            _cmds_edit.xform(_name_of(self), objectSpace=True, matrix=matrix)
            return

        # the segment scale compensated joint: the local matrix, its 3x3 times
        # diag(inverse scale), set with the compensation off, gives the channels
        # that hold the matrix once it is back on
        local = np.array(matrix, dtype=float).reshape(4, 4)
        local[:3, :3] *= inverse_scale
        name = _name_of(self)
        with _undo_chunk(f"rig.{type(self).__name__}.set_matrix"):
            _cmds_edit.setAttr(f"{name}.segmentScaleCompensate", False)
            try:
                _cmds_edit.xform(name, objectSpace=True, matrix=local.ravel().tolist())
            finally:
                _cmds_edit.setAttr(f"{name}.segmentScaleCompensate", True)

    def get_rotate_pivot(self, *, world_space: bool = False) -> OpenMaya.MPoint:
        """Returns the rotate pivot, a point in this node's object space (its
        own frame, as a point of a shape under it: ``xform -q -os -rp``), or
        in world space with ``world_space=True`` (``xform -q -ws -rp``). The
        object-space point times the world matrix is the world one. It is not
        always the ``rotatePivot`` attribute's value (``xform -q -rp``).

        Args:
            world_space: By keyword only. If True, in world space.
        """
        space = OpenMaya.MSpace.kWorld if world_space else OpenMaya.MSpace.kObject
        return type(self)._raw_get_fn_set(self).rotatePivot(space)

    def get_scale_pivot(self, *, world_space: bool = False) -> OpenMaya.MPoint:
        """Returns the scale pivot, a point in this node's object space
        (``xform -q -os -sp``), or in world space with ``world_space=True``
        (``xform -q -ws -sp``), as `get_rotate_pivot`.

        Args:
            world_space: By keyword only. If True, in world space.
        """
        space = OpenMaya.MSpace.kWorld if world_space else OpenMaya.MSpace.kObject
        return type(self)._raw_get_fn_set(self).scalePivot(space)

    def set_pivots(
        self, pivot: OpenMaya.MPoint | OpenMaya.MVector | list[float], *, world_space: bool = False
    ) -> None:
        """Sets both the scale and rotate pivots to one point, in this node's
        object space (``xform -os -piv``) or, with ``world_space=True``, in
        world space (``xform -ws -piv``): the spaces `get_rotate_pivot` and
        `get_scale_pivot` read, so ``set_pivots(node.get_rotate_pivot())``
        leaves the rotate pivot where it is, in either space. The node does
        not move (Maya writes the pivot translates that keep it). A joint's
        pivots are not set: Maya ignores ``xform -piv`` on a joint.

        Args:
            pivot: The point: an MPoint (as the getters return it), an
                MVector or 3 numbers.
            world_space: By keyword only. If True, in world space.
        """
        if isinstance(pivot, (OpenMaya.MPoint, OpenMaya.MFloatPoint)):
            # 4 values, which xform refuses: the point's x, y, z (anything else goes to
            # xform as given: OpenMaya would read a plug as a sequence and crash)
            point = OpenMaya.MPoint(pivot).cartesianize()
            pivot = (point.x, point.y, point.z)
        _cmds_edit.xform(
            _name_of(self),
            pivots      = pivot,
            worldSpace  = world_space,
            objectSpace = not world_space,
        )

    def match_matrix(self, target_transform: Transform, *, world_space: bool = False) -> None:
        """Matches the matrix of another transform node: its local matrix,
        set as this node's (`get_matrix` / `set_matrix`), by default; its world
        matrix with ``world_space=True``.

        The local match is a pose copy: it puts this node on the target only
        when both have the same parent space (siblings, say), as the values
        are the same. ``world_space=True`` snaps this node onto the target
        wherever their parents are (a joint holds no shear: under a
        non-uniformly scaled parent it lands near).

        Args:
            target_transform: The transform node to match.
            world_space: By keyword only. If True, match the world matrix.
        """
        matrix = target_transform.get_matrix(world_space=world_space)
        self.set_matrix(matrix, world_space=world_space)

    # --- serialization

    def serialize(self) -> TransformData:
        """Serialize this node to a TransformData, the inverse of
        ``Transform.create(transform_data)``.

        The data holds no ``offsetParentMatrix``: a node moved by one, set or
        driven, has it put into its scale, rotate and translate, so the data
        places the node where it is under its parent (its rotate order and
        axis and a joint's orient are kept; a transform takes a shear when
        the offset needs one). A joint holds no shear: one whose offset
        scales unevenly under a rotation is as close as its channels get,
        with one warning. A node with no offset reads as its channels are.
        """
        from rig.nodetypes import _offsets

        node   = self._serialize_channels()
        offset = _offsets.read([type(self)._raw_get_mobject(self)]).get(0)
        if offset is not None:
            _offsets.fold_alone(node, offset, "serialize")
        return node

    def _serialize_channels(self) -> TransformData:
        """[Internal] `serialize`, the node's channels as they are: its
        ``offsetParentMatrix`` is not read. `serialize_hierarchy` and
        `serialize_clip` read every node this way, then put the offsets into
        the channels with the parents known (`rig.nodetypes._offsets`)."""
        from cgmath.hierarchy import TransformData

        node   = TransformData(name=type(self).get_short_name(self), uuid=type(self)._raw_get_uuid(self))
        parent = self.get_parent()
        if parent is not None:
            _set_parent_uuid(node, type(parent)._raw_get_uuid(parent))

        # every channel off this node, by the name that is its alone: the data's is the short
        # one, and getAttr answers for every node that shares it, the first one's first
        name = _name_of(self)

        # if there is a locatorShape, set this type as "locator"
        node.node_type = cmds.nodeType(name)

        if node.node_type == "joint":
            node.joint_orient             = np.array(cmds.getAttr(f"{name}.jo")[0])
            node.segment_scale_compensate = bool(cmds.getAttr(f"{name}.ssc"))
            node.rotate_axis              = np.array(cmds.getAttr(f"{name}.ra")[0])
            node.radius                   = cmds.getAttr(f"{name}.radius")

        else:
            locators = cmds.listRelatives(name, c=True, ni=True, f=False, type="locator")

            # the shape's localScale/localPosition are not carried, only the kind
            if locators:
                node.node_type = "locator"

        node.scale        = np.array(cmds.getAttr(f"{name}.s")[0])
        node.rotate       = np.array(cmds.getAttr(f"{name}.r")[0])
        node.translate    = np.array(cmds.getAttr(f"{name}.t")[0])
        node.rotate_order = cmds.getAttr(f"{name}.ro")
        node.rotate_axis  = np.array(cmds.getAttr(f"{name}.ra")[0])
        node.visibility   = cmds.getAttr(f"{name}.v")

        # capture user defined attrs
        attrs = self.list_attr(ud=True)
        if attrs:
            node.user_defined_attributes = {}
            for att in attrs:
                # a message attribute has no value to write, a compound of nothing else neither:
                # left out, and with no warning (a rig holds one on every joint, a warning each
                # says nothing a caller can act on)
                if _is_message(type(att)._raw_get_mobject(att)):
                    LOGGER.debug("Skipped user defined attr %s: a message attribute holds no value", att)
                    continue

                try:
                    node.user_defined_attributes[type(att)._raw_get_name(att)] = self._serialize_user_attr(att)

                # gracfully pass on this one
                except Exception as e:
                    LOGGER.warning(f"Skipped user defined attr {att}: {e}")

        return node

    @staticmethod
    def _serialize_user_attr(att: Attribute) -> dict:
        """Returns the cmds.addAttr() spec of a user defined attr, with its value,
        keyable and channel box states. Compound parents carry no value, their
        children do. Multi values are [logical index, value] pairs. An attr that
        holds geometry raises, whatever it holds right now, and so does a
        compound none of whose children loads back (`_loads_nothing`):
        `serialize` skips it, with a warning. A compound's spec counts the
        children that load back: neither the ones that hold geometry nor the
        message ones. A message attribute, or a compound of nothing else,
        never gets here: `serialize` leaves it out with no warning, as it
        holds no value.
        """
        mobject = type(att)._raw_get_mobject(att)
        if _loads_nothing(mobject):
            raise ValueError("it holds geometry, whose value never loads back")

        data = {}

        # a typed attr that holds any data (a Typed spec's): addAttr(attributeType=
        # "typed"), and as its value only the numbers it holds (what a connection
        # fed it is not saved: serialization carries no connections)
        if _is_generic_slot(att):
            data["attributeType"] = "typed"
            if type(att)._raw_is_multi(att):
                data["multi"] = True
                data["value"] = [
                    [int(i), att[i].get()]
                    for i in att.get_logical_indices()
                    if cmds.getAttr(_name_of(att[i]), type=True) == "typed"
                ]
            elif cmds.getAttr(_name_of(att), type=True) == "typed":
                data["value"] = att.get()
            parent = att.get_parent()
            if parent is not None:
                data["parent"] = type(parent)._raw_get_name(parent)
            data["keyable"]     = type(att).is_keyable(att)
            data["channel_box"] = type(att).is_channel_box(att)
            return data

        # a multi's own plug reports "compound", addAttr() wants the element
        # type. it is read off the attribute, a getAttr on an element would
        # create it.
        if type(att)._raw_is_multi(att):
            data["multi"] = True
            if type(att).is_typed(att):
                data_type = OpenMaya.MFnTypedAttribute(type(att)._raw_get_mobject(att)).attrType()
                if data_type not in TYPED_DATA_NAMES:
                    raise ValueError(f"Unsupported multi data type: {data_type}")
                data["dataType"] = TYPED_DATA_NAMES[data_type]
            else:
                data["attributeType"] = type(att).get_attribute_type(att)
            data["value"] = [[int(i), att[i].get()] for i in att.get_logical_indices()]

        else:
            # typed attrs (string, stringArray, doubleArray, etc.)
            # are created with cmds.addAttr(dataType=...)
            if type(att).is_typed(att):
                data["dataType"] = type(att)._raw_get_data_type(att)
            else:
                data["attributeType"] = type(att)._raw_get_data_type(att)

            if att._mplug.isCompound:
                compound = OpenMaya.MFnCompoundAttribute(mobject)
                data["numberOfChildren"] = sum(
                    not _loads_nothing(compound.child(i)) for i in range(compound.numChildren())
                )
            else:
                data["value"] = att.get()

        if data.get("attributeType") == "enum":
            data["enumName"] = ":".join(type(att).get_enums(att))

        parent = att.get_parent()
        if parent is not None:
            data["parent"] = type(parent)._raw_get_name(parent)

        data["keyable"]     = type(att).is_keyable(att)
        data["channel_box"] = type(att).is_channel_box(att)
        return data

    def serialize_hierarchy(
        self,
        bindpose: bool | str  | DGNode = False,
        *,
        type:     str  | list | None   = None,
        exclude:  str  | list | None   = None,
    ) -> HierarchyData:
        """Serialize a whole hierarchy: this node and the transforms and joints
        below it, parents first.

        Args:
            bindpose: ``False`` (the default) reads the scene as it is.
                ``True`` reads the hierarchy at its bind pose: every dagPose
                with ``bindPose`` on that holds one of its nodes (a skinCluster
                makes one; binding another influence set makes another). Poses
                that hold the same node must agree on it.
                A dagPose name (``"bindPose5"``, ``"char:bindPose1"``) or node
                (``Node("bindPose5")``) reads it at that one pose; any dagPose
                qualifies, a saved ``tPose`` too.
            type: By keyword only, the node types kept: ``"joint"``,
                ``"transform"`` or a list of them. None (the default): both.
            exclude: By keyword only, a name pattern or a list of them
                (``"*helper__*"``): a node whose name matches one is left
                out. The pattern is matched against the name with its
                namespace and without its path (``char:root``), case
                sensitive, with ``*``, ``?`` and ``[seq]``.

        A node `type` or `exclude` leaves out goes with everything under it
        (its children would have no parent in the data), and this node is
        kept whatever it is. When that takes nodes the filter itself would
        have kept, one warning counts them by type.

        The result is what ``serialize_hierarchy()`` would return after Maya's
        own Go to Bind Pose (``dagPose -restore -global``), and nothing is
        restored: the scene, the selection and the undo queue are unchanged.
        A pose member takes its scale, rotate, translate, rotate axis and joint
        orient from the pose, its rotation re-expressed in the node's current
        rotate order (as the restore does); everything else (segment scale
        compensate, radius, visibility, user attributes, names, parents) and
        every node the pose does not hold (an end joint that is no influence,
        a helper added after the bind) keep the scene's values. At the bind
        pose the result is bit-identical to ``bindpose=False``.

        A user attribute that holds geometry (typed ``mesh``, ``nurbsCurve``,
        ``nurbsSurface``, ``lattice`` ... data) is skipped, with a warning: its
        value never loads back.

        Raises (every check runs before anything is read into the result):
            TypeError: ``bindpose`` is not False, True, a str or a node;
                ``type`` or ``exclude`` is no str and no list of them.
            NodeNotFoundError / AmbiguousNodeError: the name names no node,
                or several.
            NodeTypeError: the name is not a dagPose.
            ValueError: ``True`` and no bind pose holds a node of the
                hierarchy; the named pose holds none of its nodes; ``True``
                and the bind poses disagree on a node (name one); a member's
                DAG parent is not the parent it was posed under (a member is
                stored relative to it: restore the parent or save a new pose);
                ``type`` names a node type no TransformData describes.

        Returns:
            A HierarchyData object.
        """
        kinds    = _node_kinds("serialize_hierarchy", type)
        patterns = _name_patterns("serialize_hierarchy", exclude)
        return _serialize_hierarchy(self, bindpose, kinds, patterns)

    def serialize_clip(
        self,
        start:             int  | None        = None,
        end:               int  | None        = None,
        *,
        type:              str  | list | None = None,
        exclude:           str  | list | None = None,
        channels:          str  | list        = "driven",
        evaluation:        str  | None        = None,
        verify_evaluation: bool               = False,
        step:              int  | float       = 1,
        euler_filter:      bool               = False,
    ) -> ClipData:
        """Serialize a whole hierarchy over a range of frames: this node and
        the transforms and joints below it as a ClipData, one frame of the
        clip per frame of the timeline, at the scene's frame rate.

            clip = Node("char:root").serialize_clip(type="joint", exclude="*helper__*")
            clip = Node("char:root").serialize_clip(step=0.5)                 # two samples a frame
            clip = Node("char:root").serialize_clip(verify_evaluation=True)   # checked against DG's values on a few frames
            clip = Node("char:root").serialize_clip(evaluation="parallel")    # read under parallel evaluation
            clip = Node("char:root").serialize_clip(euler_filter=True)        # each rotate row nearest the one before

        Args:
            start: The first frame, a whole number. None (the default): the
                start of the playback range, taken inward to a whole frame
                (a range that starts at 1.25 is recorded from 2).
            end: The last frame, a whole number, recorded too. None: the end
                of the playback range, taken inward the same way.
            type: By keyword only, the node types kept: ``"joint"``,
                ``"transform"`` or a list of them. None (the default): both.
            exclude: By keyword only, a name pattern or a list of them: a
                node whose name matches one is left out. Both as
                `serialize_hierarchy` takes them: a node left out goes with
                everything under it, this node is kept whatever it is, and
                one warning counts what that took of the nodes the filter
                would have kept. A node left out is not read at all.
            channels: By keyword only, what is read on every frame.
                ``"driven"`` (the default): what has an input, a key, a
                constraint or any other connection, on the channel or on one
                of its axes; and the rotate and translate of the joints an
                ikHandle turns, which the solver writes with no connection.
                ``"all"``: every channel of every node, whatever drives it
                (a callback, a script: what no connection shows).
                A name or a list of them (``["rotate", "flash"]``): those
                channels on every node that has them, driven or not, and
                nothing else.
            evaluation: By keyword only, the evaluation manager's mode the
                frames are read in. None (the default): the session's, as
                it is. ``"parallel"``, or ``"dg"`` (the manager off): that
                mode is set for the frames read off the timeline, and the
                session's is put back after them, whatever happens. Nothing
                is set when the session is in that mode already, or when no
                frame is stepped (every channel read off its curve, or
                nothing driven). Serial evaluation is not taken.
            verify_evaluation: By keyword only, a bool, read with the
                evaluation manager on. False (the default): what the manager
                computes is what the clip holds. True: it is checked against
                DG's values on a few frames, as said below.
            step: By keyword only, the distance between two samples, in
                frames: a number above 0. 1 (the default): every frame.
                0.5: two samples a frame. 2: every other frame. The samples
                are ``start``, ``start + step`` and so on up to ``end``,
                and each is a row of the clip on the frame it was read
                on (``clip.frame_numbers``), the clip at the scene's
                rate. On a cgmath whose clip holds a row a frame only,
                each is one frame of the clip, whose rate is the scene's
                divided by `step` (48 for 0.5 in a scene at 24), and one
                warning says so.
            euler_filter: By keyword only, a bool. False (the default): each
                rotate row is what Maya gives on its frame. True: each is on
                the representation of its rotation nearest the row before,
                in its node's rotate order, as said below.

        The channels: ``scale``, ``rotate``, ``translate``, ``rotateAxis``, a
        joint's ``jointOrient``, ``visibility``, and the user defined
        attributes that are one number (a number, a bool or an enum) or a
        double3 / float3. ``channels=`` names a built-in one as Maya does or
        as the clip does (``rotate_axis``), a user defined one by its name.

        A channel is animated in the clip where its value changes along the
        frames, each axis on its own (cgmath's rule): one that is read and
        never moves is one static value, as is everything that is not read,
        at its value on the first frame. So ``"all"`` gives the clip
        ``"driven"`` gives unless something moves with no connection.

        A user attribute comes across with the ``keyable`` it has, on a
        cgmath whose clip holds one keyable or not (its ``ClipData`` has
        ``user_channels``). An older cgmath's clip holds a keyable one
        only: there, one that changes along the frames and is not keyable
        is made keyable in the clip (and in a scene made from it), and
        one warning names every such attribute. A user attribute that
        holds geometry is skipped, as `serialize` skips it.

        A channel keyed in Maya keeps its keys. Where one animation curve of
        time goes straight into a channel, or into one of its axes, and
        holds a key on at most half the frames read, the clip holds that
        curve beside the rows: ``clip["hip"].curves["rotate_x"]``, a cgmath
        ``AnimCurveData`` (the keys, each side's tangent by Maya's name, a
        weighted curve's handles, the curve's own infinities). The rows are
        still what Maya plays on each frame; between two rows the clip
        reads the curve, and `create_hierarchy` and `key_hierarchy` set its
        keys back as they are. A tangent with no rule to work it out again
        (fast, slow, the eased ones) comes across as the slope Maya plays,
        "fixed". Rows alone, as before: a curve with a key on more than
        half the frames (a bake), a channel anything else drives (a
        constraint, an expression, a driven key, an animation layer),
        rotate curves Maya turns together as a quaternion, a curve cgmath
        does not play as Maya does on the frames read (a weighted handle
        far longer than its span, any curve under the scene's time warp),
        and every channel on a cgmath before 4.2.0.

        The scene is left as it was: the timeline is stepped by the API and
        put back, the viewports are not refreshed meanwhile, and the
        selection and the undo queue are unchanged. The graph does evaluate
        on every frame, so what listens to a time change runs (expressions,
        ``timeChanged`` script jobs). With ``channels="driven"``, when
        every channel recorded is a curve of its own (no constraint, no IK,
        no offset with an input, no scene time warp), the rows are read off
        the curves and the timeline goes to the first frame only: what
        listens to a time change runs once. What was read is checked
        against Maya's value on the first frame and on up to three more,
        and a channel that fails steps the timeline as above.

        A node moved by its ``offsetParentMatrix`` has the offset put into
        its scale, rotate and translate on every frame, as `serialize` does
        for one node: the clip holds no offset and places the node where it
        is. An offset with an input is read on every frame, whatever
        `channels` says. A joint that compensates its parent's scale, under
        a node whose offset scales, takes that scale into its own channels.
        A joint holds no shear: one an uneven offset scale would shear is as
        close as its channels get, with one warning.

        With the evaluation manager off (DG) what is read is the frame's
        value. With it on (serial, parallel) it is what the manager
        computed, and that is what the clip holds: on the skeleton
        measured, DG's value on every frame under parallel evaluation, and
        the value of the frame before on two joints under serial
        evaluation. With `verify_evaluation`, what is read is compared with
        DG's value (a read at a time context) on the first frame and on up
        to three more, picked where the most channels move. When a channel
        fails, every frame is read once more with the evaluation manager
        off, the mode is put back (its graph is built again afterwards) and
        one warning names the channels. A simulation has no value at a time
        context, so it fails the check and is recorded with the manager off,
        which is right (and so is what the manager computes for it). The
        check samples: a channel that lags on other frames only passes.

        With `evaluation`, the frames are read in the mode it names, and
        what is said above holds for that mode: with ``"dg"`` nothing is
        checked. Which mode is faster depends on the scene: 300 frames of
        200 joints a constraint moves, in a scene that holds nothing else,
        read in a quarter of DG's time under parallel evaluation, the
        change of mode and back included, the values the same to the bit;
        in a scene that holds much else to evaluate (meshes a skin
        deforms), parallel evaluation computes all of it on every frame
        and DG can be the faster. A change of mode empties the cache of
        cached playback.

        With `euler_filter`, a rotate that jumps from one row to the next by
        a whole turn, or to the other Euler angles of the same rotation (as
        a constraint, an IK solver or an offset put into the channels can
        write it), turns the short way: each row of the clip's ``rotate`` is
        on the representation nearest the row before, in the node's rotate
        order (cgmath's ``euler_filter``). The values are those of Maya's
        Euler filter (``filterCurve``) wherever that one keeps the pose
        within 0.000115 degree; on a row after one at gimbal lock (the
        middle angle at 90 or -90 degrees) Maya's can turn the pose further,
        and there the pose is kept and the values can differ from Maya's
        from that row on. Every pose is as it was, within 0.000115 degree on
        a row after one at gimbal lock and to rounding on any other, the
        first row as read, and a value the filter does not move the same to
        the bit. A node that keeps the curve of a rotate axis
        (``clip.curves``) is left as it is, its rows being what the curve
        plays; every other channel is untouched.

        Raises (every check but the last runs before anything is read):
            TypeError: ``start`` or ``end`` is no whole number; ``type``,
                ``exclude`` or ``channels`` is no str and no list of them;
                ``verify_evaluation`` is no bool; ``step`` is no number;
                ``evaluation`` is no str and not None; ``euler_filter`` is no
                bool.
            ImportError: ``euler_filter=True`` on a cgmath whose transforms
                hold no ``euler_filter``.
            ValueError: ``end`` is before ``start``, or the playback range
                holds no whole frame; ``step`` is not above 0;
                ``evaluation`` is neither ``"dg"`` nor ``"parallel"``;
                ``type`` names a node type no TransformData describes;
                ``channels`` names a channel no node recorded has.

        Returns:
            A ClipData object at the scene's ``fps``: ``frame_count`` rows
            from ``start_frame`` (``start``), `step` frames apart
            (``clip.frame_numbers``; with ``step=1`` a row on every frame,
            as a clip built from a frame count). Between two rows the clip
            reads a straight line, or the channel's curve where it holds
            one (``clip.sample()``, ``clip.at(n)``). `create_hierarchy` and
            `key_hierarchy` key it back, each row on the frame it was read
            on, and a channel with a curve as that curve's own keys.
        """
        from rig.nodetypes import _clip_sample

        kinds    = _node_kinds("serialize_clip", type)
        patterns = _name_patterns("serialize_clip", exclude)
        first, last = _clip_sample.frame_range("serialize_clip", start, end)
        mode, names = _clip_sample.channel_choice("serialize_clip", channels)
        if not isinstance(verify_evaluation, bool):
            raise TypeError(f"serialize_clip: verify_evaluation= takes a bool, not {verify_evaluation!r}")
        step      = _clip_sample.step_size("serialize_clip", step)
        evaluated = _clip_sample.evaluation_mode("serialize_clip", evaluation)
        filtered  = _clip_sample.euler_filtering("serialize_clip", euler_filter)
        return _serialize_clip(
            self, first, last, kinds, patterns, mode, names, verify_evaluation, step, evaluated, filtered
        )

    @classmethod
    @_typed_creator
    def create_hierarchy(
        cls,
        hierarchy:   HierarchyData    | ClipData,
        parent:      Union[str, None]            = None,
        *,
        world_space: bool                        = False,
        uuids:       bool             | None     = None,
    ) -> List:
        """Creates a hierarchy from a HierarchyData object, and keys a ClipData.

        Args:
            hierarchy: A HierarchyData object (`serialize_hierarchy`), or a
                ClipData, built and keyed (below); it is left as it was.
            parent: An existing node to make the roots under. None: the world.
            world_space: By keyword only, a bool (anything else is a TypeError,
                before anything is made); it changes nothing without `parent`.
                The data is local by nature: it holds each node's channels, no
                matrix, and not where its root's parent was. False (the
                default): the roots take their values as local values under
                `parent`, so a hierarchy made again under the node it was
                serialized under lands where it was, as far as the channels
                place it (the data holds no pivot and none of a node's own
                shear; an offset parent matrix is in its values, where
                `serialize` puts it, and the new node has none; a joint made
                from it has no inverse scale wired; a ClipData's has, below).
                True: each root keeps its world matrix in the data, its values
                read as world values (its place in the scene it came from only
                if its root sat at the world). A joint root lands off under a
                scaled parent when its segment scale compensate is on (its
                values take the parent's scale out as an inverse scale would,
                and none is wired), and under a non-uniformly scaled one in any
                case (it holds no shear); a ClipData's compensating joints hold
                both, below.
            uuids: By keyword only, a bool or None (anything else is a
                TypeError, before anything is made). None (the default): as
                ``with rig.uuids():`` or ``rig.set_options(uuids=)`` says,
                False unless one does. False: every node
                keeps the uuid Maya gives it, so one hierarchy builds any
                number of times, a twin of a live hierarchy too (below). True:
                every node made takes its data's uuid (a recorded
                ``rename -uuid``, in the call's undo step), so the nodes are
                found by it (``Node(uuid)``, ``cmds.ls(uuid)``, a shape's
                ``parent_uuid``, ``key_hierarchy(clip, uuids=True)``) and
                `serialize_hierarchy` of them gives the same uuids back. A
                uuid a scene node already holds, or one the data holds twice,
                is then a ValueError before anything is made, naming both: a
                second copy of a hierarchy that is in the scene takes fresh
                uuids first (``hierarchy.renew_uuids()``; a Scene's
                ``renew_uuids()``). A node whose data holds no uuid keeps
                Maya's.

        Returns:
            A List of the new nodes, typed as ``Transform.create`` types its
            node (``Joint`` for a joint, ``Transform`` for a transform and a
            locator's transform), parents first:
            ``nodes[0]`` is the first root. Maya renames a node whose name is
            taken (``root1``), as for a twin of a hierarchy that is in the
            scene::

                skel = Transform.create_hierarchy(Node("root").serialize_hierarchy())
                skel[1].tx.get()

        A ClipData is built and keyed, no keyword: the type decides. Only what
        changes gets keys: a column (x, y or z) of a node's scale, rotate,
        translate, rotate axis or joint orient (or of a transform's shear,
        which the data holds when an offset parent matrix needed one) with
        any difference across the frames gets one curve, with a key on
        every frame the clip holds; a flat one is a plain value, with no curve, so a
        one-frame clip makes no curve. A node's
        visibility and the user attributes the clip animates (a number, a bool,
        an enum, a double3 or float3; keyable or not, the keyable ones only on
        an older cgmath) are keyed the same way where they change, stepped
        where they hold a whole number (the visibility, a bool, an enum, an
        integer), as Maya keys them. What gets no key takes its value on the
        clip's first frame (what `serialize_clip` records comes back this way).
        Frame for frame: a row's key lands on the row's frame number
        (``clip.frame_numbers``: ``start_frame + k`` for a clip with a row a
        frame) whatever the scene's rate; a clip at another fps logs one
        warning naming both, keys or none, and the scene's time unit and
        playback range are not touched. The tangents and the infinities are the
        clip's: linear keys, as a clip reads a straight line between two rows
        (a step out for a clip whose ``interpolation`` is "step"), and its
        ``pre_infinity`` and ``post_infinity``, so Maya plays between two keys
        and past them what ``clip.sample()`` reads there; Maya's global default
        tangent is not read. A clip that turns rotate along the shorter arc
        (``rotate_interpolation`` "quaternion") between rows set apart is keyed
        on every whole frame.
        A channel whose rows are baked from a curve the clip holds
        (``clip.curves``, cgmath 4.2.0 on: what `serialize_clip` reads off a
        keyed channel, what an fbx file's own keys load as) is keyed as
        that curve in place of a key a row: its keys on their own frames,
        each tangent by its name, a weighted curve's handles, and the
        curve's own infinities. Maya works a named tangent out by itself:
        a side it gives another slope than the clip's is keyed "fixed"
        with the clip's, so the curve plays what the clip reads (to
        Maya's single precision tangents, 3e-8 of the range measured). A
        curve that is not valid (rows written between its keys since), one
        of a part of the clip its keys reach outside of, and one under a
        clip whose own infinity it does not play (a linear one, or a cycle
        over other frames than its keys') are keyed a row, as above.
        With `parent` and ``world_space=True`` the roots are
        solved on every frame, against the parent's matrix as it is now, so
        each frame's world matrix is the clip's, and their solved channels are
        keyed where they change; a parent with shear, and a non-uniformly
        scaled one over a root that is a transform, or a joint that does not
        compensate, stay off (the channels hold no shear). A NaN or an infinity
        in a column that is keyed is a ValueError, and a missing undo plug-in,
        with keys to write, a RuntimeError, before anything is made.

        A clip's joints evaluate what its world matrices hold, scale included:
        a joint with segment scale compensate on takes its parent's scale out,
        on every frame. Under a joint of the clip it is wired,
        ``parent.scale >> joint.inverseScale``, as ``cmds.parent`` wires one;
        a root solved under a scaled parent holds that parent's world scale in
        ``inverseScale``, a plain value; under a root that does not compensate
        and gave its scale to that solve, it holds that root's scale in the
        clip, plain, or keyed where it moves. Under a transform of the clip it
        is left unwired, as Maya leaves it (it lands where Maya puts it, not
        where cgmath's ``world_matrix`` says when that transform is scaled). A
        plain HierarchyData wires nothing.

        To build a clip without keys, pass the pose of one frame, a plain
        HierarchyData: ``clip.frames[i]``, or ``clip.at(n)`` by frame number::

            clip = ClipData.load_fbx("walk.fbx")
            walk = Transform.create_hierarchy(clip)            # nodes and keys
            pose = Transform.create_hierarchy(clip.frames[0])  # nodes only

        A part of a clip is a clip: ``clip.frames[10:20]`` (those frames, on
        their own frame numbers), ``clip[["spine", "arm"]]`` or
        ``clip.match("L_*")`` (those nodes; one whose parent is left out is a
        root) builds and keys as a whole clip does.

        Inside ``with container()`` every node the call made joins the scope,
        a clip's curves too (``container=False`` leaves them all unregistered);
        the nodes keep the hierarchy's names (the creates inside this one are
        nested, so they add no prefix).

        One undo step, a clip's curves and keys in it; it selects the nodes it
        made. `load_hierarchy` (from a file or the data, the selection kept)
        returns the same List. A path here is a TypeError naming it.
        """
        if isinstance(hierarchy, (str, os.PathLike)):
            raise TypeError(
                f"{cls.__name__}.create_hierarchy() takes the data, not a file: "
                f"{cls.__name__}.load_hierarchy({os.fspath(hierarchy)!r}) reads one"
            )
        world_space = _files.space_flag(f"{cls.__name__}.create_hierarchy", world_space, _HIERARCHY_SPACE)
        uuids       = _files.uuid_flag(f"{cls.__name__}.create_hierarchy", uuids)
        with _undo_chunk(f"rig.{cls.__name__}.create_hierarchy"):
            return _typed_nodes(cls._build_hierarchy(hierarchy, parent, world_space, select=True, uuids=uuids))

    def key_hierarchy(
        self,
        clip:   ClipData | HierarchyData,
        *,
        uuids:  bool     | None          = None,
        index:  bool                     = True,
        strict: bool                     = True,
    ) -> List:
        """Keys a ClipData onto this node and the nodes below it, the inverse of
        `create_hierarchy` building them. Called on a node, as
        `serialize_hierarchy` is::

            root  = Transform("root")
            keyed = root.key_hierarchy(clip)                  # by order: node i takes the data's node i
            keyed = root.key_hierarchy(clip, index=False)     # by name
            keyed = root.key_hierarchy(clip, uuids=True)      # by uuid
            keyed = root.key_hierarchy(clip, strict=False)    # what cannot be keyed is skipped

        Args:
            clip: A ClipData, keyed as `create_hierarchy` keys one (the same
                rows: a column that changes gets a curve with a key a row, on
                the row's frame number; a flat one a plain value, the tangents
                and the infinities the clip's; a channel baked from a curve
                the clip holds, ``clip.curves``, as that curve's own keys,
                tangents and infinities), or a plain HierarchyData, which
                poses the nodes, no key (the pose of one frame of a clip is
                one: ``clip.frames[i]``, or ``clip.at(n)`` by frame number). A
                channel of a clip with no key takes its value on the clip's
                first frame, and so does a node's visibility where it does
                not change. A user attribute of the clip that changes along
                the frames is keyed on a node that has an attribute of its
                name, and left out on one that has none (no error, whatever
                `strict` is); no other user attribute is written. The data
                is left as it was.
            uuids: By keyword only, a bool or None. None (the default): as
                ``with rig.uuids():`` or ``rig.set_options(uuids=)`` says,
                False unless one does. False: the nodes are
                paired as `index` says. True: each node of the data keys the
                node holding its uuid, at or below this one (what a
                `create_hierarchy` with ``uuids=True`` made, whatever its name
                and its place are now); `index` is not read.
            index: By keyword only, a bool, read when `uuids` is False. True
                (the default): by order, one to one. Node i of the data keys
                node i of this node and the transforms and joints below it,
                in `serialize_hierarchy`'s order (parents first), so the
                data's first node lands on this one; no name and no uuid is
                read. The counts need not agree: the keys stop where the
                nodes or the data run out, with one warning naming both
                counts. False: each node of the data keys the one node of its
                name, at or below this one.
            strict: By keyword only, a bool. True (the default): a node of the
                data with no node to key, an attribute its node lacks and a
                locked channel are each a ValueError naming every one, before
                any edit. False: each is skipped, the rest is keyed, and one
                warning names every skip.

        By uuid and by name the nodes are looked for at or below this node
        only, so two copies of a skeleton each take the clip by name, and a
        branch is keyed alone: when this node is itself a node of the data
        (it holds its uuid; by name, it alone in the data has its name), only
        that node and the ones under it in the data are keyed::

            Transform("left_clavicle").key_hierarchy(clip, uuids=True)   # the clavicle and below

        On a node the data does not hold (a group above the skeleton) every
        node of the data is expected. By order there is no such rule: the
        data's first node lands on this one whatever it is, so a branch takes
        ``uuids=True``, ``index=False`` or a clip of its own, and a transform
        or a joint more or less below this node shifts every later one, with
        no error.

        What `strict` refuses, or skips, is of two kinds. A node: by uuid,
        no node at or below this one holds it; by name, none or several have
        it, or several expected nodes of the data share it. A channel: an
        attribute the node lacks, which is a joint's data on a node that is
        no joint (its joint orient, segment scale compensate, radius and draw
        style; a transform's data sets nothing a joint lacks), and a locked
        channel the data changes or keys. A locked axis is skipped alone: the
        node's other axes and channels are set and keyed. Whatever `strict`
        is, a NaN in a column that is keyed is a ValueError and a missing
        undo plug-in a RuntimeError (`create_hierarchy`'s checks), a flag
        that is no bool, a path and anything that is no ClipData and no
        HierarchyData a TypeError, all before any edit.

        A joint that compensates takes its parent's scale
        (``parent.scale >> joint.inverseScale``, left as it is when wired)
        when its parent in the data is a joint keyed onto its parent in Maya.
        Keys a channel holds already are replaced on the clip's frames.

        A node's ``offsetParentMatrix`` is left as it is: the data goes onto
        the channels, and an offset the node holds still moves it. Data
        serialized off a node with an offset holds the offset in its values
        already (`serialize`), so keyed back onto that node the offset
        counts twice: one warning names the nodes keyed that hold one.

        Returns:
            A List of the nodes keyed, typed, in the data's order (parents first).

        One undo step named ``rig.<class>.key_hierarchy``, the class this
        node's (``rig.Joint.key_hierarchy`` on a joint); the selection is
        left as it was.
        """
        from cgmath.hierarchy import ClipData, HierarchyData
        from rig._internal.list import List as _List
        from rig.nodetypes import _offsets

        method = f"{type(self).__name__}.key_hierarchy"
        if isinstance(clip, (str, os.PathLike)):
            raise TypeError(f"{method}() takes the data, not a file: ClipData.load(...) reads one")
        _files.require_pinned_cgmath(method)
        if not isinstance(clip, (HierarchyData, ClipData)):  # a clip is no HierarchyData
            raise TypeError(f"{method}() takes a ClipData or a HierarchyData, not a {type(clip).__name__}")
        uuids  = _key_flag(method, "uuids",  _files.scoped_uuids() if uuids is None else uuids)
        index  = _key_flag(method, "index",  index)
        strict = _key_flag(method, "strict", strict)

        # the pairs hold the copy's own node objects (``.list``): their ids say which are keyed
        hierarchy = _keyed_copy(clip)
        missed    = []
        notes     = []
        skips     = []
        if uuids:
            pairs, missed = _pair_by_uuid(self, hierarchy)
            sought = "holding their uuid"
        elif index:
            nodes = _walk_hierarchy(self)[0]
            pairs = list(zip(hierarchy.list, nodes))
            if len(nodes) != len(hierarchy):
                notes.append(
                    f"{method}: the data holds {len(hierarchy)} node(s), {self} and what is below it "
                    f"{len(nodes)}: the first {len(pairs)} were keyed, in order"
                )
        else:
            pairs, missed = _pair_by_name(self, hierarchy)
            sought = "of their name"
        if missed and strict:
            raise ValueError(
                f"{method}: {len(missed)} node(s) of the data have no one node {sought} at or below {self}: "
                f"{', '.join(missed)}; strict=False skips them, nothing was keyed"
            )
        if missed:
            skips.append(
                f"{len(missed)} node(s) of the data with no one node {sought} at or below {self}: {', '.join(missed)}"
            )

        for data, node in pairs:
            data.name = node
        keyed = {id(data) for data, _ in pairs}
        plan  = _key_plan(hierarchy, keyed, strict, method)
        with _undo_chunk(f"rig.{method}"):
            type(self)._key_found(hierarchy, plan, keyed)

        skips.extend(plan[2])
        if skips:
            notes.append(f"{method}: strict=False skipped {'; '.join(skips)}")
        offset = [str(node) for _, node in pairs if _offsets.holds(type(node)._raw_get_mobject(node))]
        if offset:
            shown = ", ".join(offset[:6]) + (f" and {len(offset) - 6} more" if len(offset) > 6 else "")
            notes.append(
                f"{method}: {len(offset)} node(s) keyed hold an offsetParentMatrix ({shown}): the data went "
                f"onto their channels and the offset still moves them. Data serialized off a node with an "
                f"offset holds it in its values already: there the offset counts twice"
            )
        for note in notes:
            LOGGER.warning(note)
        return _List([node for _, node in pairs])

    @staticmethod
    def _key_found(hierarchy: HierarchyData | ClipData, plan: tuple | None = None, keyed: set | None = None) -> None:
        """[Internal] `key_hierarchy`'s edits, its nodes found: `hierarchy` a copy whose nodes'
        names are the Maya nodes they key (``rig.scene.create_scene`` gives the nodes it made,
        every one keyed). `plan` is `_key_plan`'s, made here when not given: the keys and the
        values are planned before the first edit (a NaN, a missing plug-in, a locked channel).
        `keyed` holds the ids of the nodes of `hierarchy` that are keyed, None for all."""
        from cgmath.hierarchy import ClipData

        rows, changes, _ = _key_plan(hierarchy) if plan is None else plan
        for node, values in changes:
            if values:
                node.set_attrs(skip_missing=True, **values)
        if isinstance(hierarchy, ClipData) and hierarchy.frame_count:
            _clip_inverse_scales(hierarchy, {}, only=keyed)
        _key_rows(rows)

    @classmethod
    @_typed_creator
    def _create_from_data(
        cls,
        inputs:   tuple,
        name:     Any   = None,
        parent:   Any   = None,
        uuids:    Any   = None,
        **kwargs: Any,
    ) -> DAGNode:
        """[Internal] ``Transform.create(transform_data)`` / ``Joint.create(
        joint_data)``: `DGNode.create` hands it the positional ``inputs`` of
        a create on a transform class.

        The node the data describes (its ``node_type``: a transform, a joint, a
        locator's transform), named the data's name
        (``name=`` / ``n=`` overrides it), made at identity under ``parent=`` /
        ``p=`` (None: the world; with the data's uuids, below, the scene node
        holding the data's ``parent_uuid`` when there is one), given
        the data's uuid with ``uuids=True`` (a checked bool or None, as
        `create_hierarchy` takes it: None, the default, as ``with
        rig.uuids():`` or ``rig.set_options(uuids=)`` says, False unless one
        does; a uuid a scene node holds is a ValueError before anything is
        made; ``uuids=False``, or data without one, leaves the node the uuid
        Maya gives it), then given the data's
        values (as local values: scale, rotate, translate, rotate order and
        axis, visibility; a joint's orient, segment scale compensate, radius
        and draw style), its user-defined attributes, and last the attribute
        keywords, as ``create`` sets them (a keyword names an attribute of the
        node type, or one of the data's user-defined attributes).
        `create_hierarchy`'s per-node code builds it.

        Refused before anything is made: anything but one TransformData
        (TypeError, naming the keyword form: a name given there,
        ``Transform.create("ctl")``, names ``Transform.create(name='ctl')`` and
        ``Transform.define('ctl')``), a node type the data cannot
        rebuild, data of a type the class does not make (``Joint.create`` of a
        transform's data: TypeError naming ``Transform.create``; a joint's
        data on ``Transform`` makes a ``Joint``), a missing ``parent=``
        (NodeNotFoundError) and an attribute keyword the node type does not
        have (AttributeError).

        ONE undo step (``rig.<Class>.create``); the selection is left as it was
        (as ``Mesh.create``); a value that fails once the node exists deletes
        it before the error propagates. Inside ``with container()`` the nodes
        it made join the scope, as for every typed create: an explicit
        ``name=`` takes the flattened scope's prefix, the data's name is kept
        (as ``Mesh.create`` keeps its data's and ``create_hierarchy`` its
        hierarchy's names)."""
        from cgmath.hierarchy import SUPPORTED_NODE_TYPES, ClipData, HierarchyData, TransformData

        call  = f"{cls.__name__}.create()"
        named = _positional_name(cls, inputs, built_from="TransformData")
        if named is not None:
            raise named
        if len(inputs) != 1 or not isinstance(inputs[0], TransformData):
            # one node of a clip (``clip["hips"]``) is that node on every frame, no TransformData:
            # it is cgmath's, neither a clip nor a pose, and a view whose owner is the clip
            hint = ""
            one  = inputs[0] if len(inputs) == 1 else None
            mine = type(one).__module__.startswith("cgmath.") and not isinstance(one, (ClipData, HierarchyData))
            if mine and isinstance(getattr(one, "owner", None), ClipData):
                hint = (
                    f": a node of a clip holds every frame; give it on one frame, "
                    f"clip.frames[i][{one.name!r}], or clip.at(n)[{one.name!r}] by frame number"
                )
            raise TypeError(
                f"{call} takes name= and parent= as keywords, or one TransformData "
                f"(got {_got(inputs)}){hint}"
            )
        data  = inputs[0]
        uuids = _files.uuid_flag(call, uuids)
        for short, value in (("n", name), ("p", parent)):
            given = kwargs.pop(short, None)
            if given is not None:
                if value is not None:
                    long_form = "name" if short == "n" else "parent"
                    raise TypeError(f"{call} takes {long_form}= or {short}=, not both")
                if short == "n":
                    name = given
                else:
                    parent = given
        node_type = data.node_type
        if node_type not in SUPPORTED_NODE_TYPES:
            raise TypeError(
                f"{call}: a TransformData of a {node_type!r} cannot be built; it "
                f"describes a {', a '.join(SUPPORTED_NODE_TYPES)}"
            )
        made_cls = _NODE_CLASS_DICT.get("joint") if node_type == "joint" else Transform
        if not issubclass(made_cls, cls):
            raise TypeError(
                f"{call}: the data describes a {node_type}, which "
                f"{cls.__name__} does not make; {made_cls.__name__}.create(data) makes it"
            )
        # the keywords: attributes of the node type (checked on it), or of the data's
        # own user-defined attributes, which the node has once it is built
        own   = {key: kwargs.pop(key) for key in list(kwargs) if key in (data.user_defined_attributes or {})}
        attrs = {}
        if kwargs:
            attrs = _attribute_keywords(made_cls.NATIVE_NODE_TYPE, kwargs, _DATA_CREATE_FLAGS, call)
        attrs.update(own)
        if uuids and parent is None:
            # with the data's uuids, the node goes under the node of its parent_uuid
            parent = _files.node_of_uuid(getattr(data, "parent_uuid", None))
        parent = None if parent is None else _parent_path(parent)
        name   = data.name if name is None else name
        if uuids:
            _files.free_uuids(call, [(f"the TransformData {data.name!r}", data.uuid)], _files.FRESH_UUID)

        before = cmds.ls(orderedSelection=True, long=True) or []
        with _undo_chunk(f"rig.{cls.__name__}.create"):
            node = _make_from_data(data, name, parent)
            try:
                if uuids:
                    _files.adopt_uuid(type(node).get_long_name(node), data.uuid)
                _set_values(node, data)
                if data.user_defined_attributes:
                    cls._create_user_attrs(node, data.user_defined_attributes)
                for attr, value in attrs.items():
                    getattr(node, attr) << value
                _barrier()  # the values journaled: a registration that fails deletes the node too
            except BaseException:
                try:
                    _cmds_edit.delete(type(node).get_long_name(node))
                except (RuntimeError, ValueError):
                    pass
                raise
            _put_back_selection(before)
        return node

    @classmethod
    @_typed_creator
    def _load_built(
        cls,
        hierarchy:   HierarchyData | ClipData,
        parent:      Union[str, None]         = None,
        *,
        world_space: bool                     = False,
        uuids:       bool                     = False,
    ) -> list:
        """[Internal] `load_hierarchy`'s create, a typed creator (so it joins the
        container scope as `create_hierarchy` does): the new nodes, typed,
        parents first; the selection is put back as it was."""
        return _typed_nodes(cls._build_hierarchy(hierarchy, parent, world_space, select=False, uuids=uuids))

    @classmethod
    def _build_hierarchy(
        cls,
        hierarchy:   HierarchyData | ClipData,
        parent:      Union[str, None],
        world_space: bool,
        select:      bool,
        uuids:       bool                     = False,
    ) -> list[str]:
        """[Internal] The body of `create_hierarchy` and `load_hierarchy`: makes
        the nodes of `hierarchy` (a ClipData keyed, `_clip_rows`) and returns their
        names, parents first. With `select` they end selected; without, the
        selection is put back as it was before (in its order). With `uuids`
        every node takes its data's uuid (`_files.adopt_uuid`), the uuids
        checked free before any node is made (`_files.free_uuids`).

        A node is told by its own object, the copy's ``.list``'s: a ClipData
        hands out a new object per node each time it is looped over or
        indexed, and a HierarchyData loops over its ``.list``, so the one
        spelling serves both. A clip's plain values are its first frame's
        (`_frame_values`)."""
        method = f"{cls.__name__}.{'create_hierarchy' if select else 'load_hierarchy'}"
        _files.require_pinned_cgmath(method)
        from cgmath.hierarchy import SUPPORTED_NODE_TYPES, ClipData, generate_uuid

        before = None if select else (cmds.ls(orderedSelection=True, long=True) or [])

        # make a copy of the hierarchy to handle new names
        # without affecting source data and set the desired parent.
        hierarchy = _keyed_copy(hierarchy)

        # drop the nodes that can't be rebuilt from this data (constraints, ikHandles,
        # etc. found in older files) along with what is under them.
        # parents come first, same as the creation loop below expects.
        skipped = {}
        dropped = set()
        for node in hierarchy.list:
            if node.node_type in SUPPORTED_NODE_TYPES:
                if id(node.get_parent()) not in dropped:
                    continue
            dropped.add(id(node))
            skipped[node.node_type] = skipped.get(node.node_type, 0) + 1

        if skipped:
            hierarchy.list[:] = [x for x in hierarchy.list if id(x) not in dropped]
            counts            = ", ".join(f"{v} {k}" for k, v in sorted(skipped.items()))
            LOGGER.warning(f"Skipped nodes that can't be created: {counts}")

        # the data's uuids, free before any node is made
        if uuids:
            _files.free_uuids(method, ((f"the node {node.name!r}", node.uuid) for node in hierarchy.list), _RENEW)

        # if a parent is specified, make set the transforms relative to it
        under  = {}    # id of a root -> the long name of the node outside the data it goes under
        solved = {}    # id of a root solved under it -> its world scale, and the root's `_held_scale` or None
        plain  = None  # each node's plain values and user attributes (`_frame_values`), read once the roots are solved
        if parent is not None:
            if parent in hierarchy:
                for node in hierarchy.get_roots():
                    node.set_parent(parent, world_space=world_space)

            # if the parent is not in the hierarchy, add it to compute matrices
            else:
                # (the data keeps the stand-in's uuid: a parent is a uuid since
                # cgmath 2.0.0, so the name it is created under is kept here)
                # its own parent is not in the data, so it stands in as a root that
                # carries its world matrix: the roots are solved against that. It takes
                # a new uuid: a clip's columns go by uuid, and a clip taken from the
                # outside node's own branch holds a column, animated, under the old one
                outside  = _cast(parent)
                obj      = outside._serialize_channels()  # its matrix is set below, the world one
                obj.uuid = generate_uuid()
                scales   = {}
                _set_parent_uuid(obj, None)
                hierarchy.list.insert(0, obj)
                obj.matrix = cmds.xform(type(outside).get_long_name(outside), q=True, matrix=True, worldSpace=True)
                if isinstance(hierarchy, ClipData) and world_space and hierarchy.frame_count:
                    # each node's scale, before a solve writes it. This read also lines the new node
                    # up in the blocks: a solve that did would take its scale from before the line-up
                    scales = dict(zip(map(id, hierarchy.list), np.array(hierarchy.frames.scale).swapaxes(0, 1)))
                # the solve is called on the data (a clip's root there is the node on every
                # frame); the ids kept are of the root's own object
                roots = hierarchy.get_roots()
                for at, node in enumerate(roots.list[1:], 1):
                    roots[at].set_parent(obj, world_space=world_space)
                    under[id(node)] = type(outside).get_long_name(outside)
                    if world_space:
                        # a root keeps its scale when it compensates or the parent has none to
                        # give it; any other takes the parent's in, and its joints hold its own
                        kept             = node.segment_scale_compensate or np.allclose(obj.scale, 1.0)
                        solved[id(node)] = (np.array(obj.scale, dtype=float), None if kept else scales.get(id(node)))
                # the values as solved, read while the stand-in is in the data (it leads the list)
                plain = _frame_values(hierarchy)[1:]
                hierarchy.list.pop(0)
        if plain is None:
            plain = _frame_values(hierarchy)

        # a clip's keys, of the channels as solved: checked before any node is made
        rows = _clip_rows(hierarchy, solved)

        # create the hierarchy at identity before setting any attributes,
        # this is to avoid any default attrs being set by Maya.
        for node in hierarchy.list:
            # use the parent's long name, the new node is created in world
            # and may shadow the parent's short name.
            parent = node.get_parent()
            if id(node) in under:
                parent = under[id(node)]
            elif parent:
                # hierarchy data by its name, which holds its node once made (a
                # node's own name would be a Maya attr lookup); a node by its
                # long name
                if not isinstance(parent, DAGNode):
                    parent = getattr(parent, "name", parent)
                parent = type(parent).get_long_name(parent) if isinstance(parent, DAGNode) else _name_of(parent)

            # create node
            obj = _make_from_data(node, node.name, parent)
            if uuids:
                _files.adopt_uuid(type(obj).get_long_name(obj), node.uuid)

            # rename the node's string name with the node object
            # in case of scene duplicate during parenting.
            node.name = obj

        # set attributes after hierarchy creation (what `_set_values` sets: a clip's are
        # its first frame's, a channel with keys takes them below).
        for node, (values, _) in zip(hierarchy.list, plain):
            node.name.set_attrs(skip_missing=True, **values)

        # add user defined attrs once every transform is set,
        # so a bad attr can never leave the hierarchy at identity.
        for node, (_, specs) in zip(hierarchy.list, plain):
            if specs:
                cls._create_user_attrs(node.name, specs)

        if isinstance(hierarchy, ClipData) and hierarchy.frame_count:
            _clip_inverse_scales(hierarchy, solved)
        _key_rows(rows)

        # return the created nodes
        created = [str(x.name) for x in hierarchy.list]
        if select:
            _cmds_edit.select(created)
        else:
            _put_back_selection(before)
        return created

    # --- files

    def save_hierarchy(self, path: str | os.PathLike, *, bindpose: bool | str | DGNode = False) -> str:
        """Saves this node's hierarchy to a cgmath file: its HierarchyData
        (`serialize_hierarchy`), the inverse of `load_hierarchy`.

        Args:
            path: A str or os.PathLike (``~`` expanded). The extension sets the
                format: ``.npz`` (recommended), ``.json`` or ``.pkl`` (never
                load a ``.pkl`` you did not write).
            bindpose: as `serialize_hierarchy` takes it: False (the scene as it
                is), True (at its bind pose(s)), or a dagPose's name or node.

        Returns:
            `path`, as written (``~`` expanded).

        A read of the scene: no undo step, the selection unchanged. The path
        and `bindpose` are checked before anything is serialized (an extension
        cgmath does not save: ValueError; a missing folder: FileNotFoundError;
        a wrong `bindpose`: `serialize_hierarchy`'s TypeError).
        """
        path = _files.check_save_path(path, f"{type(self).__name__}.save_hierarchy")
        self.serialize_hierarchy(bindpose=bindpose).save(path)
        return path

    @_statement
    def _load_hierarchy_new(
        cls,
        hierarchy,
        *,
        parent:      Union[str, DAGNode, None]        = None,
        world_space: bool                             = False,
        container:   bool                      | None = None,
        uuids:       bool                      | None = None,
    ):
        from cgmath.hierarchy import ClipData, HierarchyData

        method      = f"{cls.__name__}.load_hierarchy"
        world_space = _files.space_flag(method, world_space, _HIERARCHY_SPACE)
        uuids       = _files.uuid_flag(method, uuids)
        data        = _files.read(hierarchy, (ClipData, HierarchyData), method, "the hierarchy")
        if type(data) is ClipData and not data.frame_count and _files.is_path(hierarchy):
            # a file names no class: a rig's file builds as a clip of no frames, so it is the rig
            data = HierarchyData.load(os.path.expanduser(os.fspath(hierarchy)))
        kwargs = {} if container is None else {"container": container}
        if isinstance(parent, DAGNode):
            parent = type(parent).get_long_name(parent)
        with _undo_chunk(f"rig.{cls.__name__}.load_hierarchy"):
            return cls._load_built(data, parent, world_space=world_space, uuids=uuids, **kwargs)

    def _load_hierarchy_refused(self, *args, **kwargs):
        name = type(self).__name__
        raise TypeError(
            f"{name}({_name_of(self)!r}).load_hierarchy(...) would update the hierarchy at {_name_of(self)!r} "
            f"in place, which rig does not do (its transforms hold the rig's constraints, skins "
            f"and children); {name}.load_hierarchy(path, parent={_name_of(self)!r}) makes a new one "
            f"under it"
        )

    load_hierarchy = _files.creates_or_updates(_load_hierarchy_new, _load_hierarchy_refused, _HIERARCHY_LOAD_DOC)
    del _load_hierarchy_new, _load_hierarchy_refused

    @staticmethod
    def _create_user_attrs(node: DAGNode, specs: dict) -> None:
        """Adds the user defined attrs of a serialized node and sets their values.

        Every attr is added first, in file order: a compound only exists once
        its children, which follow it, are added. Values are set second, on
        the attrs that exist. A failure is logged and never stops the rest.
        """
        # pass 1: add
        failed = set()
        for name, attr in specs.items():
            attr = {k: v for k, v in attr.items() if k not in ("value", "channel_box")}

            # older files stored array data types as "attributeType"
            if attr.get("attributeType") in LEGACY_DATA_TYPES:
                attr["dataType"] = attr.pop("attributeType")

            try:
                node.add_attr(name, **attr)
            except Exception as e:
                failed.add(name)
                LOGGER.warning(f"Skipped user defined attr {_name_of(node)}.{name}: {e}")

        # pass 2: channel box and values
        for name, attr in specs.items():
            if name in failed:
                continue

            att = node.find_attr(name, quiet=True)
            if att is None:
                LOGGER.warning(
                    f"User defined attr {_name_of(node)}.{name} was not created, "
                    "a compound parent is missing children"
                )
                continue

            try:
                if attr.get("channel_box"):
                    type(att).set_channel_box(att, True)

                value = attr.get("value")
                if value is None:
                    continue

                # a multi's value is [logical index, value] pairs
                if attr.get("multi"):
                    for index, element in value:
                        att[index].set(element)
                else:
                    att.set(value)

            except Exception as e:
                LOGGER.warning(f"Skipped user defined attr {_name_of(node)}.{name} value: {e}")


# the public names (import leaks hidden)
__all__ = [
    "LEGACY_DATA_TYPES",
    "SERIALIZED_NODE_TYPES",
    "Transform",
    "TYPED_DATA_NAMES",
]
