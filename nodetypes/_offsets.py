"""A node moved by its ``offsetParentMatrix``, serialized: the offset goes into the node's
own scale, rotate and translate, as the data holds no offset.

Maya puts a node's offset between its channels and its parent: the node's local transform
is ``matrix * offsetParentMatrix``. Its ``matrix`` is the channels alone, and so are
``xform -q -m``, the API's transformation matrix and the world matrix times the node's own
parent inverse (the offset is part of that parent matrix). Data read off the channels
places such a node where its channels say, not where it is.

So the data's local matrix (its channels') is multiplied by the offset and solved back
into the channels, by cgmath's ``matrix`` write: joint orient, rotate axis, rotate order
and segment scale compensate are kept. Read only: nothing here edits the scene.

Measured in Maya 2025, a joint chain under a keyed ``composeMatrix``: the worlds of the
data equal Maya's to 1e-15 on every frame, and a hierarchy built back from it holds no
offset. Two things follow a solve:

* an offset that scales changes the node's scale, and Maya's segment scale compensate
  takes out the parent's scale channel only, never its offset's: a compensating joint
  under such a node is solved again from its own local, and the ones under it in turn;
* an uneven scale in an offset, under a rotation, is a shear. A transform's data holds
  one; a joint's does not, so a joint lands as close as scale, rotate and translate get,
  and one warning names it.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from maya.api import OpenMaya

LOGGER = logging.getLogger(__name__)

# a solved node's scale is its channel's to this, of 1 + the value: the solve's round-off
_SAME_SCALE = 1e-9

# what a solve may leave of its target, of 1 + the target's largest value: past it the
# node cannot hold the transform (a shear on a joint)
_LANDS = 1e-6


def value(plug: OpenMaya.MPlug, context: OpenMaya.MDGContext | None = None) -> np.ndarray:
    """The matrix `plug` holds, (4, 4), its translation in the scene's linear unit as
    ``getAttr`` gives a translate; at the time context `context` when given."""
    data   = plug.asMObject() if context is None else plug.asMObject(context)
    matrix = np.array(OpenMaya.MFnMatrixData(data).matrix(), dtype=float).reshape(4, 4)
    matrix[3, :3] *= OpenMaya.MDistance.internalToUI(1.0)
    return matrix


def held(obj: OpenMaya.MObject) -> tuple[OpenMaya.MPlug | None, np.ndarray | None]:
    """What moves the node `obj` through its ``offsetParentMatrix``: ``(plug, None)`` when
    the offset has an input (read it where it is needed, `value`), ``(None, matrix)`` when
    it is set and is not identity, ``(None, None)`` for a node with no offset."""
    try:
        plug = OpenMaya.MFnDependencyNode(obj).findPlug("offsetParentMatrix", False)
    except RuntimeError:  # no such attribute
        return None, None
    if plug.isDestination:
        return plug, None
    if plug.isDefaultValue():
        return None, None
    matrix = value(plug)
    if np.array_equal(matrix, np.eye(4)):
        return None, None
    return None, matrix


def holds(obj: OpenMaya.MObject) -> bool:
    """True when the node `obj` has an ``offsetParentMatrix`` that is driven, or set to
    anything but identity."""
    plug, matrix = held(obj)
    return plug is not None or matrix is not None


def read(objs: list) -> dict:
    """``{index: matrix}`` for the nodes of `objs` (their MObjects) moved by an offset, as
    it is now; a node whose offset is identity has no entry."""
    found = {}
    for index, obj in enumerate(objs):
        plug, matrix = held(obj)
        if plug is not None:
            matrix = value(plug)
            if np.array_equal(matrix, np.eye(4)):
                continue
        if matrix is not None:
            found[index] = matrix
    return found


def _warn_missed(method: str, missed: list) -> None:
    """The one warning for the nodes a solve could not place, a few by name."""
    shown = ", ".join(map(str, missed[:6])) + (f" and {len(missed) - 6} more" if len(missed) > 6 else "")
    LOGGER.warning(
        f"{method}: {len(missed)} node(s) cannot hold the transform an offsetParentMatrix gives them, "
        f"their own or one above them ({shown}): an uneven scale under a rotation is a shear, and a joint "
        f"holds none. They are as close as scale, rotate and translate get"
    )


def _missed(landed: np.ndarray, target: np.ndarray) -> bool:
    """True when a solve left `landed` off its `target` by more than its round-off."""
    return bool(np.abs(landed - target).max() > _LANDS * (1.0 + np.abs(target).max()))


def fold_alone(data: Any, offset: np.ndarray, method: str) -> None:
    """Puts `offset` into the channels of the TransformData `data`, a node read alone
    (``serialize()``). Its parent is not in the data, so its parent's scale is taken as 1:
    a joint that compensates an uneven parent scale, under an offset that rotates, is exact
    in a hierarchy only (`fold` has the parent)."""
    target      = np.array(data.matrix, dtype=float) @ offset
    data.matrix = target
    if _missed(np.array(data.matrix, dtype=float), target):
        _warn_missed(method, [data.name])


def fold(data: Any, offsets: dict, method: str) -> None:
    """Puts the offsets into the channels of `data`, a HierarchyData or a ClipData that
    holds the channels as they were read. `offsets` is ``{index in data.list: matrix}``,
    (4, 4), or one a frame of a clip, (F, 4, 4).

    Parents first, as the data lists its nodes: a node with an offset takes its local
    matrix times the offset; a compensating joint whose parent's scale a solve changed
    takes its own local matrix again. Every local matrix is the one the channels gave
    before any solve. One warning names the nodes a solve could not place."""
    nodes   = data.list
    place   = {node.uuid: at for at, node in enumerate(nodes)}
    parents = [place.get(getattr(node, "parent_uuid", None)) for node in nodes]
    locals_ = np.array(data.matrix, dtype=float)
    rescaled, solved = set(), {}
    for at, node in enumerate(nodes):
        own = at in offsets
        if not own and not (
            parents[at] in rescaled and node.node_type == "joint" and node.segment_scale_compensate
        ):
            continue
        target          = locals_[..., at, :, :] @ offsets[at] if own else locals_[..., at, :, :]
        before          = np.array(data[at].scale, dtype=float)
        data[at].matrix = target
        after           = np.array(data[at].scale, dtype=float)
        if not np.allclose(after, before, rtol=_SAME_SCALE, atol=_SAME_SCALE):
            rescaled.add(at)
        solved[at] = target

    landed = np.array(data.matrix, dtype=float)
    missed = [nodes[at].name for at, target in solved.items() if _missed(landed[..., at, :, :], target)]
    if missed:
        _warn_missed(method, missed)
