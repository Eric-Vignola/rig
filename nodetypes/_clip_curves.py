"""A clip's curves and Maya's: the keys of an animation curve read beside the rows of a clip
(``Transform.serialize_clip()``), and a clip's curves keyed back as they are
(``key_hierarchy()``, ``create_hierarchy()``, ``rig.create_scene()``).

A cgmath clip holds a row a frame, and beside a channel's rows the curve they are baked
from, where it has one (``clip.curves``, ``{uuid: {channel: AnimCurveData}}``; cgmath 4.2
on, `holds_curves`). Times are frames, values the scene's units, slopes value per frame and
a weighted handle its length along time in frames: what rig's own keys hold but for the
handle, which ``AnimCurve(...)`` takes as Maya's weight.

Reading. A channel comes across with its curve where one curve alone drives it
(`plain_curve`: time based, its output straight into the channel, nothing in between) and
holds few keys (`sparse`: a key on every row is the rows themselves). The rows stay what
was read off the scene: cgmath keeps the curve only where they are what it plays
(``clip.curves.attach``), so a channel with more in it than its keys (an offset parent matrix
put into the channels, a handle longer than cgmath plays as Maya does) holds its rows
alone. A tangent keeps its name where Maya's slope for it is the one its rule gives, and is
"fixed" with Maya's slope where it is not (fast, slow and the eased ones always are).

Writing. ``clip.curves.to_keys()`` lists the curves that say all their channel plays, and
each is keyed as it is (`keys_of`) in place of a key a row: its keys, its tangents by name,
its infinities. Maya works a named tangent out by itself, so once the keys are in what it
made of each is read back (`settled`): a side that is not the curve's is keyed again as
"fixed", with the curve's slope. Measured in Maya 2025:

* a tangent's ``getTangentXY`` is (seconds, internal units), three times the handle: the
  handle along time is ``x * fps / 3`` frames and the slope ``y / (x * fps)`` a frame;
* on a weighted curve every tangent Maya works out reaches a third of the way to the next
  key, to 2e-15, so a named side whose handle is that third needs no weight; any other is
  keyed "fixed" with its weight, which is the handle divided by the cosine of the angle;
* a plug of a whole number type holds the nearest whole number of its curve's value, a
  half away from zero, and a bool is True from 0.5 up on either side, which is what a clip
  bakes from a curve too;
* ``MFnAnimCurve.evaluate`` is the plug's value on that frame, bit for bit.

Nothing here edits a node: the keys are written by ``<<`` (`rig._internal.anim_keys`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from maya.api import OpenMaya, OpenMayaAnim

_FN = OpenMayaAnim.MFnAnimCurve

# the curve type that drives a channel of each unit with nothing in between
_TYPE_OF_UNIT = {
    "angle":  _FN.kAnimCurveTA,
    "linear": _FN.kAnimCurveTL,
    None:     _FN.kAnimCurveTU,
}

# a tangent Maya worked out is the curve's to this, of the larger slope (1 at least): Maya
# holds a tangent in single precision
_SAME_SLOPE = 1e-5

# a handle is the third Maya gives a tangent it works out to this, of the third
_SAME_HANDLE = 1e-6


class SourceRow(tuple):
    """A row of ``Transform``'s key plan, ``(node data, attribute, keys)``, whose keys are a
    curve of the clip's own: ``row.source`` is that curve, which the keys are checked
    against once Maya holds them (`settled`)."""

    source = None


def holds_curves() -> bool:
    """True when this cgmath's clip holds the curve a channel's rows are baked from, and
    lists the ones a bridge keys: its ``ClipData`` has ``rebake`` (cgmath 4.2 on;
    ``clip.curves``, its ``attach`` and its ``to_keys`` come with it)."""
    from cgmath.hierarchy import ClipData

    return hasattr(ClipData, "rebake")


# --------------------------------------------------------------------------------------- #
#  Maya's curve, read
# --------------------------------------------------------------------------------------- #


def plain_curve(plug: OpenMaya.MPlug, unit: str | None) -> Any:
    """The animation curve that alone drives `plug` (one number, of `unit`: "angle",
    "linear" or None), as an ``MFnAnimCurve``, or None: its input is the output of a time
    based curve of the type its unit takes, whose own input is free (no driven key, no time
    warp). A mute, an animation layer, a pair blend, a character set or a unit conversion
    sits in between and is no curve."""
    source = plug.source()
    if source.isNull:
        return None
    node = source.node()
    if not node.hasFn(OpenMaya.MFn.kAnimCurve):
        return None
    fn = _FN(node)
    if fn.animCurveType != _TYPE_OF_UNIT[unit]:
        return None
    if not fn.findPlug("input", False).source().isNull:
        return None
    return fn


def sparse(fn: Any, numbers: np.ndarray) -> bool:
    """True when the curve of `fn` holds two keys or more and a key on at most every other
    row of `numbers` (the clip's frame numbers) from its first key to its last: keys "on
    twos" pass, a key a row does not, and a clip holds such a curve as its rows alone (as
    cgmath's fbx reader leaves it)."""
    count = fn.numKeys
    if count < 2:
        return False
    unit  = OpenMaya.MTime.uiUnit()
    first = fn.input(0).asUnits(unit)
    last  = fn.input(count - 1).asUnits(unit)
    rows  = int(np.count_nonzero((numbers >= first - 1e-9) & (numbers <= last + 1e-9)))
    return 2 * count <= rows + 1


def read_keys(fn: Any, scale: float) -> dict | None:
    """``AnimCurveData``'s keywords for the curve of `fn`: frames, values times `scale` (what
    turns Maya's internal value into the scene's unit), each tangent by its name with the
    slope Maya plays on that side, a weighted curve's handles in frames, the infinities.
    None for a curve one of whose tangents stands upright (no slope says it)."""
    from rig._internal import anim_keys

    count    = fn.numKeys
    unit     = OpenMaya.MTime.uiUnit()
    fps      = OpenMaya.MTime(1.0, OpenMaya.MTime.kSeconds).asUnits(unit)
    times    = np.array([fn.input(i).asUnits(unit) for i in range(count)], dtype=float)
    weighted = bool(fn.isWeighted)
    spans    = np.diff(times)
    names    = anim_keys._TANGENT_NAMES
    keys = {
        "times":         times,
        "values":        np.array([fn.value(i) for i in range(count)], dtype=float) * scale,
        "pre_infinity":  anim_keys._INFINITY_NAMES.get(fn.preInfinityType, "constant"),
        "post_infinity": anim_keys._INFINITY_NAMES.get(fn.postInfinityType, "constant"),
    }
    for side, is_in in (("in", True), ("out", False)):
        kinds   = [names.get(fn.inTangentType(i) if is_in else fn.outTangentType(i), "fixed") for i in range(count)]
        kinds   = ["fixed" if kind == "global" else kind for kind in kinds]
        slopes  = np.zeros(count)
        handles = np.ones(count)
        for i in range(count):
            x, y   = fn.getTangentXY(i, is_in)
            frames = x * fps
            if frames > 0.0:
                slopes[i]  = y * scale / frames
                handles[i] = frames / 3.0
            elif kinds[i] in ("step", "stepnext"):
                # a held side has no handle: the third of its span, as any side Maya works out
                span       = spans[i - 1 : i] if is_in else spans[i : i + 1]
                handles[i] = float(span[0]) / 3.0 if len(span) else 1.0
            else:
                return None
        keys[f"{side}_tangents"] = kinds
        keys[f"{side}_slopes"]   = slopes
        if weighted:
            keys[f"{side}_weights"] = handles
    return keys


def turns_as_one(fn: Any) -> bool:
    """True for a rotation curve Maya turns as a quaternion with its two sisters (its
    ``rotationInterpolation`` is past 2; measured: 1 none, 2 euler, 4 quaternion slerp): the
    three play one rotation between their keys, which no curve of the three says alone."""
    if fn.animCurveType != _FN.kAnimCurveTA:
        return False
    return fn.findPlug("rotationInterpolation", False).asInt() > 2


def beside(fn: Any, scale: float, numbers: np.ndarray) -> dict | None:
    """The keys of the curve of `fn` (`read_keys`) for a clip to hold beside its channel's
    rows, or None for a curve it holds as its rows alone: one that is not `sparse` over the
    frames `numbers`, one that does not play alone (`turns_as_one`), one with a tangent
    upright. The clip keeps them where the rows are what they play (``clip.curves.attach``,
    every curve of the clip in one call, which never writes a row)."""
    if not sparse(fn, numbers) or turns_as_one(fn):
        return None
    return read_keys(fn, scale)


# --------------------------------------------------------------------------------------- #
#  A clip's curve, keyed
# --------------------------------------------------------------------------------------- #


def sources(clip: Any) -> dict:
    """``{uuid: {channel: AnimCurveData}}``: the curves of `clip` that are keyed as they
    are, in place of a key a row (``clip.curves.to_keys()``: valid, their keys on the clip's
    frames, going on past them as the clip does). None on an older cgmath, and none for
    what is no clip."""
    from cgmath.hierarchy import ClipData

    if not isinstance(clip, ClipData) or not holds_curves():
        return {}
    return clip.curves.to_keys()


def keys_of(source: Any, fixed_in: Any = None, fixed_out: Any = None) -> Any:
    """rig's keys (``AnimCurve(values, times, ...)``) for the curve `source`, an
    ``AnimCurveData``: each side by its tangent's name where Maya gives that tangent the
    curve's slope (``source.tangent_kinds()``), "fixed" with the curve's slope anywhere
    else, and on the sides `fixed_in` / `fixed_out` mark (`settled`). On a weighted curve a
    named side keeps its name where its handle is the third of its span Maya gives it; any
    other is "fixed" with its slope and its weight. The infinities are the curve's."""
    from rig.nodetypes.anim_curve import AnimCurve

    times = np.asarray(source.times, dtype=float)
    count = len(times)
    ins, outs = (np.array(names, dtype=object) for names in source.tangent_kinds())
    held     = np.isin(outs, ("step", "stepnext"))  # the segment after a key that holds
    spans    = np.diff(times)
    options  = {"pre_infinity": source.pre_infinity, "post_infinity": source.post_infinity}
    weighted = bool(source.weighted)
    for side, names, marked, slopes, handles in (
        ("in", ins, fixed_in, source.in_slopes, source.in_weights),
        ("out", outs, fixed_out, source.out_slopes, source.out_weights),
    ):
        is_in  = side == "in"
        slopes = np.asarray(slopes, dtype=float)
        fixed  = names == "fixed"
        if marked is not None:
            fixed = fixed | np.asarray(marked, dtype=bool)
        if is_in:
            # Maya has no step on a key's in side: what cgmath reads there is flat
            names = np.where(np.isin(names, ("step", "stepnext")), "flat", names)
        weights = None
        if weighted:
            handles = np.asarray(handles, dtype=float)
            third   = np.full(count, np.nan)
            cubic   = np.zeros(count, dtype=bool)  # the sides whose handle shapes a segment
            if is_in:
                third[1:] = spans / 3.0
                cubic[1:] = ~held[:-1]
            else:
                third[:-1] = spans / 3.0
                cubic[:-1] = ~held[:-1]
            apart   = cubic & ~(np.abs(handles - third) <= _SAME_HANDLE * third)
            fixed   = fixed | (apart & ~np.isin(names, ("step", "stepnext")))
            weights = np.where(fixed, handles * np.sqrt(1.0 + slopes * slopes), np.nan)
        options[f"{side}_tangents"] = np.where(fixed, "fixed", names).tolist()
        if fixed.any():
            options[f"{side}_slopes"] = np.where(fixed, slopes, np.nan)
        if weights is not None and np.isfinite(weights).any():
            options[f"{side}_weights"] = weights
    if weighted:
        options["weighted"] = True
    return AnimCurve(np.asarray(source.values, dtype=float), times=times, **options)


def settled(plug: Any, source: Any) -> Any:
    """What Maya made of the keys of `source` on `plug` (a rig plug keyed with
    `keys_of`), checked: None when every tangent it worked out is the curve's, else the keys
    to write in their place, each side that is not "fixed" with the curve's slope
    (`keys_of`). A side is the curve's when its slope is, to `_SAME_SLOPE`, and on a
    weighted curve when its handle is too. A side that holds (a step) has no slope to
    check."""
    from rig._internal import anim_keys

    driver = plug._mplug.source()
    if driver.isNull or not driver.node().hasFn(OpenMaya.MFn.kAnimCurve):
        return None
    fn    = _FN(driver.node())
    kind  = anim_keys._CURVE_TYPES.get(fn.animCurveType)
    count = len(source.times)
    if kind is None or kind == "animCurveTT" or fn.numKeys != count:
        return None
    factor   = anim_keys._factor(kind)
    fps      = anim_keys._fps()
    weighted = bool(source.weighted)
    outs     = np.asarray(source.out_tangents)
    held     = np.isin(outs, ("step", "stepnext"))
    marks    = []
    for is_in, slopes, handles in (
        (True, source.in_slopes, source.in_weights),
        (False, source.out_slopes, source.out_weights),
    ):
        slopes = np.asarray(slopes, dtype=float)
        mark   = np.zeros(count, dtype=bool)
        for i in range(count):
            if (not is_in and held[i]) or (is_in and i and held[i - 1]):
                continue
            inner = i > 0 if is_in else i < count - 1
            x, y   = fn.getTangentXY(i, is_in)
            frames = x * fps
            if frames <= 0.0:
                mark[i] = True
                continue
            slope   = (y / factor) / frames
            mark[i] = not abs(slope - slopes[i]) <= _SAME_SLOPE * max(1.0, abs(slope), abs(slopes[i]))
            if weighted and inner and not mark[i]:
                handle  = float(np.asarray(handles, dtype=float)[i])
                mark[i] = not abs(frames / 3.0 - handle) <= _SAME_SLOPE * max(handle, frames / 3.0)
        marks.append(mark)
    if not (marks[0].any() or marks[1].any()):
        return None
    return keys_of(source, marks[0], marks[1])
