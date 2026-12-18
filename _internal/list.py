"""
:class:`List` -- vectorised broadcast for the rig DSL.

A ``List`` is a regular ``list`` whose attribute access propagates to
each element. It is ``rig.List``, not ``typing.List``.

What a List holds (`_user_items`): numbers (``numbers.Real``, bool, numpy
scalars), ``None``, a value (a tuple, list or array of numbers and plugs: a
vector, a matrix, an operand row; an OpenMaya ``MVector`` / ``MMatrix`` ...),
and rig objects (nodes, plugs, components, Lists, the membership tokens,
attribute specs and AnimCurve keys); a str is cast to the node or plug it
names (a component range flattens); an OpenMaya ``MObject`` / ``MDagPath`` /
``MPlug`` to its node or plug; any other object through its ``uuid`` (cgmath
data: the node it was serialized from) or its ``str`` (``str(TransformData)``
is its node's name). An element that is none of these is a TypeError naming
it, and nothing is added. The rule applies to ``List(items)``, ``append``,
``extend``, ``insert``, ``+=`` and item / slice assignment; a List given to
them gives its elements as they are. The Lists rig builds from what it
computed (a broadcast, an operator, a slice, a ``multi[:]``, a command's
result) keep their elements (`_values_list`), and so does a copy.

Examples::

    nodes = List(["pCube1", "pCube2", "pCube3"])
    nodes.t                    # List([Plug("pCube1.translate"), ...])
    nodes.t << src             # broadcast src to all .t
    nodes.t << [a, b, c]       # one each: a->pCube1.t, etc.
    nodes.t << [0, 5, 0]       # one vector for every .t
    a, b, c = nodes.tx + nodes.ty  # element-wise addition
    nodes.__tag__ = 5          # a '_' Maya attr, when every element has it

A ``_`` name broadcasts only when the List is not empty and every element is
a node or plug that has a Maya attr of that name (see `_private_plugs`); any
other read is AttributeError, as Python's probes (``__deepcopy__``) expect
(an assignment: see `List.__setattr__`).

``<<``, ``>>`` and the operators broadcast by rig's one rule, its functions'
(`_paired`): a sequence gives as many values as the List holds, one each, or
one for all of them, and any other length is a ValueError raised before
anything is written (``nodes.tx << [1, 2]`` on three nodes). A plain list that
is one value of the elements' shape goes to each (``nodes.t << [0, 5, 0]``).

A method of the elements does not broadcast (``List(shapes).save(...)`` raises
TypeError naming the loop to write, see `_Methods`); a List has its own
``get``, ``lock``, ``unlock``, the connection queries below, and, for a List of
plugs, ``set``: Maya's setAttr on every plug, its value paired as ``<<`` pairs
one, every element checked before the first write, in one undo step::

    nodes.tx.set(5)            # every tx; over keys or a constraint they stay
    nodes.t.set([0, 5, 0])     # one vector for every .t
    nodes.tx.set([1, 2, 3])    # one each

Connection queries are methods, N-aligned -- one result slot per element,
so index correspondence with the source list holds::

    nodes.tx.get_inputs()      # List([List([Plug(...)]), List([]), ...])
    nodes.tx.get_outputs()     # List([List([Plug(...), Plug(...)]), List([]), ...])

Every slot is a ``List``, empty where nothing is wired, so a slot can
never be a ``None`` that ``<<`` would read as "disconnect". Nested results
are terminal for attribute broadcast and arithmetic -- neither recurses into
them -- but :meth:`List.get` DOES, so a query result reads as values.
Both methods iterate the elements, so an empty ``List`` yields an empty
result.

A List holds what is in the scene (the List rule, user decisions 1A-4A and
6C, 2026-10-17): while an element it holds -- a node, a plug or components of
one, a membership token's node, a node's bound method or bare predicate, an
element of a nested List -- is deleted (to the undo queue) or freed (a new
scene, a file open, a reference unload, a flushed undo queue), every rig
operation on the List raises one RuntimeError naming the first such element
("List element [1] Transform("obj2", deleted) was deleted: this List can no
longer be used; build a new List"): a broadcast, ``<<`` / ``>>``, ``get()``,
lock / unlock, membership, ``in`` / ``index`` / ``count`` / ``remove``, every
operator, truth, a copy (``List(lst)``, ``lst[:]``, ``copy``), a numpy
conversion, a hash, every change, and rig's functions and wrappers given it.
Python's own ``len()``, integer indexing and iteration never refuse it: Maya's
argument readers go through them, and a refusal there crashes Maya. They give
the elements as they are, and a deleted node's ``str()`` is its marked name
(``"obj2 (deleted)"``), so raw ``maya.cmds`` given the List raises Maya's own
clean error. An undo that brings the node back makes the List usable again.
Its repr never raises (the element's marked repr). A List of values (numbers,
vectors) is never invalid. Building a List from a deleted node raises too
(``List([gone])``, ``append``, ``extend``, ``insert``, ``+=``, item
assignment).

``in``, ``index``, ``count`` and ``remove`` never build a node: two plugs
match when they are one Maya plug (``Node("|T1|S").v`` and
``Node("|T2|S").v``), a node matches a str that names it (``"a"``, ``"|a"``),
and a plain str given for a plug is read as the Maya plug it names, so ``"a.tx"``,
``"a.translateX"`` and an alias all find ``a.tx`` (see
:meth:`List.__contains__`).
"""

from __future__ import annotations

import contextlib
import functools
import numbers
import operator
import reprlib
from types import FunctionType, MethodType
from typing import Any, Callable, Iterable, Iterator, Optional, Union

import numpy as np
from maya import cmds
from maya.api import OpenMaya
from rig.nodetypes._base import (
    _check_enum_names,
    _class_attr,
    _ensure_node_valid,
    _ensure_owner_alive,
    _enum_value,
    _handle_valid,
    _holds_text,
    _is_enum_attr,
    _is_text,
    _is_uuid,
    _METHOD_LOAD,
    _MethodAttribute,
    _MISSING,
    _name_of,
    _GETFRAME,
    _BarePredicate,
    _is_predicate_name,
    _plug_identity_name,
    _same_plug,
    Attribute,
)
from rig._internal import anim_keys as _anim_keys
from rig._internal.anim_keys import _Keys
from rig._internal.introspect import _stack_values
from rig._internal import fuse as _fuse
from rig._internal import journal as _journal
from rig._internal.fuse import FUSE as _FUSE
from rig._internal.journal import statement, user_call
from rig._internal.node import Node
from rig._internal.operands import (
    _CAN_HOLD_STR,
    _prepared_operand,
    _render,
    _RESHAPED,
    _SCALARS,
    _text_operand,
    operator_error,
    operator_where,
    REFLECTED,
)
from rig._internal.plug import _MethodPlug, Plug
from rig._internal.types import _is_attribute_spec, _is_components, _is_membership, _is_sequence
from rig._internal.types import _lazy as _types_lazy
from rig.nodetypes.errors import AmbiguousNodeError
from rig._internal.undo import _undo_chunk


# --- the List rule (user decisions 1A-4A and 6C, 2026-10-17) ------------------
#
# A List is checked at its first rig use after the scene epoch moved
# (`rig._internal.journal.EPOCH`: a node about to be removed, a scene replaced, a
# reference unloaded): one pass over its elements, reading only handles (safe on a
# freed node). Found valid, it keeps that epoch (``_epoch``) and every later use
# costs one comparison, until the epoch moves again. Found invalid, it keeps
# nothing: each use checks again and raises, until an undo brings the element back
# (state-based). While a removal is in progress (a node announced removed is still
# valid: a user's node-removed callback using a List) no epoch is kept.

# Python's len(), integer indexing and iteration are never checked (user decision
# 6C: Maya's normal and String[...] flag argument readers read a List through them,
# and a refusal in either crashes Maya); rig checks a List where it is given one
# (`_guard`: the List's own methods, the outermost statement's arguments, rig's
# wrappers and queries, `journal.check_lists`).

# every List class (List, `_Methods`, a user's subclass): `journal.check_lists` reads
# an argument's exact type here
_LIST_TYPES: set = set()


def _register_list_type() -> None:
    _LIST_TYPES.add(List)
    _journal.LIST_TYPE[:] = [_LIST_TYPES, _guard]


def _guard(lst: "List") -> None:
    """The List rule's check of `lst`, a List a rig operation was given: one comparison
    while the scene epoch it was last found valid at is the scene's (see `_check`)."""
    if lst._epoch != _EPOCH[0]:
        _check(lst)


def _guarded(method: Callable[..., Any]) -> Callable[..., Any]:
    """A List method that checks its List first (`_guard`)."""

    @functools.wraps(method)
    def guarded(self: "List", *args: Any, **kwargs: Any) -> Any:
        if self._epoch != _EPOCH[0]:
            _check(self)
        return method(self, *args, **kwargs)

    return guarded


# the scene epoch and the doomed handles (`rig._internal.journal`)
_EPOCH  = _journal.EPOCH
_DOOMED = _journal.DOOMED

# what an element's validity is read from (`_anchor`), by its exact type
_NONE, _NODE, _PLUG, _COMPS, _LIST, _TOKEN, _BOUND, _PRED = range(8)
_KIND: dict = {}


def _kind_of(t: type) -> int:
    members = _types_lazy().members
    if issubclass(t, List):
        k = _LIST
    elif issubclass(t, Attribute):
        k = _PLUG
    elif issubclass(t, Node):
        k = _NODE
    elif issubclass(t, members.Components):
        k = _COMPS
    elif issubclass(t, members._MemberSpec):
        k = _TOKEN
    elif t is MethodType:
        k = _BOUND
    elif t is _BarePredicate:
        k = _PRED
    else:
        k = _NONE  # a value (a number, a vector, a spec, keys ...): never invalid
    _KIND[t] = k
    return k


def _anchor(x: Any, k: int) -> Any:
    """The MObjectHandle `x`'s validity is read from (its node's), or None."""
    if k is _NODE:
        return x.__dict__.get("_objhandle")
    if k is _PLUG:
        return x.__dict__.get("_handle")
    if k is _COMPS:
        return x._shape.__dict__.get("_objhandle")
    if k is _TOKEN:
        d    = getattr(x, "__dict__", None) or {}
        node = d.get("_layer") or d.get("_node")
        return node.__dict__.get("_objhandle") if isinstance(node, Node) else None
    # a bound method, or a bare predicate (``List(nodes).is_locked``: its method's)
    owner = x.__self__ if k is _BOUND else getattr(x._bound, "__self__", None)
    if isinstance(owner, Attribute):
        return owner.__dict__.get("_handle")
    if isinstance(owner, Node):
        return owner.__dict__.get("_objhandle")
    return None


def _first_gone(items: Iterable[Any], seen: Optional[set] = None) -> Optional[tuple]:
    """``(path, element, handle)`` of the first deleted or freed element of `items`
    (``path`` its index, ``[2][0]`` in a nested List), or None. Reads handles only;
    a handle met again (the plugs of one node share their owner's) is read once."""
    kinds = _KIND
    last  = None
    i     = -1
    for x in items:
        i += 1
        k = kinds.get(type(x))
        if k is None:
            k = _kind_of(type(x))
        if k == 0:  # _NONE: a value
            continue
        if k == 1:  # _NODE
            h = x.__dict__.get("_objhandle")
        elif k == 2:  # _PLUG
            h = x.__dict__.get("_handle")
        elif k == 4:  # _LIST: its own epoch first (one checked already costs nothing)
            if x.__dict__.get("_epoch") == _EPOCH[0]:
                continue
            if seen is None:
                seen = set()
            if id(x) in seen:
                continue  # a List that holds itself
            seen.add(id(x))
            found = _first_gone(list.__iter__(x), seen)
            if found is not None:
                return (f"[{i}]{found[0]}", found[1], found[2])
            continue
        else:
            h = _anchor(x, k)
        if h is last or h is None:
            continue
        if not h.isValid():
            return (f"[{i}]", x, h)
        last = h
    return None


def _settled() -> bool:
    """True when no removal is in progress (every node announced removed is gone)
    and the epoch's callbacks are registered: a List found valid may keep the epoch."""
    if not _journal._SCENE_CALLBACKS_READY and not _journal._ensure_scene_callbacks():
        return False  # (rig imported before Maya was initialised: registered once it is)
    if _DOOMED:
        for h in _DOOMED:
            if h.isValid():
                return False
        del _DOOMED[:]
    return True


def _gone_text(path: str, x: Any, h: Any) -> str:
    # (not alive: freed by a new scene, a file open, a reference unload or a
    # flushed undo queue, which no undo brings back)
    what = "was deleted" if h.isAlive() else "was deleted and freed"
    if not isinstance(x, Node) or isinstance(x, Attribute):
        what = "belongs to a node that " + what
    return f"List element {path} {_safe_repr(x)} {what}"


def _check(lst: "List") -> None:
    """The List rule's check of `lst` (its epoch is not the scene's): raise if an
    element it holds is deleted or freed, else keep the epoch (`_settled`)."""
    epoch = _EPOCH[0]
    found = _first_gone(list.__iter__(lst))
    if found is not None:
        raise RuntimeError(f"{_gone_text(*found)}: this List can no longer be used; build a new List")
    if _settled():
        lst.__dict__["_epoch"] = epoch


def _check_new(items: list, start: Any) -> None:
    """Building or adding to a List: an element deleted or freed raises."""
    found = _first_gone(items)
    if found is not None:
        path, x, h = found
        i    = int(path[1:path.index("]")])
        path = f"[{_index(start, i)}]{path[path.index(']') + 1:]}"
        raise RuntimeError(f"{_gone_text(path, x, h)}: a List holds what is in the scene")


def _derived(out: "List", src: "List") -> "List":
    """`out`, a List a broadcast just read from `src`'s elements (their plugs,
    their methods): valid at the epoch `src` was found valid at, so its first
    use costs no scan (its elements are `src`'s, or were read from them live)."""
    if src._epoch == _EPOCH[0]:
        out.__dict__["_epoch"] = src._epoch
    return out


def _safe_repr(x: Any) -> str:
    try:
        return repr(x)
    except Exception:  # noqa: BLE001 (a repr never raises: the List's and Maya's error text)
        return f"<{type(x).__name__} object at {id(x):#x}>"


_PAIRED_SEQUENCES = (set, tuple, list, dict)


def _paired(items: list, other: Any, dunder: str, owner: Any = None) -> list:
    """The rows ``(element, value)`` of a List's ``<<``, ``>>`` or operator
    ``dunder`` with ``other``, rig's one broadcast rule (its functions' rule,
    user decision 3A): a value that is not a sequence goes to every element,
    and so does a plain sequence that is one value of the shape every element
    has (``List([a, b]).t << [0, 5, 0]``: `layout.lines_up`; never a range,
    and not for ``>>``). Another sequence (a List, a list, a tuple, a range,
    an array's rows, a dict's keys) gives each element its own value, as many
    as the List holds, or one for all of them; for an operator and ``>>`` a
    List of one meets every value (``List([a.tx]) + [1, 2, 3]`` is a List of
    3). Any other
    pairing is a ValueError, raised before anything is written or built: a
    shorter side does not repeat its last value, and a longer one is not cut
    at the List's end. ``owner``, the List ``items`` were read from, is how an
    operator's error names it."""
    if not (isinstance(other, _PAIRED_SEQUENCES) or _is_sequence(other)):
        return [(x, other) for x in items]
    if dunder != "__rshift__" and _layout.lines_up(items, other):
        return [(x, other) for x in items]
    values = list(other)
    n, m = len(items), len(values)
    if m == n:
        return list(zip(items, values))
    if m == 1:
        value = values[0]
        return [(x, value) for x in items]
    if n == 1 and dunder != "__lshift__":
        mine = items[0]
        return [(mine, v) for v in values]
    raise _length_error(dunder, items if owner is None else owner, other, n, m)


def _length_error(dunder: str, items: Any, other: Any, n: int, m: int) -> ValueError:
    """`_paired`'s ValueError: ``n`` elements met ``m`` values"""
    plural = "s" if n != 1 else ""
    if dunder == "__lshift__":
        need = "give 1 value or none" if not n else "give 1 value" if n == 1 else \
            f"give 1 value for all of them, or {n}, one each"
        return ValueError(f"List << {_render(other)}: the List has {n} element{plural} and the "
                          f"right side {m} values; {need}")
    if dunder == "__rshift__":
        return ValueError(f"List >> {_render(other)}: the List has {n} element{plural} and the "
                          f"right side {m}; give 1 for all of them, or {n}, one each")
    where = operator_where(dunder, _render(items), other)
    return ValueError(f"{where}: {n} row{plural} and {m}; each side must have 1 row or as many "
                      f"as the other")


def _operand_rows(dunder: str, items: list, other: Any) -> list:
    """The broadcast rows `_paired` gives a List operator, checked before any
    row builds a node.

    A row that pairs a Plug with a plain str, or with a sequence holding one,
    raises TypeError: that Plug's operator would reject the row anyway (see
    :mod:`rig._internal.operands`), but only after the rows before it had
    built their networks. A row without a Plug is left alone
    (``Node("a") == "a"`` is a plain name comparison). As in the Plug
    operator, a freed plug raises its own error first, a set, frozenset or dict
    ``other`` raises TypeError, and an iterator ``other`` is read into a list
    first (see :mod:`rig._internal.operands`).
    """
    if items._epoch != _EPOCH[0]:
        _check(items)
    if type(other) in _LIST_TYPES and other._epoch != _EPOCH[0]:
        _check(other)
    if (
        not isinstance(other, _CAN_HOLD_STR)
        and not isinstance(other, _SCALARS)
        and isinstance(other, _RESHAPED)
    ):
        other = _prepared_operand(other, operator_where(dunder, _render(items), other))
    rows = _paired(list(items), other, dunder, items)
    for row, (mine, theirs) in enumerate(rows):
        if isinstance(mine, Plug):
            if isinstance(theirs, _CAN_HOLD_STR) and not isinstance(theirs, Attribute):
                found = _text_operand(theirs)
                if found is not None:
                    _ensure_owner_alive(mine)
                    raise operator_error(dunder, mine, theirs, found, row)
        elif isinstance(theirs, Plug) and isinstance(mine, _CAN_HOLD_STR):
            found = _text_operand(mine)
            if found is not None:
                _ensure_owner_alive(theirs)
                raise operator_error(REFLECTED[dunder], theirs, mine, found, row)
    return rows


def _enum_rows(rows: Iterable) -> list:
    """The broadcast rows ``(element, value)`` of a List ``<<``, each plain str
    given to an enum Plug replaced by the value of that field, read for every
    row before any row is set (see `_enum_value`): a wrong name raises
    TypeError, naming its row, and sets nothing. A row whose Plug is a compound
    or a multi (``pair << ["x", "y"]``) has every name its value holds read
    the same way (`_check_enum_names`), and keeps its value. Other rows are
    left as they are."""
    resolved = []
    for row, (mine, theirs) in enumerate(rows):
        if isinstance(mine, Plug) and _holds_text(theirs):
            where = f"List row {row}, {mine}"
            if _is_text(theirs) and _is_enum_attr(mine):
                theirs = _enum_value(mine._mplug, theirs, where)
            else:
                _check_enum_names(type(mine)._raw_get_mobject(mine), theirs, where, element=not mine._mplug.isArray)
        resolved.append((mine, theirs))
    return resolved


class _OfPlugs:
    """A method a List of plugs has (every element an `Attribute`, or no element):
    `List.set`. On any other List the name is read as it was before the method
    existed: this descriptor raises AttributeError, so Python asks
    `List.__getattr__`, which broadcasts it to the elements (``List(nodes).set``
    is each node's Maya attr ``set``, or its error). On the class it is the
    function."""

    def __init__(self, func: Callable[..., Any]) -> None:
        self.func = func
        functools.update_wrapper(self, func)

    def __get__(self, lst: Any, owner: Any = None) -> Any:
        if lst is None:
            return self.func
        for x in list.__iter__(lst):
            if not isinstance(x, Attribute):
                raise AttributeError(self.__name__)
        return MethodType(self.func, lst)


class List(list):
    """List-of-Plug-or-Node that propagates attribute access and arithmetic.

    It holds numbers, numeric values and rig objects; a name, an OpenMaya
    object or an object whose ``str`` names a node or plug is cast to that node
    or plug (``List(Node("root").serialize_hierarchy())`` is a List of the
    hierarchy's nodes), and anything else is a TypeError naming its index:
    see `_user_items`, which ``List(items)``, ``append``, ``extend``,
    ``insert``, ``+=`` and item / slice assignment run.

    ``nodes.ro << "zxy"`` and ``nodes.ro << ["xzy", "yxz"]`` set enum plugs by
    field name; every name is read before the first set, so one wrong name
    raises TypeError and sets nothing (see :meth:`Plug.__lshift__`).
    """

    # -- construction -- #

    def __init__(
        self,
        items:         Optional[Iterable[Any]] = None,
        _parent_multi: Optional[Any]           = None,
    ) -> None:
        super().__init__()
        # Back-reference to the parent multi attribute when this List
        # was produced by ``multi[:]`` slicing. Used by ``__lshift__`` to
        # route writes through the parent when the slice was empty (so
        # callers can do ``empty_multi[:] << values`` and have the indices
        # auto-created to match the source length). Set to ``None`` for
        # Lists not produced by slicing a multi. (Stored directly: __setattr__
        # is a journal statement, which a private name does not need.)
        object.__setattr__(self, "_parent_multi", _parent_multi)
        if items is not None:  # (an array has no truth value)
            items = _user_items(items, 0)
            _check_new(items, 0)
            list.extend(self, items)
        # every element was checked (an empty List holds none): valid at this epoch
        if _settled():
            self.__dict__["_epoch"] = _EPOCH[0]

    # the scene epoch this List was last found valid at (the List rule)
    _epoch = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _LIST_TYPES.add(cls)

    # -- the List rule: every rig use checks the epoch first (`_guard`). Python's
    # len(), integer indexing and iteration are list's own and never check (user
    # decision 6C: Maya's argument readers go through them) -- #

    def __bool__(self) -> bool:
        # truth is a use (``if lst:``); Maya's argument readers never ask it
        if self._epoch != _EPOCH[0]:
            _check(self)
        return list.__len__(self) > 0

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        # a numpy conversion is a use (numpy would otherwise read the List through
        # len() and indexing, which never refuse); numpy 2 passes ``copy=False``
        # when it must not copy, and a List has no buffer to view: ValueError, as
        # numpy expects
        if self._epoch != _EPOCH[0]:
            _check(self)
        if copy is False:
            raise ValueError("a List cannot be viewed as an array without a copy: np.asarray(lst) copies it")
        return np.array(list(list.__iter__(self)), dtype=dtype)

    @_guarded
    def __delitem__(self, key: Any) -> None:
        list.__delitem__(self, key)

    @_guarded
    def __imul__(self, n: Any) -> "List":
        return list.__imul__(self, n)

    @_guarded
    def pop(self, index: Any = -1) -> Any:
        return list.pop(self, index)

    @_guarded
    def clear(self) -> None:
        list.clear(self)

    @_guarded
    def sort(self, *, key: Any = None, reverse: bool = False) -> None:
        list.sort(self, key=key, reverse=reverse)

    @_guarded
    def reverse(self) -> None:
        list.reverse(self)

    @_guarded
    def copy(self) -> "List":
        return _rebuild(type(self), list(list.__iter__(self)), dict(self.__dict__))

    # -- adding elements: each one cast as List(items) casts it -- #

    def append(self, value: Any) -> None:
        if self._epoch != _EPOCH[0]:
            _check(self)
        if type(value) in _PLAIN:
            list.append(self, value)
            return
        if isinstance(value, _KEPT):
            # one node or plug: its handle (`_first_gone` for anything else)
            d = getattr(value, "__dict__", None)  # (a numpy scalar has none)
            h = None if d is None else d.get("_handle") or d.get("_objhandle")
            if (h is not None and not h.isValid()) or isinstance(value, List):
                _check_new((value,), list.__len__(self))
            list.append(self, value)
            return
        items = _user_items((value,), list.__len__(self))
        _check_new(items, list.__len__(self))
        list.extend(self, items)

    @_guarded
    def extend(self, values: Iterable[Any]) -> None:
        items = _user_items(values, list.__len__(self))
        _check_new(items, list.__len__(self))
        list.extend(self, items)

    @_guarded
    def insert(self, index: Any, value: Any) -> None:
        if type(value) in _PLAIN or isinstance(value, _KEPT):
            _check_new((value,), index)
            list.insert(self, index, value)
            return
        items = _user_items((value,), index)
        _check_new(items, index)
        if len(items) == 1:
            list.insert(self, index, items[0])
            return
        # a component range: its elements in its place
        start, _, _ = slice(index, index).indices(len(self))
        list.__setitem__(self, slice(start, start), items)

    @_guarded
    def __iadd__(self, values: Iterable[Any]) -> "List":
        items = _user_items(values, list.__len__(self))
        _check_new(items, list.__len__(self))
        list.extend(self, items)
        return self

    @_guarded
    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(key, slice):
            start = key.indices(list.__len__(self))[0]
            items = _user_items(value, start)
            _check_new(items, start)
            list.__setitem__(self, key, items)
            return
        try:
            operator.index(key)
        except TypeError:
            list.__setitem__(self, key, value)  # list's own error
            return
        items = _user_items((value,), key)
        _check_new(items, key)
        if len(items) != 1:
            index = operator.index(key)
            if -len(self) <= index < 0:
                index += len(self)  # the slice of a negative index (lst[-1:0] is empty)
            raise TypeError(
                f"List element [{key}]: {value!r} names {len(items)} elements; assign "
                f"them to a slice (lst[{index}:{index + 1}] = ...)"
            )
        list.__setitem__(self, key, items[0])

    def __reduce_ex__(self, protocol: Any) -> tuple:
        # copy.copy / deepcopy / pickle rebuild a list subclass through append,
        # which casts: a copy keeps the elements as they are (`_rebuild`), and
        # its state (`_parent_multi`, a `_Methods`' `_method`; not the epoch); a
        # copy is a use (user decision 2A)
        if self._epoch != _EPOCH[0]:
            _check(self)
        state = dict(self.__dict__)
        state.pop("_epoch", None)
        return _rebuild, (type(self), list(list.__iter__(self)), state)

    @reprlib.recursive_repr("List([...])")
    def __repr__(self) -> str:
        # never raises (no check): a deleted element shows marked, as its own
        # repr does (``List([Transform("obj1", deleted), Transform("obj2")])``),
        # for debugging and for Maya's "Object [...] is invalid" error text
        try:
            return f"List({list.__repr__(self)})"
        except Exception:  # noqa: BLE001
            return f"List([{', '.join(_safe_repr(x) for x in list.__iter__(self))}])"

    # -- attribute access broadcasts -- #

    def __getattr__(self, name: str) -> "List":
        if self._epoch != _EPOCH[0]:
            _check(self)
        if name.startswith("_"):
            # a Maya attr every element has (``nodes.__tag__``), else
            # AttributeError, which Python's probes (``__deepcopy__``) expect
            found = _private_plugs(self, name)
            if found is None:
                raise AttributeError(name)
            return found
        found = _values_list(
            getattr(x, name) if isinstance(x, (Plug, Node)) else x for x in self
        )
        if not list.__len__(found):
            return _derived(found, self)
        # the plug-method rule over a List: with brackets it is the method
        # (``List(nodes).lock()``, the caller's frame on a method load: each
        # method plug stands for its method), bare it is the plugs if every
        # element has the Maya attr
        f  = _GETFRAME(1)
        co = f.f_code.co_code
        i  = f.f_lasti
        k  = _METHOD_LOAD[co[i]]
        if k and (k & 1 or co[i + 1] & 1):
            found = _values_list(
                x.__dict__["_method"] if isinstance(x, _METHOD_PLUGS) else x for x in found
            )
        methods = [
            type(x) is MethodType or type(x) is FunctionType or type(x) is _BarePredicate
            for x in found
        ]
        if all(methods):
            # a method of every element (``List(shapes).save``): a List of bound
            # methods, which a call refuses with the loop to write
            return _derived(_Methods(found, name), self)
        if any(methods):
            plugs = [k for k, x in enumerate(found) if isinstance(x, _METHOD_PLUGS)]
            if plugs:
                # only some elements have the Maya attr: neither plugs nor methods
                raise AttributeError(_mixed_methods_text(name, plugs, len(found)))
        return _derived(found, self)

    @statement
    def __setattr__(self, name: str, value: Any) -> None:
        """``nodes.tx = 5`` is sugar for ``nodes.tx << 5``.

        A ``_`` name is the list's own Python state when it is (``_parent_multi``,
        a name already stored on this instance, one ``List`` or ``_Methods``
        declares), else a broadcast inject when every element is a node or plug
        that has a Maya attr of that name (``nodes.__tag__ = 5``). A name only
        some elements have raises AttributeError naming the first that lacks it,
        or its ``already deleted!`` when that one was deleted or freed, in any
        order, and sets nothing. A name no element has raises AttributeError,
        as on a node (the '_' rule, user decision 2026-10-16: ``nodes._tga = 5``;
        an empty List has no element, so it raises too). A ``List`` subclass
        keeps private state under a ``_`` name by declaring it in its class body
        (``_extra = None``), as a node class does.
        """
        if name.startswith("_"):
            if name in _LIST_STATE or name in self.__dict__:
                object.__setattr__(self, name, value)
                return
            if self._epoch != _EPOCH[0]:
                _check(self)
            if (
                name in _LIST_STATE
                or name in self.__dict__
                or _class_attr(type(self), name) is not _MISSING
                or _class_attr(_Methods, name) is not _MISSING
            ):
                object.__setattr__(self, name, value)
                return
            plugs = _private_plugs(self, name)
            if plugs is None:
                # the first element lacks it: a later one that has it raises
                # (no partial broadcast); else Node's rule (`DGNode.__setattr__`,
                # its ``_`` branch, user decision 2026-10-16): a `_` name that
                # is no List state, no class member and no element's Maya attr
                # raises
                _refuse_partial(self, name)
                raise AttributeError(
                    f"{type(self).__name__}.{name}: a '_' name on a List is its "
                    f"class's Python state or every element's Maya attr, and no "
                    f"element has {name!r}: declare it in the class body "
                    f"({name} = None) to keep Python state"
                )
            plugs.__lshift__(value)
            return
        # Broadcast assignment => broadcast inject on each element's plug.
        self.__getattr__(name).__lshift__(value)

    def __getitem__(self, key: Any) -> Any:
        # Slice / int / list of int -- preserve normal list behaviour but
        # wrap in List where appropriate. An integer index is list's own and
        # never checks (user decision 6C: Maya's argument readers index); a
        # slice is a copy and a name a broadcast: rig uses, checked.
        if type(key) is int:
            return list.__getitem__(self, key)
        if self._epoch != _EPOCH[0] and not hasattr(key, "__index__"):
            _check(self)
        if isinstance(key, slice):
            return _values_list(super().__getitem__(key))
        if isinstance(key, str):
            return _values_list(
                getattr(x, key) if isinstance(x, (Plug, Node)) else x for x in self
            )
        if isinstance(key, (list, tuple)):
            # ``list.__getitem__`` explicitly: a zero-argument ``super()``
            # inside a generator expression loses its ``__class__`` cell and
            # raises ``TypeError: super(type, obj)`` instead of indexing.
            return _values_list([list.__getitem__(self, k) for k in key])
        return super().__getitem__(key)

    # -- inject broadcast -- #

    @statement
    def __lshift__(self, other: Any) -> Any:
        if self._epoch != _EPOCH[0]:
            _check(self)
        if _FUSE.alive and _fuse._has_fused(other):
            other = _fuse.materialized(other, into=self)   # rig.fuse(): fused values connect as plugs
        # Retired connection-query sentinel (the class itself on the right).
        if other is List:
            raise TypeError(
                "'<list> << List' has been replaced by '<list>.get_inputs()'. "
                "Use '<list> << List([...])' -- an INSTANCE -- to connect."
            )

        # Membership -- the whole list is the left-hand side (grouped per
        # node by the spec, validated before any element is written); sits
        # BEFORE the attribute-spec fan-out so a Components element is never
        # fanned out element by element.
        if _is_membership(other):
            return other._member().inject(self)

        # lock / unlock: the List's own verbs (every element checked first, the
        # plugs and the nodes in one undo step), not a fan-out per element
        if _is_attribute_spec(other):
            kargs = getattr(other, "kargs", None)
            if kargs is not None and kargs.keys() == {"lock"}:  # a dict, or a modifier's read-only mapping
                return self.lock() if kargs["lock"] else self.unlock()

        # Keys: one curve per plug (``List(ctrls).ry << AnimCurve([...])``), every
        # row planned first, then one undo step (``rig.animcurve``)
        if type(other) is _Keys:
            _anim_keys.inject_rows(_paired(list(self), other, "__lshift__"))
            return self

        # Spec broadcast -- apply the same spec to every element node. An
        # element that cannot take an attribute is a TypeError naming it,
        # raised before anything is applied; nothing is silently dropped.
        if _is_attribute_spec(other):
            for i, x in enumerate(self):
                if not isinstance(x, (Plug, Node)):
                    raise TypeError(
                        f"element [{i}] ({x!r}) is not a Plug or a Node and cannot "
                        f"take an attribute spec"
                    )
            # every element's checks first: a refused one (another kind of
            # attribute, a setting that cannot apply) leaves every other as it was
            if len(self) > 1:
                for x in self:
                    user_call(other._precheck, x)
            return _values_list(user_call(other.apply, x) for x in self)

        # v4.F.b: empty List from ``multi[:]`` slicing on an
        # unpopulated multi + a sequence source -> route the write
        # through the parent multi so we can auto-create indices to
        # match the source length. Without this fallback,
        # ``empty_multi[:] << values`` would raise (an empty List has no
        # element to pair: `_yield`'s IndexError).
        parent = getattr(self, "_parent_multi", None)
        if not list.__len__(self) and parent is not None:
            from rig._internal.types import _is_sequence

            if isinstance(other, List) or (
                _is_sequence(other) and not isinstance(other, str)
            ):
                parent << other
                return self

        # The broadcast (`_paired`): one value for every element, or one each
        # (``nodes.tx << [1, 2]`` on three nodes is a ValueError, and so is
        # ``nodes.tx << range(100)``), checked before any element is written.
        # A Components element dispatches too, so
        # ``List([cube.f[:2], cube.f[2:]]) << [Tag("a"), Tag("b")]``
        # pairs each selection with its own spec. Enum field names are read
        # for every row first, so a wrong one sets nothing.
        rows = _paired(list(self), other, "__lshift__")
        if isinstance(other, (list, tuple)) and any(_is_membership(o) for o in other):
            return self._membership_rows(rows)
        if isinstance(other, (list, tuple)) and any(type(o) is _Keys for o in other):
            # pairs of keys: every pair planned first (a row of another kind is a
            # TypeError: one '<<' per kind), then one undo step
            _anim_keys.inject_rows(rows)
            return self
        if _holds_text(other):
            rows = _enum_rows(rows)
        for s, o in rows:
            if isinstance(s, (Plug, Node)) or _is_components(s):
                s << o
        return self

    def _membership_rows(self, rows: list) -> "List":
        """``List([a, b]) << [red, blue]``: every pair's checks and plan first
        (a refused pair writes nothing, not even the pairs before it), then the
        pairs in order, in one undo step (``rig.membership``). Every right-hand
        side is a membership (a collection node, a token, a Tag)."""
        for i, (s, o) in enumerate(rows):
            if not _is_membership(o):
                raise TypeError(
                    f"a pair broadcast with membership takes a membership on every right-hand "
                    f"side; [{i}] is {o!r}: write one '<<' per kind"
                )
            if not (isinstance(s, (Plug, Node)) or _is_components(s)):
                raise TypeError(f"element [{i}] ({s!r}) is not a node, a plug or components")
            o._member()._prepare(s)
        with _undo_chunk("rig.membership"):
            for s, o in rows:
                s << o
        return self

    # -- introspect (numpy-aware `get()` + `>>` operator) -- #

    @statement
    def __rshift__(self, other: Any) -> Any:
        """Broadcast ``__rshift__`` across each element.

        - ``items >> None`` => :meth:`get` (numpy-aware stacked value).
        - ``items >> Tag("x")`` (membership: a tag, a layer, shader or
          shading engine node, a kind token) => query membership of the
          whole list at once (never an element-wise clone onto a membership
          node); the collection answers with a plain value.
        - ``items >> Node`` => clone each plug's spec onto the target,
          returning a :class:`List` of new :class:`Plug` instances.
        - Other RHS types delegate to each element's :meth:`Plug.__rshift__`,
          which raises :class:`TypeError` for unsupported pairings.

        A sequence ``other`` pairs with the elements as in the other List
        operators (`_paired`): as many as the List holds, or one for all of
        them; a List of one goes to every one (a fan-out).
        """
        if self._epoch != _EPOCH[0]:
            _check(self)
        # `>> None` short-circuit -- return numpy-aware stacked values.
        if other is None:
            return self.get()

        if _is_membership(other):
            return other._member().query(self)

        # Retired connection-query sentinel (the class itself on the right).
        if other is List:
            raise TypeError(
                "'<list> >> List' has been replaced by '<list>.get_outputs()'."
            )

        results = []
        for x, y in _paired(list(self), other, "__rshift__"):
            if isinstance(x, (Plug, Node)) or _is_components(x):
                results.append(x >> y)
            else:
                results.append(x)
        return _values_list(results)

    # -- connection queries -- #

    def _query_each(self, method: str) -> "List":
        if self._epoch != _EPOCH[0]:
            _check(self)
        out = _values_list()
        for x in self:
            if not isinstance(x, Plug):
                raise TypeError(
                    f"'{method}()' needs Plug elements; got "
                    f"{type(x).__name__} ({x!r}). Did you mean "
                    f"'<list>.<attr>.{method}()'?"
                )
            list.append(out, getattr(x, method)())
        return out

    # -- lock / unlock -- #

    def lock(self) -> "List":
        """Locks every element, nodes and plugs, and returns this List:
        ``lst.lock()`` is ``lst << lock``. All or nothing: every element is
        checked first (a refused one raises InjectionError and changes
        nothing, an element that is no node or plug a TypeError); the plugs
        are locked first, then the nodes in one ``lockNode`` (a locked node's
        plugs never lock), in one undo step (``rig.lock``). An element locked
        already is left as it is; nothing to change writes nothing and adds no
        undo step.

        Defined explicitly because methods do not broadcast through
        :meth:`__getattr__` (``is_locked()`` is a method of a node and of a plug:
        ``[x.is_locked() for x in lst]``)."""
        if self._epoch != _EPOCH[0]:
            _check(self)
        return _set_locks(self, True)

    def unlock(self) -> "List":
        """Unlocks every element and returns this List: ``lst.unlock()`` is
        ``lst << unlock``. The nodes first (one ``lockNode``), then the plugs;
        all or nothing, one undo step (``rig.unlock``), as :meth:`lock`."""
        if self._epoch != _EPOCH[0]:
            _check(self)
        return _set_locks(self, False)

    # -- set: Maya's setAttr over every plug -- #

    @_OfPlugs
    @statement
    def set(self, *args: Any, **kwargs: Any) -> None:
        """Sets every plug of this List as its own ``set`` does (`Attribute.set`:
        Maya's setAttr), in one undo step (``rig.set``). Defined for a List of
        plugs only (every element a plug; an empty List sets nothing); on any other
        List the name broadcasts as before (`_OfPlugs`).

        One value and no keyword pairs with the elements as ``<<`` pairs it
        (`_paired`): one number for all (``nodes.tx.set(5)``; on compounds
        ``nodes.t.set(5)`` sets every child), one value of the elements' shape for
        each (``nodes.t.set([0, 5, 0])``), or one value per element
        (``nodes.tx.set([1, 2])`` on two nodes); a length that fits none of them
        raises the ValueError ``<<`` raises, and an enum field name is read for
        every element, before anything is written. Several values, or any keyword,
        go to each element as they are (``nodes.t.set(1, 2, 3)``,
        ``nodes.label.set("x", type="string")``).

        All or nothing: before the first write, an element that Maya's setAttr
        would refuse, locked or connected (a plain connection, an expression), or
        a compound element with such a child, or a child under such a parent,
        raises RuntimeError naming it, with nothing changed (read from
        ``MPlug.isFreeToChange``, which answers as setAttr does). A driver Maya sets
        over (keys, a driven key, a constraint, a pairBlend, an anim layer, a mute)
        is kept, as ``plug.set`` keeps it. An error Maya raises for a value
        (a string into a number, a value past a hard limit) comes from the element
        it is met at; the elements set before it are in the same undo step. A
        call with no value (flags only: ``nodes.tx.set(lock=True)``) checks
        nothing. Returns None, as ``plug.set`` does."""
        if self._epoch != _EPOCH[0]:
            _check(self)
        items = list(list.__iter__(self))
        if len(args) == 1 and not kwargs:
            value = args[0]
            rows  = _paired(items, value, "__lshift__")
            if _holds_text(value):
                rows = _enum_rows(rows)
            rows = [(x, (v,)) for x, v in rows]
        else:
            rows = [(x, args) for x in items]
        if args:
            for i, (x, _values) in enumerate(rows):
                _ensure_owner_alive(x)
                why = _set_refusal(x)
                if why:
                    raise RuntimeError(f"List(...).set(...): element [{i}] {why}; nothing was changed")
        with _undo_chunk("rig.set") if len(rows) > 1 else contextlib.nullcontext():
            for x, values in rows:
                type(x)._raw_set(x, *values, **kwargs)

    def get_inputs(self) -> "List":
        """N-aligned incoming connections -- one ``List`` per element.

        Defined explicitly because methods do not broadcast through
        :meth:`__getattr__`; only attribute access does.
        """
        return self._query_each("get_inputs")

    def get_outputs(self) -> "List":
        """N-aligned outgoing connections -- one ``List`` per element."""
        return self._query_each("get_outputs")

    # -- value snapshot -- #

    def get(self) -> Any:
        """Vectorised, numpy-aware ``cmds.getAttr`` -- same shape as ``self >> None``.

        Per-element values follow each element's ``>> None`` semantic:

        - :class:`Plug` => :meth:`Plug.get` (numpy-shaped value).
        - a node => the node itself (``node >> None``).
        - Plain numbers / ``None`` / strings => passthrough.

        The per-element results are then stacked into one homogeneous
        ``np.ndarray`` when shapes line up. Falls back to a plain
        Python ``list`` for heterogeneous content (mixed scalars +
        nodes, mixed shapes, ``str``/``None`` entries).

        Useful for snapshot-copy idioms where ``<<`` would otherwise
        build a live connection::

            target.t << source.t           # live cmds.connectAttr
            target.t << source.t.get()     # one-shot value snapshot
        """
        # List is included so NESTED results (``get_outputs()`` and
        # friends) actually resolve to values. Without it a nested slot is
        # neither Plug nor Node, so it passes through unconverted -- and
        # because Plug subclasses str, a rectangular nesting would then stack
        # into an array of plug NAME STRINGS rather than raising.
        if self._epoch != _EPOCH[0]:
            _check(self)
        per_element = [
            x >> None if isinstance(x, (Plug, Node, List)) else x for x in list.__iter__(self)
        ]
        return _stack_values(per_element)

    # -- arithmetic broadcast -- #

    def __add__(self, other: Any) -> "List":
        return _values_list(s + o for s, o in _operand_rows("__add__", self, other))

    def __radd__(self, other: Any) -> "List":
        return _values_list(o + s for s, o in _operand_rows("__radd__", self, other))

    def __sub__(self, other: Any) -> "List":
        return _values_list(s - o for s, o in _operand_rows("__sub__", self, other))

    def __rsub__(self, other: Any) -> "List":
        return _values_list(o - s for s, o in _operand_rows("__rsub__", self, other))

    def __mul__(self, other: Any) -> "List":
        return _values_list(s * o for s, o in _operand_rows("__mul__", self, other))

    def __rmul__(self, other: Any) -> "List":
        return _values_list(o * s for s, o in _operand_rows("__rmul__", self, other))

    def __truediv__(self, other: Any) -> "List":
        return _values_list(s / o for s, o in _operand_rows("__truediv__", self, other))

    def __rtruediv__(self, other: Any) -> "List":
        return _values_list(o / s for s, o in _operand_rows("__rtruediv__", self, other))

    def __pow__(self, other: Any) -> "List":
        return _values_list(s**o for s, o in _operand_rows("__pow__", self, other))

    def __rpow__(self, other: Any) -> "List":
        return _values_list(o**s for s, o in _operand_rows("__rpow__", self, other))

    def __floordiv__(self, other: Any) -> "List":
        return _values_list(s // o for s, o in _operand_rows("__floordiv__", self, other))

    def __rfloordiv__(self, other: Any) -> "List":
        return _values_list(o // s for s, o in _operand_rows("__rfloordiv__", self, other))

    def __mod__(self, other: Any) -> "List":
        return _values_list(s % o for s, o in _operand_rows("__mod__", self, other))

    def __rmod__(self, other: Any) -> "List":
        return _values_list(o % s for s, o in _operand_rows("__rmod__", self, other))

    def __and__(self, other: Any) -> "List":
        return _values_list(s & o for s, o in _operand_rows("__and__", self, other))

    def __rand__(self, other: Any) -> "List":
        return _values_list(o & s for s, o in _operand_rows("__rand__", self, other))

    def __or__(self, other: Any) -> "List":
        return _values_list(s | o for s, o in _operand_rows("__or__", self, other))

    def __ror__(self, other: Any) -> "List":
        return _values_list(o | s for s, o in _operand_rows("__ror__", self, other))

    def __xor__(self, other: Any) -> "List":
        return _values_list(s ^ o for s, o in _operand_rows("__xor__", self, other))

    def __rxor__(self, other: Any) -> "List":
        return _values_list(o ^ s for s, o in _operand_rows("__rxor__", self, other))

    @_guarded
    def __neg__(self) -> "List":
        return _values_list(-x for x in list.__iter__(self))

    @_guarded
    def __invert__(self) -> "List":
        return _values_list(~x for x in list.__iter__(self))

    # -- comparison broadcast -- #

    def __eq__(self, other: Any) -> "List":
        return _tests_list(s == o for s, o in _operand_rows("__eq__", self, other))

    def __ne__(self, other: Any) -> "List":
        return _tests_list(s != o for s, o in _operand_rows("__ne__", self, other))

    def __ge__(self, other: Any) -> "List":
        return _tests_list(s >= o for s, o in _operand_rows("__ge__", self, other))

    def __le__(self, other: Any) -> "List":
        return _tests_list(s <= o for s, o in _operand_rows("__le__", self, other))

    def __gt__(self, other: Any) -> "List":
        return _tests_list(s > o for s, o in _operand_rows("__gt__", self, other))

    def __lt__(self, other: Any) -> "List":
        return _tests_list(s < o for s, o in _operand_rows("__lt__", self, other))

    # -- list protocol (must not route through __eq__) -- #

    def __contains__(self, other: Any) -> bool:
        """True if an element is `other`; builds no node (``list``'s own test
        is ``==``, which builds a condition network for a plug).

        Two plugs match when they are one Maya plug (see ``_same_plug``): the
        same node, attribute and logical indices, through any instance path.
        A plain str (not a Plug) given for a plug is read as the Maya plug it
        names (decision S3 Q4): ``"a.tx"``, ``"a.translateX"``, an alias,
        another instance path (``"|T1|S.v"`` finds ``Node("|T2|S").v``), a
        namespaced name and a component name (``"np.cv[1][2]"`` finds its
        ``controlPoints`` element) all find it. A str that names no single plug
        matches no plug element: no such node or attribute, a node's name, a
        pattern or a range, a name more than one object has, a node deleted to
        the undo queue (see ``_plug_named``). The str is resolved once per call,
        when the first plug element is reached. A node element matches a str
        that names it, as ``Node(text) == element`` would (``"|a"`` and ``"a"``
        find ``Node("a")``; another instance path is another DAG node object),
        and any other element as ``list`` does. A plug element of a deleted or
        freed node raises ``already deleted!``, as its name does. The probe is
        read once per call too (its name, its plug identity), at the first
        element; an element that is the probe object matches at once.

        ``index``, ``count`` and ``remove`` match elements the same way.
        """
        if self._epoch != _EPOCH[0]:
            _check(self)
        match = _matcher(other)
        return any(match(x) for x in list.__iter__(self))

    def index(self, value: Any, start: int = 0, stop: Optional[int] = None) -> int:
        if self._epoch != _EPOCH[0]:
            _check(self)
        items  = list(list.__iter__(self))
        length = len(items)
        if stop is None:
            stop = length
        if start < 0:
            start = max(length + start, 0)
        if stop < 0:
            stop = max(length + stop, 0)
        match = _matcher(value)
        for i in range(start, min(stop, length)):
            if match(items[i]):
                return i
        raise ValueError(f"{value!r} is not in List")

    @_guarded
    def count(self, value: Any) -> int:
        match = _matcher(value)
        return sum(1 for x in list.__iter__(self) if match(x))

    def remove(self, value: Any) -> None:
        list.__delitem__(self, self.index(value))

    # -- hashable (so List works in sets / dict keys) -- #

    @_guarded
    def __hash__(self) -> int:
        try:
            return hash(tuple(hash(x) for x in self))
        except TypeError:
            return id(self)


# each broadcast operator is one journal statement
def _plug_operands(method: Callable[..., Any], dunder: str) -> Callable[..., Any]:
    """`method` (a List operator) fused row by row in a ``rig.fuse()`` block (every row
    in the block's node, `fuse.list_operator`), or with a fused operand a plug"""

    @functools.wraps(method)
    def operator_method(self: "List", *other: Any) -> Any:
        if _FUSE.on and not _journal._S.open:
            if other and isinstance(other[0], _fuse._ITERATOR):
                other = (list(other[0]),)   # read once: rig's operator reads it into a list too
            fused = _fuse.list_operator(dunder, self, other)
            if fused is not NotImplemented:
                return fused
        if _FUSE.alive and other and _fuse._has_fused(other[0]):
            other = (_fuse.materialized(other[0]),)
        return method(self, *other)

    return operator_method


for _operator in (
    "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__",
    "__truediv__", "__rtruediv__", "__pow__", "__rpow__", "__floordiv__",
    "__rfloordiv__", "__mod__", "__rmod__", "__and__", "__rand__", "__or__",
    "__ror__", "__xor__", "__rxor__", "__neg__", "__invert__",
    "__eq__", "__ne__", "__ge__", "__le__", "__gt__", "__lt__",
):
    setattr(List, _operator, _plug_operands(statement(List.__dict__[_operator]), _operator))
del _operator


def _set_locks(items: "List", state: bool) -> "List":
    """`List.lock` (``state`` True) / `List.unlock`: every check first, then the
    edits (lock: the plugs, then the nodes in one ``lockNode``; unlock: the
    nodes, then the plugs), in one undo step when there is more than one
    command. An element already in that state, and a node or plug met again,
    is left out. Returns ``items``."""
    from rig._internal.journal import cmds_edit
    from rig.nodetypes._base import _injection_error, _node_lock_refusal, _plug_lock_refusal

    nodes:      list = []
    plugs:      list = []
    seen_nodes: set = set()
    seen_plugs: dict = {}
    for i, x in enumerate(items):
        if isinstance(x, Attribute) and not _is_components(x):
            _ensure_owner_alive(x)
            if x._mplug.isLocked == state:
                continue
            same = seen_plugs.setdefault(hash(x), [])
            if any(_same_plug(x, other) for other in same):
                continue
            same.append(x)
            plugs.append(x)
        elif isinstance(x, Node):
            fn = type(x)._raw_get_fn_set(x)
            if fn.isLocked == state:
                continue
            uuid = str(fn.uuid())
            if uuid not in seen_nodes:
                seen_nodes.add(uuid)
                nodes.append((x, fn))
        else:
            raise TypeError(f"element [{i}] ({x!r}) is not a node or a plug: it has no lock")

    # the checks, in the order of the edits
    for x, fn in nodes:
        why = _node_lock_refusal(fn, _name_of(x), state)
        if why:
            raise _injection_error(why)
    for x in plugs:
        owner = OpenMaya.MFnDependencyNode(x._mplug.node())
        # a plug of a node this List unlocks first: only a parent's lock refuses it
        first = not state and owner.isLocked and str(owner.uuid()) in seen_nodes
        why   = _plug_lock_refusal(x, state, node=not first)
        if why:
            raise _injection_error(why)

    commands = (1 if nodes else 0) + len(plugs)
    if commands == 0:
        return items
    with _undo_chunk("rig.lock" if state else "rig.unlock") if commands > 1 else contextlib.nullcontext():
        if not state and nodes:
            cmds_edit.lockNode([_name_of(x) for x, _ in nodes], lock=False)
        for x in plugs:
            cmds_edit.setAttr(_name_of(x), lock=state)
        if state and nodes:
            cmds_edit.lockNode([_name_of(x) for x, _ in nodes], lock=True)
    return items


# `MPlug.isFreeToChange`'s answers (`_set_refusal`)
_FREE_TO_CHANGE     = OpenMaya.MPlug.kFreeToChange
_NOT_FREE_TO_CHANGE = OpenMaya.MPlug.kNotFreeToChange


def _set_refusal(x: Attribute) -> Optional[str]:
    """Why Maya's setAttr would refuse a value for the plug `x`, as `List.set`'s
    refusal words it (``"a.translateX is locked or connected ..."``), or None.

    Read from ``MPlug.isFreeToChange()`` (parents and children checked), which
    answers as setAttr does (measured in Maya 2025): free over keys, a driven key,
    a constraint, a pairBlend, an anim layer and a mute, and for a child with keys of
    its own under a compound connected whole; not free for a plug that is locked,
    fed by a plain connection or an expression, or under a parent that is locked or
    connected; ``kChildrenNotFreeToChange`` for a compound with such a child."""
    mplug = x._mplug
    state = mplug.isFreeToChange()
    if state == _FREE_TO_CHANGE:
        return None
    what = "is locked or connected and cannot be modified"
    if state != _NOT_FREE_TO_CHANGE:
        child = _refused_child(x)
        if child is not None:
            return f"{x} has a child, {child}, that {what}"
        return f"{x} has a child that {what}"
    if mplug.isFreeToChange(False, False) == _FREE_TO_CHANGE:
        # free on its own: a parent refuses it
        parent = x.get_parent()
        while parent is not None:
            if parent._mplug.isFreeToChange(False, False) != _FREE_TO_CHANGE:
                return f"{x} is a child of {parent}, which {what}"
            parent = parent.get_parent()
    return f"{x} {what}"


def _refused_child(x: Attribute) -> Optional[Attribute]:
    """The first child of the compound plug `x`, at any depth, that is not free to
    change (`_set_refusal`), or None."""
    for i in range(x._mplug.numChildren()):
        child = type(x)._raw_child(x, i)
        state = child._mplug.isFreeToChange(False, True)
        if state == _NOT_FREE_TO_CHANGE:
            return child
        if state != _FREE_TO_CHANGE:
            return _refused_child(child) or child
    return None


# the List's own Python state (``_Methods`` keeps its method name): never a
# Maya attr, whatever its elements have
_LIST_STATE = frozenset(("_parent_multi", "_method", "_epoch"))


def _private_plugs(items: "List", name: str) -> Optional["List"]:
    """``items.<name>`` for a ``_`` name (``nodes.__tag__``): the List of each
    element's Maya attr of that name, or None (the caller's AttributeError, or,
    for an assignment, `_refuse_partial` then the '_' rule's raise) when the list is
    empty or its first element is no node or plug with such an attr (see
    `_private_plug`). A Python probe (``__deepcopy__``, ``__array__``) costs
    one lookup, on the first element.

    Once an element has it, every other must: a later element without it
    raises AttributeError naming it, and one deleted or freed raises its
    ``already deleted!``, before anything is read or set (no partial
    broadcast)."""
    found = []
    for x in list.__iter__(items):
        plug = _private_plug(x, name)
        if plug is not None:
            found.append(plug)
            continue
        if not found:
            return None
        _raise_partial(x, len(found), name, 0)
    return _values_list(found) if found else None


def _refuse_partial(items: "List", name: str) -> None:
    """For an assignment `_private_plugs` found no broadcast for (its first
    element lacks `name`): raise as `_private_plugs` does for a later element
    when any element has `name`, naming the first element, which lacks it (its
    ``already deleted!`` when deleted or freed), and return when none has it
    (the caller raises: Node's '_' rule). So ``List([d, a]).__tag__ = 5``
    raises as ``List([a, d]).__tag__ = 5`` does, whatever the order. Every
    element is read: an assignment is no Python probe."""
    for i, x in enumerate(list.__iter__(items)):
        if i and _private_plug(x, name) is not None:
            _raise_partial(list.__getitem__(items, 0), 0, name, i)


def _raise_partial(x: Any, index: int, name: str, has: int) -> None:
    """Raise for element `index` (`x`), which lacks the ``_`` name `name`
    element `has` has: its ``already deleted!`` when it is a node or plug that
    was deleted or freed, else AttributeError naming it."""
    if isinstance(x, Plug):
        _ensure_node_valid(x)
    elif isinstance(x, Node):
        ensure = getattr(type(x), "_check_valid", None)
        if ensure is not None:
            ensure(x)
    raise AttributeError(
        f"List element [{index}] ({x!r}) has no attribute {name!r}, which "
        f"element [{has}] has: a '_' name broadcasts only when every element has it "
        f"(nothing was read or set)"
    )


def _private_plug(x: Any, name: str) -> Any:
    """Element `x`'s Maya attr of the ``_`` name `name`, as `x` resolves it on
    its own, or None: a node through `DGNode.__getattr__` (a Maya attr of the
    live node), a plug through `Plug.__getattr__` (a compound child, else a
    Maya attr of its node), never through their Python members. Anything else
    is None.

    A plug is read from its handles first, which is safe on a node deleted or
    freed (None then: `Plug.__getattr__` would raise ``already deleted!`` for
    a node deleted to the undo queue, where a probe expects AttributeError).
    Then the ``hasAttribute`` of the node (of a plug's node) must answer True
    before the lookup: a compound child, of a multi too, is an attr of the
    node, and every node class resolves a ``_`` name only through that check
    (`DGNode.__getattr__`, which `Container.__getattr__` defers to), so a probe
    costs one ``hasAttribute``, with no raise, no child-name table, no node
    cast."""
    if isinstance(x, Plug):
        d      = x.__dict__
        handle = d.get("_handle")
        if handle is not None:
            if not handle.isValid():
                return None
            attrh = d.get("_attrh")
            if attrh is not None and not attrh.isAlive():
                return None
            # the owner's fn set when the plug shares its handle (it is the
            # plug's node), else one of the node the handle holds
            node = d.get("_node")
            fn   = None
            if node is not None:
                nd = node.__dict__
                if nd.get("_objhandle") is handle:
                    fn = nd.get("_fn_set")
            if fn is None:
                fn = OpenMaya.MFnDependencyNode(handle.object())
            if not fn.hasAttribute(name):
                return None
        else:
            attrh = d.get("_attrh")
            if attrh is not None and not attrh.isAlive():
                return None
    elif isinstance(x, Node):
        # `DGNode.__getattr__`'s own ``_`` check, without its raise
        d  = x.__dict__
        fn = d.get("_fn_set")
        if fn is None or not _handle_valid(d) or not fn.hasAttribute(name):
            return None
    else:
        return None
    try:
        return type(x).__getattr__(x, name)
    except AttributeError:
        return None


# the method plugs a broadcast can gather (`List.__getattr__`)
_METHOD_PLUGS = (_MethodPlug, _MethodAttribute)


def _mixed_methods_text(name: str, plugs: list, count: int) -> str:
    """The refusal of ``List(items).<name>`` where elements `plugs` (indices) have
    a Maya attr `name` (their plugs) and the others do not (their methods)."""
    others = [k for k in range(count) if k not in plugs]
    def spell(ids: list) -> str:
        return ", ".join(f"[{k}]" for k in ids)
    return (
        f"List(...).{name}: {name} is a method of each element, and a method does not "
        f"broadcast over a List (plugs and values do); element(s) {spell(plugs)} have a "
        f"Maya attr {name!r} (their plugs), {spell(others)} do not (their methods): "
        f"give every element the attr for the plugs, or call the method on each one: "
        f"[x.{name}(...) for x in items]"
    )


class _Methods(List):
    """``List(items).<method>``: the bound method of each element. A method of the
    elements does not broadcast over a List (only plugs and values do; the List's
    own methods, ``get``, ``set`` on plugs, ``lock`` ..., are not read here): calling
    it raises a TypeError that names the loop. Iterating it, or indexing it, gives
    the methods."""

    def __init__(self, items: Iterable[Any], name: str) -> None:
        # the bound methods are kept as they are (`_values_list`), never cast
        object.__setattr__(self, "_parent_multi", None)
        if items is not None:
            _fill_values(self, items)
        object.__setattr__(self, "_method", name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._epoch != _EPOCH[0]:
            _check(self)
        name = self._method
        raise TypeError(
            f"List(...).{name}(...): {name} is a method of each element, and a method does "
            f"not broadcast over a List (plugs and values do); call it on each one: "
            f"[x.{name}(...) for x in items]"
        )

    def __bool__(self) -> bool:
        # a predicate of each element named without brackets (``if
        # List(plugs).is_locked:``) has no truth value, as an element's has none
        # (`_BarePredicate`); any other method List is a non-empty list
        if self._epoch != _EPOCH[0]:
            _check(self)
        name = self._method
        if _is_predicate_name(name):
            raise TypeError(
                f"List(...).{name} is a method of each element: call it on each one "
                f"([x.{name}() for x in items], all(...) / any(...) for one answer)"
            )
        return list.__len__(self) > 0


def _lift_or_pass(obj: Any) -> Any:
    """Convert a string into a Plug/Node; pass other types through."""
    if isinstance(obj, (Plug, Node, numbers.Real)) or obj is None:
        return obj
    if isinstance(obj, str):
        if "." in obj:
            return Plug(obj)
        return Node(obj)
    return obj


def _values_list(items: Optional[Iterable[Any]] = None, parent_multi: Any = None) -> "List":
    """[Internal] A List rig builds from what it computed: a broadcast
    (``nodes.tx``, ``nodes.t``), an operator's results, a slice, a
    ``multi[:]`` (with `parent_multi`), a vectorized call's or a command's
    results. Its elements are kept as they come (`_fill_values`: a str is
    still read as a name), never refused by `_user_items`' rule: a value
    (a vector tuple, a matrix, a bound method) stays a value."""
    out = list.__new__(List)
    object.__setattr__(out, "_parent_multi", parent_multi)
    if items is not None:  # (an array has no truth value)
        _fill_values(out, items)
    return out


def _rebuild(cls: type, items: list, state: dict) -> "List":
    """[Internal] `List.__reduce_ex__`'s rebuild (a copy, a deepcopy, an
    unpickle): a `cls` holding `items` as they are, with `state`."""
    out = list.__new__(cls)
    for name, value in state.items():
        object.__setattr__(out, name, value)
    list.extend(out, items)
    return out


def _fill_values(out: "List", items: Iterable[Any]) -> None:
    """Fill `out` with `items` as a List always did before the casting rule:
    numbers, None, plugs and nodes as they are, a component range str
    flattened with ``cmds.ls``, any other str lifted to its plug or node, and
    anything else kept."""
    append = list.append.__get__(out)  # list's own append: no cast
    for x in items:
        if isinstance(x, numbers.Real) or x is None:
            append(x)
        elif isinstance(x, (Plug, Node)):
            append(x)
        elif isinstance(x, str) and "." in x and ":" in x.split(".")[-1]:
            # Component / range selector (e.g. ``pCube1.vtx[0:5]``)
            # -- flatten via cmds.ls.
            for resolved in cmds.ls(x, fl=True) or []:
                append(_lift_or_pass(resolved))
        else:
            append(_lift_or_pass(x))


# the elements a List takes as they are: the rig objects every List holds and
# numbers (the numpy ones too: np.int32 is no int on Windows); `_user_items`
# checks the rest. `_PLAIN` is the exact types of the common ones, one set
# lookup (an isinstance miss costs a ``__class__`` read, and one on Node an
# ``__instancecheck__`` call: its class has a metaclass).
_PLAIN = frozenset((
    float, int, bool, type(None), np.float64, np.float32, np.int64, np.int32, np.bool_,
))
_KEPT = (Plug, Node, List, np.integer, np.floating, np.bool_, float, int)

# the containers a value comes in (a vector, a matrix, an operand row)
_SEQUENCES = (tuple, list, np.ndarray)

# the OpenMaya objects Node() / Plug() take
_API_NODES = (OpenMaya.MObject, OpenMaya.MDagPath)

# the OpenMaya values a plug takes or rig's API reads (a vector, a point, a
# matrix, a rotation, a colour, their arrays): kept as values, as a tuple is
_API_VALUES = tuple(
    getattr(OpenMaya, name) for name in (
        "MVector", "MFloatVector", "MPoint", "MFloatPoint", "MMatrix", "MFloatMatrix",
        "MTransformationMatrix", "MEulerRotation", "MQuaternion", "MColor", "MAngle",
        "MDistance", "MTime", "MBoundingBox",
        "MDoubleArray", "MFloatArray", "MIntArray", "MInt64Array", "MUintArray",
        "MUint64Array", "MPointArray", "MFloatPointArray", "MVectorArray",
        "MFloatVectorArray", "MMatrixArray", "MColorArray", "MTimeArray",
    ) if hasattr(OpenMaya, name)
)

# the leaves of a value (`_value`): a number, a plug (an operand row such as
# ``(c.tx, 1, 2)``), an OpenMaya value
_LEAVES = (numbers.Real, np.bool_, Plug) + _API_VALUES


def _user_items(items: Iterable[Any], start: Any) -> list:
    """The elements `items` gives a List (``List(items)``, ``append``,
    ``extend``, ``insert``, ``+=``, item and slice assignment), every one
    checked before any is added. `start` is the index the first one takes,
    named by an error.

    * a fused value (`rig.fuse`): its plug (the values of one call in one node);

    * a List: its elements as they are (a List holds what it was given or
      what rig computed);
    * a number (``numbers.Real``, bool, a numpy scalar), ``None``, a rig
      object (a node, a plug, components, a List, a membership token, an
      attribute spec, AnimCurve keys), an OpenMaya value (``MVector``,
      ``MMatrix`` ...): as it is;
    * a value, a tuple, list or array of numbers, plugs and OpenMaya values
      (nested too: a matrix; an operand row ``(c.tx, 1, 2)``): as it is;
    * a str: the plug (``"a.tx"``) or node it names, a component range
      (``"pCube1.vtx[0:5]"``) its elements; a name that names nothing raises
      as ``Node(name)`` / ``Plug(name)`` do, a range that names nothing is a
      TypeError;
    * an OpenMaya ``MPlug``: its Plug; an ``MObject`` / ``MDagPath``: its node;
    * any other object: the node of its ``uuid`` if it has one that names one
      node (cgmath data: a ``TransformData``), else what its ``str`` names,
      read as a str is (``str(TransformData)`` is its node's name).

    Anything else is a TypeError naming its index, its type and its str: a
    sequence holding anything else (a nested List is
    ``List([List([...]), ...])``), a set or a dict, a class or a function, an
    object whose ``str`` names no node or plug."""
    if _FUSE.alive and type(items) in (list, tuple) and _fuse._has_fused(items):
        items = _fuse.materialized(items)    # rig.fuse(): the plugs, in one node
    if isinstance(items, List):
        # its elements as they are; giving it is a use (a copy, user decision 2A)
        if items._epoch != _EPOCH[0]:
            _check(items)
        return list(list.__iter__(items))
    out    = []
    append = out.append
    for i, x in enumerate(items):
        if type(x) in _PLAIN or isinstance(x, _KEPT):
            append(x)
        elif isinstance(x, str):
            if "." in x and ":" in x.split(".")[-1]:
                # Component / range selector (e.g. ``pCube1.vtx[0:5]``)
                # -- flatten via cmds.ls.
                found = cmds.ls(x, fl=True)
                if not found:
                    raise _element_error(x, _index(start, i), "it names nothing")
                for resolved in found:
                    append(_lift_or_pass(resolved))
            else:
                append(_lift_or_pass(x))
        elif isinstance(x, _SEQUENCES):
            if not _value(x):
                raise _element_error(x, _index(start, i), "a sequence holds numbers and plugs "
                                     "only (a nested List is List([List([...]), ...]))")
            append(x)
        elif (
            isinstance(x, (numbers.Real, _API_VALUES))
            or _is_components(x)
            or _is_membership(x)
            or _is_attribute_spec(x)
            or type(x) is _Keys
        ):
            append(x)
        else:
            out.extend(_cast_other(x, _index(start, i)))
    return out


def _index(start: Any, i: int) -> Any:
    """The index an error names: `start` plus `i` (`start` as given, for a
    one-element call such as ``insert(-1, x)``)."""
    return start + i if i else start


def _value(value: Any) -> bool:
    """True for a value a List keeps: an array of numbers or bools, a tuple
    or list of numbers, plugs and OpenMaya values (nested too: a matrix, an
    operand row ``(c.tx, 1, 2)``)."""
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "biuf"
    for v in value:
        if type(v) is float or type(v) is int or isinstance(v, _LEAVES):
            continue
        if isinstance(v, _SEQUENCES) and not isinstance(v, List) and _value(v):
            continue
        return False
    return True


def _cast_other(x: Any, index: Any) -> list:
    """The elements an object that is no number, rig object or str gives a
    List (`_user_items`): an OpenMaya plug or node object through ``Plug()`` /
    ``Node()``; else the node of its ``uuid`` when that names one node (cgmath
    data: the node it was serialized from, renamed or not, whatever else has
    its name); else what its ``str`` names, read as a str is. A TypeError
    names it when nothing resolves."""
    if isinstance(x, OpenMaya.MPlug):
        if x.isNull:
            raise _element_error(x, index, "a null MPlug", "MPlug()")
        try:
            return [Plug(x)]
        except Exception as e:
            raise _element_error(x, index, _first_line(e)) from e
    if isinstance(x, _API_NODES):
        try:
            return [Node(x)]
        except Exception as e:
            raise _element_error(x, index, _first_line(e)) from e
    if isinstance(x, (set, frozenset, dict, type)) or callable(x):
        raise _element_error(x, index, "it has no node or plug")
    node = _node_of_uuid(x)
    if node is not None:
        return [node]
    try:
        text = str(x)
    except Exception as e:
        raise _element_error(x, index, f"its str raised {type(e).__name__}") from e
    try:
        if "." in text and ":" in text.split(".")[-1]:
            found = [_lift_or_pass(r) for r in cmds.ls(text, fl=True) or []]
        else:
            found = [_lift_or_pass(text)]
    except AmbiguousNodeError as e:
        # (a name more than one node has: the error names them)
        raise _element_error(x, index, _first_line(e), text) from e
    except Exception as e:
        raise _element_error(x, index, "its str names no node or plug", text) from e
    if not found:
        raise _element_error(x, index, "its str names no node or plug", text)
    return found


def _node_of_uuid(x: Any) -> Any:
    """The node of `x`'s ``uuid`` attribute (cgmath data carry the uuid of the
    node they were serialized from) when it is a uuid exactly one node of the
    scene has; else None (no uuid, or data from another scene: the name
    decides)."""
    try:
        uuid = getattr(x, "uuid", None)
    except Exception:
        return None
    if type(uuid) is not str or not _is_uuid(uuid):
        return None
    found = cmds.ls(uuid, long=True)
    if not found or len(found) != 1:
        return None
    return Node(found[0])


def _first_line(error: Exception) -> str:
    return (str(error).strip().splitlines() or [type(error).__name__])[0]


def _element_error(x: Any, index: Any, why: str, text: Optional[str] = None) -> TypeError:
    """The TypeError of an element a List does not take (`_user_items`)."""
    if text is None:
        try:
            text = str(x)
        except Exception:
            text = object.__repr__(x)
    if len(text) > 80:
        text = text[:77] + "..."
    return TypeError(
        f"List element [{index}] ({type(x).__name__} {text!r}) is no node or plug ({why}): "
        f"a List holds numbers and rig nodes / plugs, and casts a name (or an object whose "
        f"str is one) to its node or plug; nothing was added"
    )


def _matcher(probe: Any) -> Callable[[Any], bool]:
    """The test `List.__contains__`, `index` and `count` run on each element for
    `probe`: `_NamedPlug` for a plain str (not an Attribute), `_SamePlug` for a
    plug, `_SameNode` for a node (each reads the probe once per call), else
    `_same_entity`."""
    if isinstance(probe, str):
        if isinstance(probe, Attribute):
            return _SamePlug(probe)
        return _NamedPlug(probe)
    if isinstance(probe, Node):
        return _SameNode(probe)
    return functools.partial(_same_entity, probe=probe)


class _SamePlug:
    """The element test of a plug probe, `_same_entity`'s rule with the probe
    read once, at the first element: named (a deleted or freed probe raises, as
    its name does), its node and plug identity kept. An element that is the
    probe matches; another plug element is named (a deleted one raises) and
    matches when it is the same Maya plug (see `_same_plug`); any other element
    compares by name."""

    __slots__ = ("probe", "name", "mnode", "identity")

    def __init__(self, probe: Attribute) -> None:
        self.probe = probe
        self.name  = None

    def __call__(self, item: Any) -> bool:
        probe = self.probe
        if self.name is None:
            self.name     = _name_of(probe)
            self.mnode    = probe.__dict__["_mplug"].node()
            self.identity = _plug_identity_name(probe)
        if item is probe:
            return True
        if isinstance(item, Attribute):
            _name_of(item)
            return item.__dict__["_mplug"].node() == self.mnode and (
                _plug_identity_name(item) == self.identity
            )
        if isinstance(item, List):
            return False
        return _name_of(item) == self.name


class _SameNode:
    """The element test of a node probe, `_same_entity`'s rule with the probe's
    name read once, at the first element (a deleted or freed probe raises, as
    its name does): an element that is the probe matches, any other compares
    by name (a deleted element raises)."""

    __slots__ = ("probe", "name")

    def __init__(self, probe: Any) -> None:
        self.probe = probe
        self.name  = None

    def __call__(self, item: Any) -> bool:
        if self.name is None:
            self.name = _name_of(self.probe)
        if item is self.probe:
            return True
        if isinstance(item, List):
            return False
        return _name_of(item) == self.name


def _plug_named(text: str) -> Optional[Plug]:
    """The Plug of the one Maya plug `text` names, read as ``Plug(text)`` reads
    it (a component name is its ``controlPoints`` / ``uvpt`` element), or None
    when `text` names no single plug: no such node or attribute, a node's name,
    a pattern or a range (``"t*.tx"``, ``"box.vtx[0:3]"``), a name more than one
    object has (``"X.tx"`` for ``|P1|X`` and ``|P2|X``), a name read against the
    selection (``".tx"``), a node deleted to the undo queue, or anything else
    Maya refuses. Builds no node."""
    if not text or text[0] == "." or "*" in text or "?" in text:
        return None
    try:
        selection = OpenMaya.MSelectionList()
        selection.add(text)
        if selection.length() != 1:
            return None
        try:
            component = selection.getComponent(0)[1]
        except (RuntimeError, TypeError):
            component = None  # a plug, or a DG node
        if (
            component is not None
            and not component.isNull()
            and OpenMaya.MFnComponent(component).elementCount != 1
        ):
            return None
        return Plug(text)
    except Exception:
        return None


class _NamedPlug:
    """The element test of a plain str probe (see `List.__contains__`): a plug
    element matches when it is the Maya plug the str names (`_same_plug`),
    which is resolved once, when the first plug element is reached; a str
    that names none matches no plug element. A node element matches when the
    str is its name, or names it (`_node_named`, resolved once, when the first
    node element the str is not the name of is reached). Any other element is
    compared by `_same_entity`."""

    __slots__ = ("text", "plug", "pending", "node_name", "node_pending")

    def __init__(self, text: str) -> None:
        self.text         = text
        self.plug         = None
        self.pending      = True
        self.node_name    = None
        self.node_pending = True

    def __call__(self, item: Any) -> bool:
        if isinstance(item, Node):
            # its name raises for a deleted or freed node
            name = _name_of(item)
            if name == self.text:
                return True
            if self.node_pending:
                self.node_pending = False
                self.node_name    = _node_named(self.text)
            return name == self.node_name
        if not isinstance(item, Attribute):
            return _same_entity(item, self.text)
        if self.pending:
            self.pending = False
            self.plug    = _plug_named(self.text)
        if self.plug is None:
            # a deleted or freed element raises, as its name does (and as
            # `_same_plug` names both)
            _name_of(item)
            return False
        return _same_plug(item, self.plug)


def _node_named(text: str) -> Optional[str]:
    """The name (``str(node)``) of the one node `text` names (``"|a"``,
    ``"ns:a"``, a uuid), or None when it names none or more than one, or names
    a plug, a component or a pattern. Builds no node."""
    if not text or "." in text or "*" in text or "?" in text:
        return None
    try:
        selection = OpenMaya.MSelectionList()
        selection.add(text)
        if selection.length() != 1:
            return None
        try:
            return selection.getDagPath(0).partialPathName()
        except TypeError:
            return OpenMaya.MFnDependencyNode(selection.getDependNode(0)).name()
    except Exception:
        return None


def _same_entity(item: Any, probe: Any) -> bool:
    """Plain-list equality, except that two plugs compare as Maya plugs and a
    plug and anything else (a node, a str element) compare by name.

    ``list`` containment compares with ``==``, and :meth:`Plug.__eq__` returns a
    condition-node Plug -- so a plug on EITHER side must be diverted, including
    the reflected ``3.0 == plug``. Two plugs are the same entity when they are
    the same Maya plug (see :meth:`Plug.equals`): ``Node("|T1|S").v`` and
    ``Node("|T2|S").v`` are, though their names differ. A node and a str
    compare by name. (A plain str probe of a plug element never reaches here:
    `_NamedPlug` reads it as the plug it names.) Nested :class:`List` compares
    by identity for the same reason.
    """
    if isinstance(item, Attribute) and isinstance(probe, Attribute):
        return _same_plug(item, probe)
    if isinstance(item, (Attribute, Node)) or isinstance(probe, (Attribute, Node)):
        return _name_of(item) == _name_of(probe)
    if isinstance(item, List) or isinstance(probe, List):
        return item is probe
    try:
        return bool(item == probe)
    except Exception:
        return False


class _Tests(List):
    """A List of comparisons (``ctls.tx > 0``, ``List(a) == List(b)``, ``5 >
    ctls.tx``): a List of results, with no truth value of its own, as a numpy
    array of more than one element has none (user decision 9A, 2026-10-17).
    ``&``, ``|``, ``^``, ``~``, a slice, a list of indices and a copy of it are
    Lists of comparisons too; arithmetic and ``List(...)`` give a plain List."""

    def __bool__(self) -> bool:
        # the List rule first (an invalid List raises its RuntimeError)
        if self._epoch != _EPOCH[0]:
            _check(self)
        raise TypeError(
            "the truth value of a List of comparisons is ambiguous, as a numpy "
            "array's is: use all() or any() on the values (all(ctls.tx.get() > 0)), "
            "or pick per element with rig.condition(...)"
        )

    def __getitem__(self, key: Any) -> Any:
        out = List.__getitem__(self, key)
        if type(out) is List and isinstance(key, (slice, list, tuple)):
            out.__class__ = _Tests
        return out


def _keeps_tests(name: str) -> Callable[..., Any]:
    """`_Tests`' ``name`` operator: List's, whose result is a List of comparisons."""
    base = getattr(List, name)

    @functools.wraps(base)
    def op(self: "List", *args: Any) -> Any:
        out = base(self, *args)
        if type(out) is List:
            out.__class__ = _Tests
        return out

    return op


# the logical operators of a List of comparisons keep it one (a plain List
# ``&`` a List of comparisons: Python asks the subclass's reflected operator
# first)
for _operator in ("__and__", "__rand__", "__or__", "__ror__", "__xor__", "__rxor__", "__invert__"):
    setattr(_Tests, _operator, _keeps_tests(_operator))
del _operator


def _tests_list(items: Iterable[Any]) -> "_Tests":
    """[Internal] A List of comparisons (`_Tests`) holding `items`, the results
    of a comparison broadcast, kept as `_values_list` keeps them."""
    out = list.__new__(_Tests)
    object.__setattr__(out, "_parent_multi", None)
    _fill_values(out, items)
    return out


_register_list_type()

# `_paired`'s shapes (`lines_up`); layout reads List, so it is imported once List exists
from rig._internal import layout as _layout  # noqa: E402
