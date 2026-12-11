from __future__ import annotations

import functools
import inspect
import re
from functools import total_ordering
from typing import Any, Sequence

from maya import cmds
from maya.api import OpenMaya
from rig._internal import journal as _journal_mod
from rig._internal.journal import (
    barrier as _barrier,
    cmds_edit as _cmds_edit,
    one_step as _one_step,
    outside as _outside,
    rig_code as _rig_code,
    statement as _statement,
    user_call as _user_call,
)
from rig.nodetypes._base import (
    _PLUG_TYPES,
    _MISSING,
    _as_method_plug,
    _attr_handle,
    _attr_mobject,
    _attr_state,
    _cast,
    _check_attrs,
    _class_attr,
    _class_data_hint,
    _ClassData,
    _own_class_data,
    _current_namespace,
    _deleted_error,
    _DELETED_MARK,
    _name_of,
    _ensure_owner_alive,
    _full_name_buffer,
    _handle_valid,
    _injection_error,
    _lookup,
    _named_through_owner,
    _HELD_ELEMENTS,
    _hold_if_element,
    _hold_like,
    _hold_path,
    _new_attr,
    _node_has_attr,
    _node_from_str,
    _PLUG_DESCRIPTORS,
    _raw_function,
    _node_lock_refusal,
    _refuse_locked_node,
    _queried_data_type,
    _shared_refused,
    _top_path,
    _type_label,
    _typed,
    Attribute,
    get_custom_type,
    Node,
    set_custom_type,
)
from rig.nodetypes import _base as _base_module
from rig.nodetypes.errors import _article, AmbiguousNodeError, NodeNotFoundError, NodeTypeError


# Maya recognises these short names in cmds and MSelectionList parsing,
# but ``MFnDependencyNode.findPlug()`` does not -- they need explicit
# translation to the underlying plug name. Used as a fast filter in
# :meth:`DGNode.find_attr` to gate the alias-resolution fallback;
# the actual canonical name is looked up per-node-type via
# ``cmds.listAttr(f"{node}.{alias}[0]")`` so that aliases which are
# invalid for a given node type (e.g. ``mesh.cv``, ``curve.vtx``,
# ``lattice.pnts``) are correctly rejected.
#
# Edge / face component types (``e``, ``f``) intentionally have no entry
# here -- they're component types, not plugs, and have no settable /
# connectable underlying attribute.
_COMPONENT_ALIASES = frozenset(
    {
        "vtx",  # mesh vertices
        "cv",  # nurbsCurve / nurbsSurface CVs
        "pt",  # lattice points / generic point alias
        "pnts",  # alternative spelling
        "map",  # mesh UV components
        "uv",  # mesh UV components (alternative spelling)
    }
)


# Maya 2026 changed the canonical plug name that ``cmds.listAttr`` reports for
# some mesh component aliases:
#   * ``vtx`` / ``pt``  -> ``"pnts"``               (was ``"controlPoints"``)
#   * ``map`` / ``uv``  -> ``"uvSet.uvSetPoints"``  (was ``"uvpt"``)
# Normalize those back to the stable, cross-version canonical the rest of the
# DSL uses (mirrors ``rig._internal.plug._COMPONENT_TYPE_TO_PLUG_ATTR``,
# which the ``Plug("mesh.vtx[0]")`` construction path already uses) so that
# Node attribute access (``node.vtx``) and Plug construction resolve a
# component to the SAME plug regardless of Maya version. Both targets are
# valid, LIVE attributes on 2026: ``controlPoints`` mirrors ``pnts`` for
# vertex position, and ``uvpt`` is the attribute that actually drives the
# ``map`` UV component (the same-named ``uvSet.uvSetPoints`` array is
# independent of the live UVs that ``cmds.polyEditUV`` reflects).
_CANONICAL_COMPONENT_PLUG = {
    "pnts": "controlPoints",
    "uvSetPoints": "uvpt",
    "uvSet.uvSetPoints": "uvpt",
}


def _is_unresolved_multi_child(plug: OpenMaya.MPlug) -> bool:
    """True if ``plug`` (or an ancestor) is a multi element with an unresolved
    logical index (-1).

    ``MFnDependencyNode.findPlug`` returns such a plug for a bare child-of-multi
    name -- e.g. a blendShape's ``weights`` (child of the ``weightList`` multi)
    resolves to ``weightList[-1].weights``. That plug cannot be set/connected,
    and slicing it calls ``MPlug.getExistingArrayAttributeIndices()`` which
    aborts Maya with a ``TDEbadMultiIndex`` C++ exception.
    """
    return _multi_child_walk(plug)[0]


def _multi_child_walk(plug: OpenMaya.MPlug) -> tuple:
    """``(unresolved, element)`` of ``plug`` in one walk up its parents (an element
    goes to its array, a child to its compound): ``unresolved`` is
    `_is_unresolved_multi_child`'s answer (the walk stops there), ``element`` True
    when ``plug`` or a plug above it is an element, `_top_path`'s answer (whose
    walk visits the same elements: an array plug, which only this walk may skip,
    is never an element). `DGNode.find_attr` holds the attr it builds for an
    element only (`_hold_path` of its `_top_path`), without a second walk for any
    other."""
    cur, element = plug, False
    while True:
        if cur.isElement:
            if cur.logicalIndex() < 0:
                return True, True
            element = True
        if cur.isChild:
            cur = cur.parent()
        elif cur.isElement:
            cur = cur.array()
        else:
            return False, element


_NORMAL_ATTR    = OpenMaya.MFnDependencyNode.kNormalAttr
_EXTENSION_ATTR = OpenMaya.MFnDependencyNode.kExtensionAttr

# The rig DSL layer: ``rig._internal.plug`` sets these when it loads, since it
# imports this module (it always loads with ``import rig``). Until then
# ``DGNode.__getattr__`` returns Attributes, a state that only exists mid-import.
_PLUG_CLASS     = None  # rig._internal.plug.Plug
_COMPONENT_PLUG = None  # rig._internal.plug._maybe_component_plug

# rig._internal.node, the DSL's node verbs (``node << x``), bound on the first
# `DGNode.__lshift__` (`_dsl_node`; it imports this module): the module, read at
# each call, without the per-call ``from ... import`` (1.2 us under Maya's import
# hook). The D31 pattern: nodetypes imports no rig._internal module at load.
_DSL_NODE = None


def _dsl_node():
    """Binds and returns `_DSL_NODE`."""
    global _DSL_NODE
    from rig._internal import node

    _DSL_NODE = node
    return node


# The container scope's typed-create hook (D13; the D31 pattern keeps nodetypes
# free of ``rig._internal`` imports). ``rig._internal.container`` sets it when it
# loads, to ``_typed_create(cls, run, args, kwargs, name_index=None)``, which
# calls ``run(cls, args, kwargs)``. Until then (mid-import only) a typed create
# runs plain.
_TYPED_CREATE_HOOK = None

# The key of a typed create's kwargs dict under which `DGNode.create` hands its
# attribute keywords to `_create_template` (through the hook, which passes
# every other keyword on untouched). Not an identifier, so no command flag.
_CREATE_ATTRS = "<attributes>"

# The abstract Maya types rig's base classes stand for (DGNode, DAGNode,
# Geometry, AnimCurve): ``cmds.createNode`` cannot make one (``DGNode.create()``
# would ask for an ``entity``).
_ABSTRACT_TYPES = frozenset({"entity", "dagNode", "geometryShape", "animCurve"})

# The ``_create``s that make just the class's node by ``cmds.createNode``
# (DGNode's; dag_node adds DAGNode's): their class's create takes no
# positional argument.
_PLAIN_CREATES = set()

# The other ``_create``s whose class's create takes no positional argument
# (ShadingEngine's ``cmds.sets``): refused as for a plain create, never
# dropped (review of the shade retirement, 2026-10-22).
_NO_INPUT_CREATES = set()

# The container scope's define hook (the D31 pattern): ``rig._internal.container``
# sets it when it loads, to the object `_define` reads the scope through (its
# ``_DefineScope``: the flatten prefix, the stack's frames, the node-added
# tracking, the container owner of a node, the undo chunk, ``createNode``).
_DEFINE_HOOK = None

# ``define``'s name: ':'-separated parts Maya keeps as written (a letter or
# '_', then letters, digits or '_'); a leading ':' is the root namespace
_DEFINE_NAME = re.compile(r"^:?(?:[A-Za-z_]\w*:)*[A-Za-z_]\w*$", re.ASCII)

# the create flags ``define`` refuses: its name and ``parent=`` are its own
# arguments (the key)
_DEFINE_OWN = frozenset({"n", "p"})


def _create_template(cls, args, kwargs):
    """`DGNode.create`'s body: ``cls._create``, then ``cls.post_create``, given
    the call's ``args`` tuple and ``kwargs`` dict, then the attribute keywords
    (``kwargs[_CREATE_ATTRS]``, checked by type before) set on the new node
    with ``<<``. With attributes, the whole create is one ``rig.create`` undo
    step, and a value the attribute refuses (``t=(1, 2)``) deletes every node
    the call made before its error propagates: nothing half-built is left."""
    attrs = kwargs.pop(_CREATE_ATTRS, None)
    if not attrs:
        new_node = _user_call(cls._create, *args, **kwargs)
        return _user_call(cls.post_create, new_node, *args, **kwargs)
    hook = _define_hook()
    with hook.chunk("rig.create"):
        node, _ = hook.track(_create_with_attrs, (cls, args, kwargs, attrs), {}, discard=True)
    return node


def _makes_just_the_node(cls: type) -> bool:
    """True for a class whose ``create`` makes just the node it returns (and,
    given attributes, deletes it itself when a value fails): DGNode's
    ``_create`` on a DG class, DAGNode's on a transform class (a shape type's
    ``createNode`` also makes its transform), DGNode's ``post_create``."""
    make = getattr(cls._create, "__func__", None)
    if make not in _PLAIN_CREATES or getattr(cls.post_create, "__func__", None) is not _DG_POST_CREATE:
        return False
    if not issubclass(cls.FN_SET, OpenMaya.MFnDagNode):
        return True
    from rig.nodetypes.transform import Transform

    return issubclass(cls, Transform) and make is not DGNode._create.__func__


def _set_or_delete(node: Any, attrs: dict) -> None:
    """Set the attribute values of a node just made, which makes nothing else;
    a value the node refuses deletes it (``cmds.delete``, never an undo) before
    the error propagates."""
    try:
        for attr, value in attrs.items():
            getattr(node, attr) << value
        _barrier()  # the values journaled: a registration that fails deletes the node too
    except BaseException:
        try:
            _cmds_edit.delete(type(node).get_long_name(node))
        except (RuntimeError, ValueError):
            pass
        raise


def _create_with_attrs(cls, args, kwargs, attrs):
    """`_create_template`'s create, then the attribute values."""
    new_node = _user_call(cls._create, *args, **kwargs)
    node     = _user_call(cls.post_create, new_node, *args, **kwargs)
    for attr, value in attrs.items():
        getattr(node, attr) << value
    return node


def _got(inputs: tuple) -> str:
    """The positional arguments of a refused call, for its message."""
    return ", ".join(repr(x) for x in inputs)


def _positional_name(
    cls:        type,
    inputs:     tuple,
    *,
    needs:      str        = "",
    extra:      str        = "",
    built_from: str | None = None,
    noun:       str        = "node",
    loads:      bool       = False,
) -> TypeError | None:
    """The refusal of a name given to ``create`` as its one positional
    argument (``Transform.create("ctl")``), naming what to write: the keyword
    form, and ``define`` when the class has one (user decision 2026-10-22).
    ``needs`` is what the keyword form writes before ``name=`` (``mesh_data,
    ``), ``extra`` after it (``, type='blinn'``); ``built_from`` the input
    ``create``'s positionals are (``TransformData``), of a ``noun``. None
    when ``inputs`` is not one plain str (a ``Plug``, a str too, is an input
    the class's own checks refuse). ``loads``: the class has a ``load``, and
    a str that looks like a file (``"body.obj"``) is told to use it instead."""
    if len(inputs) != 1 or type(inputs[0]) is not str:
        return None
    name = inputs[0]
    call = cls.__name__
    takes = (
        f"a positional argument is the {built_from} a {noun} is built from"
        if built_from else "it takes no positional argument"
    )
    if loads:
        from rig.nodetypes import _files

        if _files.looks_like_file(name):
            return TypeError(
                f"{call}.create({name!r}): a file is read by {call}.load({name!r}); {takes}"
            )
    forms = f"{call}.create({needs}name={name!r}{extra}) makes one"
    if not getattr(cls, "_DEFINE_REFUSED", None):
        forms += f", {call}.define({name!r}{extra}) finds or makes it"
    return TypeError(f"{call}.create({name!r}): the name is a keyword: {forms}; {takes}")


def _abstract_create(cls: type) -> TypeError:
    """The refusal of ``create`` on a class of an abstract Maya type."""
    return TypeError(
        f"{cls.__name__}.create() makes no node: {cls.NATIVE_NODE_TYPE!r} is an "
        f"abstract Maya type; Node.create('<type>', name=...) makes a node of a type"
    )


def _attribute_keywords(node_type: str, kwargs: dict, flags: frozenset, call: str) -> dict:
    """The keywords of `kwargs` that are no flag in `flags`, taken out of it:
    the attributes of a create or define, each checked on `node_type` first (a
    typo raises AttributeError naming `call`, before anything is made)."""
    attrs = {key: value for key, value in kwargs.items() if key not in flags}
    for key in attrs:
        del kwargs[key]
    try:
        _check_attrs(attrs, node_type=node_type)
    except AttributeError as error:
        raise AttributeError(
            f"{call}: {error}, and no create flag is named so "
            f"({', '.join(sorted(flags)) or 'it takes none'}); nothing was made"
        ) from None
    return attrs


def _define_hook() -> Any:
    """`_DEFINE_HOOK`, loading the container module first if it is not yet
    set (mid-import only)."""
    if _DEFINE_HOOK is None:
        import rig._internal.container  # noqa: F401 -- sets the hook
    return _DEFINE_HOOK


def _shown(spelling: str) -> str:
    """A key spelled absolutely (``|:grp|:char:x``, ``:x``) as a user reads it
    (``|grp|char:x``, ``x``)."""
    return "|".join(part[1:] if part[:1] == ":" else part for part in spelling.split("|"))


def _absolute_path(dag_path: OpenMaya.MDagPath) -> str:
    """The path of `dag_path` with every node's absolute name (``|:grp|:char:x``),
    which names it whatever the current namespace and ``relativeNames``."""
    path  = OpenMaya.MDagPath(dag_path)
    parts = []
    while path.length():
        parts.append(OpenMaya.MFnDependencyNode(path.node()).absoluteName())
        path.pop()
    return "|" + "|".join(reversed(parts))


def _node_at(spelling: str, dag: bool) -> Any:
    """The node an absolute spelling names (a DAG key: that exact path), cast,
    or None when no single node has it."""
    sel = OpenMaya.MSelectionList()
    try:
        sel.add(spelling)
    except RuntimeError:
        return None
    return _cast(sel.getDagPath(0) if dag else sel.getDependNode(0))


def _is_at(node: Any, spelling: str) -> bool:
    """True if the absolute spelling names exactly the node object `node`."""
    sel = OpenMaya.MSelectionList()
    try:
        sel.add(spelling)
        return sel.getDependNode(0) == type(node)._raw_get_mobject(node)
    except RuntimeError:
        return False


def _absolute_name(name: str) -> str:
    """The absolute name (``:char:x``) of the one node a name Maya returned
    names."""
    sel = OpenMaya.MSelectionList()
    sel.add(name)
    return OpenMaya.MFnDependencyNode(sel.getDependNode(0)).absoluteName()


def _reference_of(namespace: str) -> str | None:
    """The file reference whose namespace is `namespace` (absolute, not the
    root) or holds it (``:char:sub`` is in ``:char``), loaded or not, as
    ``charRN (C:/.../char.ma)``; None when no reference owns it. A scene with
    no file reference (``file -q -reference`` lists the top-level ones, loaded
    or not; a nested one has a top-level parent) reads no reference node."""
    if not cmds.file(query=True, reference=True):
        return None
    for node in cmds.ls(type="reference") or ():
        try:
            owned = cmds.referenceQuery(node, namespace=True)
        except RuntimeError:  # sharedReferenceNode, _UNKNOWN_REF_NODE_: no file
            continue
        if owned != ":" and (namespace == owned or namespace.startswith(owned + ":")):
            try:
                path = cmds.referenceQuery(node, filename=True, withoutCopyNumber=True)
            except RuntimeError:
                return node
            return f"{node} ({path})"
    return None


def _refuse_owner(hook: Any, node: Any, refer: str) -> None:
    """The container-owner guard of a found node (CC-11): inside a real
    ``with container()`` scope, define finds a node no container owns or one
    a container on the stack owns; any other owner is refused, before any
    write, with the re-run text when that owner has the current real scope's
    requested name and Maya renamed the scope (a build run again in the same
    scene: the requested name, or it with the digits Maya adds when a node
    had the name already). The re-run text names this scope's container too,
    which the refused run leaves empty."""
    reals = [(requested, real) for requested, real in hook.frames() if real is not None]
    if not reals:
        return
    long_name = type(node).get_long_name(node)
    owner     = hook.owner(long_name)
    if owner is None or owner in {_name_of(real) for _, real in reals}:
        return
    requested, current = reals[-1]
    here  = _name_of(current)
    shown = _name_of(node)
    # (by leaf: a scope's container is made in the current namespace)
    leaf = requested.rsplit(":", 1)[-1]
    if here != requested and re.fullmatch(rf"{re.escape(leaf)}\d*", owner.rsplit(":", 1)[-1]):
        raise ValueError(
            f"{shown!r} belongs to container {owner!r} from an earlier run; this scope is "
            f"{here!r}. Delete {owner!r} and {here!r} to rebuild it, or build in a new scene."
        )
    raise ValueError(
        f"{shown!r} belongs to container {owner!r}; define inside {here!r} only finds "
        f"nodes this build scope owns. Refer to it with {refer}({shown!r}), or define it "
        f"outside the containers."
    )


def _check_define_name(spell: Any, refer: str, name: Any) -> None:
    """``define``'s name checks that need no scene read: a str (TypeError),
    whose ``:`` parts Maya keeps as written (ValueError; a path is refused by
    `_define`, which names the parent= form)."""
    if not isinstance(name, str) or isinstance(name, Attribute):
        raise TypeError(f"{spell('name')} takes the node's name, a str (got {name!r}); {refer}(x) refers to a node")
    if "|" not in name and not _DEFINE_NAME.match(name):
        raise ValueError(
            f"{spell(repr(name))}: {name!r} is not a name Maya keeps as written: each ':' part is a letter "
            f"or '_' and then letters, digits or '_' (Maya would rename the node)"
        )


def _define(
    spell:  Any,
    refer:  str,
    label:  str,
    name:   Any,
    parent: Any,
    *,
    dag:    bool,
    update: bool,
    attrs:  dict,
    accept: Any,
    make:   Any,
    aware:  bool,
    joins:  bool | None,
    typed:  bool,
    hint:   Any         = None,
    plain:  Any         = False,
) -> Any:
    """The body of every ``define`` (``Cls.define``, ``Node.define``): find the
    node at the key, or make it there, never a second node under a name the
    reference already gives.

    `spell(args)` spells the call (``Transform.define(args)``), `refer` the
    reference that finds its nodes (``Transform``), `label` their type
    (``"transform"``); `accept(found)` is the node to return for a node found
    at the key (None: another type), `make(name, parent)` makes the node;
    `aware` / `typed` say how the scope prefixes the made node's name (a typed
    create of a container-aware class, or ``createNode``), `joins` is the
    ``container=`` given; `hint(found)` adds to the type mismatch's text.
    `plain` (a bool, or a callable read on a miss only): `make` makes just
    the node it returns, and deletes it itself when an attribute value fails,
    so no node-added tracking is needed. Every refusal raises before any write; a value the new
    node refuses deletes what the call made."""
    hook = _define_hook()
    call = spell(repr(name))
    # 1. the name: a key Maya keeps as written
    _check_define_name(spell, refer, name)
    if "|" in name:
        if not dag:
            raise TypeError(f"{call}: {_article(label)} {label} is a DG node: its name has no '|'")
        up, _, leaf = name.rstrip("|").rpartition("|")
        where = f"{spell(f'{leaf!r}, parent={up!r}')} keys it under {up!r}" if up else f"{spell(repr(leaf))} keys it at the world"
        raise TypeError(f"{call}: a define's name is a key, not a path: {where}")
    # 2. the key, spelled absolutely: the node create(name=...) would make
    if ":" in name:
        space, _, leaf = name.lstrip(":").rpartition(":")
        space = f":{space}" if space else ":"
    else:
        space, leaf = _current_namespace(), name
    made_name   = f"{space}:{leaf}" if space != ":" else f":{leaf}"
    prefix      = hook.prefix(aware, typed)
    key_leaf    = f"{prefix}_{leaf}" if prefix else leaf
    absolute    = f"{space}:{key_leaf}" if space != ":" else f":{key_leaf}"
    parent_node = None
    if parent is not None:
        from rig.nodetypes.dag_node import DAGNode

        parent_node = DAGNode(parent)  # the reference: a missing parent raises here
        spelling    = f"{_absolute_path(type(parent_node).get_mdagpath(parent_node))}|{absolute}"
    else:
        spelling = f"|{absolute}" if dag else absolute
    key = _shown(spelling)

    # 3. found at the key: that node, of the class, never moved or enrolled
    found = _node_at(spelling, dag)
    if found is not None:
        node = accept(found)
        if node is None:
            shown = _name_of(found)
            raise NodeTypeError(
                name, label, type(found).get_node_type(found),
                f"Node({shown!r}) is {found!r}{hint(found) if hint else ''}",
            )
        if aware or joins:
            _refuse_owner(hook, node, refer)
        if update and attrs:
            _check_attrs(attrs, node=_name_of(node))
            with hook.chunk("rig.define"):
                for attr, value in attrs.items():
                    getattr(node, attr) << value
        return node

    # 4. missing at the key: the guards
    if space != ":":
        if not OpenMaya.MNamespace.namespaceExists(space):
            raise ValueError(
                f"{call}: there is no namespace {space[1:]!r}; define never creates one "
                f"(cmds.namespace(add={space[1:]!r}) does)"
            )
        reference = _reference_of(space)
        if reference:
            raise ValueError(
                f"{call}: the namespace {space[1:]!r} belongs to the file reference {_name_of(reference)}; "
                f"define never makes a node there (Maya would make it in the reference's "
                f"namespace, unreferenced)"
            )
    # a name Maya would change because a namespace has it (a node and a
    # namespace of one name cannot live side by side: ``rig`` becomes ``rig1``)
    if OpenMaya.MNamespace.namespaceExists(absolute):
        raise ValueError(
            f"{call}: {_shown(absolute)!r} is the name of a namespace; Maya would rename a new "
            f"{label} ({_shown(absolute)}1): pick another name"
        )
    # a name Maya would change on the new node: a DG node's (any node's, for a
    # DG key), since a DG name is unique among every node's short names
    holders = [n for n in cmds.ls(absolute, long=True) or () if not dag or n[:1] != "|"]
    if holders:
        kind = cmds.nodeType(holders[0])
        what = (
            f"{_article(kind)} {kind} ({holders[0]})" if len(holders) == 1
            else f"{len(holders)} nodes ({', '.join(holders[:3])}{', ...' if len(holders) > 3 else ''})"
        )
        raise NodeTypeError(
            name, label, kind,
            message=f"{call}: {_shown(absolute)!r} is taken by {what}; Maya would rename a new {label}",
        )
    if parent is None:
        # the reference of the name finds a node elsewhere (nested, or in the
        # other namespace the lookup rule reads): a second one would fork it
        bare = key_leaf if ":" not in name else absolute
        try:
            other = _lookup(bare, label)
        except NodeNotFoundError:
            other = None
        except AmbiguousNodeError as error:
            raise AmbiguousNodeError(
                name, error.candidates, label, namespaces=error.namespaces,
                message=(
                    f"{call}: {name!r} already names {' and '.join(error.candidates)}; "
                    f"{_article(label)} {label} at the key {key} would be one more: "
                    + ("pass parent= to key one of them" if dag else "spell the namespace")
                ),
            ) from None
        if other is not None:
            other_node = _cast(other)
            other_abs  = _absolute_name(other)
            who        = refer if accept(other_node) is not None else "Node"
            if other_abs != absolute:
                spelled = f"{space[1:]}:{name}" if space != ":" else f":{name}"
                message = (
                    f"{call}: {name!r} exists as {other_abs}; this define's key is {key}: "
                    f"{who}({other_abs!r}) refers to it, {spell(repr(spelled))} makes {key}"
                )
            else:
                # the define of that key only when it would find the node (a
                # node of another type there would raise)
                up = other_node.get_parent() if dag and who == refer else None
                message = (
                    f"{call}: {name!r} exists at {other}; {who}({name!r}) refers to it"
                    + (f", and {spell(f'{name!r}, parent={_name_of(up)!r}')} keys it there" if up is not None else "")
                )
            raise AmbiguousNodeError(name, [other], label, message=message)

    # 5. make it, in one undo chunk, knowing exactly what the call made; a
    # value the new node refuses deletes what the call made (the create's own
    # cleanup for a plain make, else the tracking's)
    with hook.chunk("rig.define"):
        if plain is True or (callable(plain) and plain()):
            node    = make(made_name, parent_node)
            created = [type(node).get_long_name(node) if dag else _name_of(node)]
        else:
            node, created = hook.track(make, (made_name, parent_node), {}, discard=True)
        # 6. the post-condition: the new node is the key; else what the call
        # made is deleted (never cmds.undo(): with the queue off it raises and
        # keeps the node, with it on it names the user's previous step)
        if not _is_at(node, spelling):
            made = type(node).get_long_name(node)
            # not the hyperLayout a scope's container makes with its first
            # member: deleting it deletes the container
            alive = [n for n in created if cmds.objExists(n) and cmds.nodeType(n) != "hyperLayout"]
            if alive:
                _cmds_edit.delete(alive)
            raise NodeTypeError(
                name, label, label,
                message=(
                    f"{call}: Maya made {made!r}, not the key {key!r}; define deleted what "
                    f"the call made ({', '.join(alive) or 'nothing'})"
                ),
            )
    return node


def _define_untyped(
    node_type: str, name: Any, parent: Any, update: bool, joins: bool | None, kwargs: dict
) -> Any:
    """``Node.define(node_type, name, ...)`` for a type no node class is
    registered for: `_define` with an exact node type check on a hit and the
    scope's ``createNode`` (plus the attribute keywords) on a miss. A shape
    type is refused (Maya makes it under a new transform, so no key names
    it), and so is a container (``with container()`` makes one)."""
    hook  = _define_hook()
    spell = lambda args: f"Node.define({node_type!r}, {args})"  # noqa: E731
    # the refusals that read nothing come before the plug-in load (a refused
    # define writes nothing: a loaded plug-in is a requirement of the file)
    _check_define_name(spell, "Node", name)
    own = _DEFINE_OWN.intersection(kwargs)
    if own:
        raise TypeError(
            f"{spell('name')} takes its name after the type and parent= "
            f"(got {', '.join(f'{key}=' for key in sorted(own))})"
        )
    hook.ensure_plugin(node_type)
    try:
        chain = cmds.nodeType(node_type, isTypeName=True, inherited=True) or []
    except RuntimeError:
        chain = []
    if not chain:
        raise ValueError(f"{node_type!r} is not a Maya node type")
    # (not "containerBase": every entity's chain starts there)
    if "container" in chain:
        raise TypeError(
            f"{spell(repr(name))} is refused: {_article(node_type)} {node_type} is made by its scope: "
            f"with container('x'): makes one; Container('x') refers to one"
        )
    if "shape" in chain:
        raise TypeError(
            f"{spell(repr(name))}: {_article(node_type)} {node_type} is a shape, which Maya makes under a new "
            f"transform: define the transform, then Node.create({node_type!r}, parent=...) "
            f"makes the shape under it"
        )
    dag   = "dagNode" in chain
    flags = frozenset({"name", "n", "skipSelect", "ss"} | ({"parent", "p"} if dag else set()))
    if parent is not None and not dag:
        raise TypeError(f"{spell(repr(name))} takes no parent=: {_article(node_type)} {node_type} is a DG node")
    attrs = {}
    if kwargs and not flags.issuperset(kwargs):
        attrs = _attribute_keywords(node_type, kwargs, flags, spell("..."))

    def accept(found):
        return found if type(found).get_node_type(found) == node_type else None

    def make(made_name, parent_node):
        if parent_node is not None:
            kwargs["parent"] = type(parent_node).get_long_name(parent_node)
        node = hook.create_node(node_type, name=made_name, container=joins, **kwargs)
        if attrs:
            _set_or_delete(node, attrs)
        return node

    return _define(
        spell, "Node", node_type, name, parent, dag=dag, update=update, attrs=attrs,
        accept=accept, make=make, aware=True, joins=joins, typed=False, plain=True,
    )


def _typed_creator(fn):
    """Decorate the body ``fn(cls, ...)`` of a typed creator classmethod that
    does not go through `DGNode.create` (put it under ``@classmethod``).

    Inside ``with container()`` the call joins the scope as `DGNode.create`
    does: ``container=`` is consumed (False: nothing is registered), an
    explicit ``name`` (by keyword, or at its position in ``fn``'s signature)
    takes the flattened scope's prefix, and every node the call made for
    itself is registered. ``skipSelect`` is never added (the body takes no
    such flag). A class that makes nodes before calling
    ``super().create()`` has them tracked only through this decorator."""
    params     = list(inspect.signature(fn).parameters)[1:]  # after cls
    name_index = params.index("name") if "name" in params else None

    def run(cls, args, kwargs):
        return _user_call(fn, cls, *args, **kwargs)

    @functools.wraps(fn)
    def creator(cls, *args, **kwargs):
        hook = _TYPED_CREATE_HOOK
        if hook is None:
            kwargs.pop("container", None)
            return _user_call(fn, cls, *args, **kwargs)
        return hook(cls, run, args, kwargs, name_index)

    return _statement(creator)


# the file methods a transform has not (its shape and its branch have them), named by
# the attribute miss's hint (`_file_method_hint`)
_FILE_METHODS = frozenset({"save", "load"})


def _file_method_hint(node, name: str) -> str | None:
    """The hint of ``node.save`` / ``node.load`` missed on a transform: its
    shape's class saves and loads the shape, ``save_hierarchy`` /
    ``load_hierarchy`` the branch. None on any other node."""
    from rig.nodetypes.transform import Transform

    if not isinstance(node, Transform):
        return None
    short = type(node).get_short_name(node)
    kind  = "joint" if type(node).__name__ == "Joint" else "transform"
    shape = None
    try:
        shape = node.get_shape()
    except (RuntimeError, ValueError):
        pass
    if shape is not None and hasattr(type(shape), name):
        cls  = type(shape).__name__
        what = "mesh" if cls == "Mesh" else "curve" if cls == "NurbsCurve" else "surface"
        own  = f"{cls}({short!r}).{name}(...) {'saves' if name == 'save' else 'updates'} its {what}, "
    else:
        own = ""
    if name == "save":
        branch = "save_hierarchy(...) its branch" if own else "save_hierarchy(...) saves its branch"
    else:
        branch = f"{type(node).__name__}.load_hierarchy(path) makes a branch"
    return f"{short!r} is a {kind}: {own}{branch}"


# The node properties rig had before the property ban (user decision 2026-10-16)
# and the node methods the names review retired (user decision 2026-10-30), and
# their spelling now: the miss path of ``DGNode.__getattr__`` names it
# (``node.uuid`` is a Maya attr lookup, which misses unless the node has an attr
# ``uuid``); the hot path never reads it. The miss path is an instance's: a call
# through the class (``Mesh.old(mesh)``) is the plain AttributeError of a name the
# class does not have. The predicates (``is_locked``, ``is_valid``, ``is_shape``,
# ``is_default``) kept their names: a bare one is guarded (``_BarePredicate``).
_OLD_NODE_NAMES = {
    "name":                       "node.get_name() or str(node)",
    "long_name":                  "node.get_long_name()",
    "short_name":                 "node.get_short_name()",
    "clean_name":                 "node.get_short_name(namespace=False)",
    "uuid":                       "node.get_uuid()",
    "namespace":                  "node.get_namespace() / node.set_namespace(ns)",
    "node_type":                  "node.get_node_type()",
    "mobject":                    "node.get_mobject()",
    "fn_set":                     "node.get_fn_set()",
    "mdagpath":                   "node.get_mdagpath()",
    "local_shape_attr":           "node.get_output_attr()",
    "world_shape_attr":           "node.get_output_attr(world_space=True)",
    "injection_node":             "node.get_injection_node()",
    "component_tags":             "node.get_tag_names()",
    "num_vertices":               "node.get_vertex_count()",
    "num_polygons":               "node.get_face_count()",
    "num_weight_points":          "node.get_weight_point_count()",
    "num_cvs":                    "node.get_cv_count()",
    "uv_sets":                    "node.get_uv_sets()",
    "current_uv_set":             "node.get_current_uv_set()",
    "paintable_maps":             "node.get_map_names()",
    "engine":                     "node.get_engine()",
    "num_targets":                "node.get_target_count()",
    "num_keys":                   "node.get_key_count()",
    "file_path":                  "node.get_file_path()",
    "file_path_with_copy_number": "node.get_file_path(copy_number=True)",
    # the methods the names review retired
    "ensure_valid":   "node.is_valid(failfast=True)",
    "get_clean_name": "node.get_short_name(namespace=False)",
    "for_node":       "DisplayLayer.of(node), a list: [layer] or [], never None; a node, not a name",
    "get_num_keys":   "node.get_key_count()",
    # a geometry's component tags
    "add_component_tag":             "node.add_tag(key)",
    "remove_component_tag":          "node.delete_tag(tag)",
    "rename_component_tag":          "node.rename_tag(tag, new_key)",
    "set_component_tag_contents":    "node.set_tag_contents(tag, contents)",
    "select_component_tag_contents": "node.select_tag_contents(key)",
    "get_component_tags":            "node.get_tag_names()",
    "has_component_tag":             "node.has_tag(tag)",
    "get_component_tag_index":       "node.get_tag_index(key)",
    "get_component_tag_name":        "node.get_tag_name(i)",
    "get_component_tag_history":     "node.get_tag_history()",
    "get_component_tag_category":    "node.get_tag_category(tag)",
    "set_component_tag_category":    "node.set_tag_category(tag, category)",
    "get_component_tag_contents":    "node.get_tag_contents(tag)",
    "get_component_tag_indices":     "node.get_tag_component_indices(tag)",
    "is_component_tag_empty":        "node.is_tag_empty(tag)",
    "get_component_tag_data":        "node.get_tag_data(tag)",
    "serialize_component_tags":      "node.serialize_tags()",
    "transfer_component_tags":       "node.transfer_tags(tags, other)",
    # the component tag read that had no verb
    "component_tag_expression_subset_state": "node.get_tag_subset_state(expr)",
    # a shape's output and its normals
    "get_local_shape_attr":        "node.get_output_attr()",
    "get_world_shape_attr":        "node.get_output_attr(world_space=True)",
    "get_per_face_vertex_normals": "node.get_face_vertex_normals()",
    # the counts
    "get_num_vertices":      "node.get_vertex_count()",
    "get_num_polygons":      "node.get_face_count()",
    "get_num_weight_points": "node.get_weight_point_count()",
    "get_num_cvs":           "node.get_cv_count()",
    # the maps
    "get_paintable_maps":  "node.get_map_names()",
    "paint_map":           "node.enter_paint_tool(map_name)",
    "sanitize_map_values": "node.set_map_values(map_attr, values), which fits them to the vertex count",
    "merge_maps":          "gone: a stub, never implemented",
    "merge_maps_list":     "gone: a stub, never implemented",
    # a follicle's
    "set_uv_values": "node.set_uv(uv)",
    # a joint's
    "convert_orients_to_rotation": "node.orients_to_rotations()",
    "convert_rotation_to_orients": "node.rotations_to_orients()",
    "hierarchy_to_rotations":      "node.orients_to_rotations(hierarchy=True)",
    "hierarchy_to_orients":        "node.rotations_to_orients(hierarchy=True)",
    "orient_joint":                "node.orient(aim_axis, up_axis)",
    "orient_chain":                "node.orient(aim_axis, up_axis, hierarchy=True)",
    # a blendShape's
    "target_data_attrs": "node.get_target_data_attrs(index)",
    "get_num_targets":   "node.get_target_count()",
    "set_targets_data":  "node.set_target_data(morphs)",
    # a skinCluster's
    "copy_skincluster":          "SkinCluster.transfer_from_meshes(source_meshes, target_vertices)",
    "connect_bind_pre_matrices": "node.connect_bind_pre_matrix(drivers)",
    # a transform's
    "set_xfrom_attrs_locked": "node.set_xform_attrs_locked(locked)",
}

# ``node.<name> = value`` of a node property before the ban: its spelling now
_OLD_NODE_SETTERS = {
    "name":      "node.name = x is now node.rename(x)",
    "namespace": "node.namespace = ns is now node.set_namespace(ns)",
    "is_locked": "node.is_locked = state is now node.lock() / node.unlock()",
}


def _old_node_hint(name: str) -> str:
    """``"; node.uuid is now node.get_uuid()"`` for an old node name, else ``""``:
    the end of a lookup miss's AttributeError."""
    new = _OLD_NODE_NAMES.get(name)
    return f"; node.{name} is now {new}" if new else ""


def _refuse_undeclared(node: Any, name: str) -> None:
    """Raise for ``node.<name> = value`` of a ``_`` name that is no node state,
    no member of the node's class and no Maya attr of the live node (the '_'
    rule, user decision 2026-10-16): ``already deleted!`` for a deleted or freed
    node, else AttributeError naming the declaration that keeps Python state."""
    d = node.__dict__
    if d.get("_attr_dict") is not None and not _handle_valid(d):  # a built node
        _ensure_valid(node)
    cls = type(node).__name__
    raise AttributeError(
        f"{cls}.{name}: a '_' name on a node is its class's Python state or the "
        f"node's Maya attr, and {cls} declares no {name!r} nor has the node that "
        f"attr: declare it in the class body ({name} = None) to keep Python state"
    )


# NURBS-surface ``cv`` / lattice ``pt``: the names a ComponentPlug may answer
_MULTIDIM = frozenset({"cv", "pt"})

# Names that ``DGNode.__getattr__`` resolves as geometry components AFTER the
# real attribute lookup fails: faces / edges become a ``Components`` (they have
# no plug), and the point aliases reach through a transform to its one shape.
_COMPONENT_TOKENS = frozenset({"f", "e"}) | _COMPONENT_ALIASES

# The instance state the node constructors, caches and the plug hash store,
# which the ``=`` sugar stores directly (never a Maya attr of that name): rig's
# own node state under the '_' rule (user decision 2026-10-16), with the ``_``
# names a node class declares
_NODE_STATE = frozenset(
    {
        "_mobject",
        "_mdagpath",
        "_fn_set",
        "_objhandle",
        "_attr_dict",
        "_Geometry__local_output_attr",
        "_Geometry__world_output_attr",
        # round 3: the node's plug hash serial and a DAG node's taken path
        "_node_serial",
        "_taken_mdagpath",
        # the name the node was last read by (`_name`): a deleted or freed
        # node's marked str (`_deleted_name`, user decision 2026-10-16)
        "_last_name",
    }
)

def _deleted_name(node: Any) -> str:
    """The last known name of `node`, a node object whose handle is not valid
    (deleted to the undo queue, or freed by a new scene, a file open or a
    reference unload), with no marker: a node deleted to the undo queue is
    alive, and named by its MObject (as `DGNode._check_valid` names it); a
    freed one cannot
    be read, so it is the name `_name` last read (every node object reads it
    when it is built or cast by a name), else its class name."""
    d      = node.__dict__
    name   = None
    handle = d.get("_objhandle")
    if handle is not None and handle.isAlive():
        try:
            fn   = OpenMaya.MFnDependencyNode(d["_mobject"])
            name = fn.name()
        except Exception:  # noqa: BLE001 (the cached name then)
            name = None
    return name or d.get("_last_name") or type(node).__name__


def _deleted_repr(node: Any) -> str:
    """The repr of `node`, a node object deleted or freed: its class and last
    known name, marked (``Transform("obj1", deleted)``)."""
    return f'{type(node).__name__}("{_deleted_name(node)}", deleted)'


def _is_deleted_node(node: Any) -> bool:
    """True if `node` (a node object) was deleted to the undo queue or freed
    (its handle is not valid); False for a valid or a half-built one."""
    handle = node.__dict__.get("_objhandle")
    return handle is not None and not handle.isValid()


def _filtered(
    attr_obj: Attribute, category: str | None, data_type: str | None
) -> Attribute | None:
    """`attr_obj` if it is in `category` and holds `data_type` (each when given),
    else None: `DGNode.find_attr`'s filters."""
    if (not category or attr_obj.has_category(category)) and (
        not data_type or type(attr_obj)._raw_get_data_type(attr_obj) == data_type
    ):
        return attr_obj
    return None


def get_short_name(name: Any, *, namespace: bool = True) -> str:
    """Returns the short name of a given node, without its namespace if
    `namespace` is False."""
    short = _name_of(name).rsplit("|", 1)[-1]
    return short if namespace else short.rsplit(":", 1)[-1]


@total_ordering
class DGNode(Node):
    """Base class for DG nodes.

    This is a pymel-style class that maintains API handles to objects (no need to worry
    about name and hierarchy changes), it also provides rich methods for interacting
    with node properites, attributes, and connections.

    It can also be extended to implement custom object types.

    Instances of this class can be used as dict keys and passed into functions that
    expect string names.

    A subclass of the root :class:`rig.nodetypes._base.Node` (its metaclass,
    NodeMeta, is inherited): ``Node("x")`` returns an instance of the class the
    node's type maps to, which carries this typed API and the DSL
    (``node.tx`` is a :class:`Plug`, ``<<`` / ``>>``, the ``=`` sugar).
    ``DGNode("x")`` and every subclass's call is the strict typed reference
    (see :class:`Node`): the node ``Node("x")`` gives, checked to be of the
    class; ``create`` makes a node."""

    # the maya native node type string
    NATIVE_NODE_TYPE = "entity"

    # custom node type string
    CUSTOM_NODE_TYPE = None

    # the OpenMaya function set for this type
    FN_SET = OpenMaya.MFnDependencyNode

    # a typed create inside `with container()` joins the scope (D13); a scene
    # registry, found again by name, sets False and stays out unless
    # ``create(container=True)``
    _CONTAINER_AWARE = True

    # The inputs, named, of a class whose typed create builds the node from
    # positional inputs (a skinCluster's geometry and influences, a blendShape's
    # shapes, a mesh's data, a nurbsCurve's points, a reference's file):
    # ``Node.create`` of its type with none raises TypeError naming them, before
    # anything is made (a bare ``cmds.blendShape`` deforms the selection). None
    # elsewhere.
    _CREATE_TAKES_INPUTS = None

    # The keywords of ``create`` handed to ``_create`` / ``post_create``: the
    # flags of the class's command (long and short names) and the inputs of an
    # input-built class by name; every other keyword is an attribute of the
    # new node. A class whose ``_create`` runs another command (or takes other
    # keywords) declares its own.
    _CREATE_FLAGS = frozenset({"name", "n", "skipSelect", "ss"})

    # Why ``define`` is refused for this class, naming its creator (a class
    # built from data or inputs rather than a name, or made another way); None:
    # ``define`` finds or makes its nodes
    _DEFINE_REFUSED = None

    # A membership class (a collection on the right of ``<<`` / ``>>`` /
    # ``in``: ``DisplayLayer``) sets True: then ``Cls()`` is its kind token
    # (``cls._kind()``, ``Layer()``) instead of a TypeError. ``_NONE_TEXT`` is
    # the text of the ``Cls(None)`` TypeError (None: "None is not a joint
    # name").
    _MEMBER_KIND = False
    _NONE_TEXT   = None

    # A class whose call also makes a value (``AnimCurve([0, 1])``: keys) sets a
    # classmethod ``_KEYS_CALL(args, kwargs)``, which the reference asks first:
    # what it returns, or None for a name (the reference then runs)
    _KEYS_CALL = None

    # A membership class that is no kind (``ShadingEngine``) names the kind
    # token of its collections in its ``Cls()`` / ``Cls(None)`` refusals
    _KIND_HINT = None

    def __init__(self, node: str | OpenMaya.MObject | DGNode) -> None:
        """Initialize an instance from a node name or a MObject.

        Reached through the cast and ``Cls._wrap(x)`` (a class call is the
        reference, see :class:`Node`). A node of this class (or a subclass)
        shares its internals; any other node object is taken by its name. The
        state is written to ``__dict__``, in this order, so no ``__setattr__``
        runs.

        The handle (``_objhandle``) is built from the MObject just resolved,
        while the node is alive: a handle built later from a held MObject
        cannot tell a node a new scene freed (see `_ensure_owner_alive`).
        """
        d = self.__dict__
        if isinstance(node, type(self)):
            d["_mobject"]   = node._mobject
            d["_fn_set"]    = node._fn_set
            d["_objhandle"] = node._objhandle
        else:
            if isinstance(node, OpenMaya.MObject):
                d["_mobject"] = node
            else:
                sel = OpenMaya.MSelectionList()
                try:
                    sel.add(_name_of(node))
                except Exception:
                    # the lookup rule of Node(x): its error (not found,
                    # ambiguous, a pattern), or the node it finds (the
                    # current namespace's)
                    sel.add(_lookup(_name_of(node), _type_label(type(self))))
                d["_mobject"] = sel.getDependNode(0)
            d["_fn_set"]    = type(self)._raw_FN_SET(d["_mobject"])
            d["_objhandle"] = OpenMaya.MObjectHandle(d["_mobject"])
        type(self)._raw_is_type(self._name(), exact_type=False, failfast=True)
        d["_attr_dict"] = {}  # cache queried attributes

    # --- dunders: they read the private naming (`_name`, `_long_name`), never a
    # public method (the property ban, user decision 2026-10-16), so ``str(node)``
    # is the check-free way to read a node's name

    def __repr__(self) -> str:
        # a deleted or freed node: its class and last known name, marked
        # (``Transform("obj1", deleted)``); a repr never raises (a List's repr,
        # Maya's "Object [...] is invalid" error text, a debugger)
        try:
            return f'{self.__class__.__name__}("{self._name()}")'
        except Exception:  # noqa: BLE001
            if _is_deleted_node(self):
                return _deleted_repr(self)
            return object.__repr__(self)  # (a half-built instance)

    def __str__(self) -> str:
        # a deleted or freed node is its last known name, marked, for everyone:
        # "obj1 (deleted)" names no Maya node, so maya.cmds given it (a List of
        # nodes too, which Maya's argument readers read through len(), indexing
        # and str()) raises its own clean error, where a str() that raised
        # would crash Maya (user decision 6C, 2026-10-17). rig's own code reads
        # a name through `_base._name_of` (`_rig_name`), which raises "...
        # already deleted!". A live node pays nothing: its name raises only for
        # such a node (`_name`)
        try:
            return self._name()
        except RuntimeError:
            if not _is_deleted_node(self):
                raise
            return _deleted_name(self) + _DELETED_MARK

    def _rig_name(self) -> str:
        # the private name reader's (`_base._name_of`): the name, "... already
        # deleted!" for a node deleted or freed
        return self._name()

    def __hash__(self) -> int:
        return hash(self._long_name())

    def __eq__(self, other: Any) -> bool:
        # another object answers for itself (a plug: ``plug == node`` is
        # False and builds nothing)
        if not isinstance(other, Node):
            return NotImplemented
        return isinstance(other, type(self)) and self._name() == other._name()

    def __gt__(self, other: Any) -> bool:
        return self._name() > _name_of(other)

    def __getattr__(self, attr_name):
        """Returns the Maya attribute ``attr_name`` as a DSL :class:`Plug` owned
        by this node (``node.tx.get_node() is node``).

        Only runs once normal lookup failed, so Python members win, except a
        public method: a node with a Maya attr of that name gives its plug
        (``node.lock``, a ``_MethodPlug`` whose call ``node.lock()`` is the
        method; see ``rig.nodetypes._base._PlugMethod``). A
        ``_`` name (Python probes dunders constantly: ``__deepcopy__``,
        ``__array__``, ``__apiobject__``) resolves only to a Maya attr that
        really exists on a live node; the node's handle is read first, it is
        safe on a node a new scene freed, and a half-built instance (``copy``)
        raises ``AttributeError``. A node a new scene, a file open or a
        reference unload freed raises ``already deleted!``, a cached attr too.

        The plug carries the handle of its node (this node's, shared) and, for
        a dynamic attr, of its attribute, and, on a node with more than one DAG
        path, is named through this node's path (``Node("|T2|S").v`` is
        ``T2|S.visibility``). An attr of another node (a shape's, read through
        its transform) keeps that node as its owner, or none.

        Real attributes always win (``curveShape.f`` is ``form``). Only once the
        lookup has raised do ``f`` / ``e`` become a ``Components`` on a mesh
        shape or a transform with exactly one mesh shape, and do the point
        aliases (``vtx`` / ``cv`` / ``pt`` / ``map`` / ``uv``) resolve through a
        transform with exactly one geometry shape. A NURBS-surface ``cv`` or a
        lattice ``pt`` is a ``ComponentPlug`` (``node.cv[u, v]``).

        The typed API reads Maya attrs with :meth:`find_attr`, which returns
        :class:`Attribute` instances.

        Example:
        ```
        node.my_attr << value
        ```
        """
        d = self.__dict__
        if attr_name[:1] == "_":
            fn = d.get("_fn_set")
            if fn is None or not _handle_valid(d) or not fn.hasAttribute(attr_name):
                raise AttributeError(attr_name)
        cache = d.get("_attr_dict")
        if cache is None:  # half-built (a failed __init__, object.__new__)
            raise AttributeError(attr_name)
        attr  = cache.get(attr_name)
        fresh = False
        if attr is None:
            try:
                # read off the class and this node's own dict, never as
                # ``self.find_attr``: that is a plug method (on a node with a
                # Maya attr ``find_attr`` it would build that plug through here)
                cls  = type(self)
                find = d.get("find_attr")
                if find is None and cls.__getattribute__ is not _OBJECT_GETATTRIBUTE:
                    # a class with a lookup of its own: its answer
                    find = self.find_attr
                if find is None and cls._raw_find_attr is _FIND_ATTR:
                    # DGNode's own lookup, which also says whether it built the
                    # attr from its MPlug just now (see below)
                    attr, fresh = DGNode._find_attr_fresh(self, attr_name)
                elif find is not None:
                    attr = find(attr_name)
                else:
                    attr = cls._raw_find_attr(self, attr_name)
            except AttributeError as error:
                if attr_name in _COMPONENT_TOKENS:
                    from rig._internal.node import _component_fallback

                    found = _component_fallback(self, attr_name)
                    if found is not None:
                        return found
                if attr_name in _FILE_METHODS:
                    hint = _file_method_hint(self, attr_name)
                    if hint:
                        raise AttributeError(f"{error}; {hint}") from None
                if attr_name in _OLD_NODE_NAMES:
                    raise AttributeError(f"{error}{_old_node_hint(attr_name)}") from None
                hint = _class_data_hint(self, attr_name)
                if hint:
                    raise AttributeError(f"{error}{hint}") from None
                raise
        elif not d["_objhandle"].isAlive():
            # a node a new scene freed: its cached MPlug points at freed memory
            # (a miss raised through the fn set). `_attr_dict` is set last by
            # every constructor, so the handle is there.
            self._check_valid()
        plug_cls = _PLUG_CLASS
        if plug_cls is None:
            return attr
        attr_d = attr.__dict__
        owner  = attr_d["_node"]
        # with the handle of its attribute, for a dynamic attr
        attrh = attr_d.get("_attrh")
        if attr_name in _MULTIDIM:
            # NURBS-surface ``cv`` / lattice ``pt``: ``node.cv[u, v]`` resolves
            # like the ``Plug("shape.cv[u][v]")`` string path (it took the
            # handle `attr` holds, its owner's)
            plug = _COMPONENT_PLUG(attr_name, attr)
            if plug is not None:
                plug.__dict__["_node"] = owner
                return _named_through_owner(plug)
        # the handle of the plug's node: this node's, or for an attr of another
        # node its owner's, or with none the one the attr took, which checks it
        # until ``Plug.get_node()`` casts it
        handle = d["_objhandle"] if owner is self else attr_d["_handle"]
        if fresh:
            # the lookup built `attr` of this MPlug just now, so the plug takes
            # its str: the MPlug's (a second conversion gives it again: nothing
            # renames a node within this call), or, on a node of more than one
            # path, the full name `_named_through_owner` gives the plug anyway.
            # A copy instead of a conversion.
            plug = str.__new__(plug_cls, str.__str__(attr))
            plug.__dict__.update(_attr_state(attr_d["_mplug"], handle, attrh))
        else:
            plug = _new_attr(plug_cls, attr_d["_mplug"], handle, attrh)
        plug.__dict__["_node"] = owner
        # held as `attr` is (`_hold_like` inline: for a plug that is no element,
        # one dict miss)
        ref = _HELD_ELEMENTS.get(id(attr))
        if ref is not None and handle is not None:
            _hold_path(plug, ref.path)
        # ``find_attr`` named an attr of this node through its path if it has
        # more than one; one it did not is named as the MPlug. An attr of another
        # node is named through its owner, if it has one.
        if owner is self and not str.__contains__(attr, "|"):  # _named_through_a_path
            return plug
        return _named_through_owner(plug)

    @_statement
    def __setattr__(self, name: str, value: Any) -> None:
        """``node.tx = 5`` is sugar for ``node.tx << 5``.

        The node's own state (``_mobject``, ``_attr_dict`` ...) and a Python
        attribute already stored on this instance (``vars(node)["tag"] = 1``)
        are stored. A node has no settable public member (the property ban, user
        decision 2026-10-16: ``node.set_namespace(ns)``, ``node.rename(x)``), and
        no public Python state: a node class keeps its state under the ``_``
        names its body declares (``_side = None``, then ``self._side = "L"``; a
        private class member's setter runs). Class data (an UPPER_CASE
        declaration, ``DEFAULT``) is the class's, never an instance's:
        ``node.DEFAULT = x`` is the Maya attr's sugar. A public method's name
        follows the plug-method rule: with a Maya attr of that name (or an
        alias), ``node.lock = 1`` is ``node.lock << 1``; without one it raises,
        as assignment is strict: a method is never replaced on one node (patch
        the class, or write ``vars(node)``). A ``_`` name follows the '_' rule
        (user decision 2026-10-16): it is Python state only if it is rig's node
        state or the class body (its MRO) declares it; otherwise it is the live
        node's Maya attr of that name (``node.__parked__ = 4.0``), else it raises
        (``node._tga = 5`` on a node with no ``_tga`` attr). Any other name must
        be a Maya attr: a typo raises "Attribute not found" instead of adding a
        Python attribute, and a deleted node raises ``already deleted!``.
        """
        d = self.__dict__
        # the node state, and a Python attribute already stored on this instance
        # (``vars(node)["tag"] = ...``, a method a test patched in vars(node))
        if name in _NODE_STATE or name in d:
            d[name] = value
            return
        found = _class_attr(type(self), name)
        if isinstance(found, _PLUG_DESCRIPTORS):
            # a plug method (user decision 2026-10-16, strict): ``node.x = v`` is
            # ``node.x << v`` when the node has the Maya attr ``x`` (``node.x``
            # is then its plug); else it raises: a method is never replaced on
            # one node (patch the class, or write vars(node))
            if _node_has_attr(d, name):
                type(self).__getattr__(self, name) << value
                return
            _ensure_valid(self)
            hint = _OLD_NODE_SETTERS.get(name)
            raise AttributeError(
                f"{type(self).__name__}.{name} is a method and {_name_of(self)} has no Maya "
                f"attr {name!r}: {_name_of(self)}.{name} = value sets that attr once it exists; "
                f"a method is not replaced on a node" + (f"; {hint}" if hint else "")
            )
        if found is not _MISSING and type(found) is not _ClassData:
            if name[:1] == "_":
                # a private member: a property setter runs, a read-only one
                # raises, a private class default is shadowed on the instance;
                # a setter that is not rig's own is code a user wrote
                # (journal.outside)
                if _rig_code(found.fset if isinstance(found, property) else type(found)):
                    object.__setattr__(self, name, value)
                else:
                    with _outside():
                        object.__setattr__(self, name, value)
                return
            # a public member that is no plug method: a callable a class
            # assignment kept (a mock). Class data (`_ClassData`) is never an
            # instance's: ``node.DEFAULT = x`` is the Maya attr's sugar, below
            raise AttributeError(
                f"{type(self).__name__}.{name} is a method, not a plug; use "
                f"Plug(node.find_attr({name!r})) << value for a Maya attr of that name"
            )
        if name[:1] == "_":
            # the '_' rule (user decision 2026-10-16): a '_' name that is no node
            # state and no class member is the live node's Maya attr of that
            # name (``node.__parked__ = 4.0``), else it raises
            fn = d.get("_fn_set")
            if fn is None or not _handle_valid(d) or not fn.hasAttribute(name):
                _refuse_undeclared(self, name)
        try:
            plug = type(self).__getattr__(self, name)
        except AttributeError as error:
            hint = _OLD_NODE_SETTERS.get(name)
            if hint:
                raise AttributeError(f"{str(error).split(';')[0]}; {hint}") from error
            if _class_data_hint(self, name):
                raise  # names the class data
            raise AttributeError(
                f"{error} (a node object keeps Python state under a '_' name its "
                f"class body declares: _{name} = None)"
            ) from error
        plug << value

    # --- DSL operators

    @_statement
    def __lshift__(self, other: Any) -> Any:
        """``node << X`` -- inject: a membership node (a layer, a shader, an
        engine) or ``Tag`` makes the node a member, an
        attribute spec adds an attribute, a matrix source on a transform drives
        its channels. See :func:`rig._internal.node._node_lshift`."""
        return (_DSL_NODE or _dsl_node())._node_lshift(self, other)

    @_statement
    def __rshift__(self, other: Any) -> Any:
        """``node >> None`` returns the node itself (a no-op: the node already is
        the typed node); ``node >> spec`` declares an output attribute and
        ``node >> Tag(...)`` queries membership. See
        :func:`rig._internal.node._node_rshift`."""
        if other is None:
            return self
        from rig._internal.node import _node_rshift

        return _node_rshift(self, other)

    def __fspath__(self) -> str:
        return self._name()

    def __dir__(self) -> list:
        # without the class data, which an instance never reads (`_ClassData`):
        # ``inspect.getmembers(node)`` reads every name ``dir`` lists; nor the
        # class-route mirrors (`rig.nodetypes._base._MIRRORED`)
        cls = type(self)
        return [
            n for n in object.__dir__(self)
            if n[:5] != "_raw_" and type(_class_attr(cls, n)) is not _ClassData
        ]

    # --- the node's own naming (private: the dunders and rig's internals read
    # it; a DAG node overrides both readers)

    def _name(self) -> str:
        """The node name: its held fn set's (``"... already deleted!"`` for a
        deleted node), what ``str(node)`` gives a valid node. Kept as the last
        known name (`_deleted_name`)."""
        _ensure_valid(self)
        d    = self.__dict__
        name = d["_last_name"] = d["_fn_set"].name()
        return name

    # a DG node's long name is its name
    _long_name = _name

    # --- queries: every public member is a method (the property ban, user
    # decision 2026-10-16). Bare, a name is the node's Maya attr of that name
    # when it has one, else the method; with brackets it is the method. rig's
    # own code reads them through the class (``type(node)._raw_get_uuid(node)``,
    # the mirror `rig.nodetypes._base._MIRRORED` keeps, or ``type(node).m(node)``),
    # ``str(node)`` for the name, or private state.

    def get_mobject(self) -> OpenMaya.MObject:
        """Returns the mobject."""
        _ensure_valid(self)
        return self.__dict__["_mobject"]

    def get_node_type(self) -> str:
        """Returns the node type."""
        if type(self)._raw_CUSTOM_NODE_TYPE:
            return type(self)._raw_CUSTOM_NODE_TYPE
        return cmds.nodeType(_name_of(self))

    def has_base_type(self, base_type: str) -> bool:
        """Checks if this node inherits from the given base type."""
        return cmds.objectType(_name_of(self), isAType=base_type)

    def get_fn_set(self) -> OpenMaya.MFnBase:
        """Returns the OpenMaya function set."""
        _ensure_valid(self)
        return self.__dict__["_fn_set"]

    def is_valid(self, *, failfast: bool = False) -> bool:
        """Check if this node is valid (not deleted, not freed by a new scene, a
        file open or a reference unload). False for a half-built node.

        Args:
            failfast: By keyword only. If True, a node that is gone raises the
                RuntimeError its every method raises (``"box already deleted!"``)
                instead of answering False. It then never returns False, so it
                is a statement, not a condition (as ``is_type(failfast=True)``).
        """
        if failfast:
            self._check_valid()
            return True
        return _handle_valid(self.__dict__)

    def _check_valid(self) -> None:
        """Raise errors if an object is deleted.

        A node deleted to the undo queue is still alive, and is named (through a
        fn set of its MObject, which is safe while it is alive). A node a new
        scene, a file open or a reference unload freed is not: its MObject and
        fn sets point at freed memory, so it is named by its class only
        (reading its name would read another node's, or crash Maya).
        """
        handle = self._objhandle
        if not handle.isValid():
            if handle.isAlive():
                fn = OpenMaya.MFnDependencyNode(self._mobject)
                raise _deleted_error(fn.name())
            raise _deleted_error(type(self).__name__, freed=True)

    def get_name(self) -> str:
        """Returns the node name: a DAG node's shortest unique path. ``str(node)``
        is the same name."""
        return self._name()

    def get_long_name(self) -> str:
        """Returns the long name: a DAG node's full path, a DG node's name."""
        return self._long_name()

    def get_uuid(self) -> str:
        """Returns the node's universally unique identifier as a string."""
        return str(type(self)._raw_get_fn_set(self).uuid())

    def get_short_name(self, *, namespace: bool = True) -> str:
        """Returns the short name (the part after the last ``|``), without its
        namespace if `namespace` is False."""
        return get_short_name(self._name(), namespace=namespace)

    def rename(self, new_name: Any) -> None:
        """Renames the node. A locked node is refused (InjectionError, nothing
        changed)."""
        new_name = _name_of(new_name)
        if type(self).get_short_name(self) != new_name:
            self._refuse_if_locked("rename")
            _cmds_edit.rename(_name_of(self), new_name)

    # --- lockNode

    def is_locked(self) -> bool:
        """True when the node is locked (read only; ``lock()`` / ``unlock()``
        change it): its own ``lockNode``, or a locked container it is in (Maya
        tells them apart nowhere). Maya then refuses to rename, delete or
        reparent it, to add, delete or rename its attributes, and to lock or
        unlock its plugs; values and connections still change."""
        return type(self)._raw_get_fn_set(self).isLocked

    def lock(self) -> "DGNode":
        """Locks the node (``lockNode -lock on``) and returns it: ``node.lock()``
        is ``node << lock``. A locked node is left as it is (no command, no undo
        step). Lock its plugs first: a locked node's plugs never lock.

        Refused (InjectionError, nothing changed): a referenced node (Maya
        saves no lockNode edit for one), a container whose ``with container()``
        block is open."""
        fn = type(self)._raw_get_fn_set(self)
        if not fn.isLocked:
            why = _node_lock_refusal(fn, _name_of(self), True)
            if why:
                raise _injection_error(why)
            _cmds_edit.lockNode(_name_of(self), lock=True)
        return self

    def unlock(self) -> "DGNode":
        """Unlocks the node (``lockNode -lock off``) and returns it:
        ``node.unlock()`` is ``node << unlock``. An unlocked node is left as it
        is (no command, no undo step).

        Refused (InjectionError, nothing changed): a referenced node, a
        reference node (``xRN``, which Maya keeps locked), a member of a locked
        container (unlock the container: Maya unlocks every member with it)."""
        fn = type(self)._raw_get_fn_set(self)
        if fn.isLocked:
            why = _node_lock_refusal(fn, _name_of(self), False)
            if why:
                raise _injection_error(why)
            _cmds_edit.lockNode(_name_of(self), lock=False)
        return self

    def _refuse_if_locked(self, verb: str) -> None:
        """InjectionError ``cannot <verb> 'x': it is locked; Node('x').unlock()
        unlocks it. Nothing was changed`` when this node is locked, before
        Maya's own error (an ``MFn.isLocked`` read, 0.1 us)."""
        fn = type(self)._raw_get_fn_set(self)
        if fn.isLocked:
            _refuse_locked_node(fn, verb, _name_of(self))

    @classmethod
    def is_type(cls, node_name, failfast: bool = False, **kwargs) -> bool:
        """Checks if a node is a valid node of this type.

        Args:
            node_name: A node name to check.
            failfast: If True, raise error if this node is invalid.
        """
        # a node is dg unless it's a custom type
        if not cls.CUSTOM_NODE_TYPE:
            return True
        ctyp = get_custom_type(node_name)
        if ctyp and ctyp == cls.CUSTOM_NODE_TYPE:
            return True

        if failfast:
            raise ValueError(f"{node_name} is not a {cls.CUSTOM_NODE_TYPE}")
        return False

    @classmethod
    def exists(cls, name: Any) -> bool:
        """Whether ``cls(name)`` would return a node: True for a node of this
        class or a subclass (a joint is a transform: ``Transform.exists("j1")``
        is True), False for a name no node has, a node of another type
        (``DisplayLayer.exists("cube")``), a node object that was deleted, and
        ``None`` or ``""`` (no name). A name it cannot answer yes or no for
        raises as the reference does: AmbiguousNodeError (two ``a``: a False
        would let ``if not Transform.exists("a"): Transform.create(name="a")``
        add a third ``a``) and the pattern's NodeLookupError (``"red*"`` is a
        search: ``cmds.ls``).

        A name takes the reference's own lookup in its probe mode
        (`_node_from_str`), which neither raises for a miss nor builds a node
        whose class its type key decides, when that class keeps the base
        constructor. A node of another class is built, for the class's
        ``_coerce`` hook, and so is a node of a class with its own
        constructor (a geometry shape, which an empty shape's function set
        refuses: exists then raises the reference's error)."""
        if name is None:
            return False
        if isinstance(name, str) and not isinstance(name, Attribute):
            label = _type_label(cls)
            name  = name.split(".", 1)[0]
            found = _node_from_str(name, label, probe=True)
            if found is None:
                return False
            if isinstance(found, type):
                if issubclass(found, cls):
                    return True
                found = _node_from_str(name, label)
            node = _typed(cls, found)
            return node is not None and type(node)._raw_is_valid(node)
        try:
            node = cls(name)
        except (NodeNotFoundError, NodeTypeError):
            return False
        return type(node)._raw_is_valid(node)

    @classmethod
    def _coerce(cls, node: Any) -> Any:
        """``cls(x)``'s hook for the node ``Node(x)`` gave when it is not an
        instance of ``cls``: the node object to return instead, or None (the
        reference then raises NodeTypeError).

        A class with no node type of its own (``NATIVE_NODE_TYPE`` /
        ``CUSTOM_NODE_TYPE`` in its body: a user's wrapper subclass, which is
        not registered for a type) wraps a node its ``is_type`` accepts, as
        its constructor does. A registered class takes nothing else."""
        if _own_class_data(cls, "CUSTOM_NODE_TYPE") or _own_class_data(cls, "NATIVE_NODE_TYPE"):
            return None
        name = _name_of(node)
        if not cls._raw_is_type(name, exact_type=False):
            return None
        return cls._wrap(name)

    @classmethod
    def _mismatch_hint(cls, node: Any) -> str:
        """Text the reference's NodeTypeError adds after ``Node('x') is ...``
        (empty by default)."""
        return ""

    @classmethod
    def _define_door(cls, name: str) -> str | None:
        """The call the reference's NodeNotFoundError names for a missing
        ``name`` ("Joint.define('spnie_01') finds or makes it"), read when the
        error is printed (``NodeNotFoundError.door``), or None when
        ``define`` would not make the node from the name alone: a class that
        refuses it (``_DEFINE_REFUSED``), an abstract type (DGNode, DAGNode,
        Geometry, the generic Material, which takes ``type=``), a name that is
        no define key (a path, ``1bad``), or a key in a namespace that does
        not exist or belongs to a file reference (define's own guards)."""
        if cls._DEFINE_REFUSED or cls.NATIVE_NODE_TYPE in _ABSTRACT_TYPES or not _DEFINE_NAME.match(name):
            return None
        # define's key: the name's namespace, or else the current one
        space = name.lstrip(":").rpartition(":")[0]
        space = f":{space}" if space else ":" if name[0] == ":" else _current_namespace()
        if space != ":" and (not OpenMaya.MNamespace.namespaceExists(space) or _reference_of(space)):
            return None
        return f"{cls.__name__}.define({name!r})"

    @classmethod
    def _hint_type(cls) -> str | None:
        """The node type whose names the reference's NodeNotFoundError
        compares for its did-you-mean hint (``cmds.ls(type=...)``, subtypes
        included): the class's node type, so ``Joint('spnie_01')`` compares
        joints only; None (every node, as for ``Node(x)``) for DGNode and the
        classes of no node type of their own (the generic Material,
        Container)."""
        node_type = cls.NATIVE_NODE_TYPE
        return None if node_type == "entity" else node_type

    @classmethod
    def find_all(cls, *args, exact_type: bool = True, **kwargs) -> list["DGNode"]:
        """Returns a list of objects of this type in the scene.

        Args:
            exact_type: If True, return nodes of this exact type. Otherwise return
                inherited types as well.
        """
        nodes    = []
        type_key = "exactType" if exact_type else "type"
        kwargs.setdefault(type_key, cls.NATIVE_NODE_TYPE)

        # a node listed by its type is built as this class (its exact type); a
        # List argument raises the List rule's error first (`check_lists`)
        if _journal_mod.LIST_TYPE:
            _journal_mod.check_lists(args, kwargs)
        for node in cmds.ls(*args, **kwargs):
            if cls.CUSTOM_NODE_TYPE:
                if get_custom_type(node) == cls.CUSTOM_NODE_TYPE:
                    nodes.append(cls._wrap(node))
            else:
                nodes.append(
                    cls._wrap(node)
                    if cmds.nodeType(node) == cls.NATIVE_NODE_TYPE
                    else _cast(node)
                )
        return nodes

    # --- creation & deletion

    @classmethod
    def _create(cls, *args, **kwargs) -> str:
        """[Internal] Creates a new node of this type. Can be overridden by subclasses.
        This class can only use Maya APIs and must return a node name string.

        ``name`` / ``n`` and ``skipSelect`` / ``ss`` (its ``_CREATE_FLAGS``,
        the only keywords `create` hands it) reach ``cmds.createNode``.
        """
        name = kwargs.get("name", kwargs.get("n"))
        name = name or (cls.CUSTOM_NODE_TYPE or cls.NATIVE_NODE_TYPE)
        skip = kwargs.get("skipSelect", kwargs.get("ss"))
        if skip is None:
            return cmds.createNode(cls.NATIVE_NODE_TYPE, name=name)
        return cmds.createNode(cls.NATIVE_NODE_TYPE, name=name, skipSelect=skip)

    @classmethod
    @_statement
    def create(
        cls,
        *inputs:   Any,
        name:      str  | None = None,
        parent:    Any         = None,
        container: bool | None = None,
        **kwargs:  Any,
    ) -> "DGNode":
        """Creates a new node of this type, always: ``_create``, then
        ``post_create``, then the attribute keywords. Maya picks the final
        name (a second ``Transform.create(name="t")`` is ``t1``).

        * ``name=`` and (a DAG class) ``parent=`` are keywords only. The
          positional arguments are the inputs a class is built from
          (``Mesh.create(mesh_data)``, ``SkinCluster.create(geo, joints)``,
          ``Reference.create(path, namespace)``, ``DisplayLayer.create(*objects)``,
          ``Transform.create(transform_data)`` / ``Joint.create(joint_data)``);
          a class that makes just its node refuses any other before anything
          is made, and a name given there is told what to write
          (``Transform.create("ctl")``: "Transform.create('ctl'): the name is
          a keyword: Transform.create(name='ctl') makes one,
          Transform.define('ctl') finds or makes it; ...", TypeError; user
          decision 2026-10-22). A DG class refuses
          ``parent=``; a class whose command takes no name refuses ``name=``.
          A shape class built from data (``Mesh``, ``NurbsCurve``,
          ``NurbsSurface``) refuses ``parent=`` too, naming its
          ``transform=``: the new shape under an existing transform.
        * Every other keyword is a flag of the class's command when it is in
          ``_CREATE_FLAGS`` (``skipSelect`` / ``ss``; a DAG class's ``p``; a
          display layer's ``empty`` / ``noRecurse`` / ``number`` /
          ``makeCurrent``; a skinCluster's or blendShape's create flags),
          else an attribute of the new node: every attribute name, and an
          enum field name given as a value, is checked on the node type
          before the node is made (a typo is an AttributeError with nothing
          made), and the values are set with ``<<`` once it exists
          (``Transform.create(name="t", tx=1, rotateOrder="xzy")``; a plug
          connects, a spec such as ``lock`` applies). A name that is both a
          flag and an attribute (a skinCluster's ``normalizeWeights``) is the
          flag. A value the attribute refuses raises once the node exists, as
          ``node.attr << value`` would.
        * ``shared=`` is refused (TypeError, nothing made): create always
          makes a new node; ``Transform.define("x")`` finds or makes one.
        * The base classes of an abstract Maya type (``DGNode``, ``DAGNode``,
          ``Geometry``) make no node: TypeError, naming ``Node.create(type,
          ...)``.

        A subclass that overrides ``create`` calls ``super().create()`` (as
        ``Mesh`` does), so the rules below hold for every class.

        Inside ``with container()`` the new node joins the scope with
        ``container.createNode``'s rules, in one undo step: an explicit
        ``name=`` / ``n=`` takes the flattened scope's prefix (after any
        namespace: ``ns:x`` is ``ns:inner_x``), ``skipSelect`` defaults to
        ``ContainerOptions.skip_selection`` (for the ``_create``s that forward
        it to ``cmds.createNode``: DGNode's and DAGNode's), the returned node is
        tagged for ``cleanup()`` when its type is a GC-eligible utility type,
        and every node the call made for itself is registered (a deformer's
        Orig shape under the user's mesh and a shared bind pose are not).
        ``container=False`` leaves the nodes unregistered, as it does for
        ``createNode`` (the prefix, ``skipSelect`` and the tag still apply). A
        scene registry (``_CONTAINER_AWARE = False``: display layers, sets and
        shading engines, references) stays out (no prefix, not registered)
        unless ``container=True`` (then registered, never prefixed). Only the
        outermost typed create does this. Outside a scope nothing changes
        (``container=`` is always consumed, never passed on). The attribute
        keywords are set inside that undo step.
        """
        if "shared" in kwargs:
            raise _shared_refused(
                f"{cls.__name__}.create(shared=...)",
                cls.NATIVE_NODE_TYPE,
                name or kwargs.get("n"),
                cls,
            )
        flags = cls._CREATE_FLAGS
        make  = getattr(cls._create, "__func__", None)
        if inputs and (make in _PLAIN_CREATES or make in _NO_INPUT_CREATES):
            # a class built from data as well (``Transform.create(transform_data)``,
            # user decision 2026-10-16) takes its data there, with its own checks
            from_data = getattr(cls, "_create_from_data", None)
            if from_data is not None:
                return from_data(inputs, name=name, parent=parent, container=container, **kwargs)
            if cls.NATIVE_NODE_TYPE in _ABSTRACT_TYPES:
                raise _abstract_create(cls)
            named = _positional_name(cls, inputs)
            if named is not None:
                raise named
            keywords = "name= and parent= as keywords" if "parent" in flags else "name= as a keyword"
            raise TypeError(f"{cls.__name__}.create() takes {keywords} (got {_got(inputs)})")
        if cls.NATIVE_NODE_TYPE in _ABSTRACT_TYPES:
            raise _abstract_create(cls)
        if name is not None:
            if "name" not in flags:
                raise TypeError(f"{cls.__name__}.create() takes no name=: its command names the node")
            kwargs["name"] = name
        if parent is not None:
            if "parent" not in flags:
                why = (
                    "its command places the node"
                    if issubclass(cls.FN_SET, OpenMaya.MFnDagNode)
                    else f"a {_type_label(cls)} is a DG node"
                )
                if "transform" in flags:
                    # a shape class built from data: its new shape goes under an existing transform
                    why += "; transform= makes the shape under an existing transform"
                raise TypeError(f"{cls.__name__}.create() takes no parent=: {why}")
            kwargs["parent"] = parent
        if kwargs and not flags.issuperset(kwargs):
            kwargs[_CREATE_ATTRS] = _attribute_keywords(
                cls.NATIVE_NODE_TYPE, kwargs, flags, f"{cls.__name__}.create()"
            )
        if container is not None:
            kwargs["container"] = container
        hook = _TYPED_CREATE_HOOK
        if hook is None:
            kwargs.pop("container", None)
            return _create_template(cls, inputs, kwargs)
        return hook(cls, _create_template, inputs, kwargs)

    @classmethod
    @_statement
    def define(
        cls,
        name:      str,
        *,
        parent:    Any         = None,
        update:    bool        = True,
        container: bool | None = None,
        **kwargs:  Any,
    ) -> "DGNode":
        """Finds the node of this class at the key ``name`` names, or makes it
        there: never a second node under a name ``Cls(name)`` already refers to.
        ``Cls(x)`` refers (never writes), ``Cls.create(name=...)`` always makes
        a new node, ``Cls.define(name)`` makes sure it exists::

            rig  = Transform.define("rig")                   # |rig: made, or found on a re-run
            ctl  = Transform.define("ctl", parent=rig, tx=1) # |rig|ctl, made or found: tx set to 1
            Transform.define("ctl", parent=rig, tx=5, update=False)  # found: tx left as it is
            layer = DisplayLayer.define("proxy", displayType=2)

        **The key** is the node ``create(name=name, parent=parent)`` would
        make, spelled in full: the flattened ``with container()`` scope's
        prefix on the leaf (a container-aware class; the registries - layers,
        sets, engines - never), the name's namespace or else the current one,
        and for a DAG class the path of ``parent=`` (the reference rule: a
        missing parent raises NodeNotFoundError) or else the world. So
        ``Transform.define("ctl", parent="L_arm")`` and ``parent="R_arm"`` are
        two keys. The name is a str without ``|`` (a DAG parent is
        ``parent=``) whose ``:`` parts Maya keeps as written (``"1bad"``:
        ValueError); a namespace in it is read from the root (``"char:x"``).

        **Found at the key**: that node, when it is of this class or a
        subclass (``Transform.define("j1")`` is ``Joint("j1")``), else
        NodeTypeError. It is never moved, reparented or added to a container;
        the attribute keywords are set on it as on a node it makes, in one undo
        step (``rig.define``): the script is the source of truth.
        ``update=False`` leaves a found node as it is (hand edits survive a
        re-run). Inside a real ``with container()`` scope a node
        owned by a container that is not on the scope's stack is refused (a
        re-run in the same scene: "'arm_root' belongs to container 'arm' from
        an earlier run; this scope is 'arm1' ..."); a registry is checked only
        with ``container=True``.

        **Missing at the key**: refused when the reference ``Cls(name)``
        (without ``parent=``) already finds a node elsewhere or is ambiguous
        (``'root' exists at |char_grp|root; Joint('root') refers to it, and
        Joint.define('root', parent='char_grp') keys it there``;
        AmbiguousNodeError), when the namespace does not exist (define never
        creates one) or belongs to a file reference, loaded or not
        (ValueError), and when a DG node holds the name, which Maya would
        change (``'knob' is taken by a multiplyDivide``, NodeTypeError). Else
        ``create`` makes it, in one undo step (``rig.define``), with every
        keyword: the class's command flags (``_CREATE_FLAGS``) and the
        attributes, whose names are checked on the node type before any
        lookup (a typo raises on a hit and on a miss). If the made node is not
        the key after all, define deletes exactly what the call made (never
        ``cmds.undo()``) and raises NodeTypeError.

        Every refusal writes nothing. A class built from data or inputs
        (``Mesh``, ``NurbsCurve``, ``NurbsSurface``, ``SkinCluster``,
        ``BlendShape``, ``Reference``, ``Follicle``) and ``Container`` refuse
        ``define`` (TypeError naming their creator); ``Node.define(type,
        name)`` is the door for a type by name.
        """
        refused = cls._DEFINE_REFUSED
        if refused:
            raise TypeError(f"{cls.__name__}.define() is refused: {refused}")
        if cls.NATIVE_NODE_TYPE in _ABSTRACT_TYPES:
            raise TypeError(
                f"{cls.__name__}.define() makes no node: {cls.NATIVE_NODE_TYPE!r} is an "
                f"abstract Maya type; Node.define('<type>', 'x') finds or makes a node of a type"
            )
        label = _type_label(cls)
        flags = cls._CREATE_FLAGS
        own   = _DEFINE_OWN.intersection(kwargs)
        if own:
            raise TypeError(
                f"{cls.__name__}.define() takes its name first and parent= "
                f"(got {', '.join(f'{key}=' for key in sorted(own))})"
            )
        if parent is not None and "parent" not in flags:
            raise TypeError(f"{cls.__name__}.define() takes no parent=: {_article(label)} {label} is a DG node")
        attrs = {}
        if kwargs and not flags.issuperset(kwargs):
            attrs = _attribute_keywords(cls.NATIVE_NODE_TYPE, kwargs, flags, f"{cls.__name__}.define()")

        def accept(found):
            return found if isinstance(found, cls) else cls._coerce(found)

        def make(made_name, parent_node):
            return _user_call(
                cls.create, name=made_name, parent=parent_node, container=container, **kwargs, **attrs
            )

        return _define(
            lambda args: f"{cls.__name__}.define({args})", cls.__name__, label, name, parent,
            dag=issubclass(cls.FN_SET, OpenMaya.MFnDagNode), update=update, attrs=attrs,
            accept=accept, make=make, aware=cls._CONTAINER_AWARE, joins=container, typed=True,
            hint=cls._mismatch_hint, plain=lambda: _makes_just_the_node(cls),
        )

    @classmethod
    def post_create(cls, new_node_name: str, *args, **kwargs) -> "DGNode":
        """Post creation operations. Can be overridden by subclasses."""
        if cls.CUSTOM_NODE_TYPE:
            set_custom_type(new_node_name, cls.CUSTOM_NODE_TYPE)
        # the node just made is of this class
        return cls._wrap(new_node_name)

    def duplicate(self, *args, **kwargs) -> list[DGNode]:
        """Thin wrapper around `cmds.duplicate()`."""
        old_nodes = set(cmds.ls(dagObjects=True, long=True))
        _cmds_edit.duplicate(_name_of(self), *args, **kwargs)
        if kwargs.get("returnRootsOnly", kwargs.get("rr", False)):
            for node in cmds.ls(dagObjects=True, long=True):
                if node not in old_nodes:
                    return [_cast(node)]
            return []
        return [
            _cast(x) for x in cmds.ls(dagObjects=True, long=True) if x not in old_nodes
        ]

    def delete(
        self, nodes: str | DGNode | Sequence[str | DGNode] | None = None, **kwargs
    ) -> None:
        """Thin wrapper around `cmds.delete()`.
        If `nodes` is given, delete them. Otherwise delete this node; a locked
        one is refused (InjectionError, nothing changed)."""
        if not nodes:
            self._refuse_if_locked("delete")
        _cmds_edit.delete(nodes or _name_of(self), **kwargs)

    # --- namespace

    def get_namespace(self) -> str:
        """Returns the namespace of this node."""
        return type(self)._raw_get_fn_set(self).namespace

    @_statement
    def set_namespace(self, namespace: str) -> None:
        """Moves this node to `namespace` (made if missing): one undo step. A
        locked node is refused (InjectionError, nothing changed)."""
        self._refuse_if_locked("set the namespace of")
        if not cmds.namespace(exists=namespace):
            _one_step()  # the namespace and the rename: one undo step
            _cmds_edit.namespace(add=namespace)
        self.rename(f"{namespace}:{get_short_name(self._name(), namespace=False)}")

    # --- attribute methods

    def find_attr(
        self,
        attr:      Attribute | str | int,
        category:  str       | None      = None,
        data_type: str       | None      = None,
        quiet:     bool                  = False,
    ) -> Attribute | None:
        """Returns an attribute instance that matches the given criteria.

        Args:
            attr: The name or id of the attribute to search for.
            category: The attribute category.
            data_type: The attribute type string.
            quiet: If True, don't raise errors on failure.

        Returns:
            The attribute instance or None if no match was found. An attr of this
            node is owned by this node object (its ``node`` is ``self``); the
            normal attrs are cached, so the same instance is returned again.
        """
        # a cached attr named by a plain str with no filter: the lookup's first
        # answer, read here without the call
        if type(attr) is str and not category and not data_type:
            attr_obj = self._attr_dict.get(attr)
            if attr_obj is not None:
                return attr_obj
        return DGNode._find_attr_fresh(self, attr, category, data_type, quiet)[0]

    def _find_attr_fresh(
        self,
        attr:      Attribute | str | int,
        category:  str       | None      = None,
        data_type: str       | None      = None,
        quiet:     bool                  = False,
    ) -> tuple:
        """The lookup of `find_attr`: its answer, and True if this call built that
        attribute from the MPlug it found (a lookup the cache missed), else False.
        Such an attribute's str buffer was made from its MPlug just now (the
        MPlug's name, or on a node of more than one path its full name), so
        `__getattr__` gives the plug of it that str instead of converting the
        MPlug again."""
        # pass through; a DSL Plug (``mesh.skinMask``) gives the Attribute of its
        # MPlug, with its owner and handles, since the typed API reads
        # Attributes (a Plug's `get()` is numpy-shaped, its `==` / `<` build
        # nodes). Its MPlug is read once its node is known alive.
        if type(attr) in _PLUG_TYPES:
            _ensure_owner_alive(attr)
            if attr._mplug.node() != type(self)._raw_get_mobject(self):
                if quiet:
                    return None, False
                raise AttributeError(f"{_name_of(attr)} doesn't belong to {_name_of(self)}.")
            if type(attr) is not Attribute:
                attr_d = attr.__dict__
                typed = _new_attr(
                    Attribute, attr_d["_mplug"], attr_d["_handle"], attr_d.get("_attrh")
                )
                typed.__dict__["_node"] = attr_d["_node"]
                _hold_like(typed, attr)
                # named through its owner's path, as the plug was
                if str.__contains__(attr, "|"):  # _named_through_a_path
                    typed = _named_through_owner(typed)
                return typed, False
            return attr, False

        # return cached attr, filtered like a new lookup
        attr_obj = self._attr_dict.get(attr)
        if attr_obj is not None:
            if not category and not data_type:
                return attr_obj, False
            return _filtered(attr_obj, category, data_type), False

        # find mplug: a name with a "[" or a "." is a plug path, which the
        # selection list resolves. For a name with no newline the two `in` tests
        # decide as the regex (`.` stops at a newline, `$` matches before a last
        # one), which decides a name with one.
        text = _name_of(attr)
        try:
            if ("[" in text or "." in text) and (
                "\n" not in text or re.match(r"^.*[\[\.].*$", text)
            ):
                sel = OpenMaya.MSelectionList()
                sel.add(f"{_name_of(self)}.{_name_of(attr)}")
                plug = sel.getPlug(0)
            else:
                plug = type(self)._raw_get_fn_set(self).findPlug(attr, False)
        except RuntimeError:
            # Fallback: component-alias resolution. Maya's
            # ``MFnDependencyNode.findPlug()`` doesn't recognise short
            # component aliases like ``vtx`` / ``cv`` / ``pt``, but
            # ``cmds.listAttr`` does -- and crucially it respects node
            # type, so e.g. ``mesh.cv`` (a nurbsCurve / nurbsSurface
            # alias) is rejected here rather than silently resolving to
            # ``controlPoints``. The static set acts as a fast filter so
            # we only invoke ``cmds.listAttr`` for known aliases, not
            # for arbitrary failed plug lookups (typos etc.).
            canonical = None
            if isinstance(attr, str) and attr in _COMPONENT_ALIASES:
                try:
                    resolved = cmds.listAttr(f"{_name_of(self)}.{_name_of(attr)}[0]")
                except (RuntimeError, ValueError):
                    resolved = None
                if resolved:
                    # cmds.listAttr returns the canonical name, possibly
                    # with an element index suffix (e.g. ``"pnts[0]"``).
                    canonical = resolved[0].split("[")[0]
                    # Normalize Maya 2026's renamed mesh-component plugs back
                    # to the DSL's stable canonical so Node attribute access
                    # matches Plug construction and stays on the live attr.
                    canonical = _CANONICAL_COMPONENT_PLUG.get(canonical, canonical)
            if canonical is not None:
                try:
                    plug = type(self)._raw_get_fn_set(self).findPlug(canonical, False)
                except RuntimeError:
                    # ``cmds.listAttr`` enumerated the alias but
                    # ``findPlug`` rejected the canonical name. Honour
                    # the ``quiet`` contract and surface the resolution
                    # mismatch in the error so it's debuggable.
                    if quiet:
                        return None, False
                    raise AttributeError(
                        f"Attribute not found: {_name_of(self)}.{_name_of(attr)} "
                        f"(alias resolved to {canonical!r}, but findPlug failed)"
                    )
            else:
                # ``findPlug`` doesn't resolve node-level aliases (e.g. a
                # blendShape target weight aliased to ``smile``); ``MSelectionList``
                # does -- and returns the concrete element (``weight[0]``) whose
                # ``name()`` reports the alias. Fall back to it before giving up.
                try:
                    sel = OpenMaya.MSelectionList()
                    sel.add(f"{_name_of(self)}.{_name_of(attr)}")
                    plug = sel.getPlug(0)
                except RuntimeError:
                    if quiet:
                        return None, False
                    # nicer error message
                    raise AttributeError(f"Attribute not found: {_name_of(self)}.{_name_of(attr)}")

        # Component aliases that name a *real* attribute (mesh ``pnts`` and
        # its short name ``pt``) resolve via the primary ``findPlug`` branch
        # above, skipping the ``cmds.listAttr`` normalization; re-canonicalize
        # so ``Node`` access matches the ``Plug(...)`` path on every geometry
        # type and Maya version. (Any other name's plug is returned as it is:
        # the method's own first test.)
        if isinstance(attr, str) and attr in _COMPONENT_ALIASES:
            plug = self._canonicalize_component_alias_plug(attr, plug)

        # A bare child-of-multi name resolves to a plug whose enclosing array
        # element is unresolved (logicalIndex -1); it is unusable and aborts
        # Maya when sliced. Reject it like any other missing attribute. (Only an
        # element or a child plug can be one: the helper's first tests.) The
        # same walk says whether the plug is an element or below one, which the
        # attr built below is held for (its `_top_path`); any other plug
        # (``tx``, a compound's child) needs no second walk.
        below = False
        if plug.isElement or plug.isChild:
            unresolved, below = _multi_child_walk(plug)
            if unresolved:
                if quiet:
                    return None, False
                raise AttributeError(
                    f"Attribute not found: {_name_of(self)}.{_name_of(attr)} "
                    f"(resolves to {plug.name()!r}, a child of an unindexed multi; "
                    f"index the parent multi element first)"
                )

        # An attr of this node is owned by this node object. One found on
        # another node (a transform's shape) finds its own node when asked (it
        # takes a handle of that node, see `_ensure_owner_alive`), and is not
        # cached: that shape can be deleted or replaced under the node.
        # Only normal attrs are cached: dynamic attrs can be renamed, and
        # dynamic and extension attrs can be deleted and re-added.
        if plug.node() != self._mobject:
            attr_obj = Attribute(plug)
        else:
            attr_obj = _new_attr(Attribute, plug, self.__dict__["_objhandle"])
            if below:
                # an element or below one (the walk above said so, as `_top_path`
                # would): held with its path, without `_hold_if_element`'s walk
                _hold_path(attr_obj, _top_path(plug)[0])
            attr_obj.__dict__["_node"] = self
            # named through this node's path in the str buffer cmds reads, if
            # the node has more than one (see `_named_through_owner`); the fn
            # set was just read, so the node is valid
            fn = self._fn_set
            if isinstance(fn, OpenMaya.MFnDagNode) and fn.isInstanced(True):
                attr_obj = _full_name_buffer(attr_obj)
            attr_class = self._fn_set.attributeClass(_attr_mobject(attr_obj))
            if attr_class == _NORMAL_ATTR:
                # with the instanced indices: an element of a world space attr
                # (``worldMatrix[1]``) is otherwise named like its array
                ln                  = plug.partialName(False, False, True, False, False, True)
                sn                  = plug.partialName(False, False, True, False, False, False)
                self._attr_dict[ln] = attr_obj
                self._attr_dict[sn] = attr_obj
            else:
                # a dynamic attr keeps a handle of its attribute, which a delete
                # frees once it leaves the undo queue, and so does an extension
                # attr, which deleteExtension frees (see `_ensure_owner_alive`)
                attr_obj.__dict__["_attrh"] = _attr_handle(
                    plug, extension=attr_class == _EXTENSION_ATTR
                )

        if not category and not data_type:
            return attr_obj, True
        attr_obj = _filtered(attr_obj, category, data_type)
        return attr_obj, attr_obj is not None

    def _canonicalize_component_alias_plug(
        self, attr: Attribute | str | int, plug: "OpenMaya.MPlug"
    ) -> "OpenMaya.MPlug":
        """Normalize a component alias that ``findPlug`` resolved to a
        version-specific plug name back to the DSL's stable canonical.

        ``pnts`` (and its short name ``pt``) are *real* mesh attributes, so
        ``MFnDependencyNode.findPlug`` resolves them directly in
        :meth:`find_attr`'s primary branch -- bypassing the ``cmds.listAttr``
        fallback that normalizes the other aliases. Left alone,
        ``node.pnts`` / ``node.pt`` would diverge from ``Plug("mesh.pnts[0]")``
        (which Maya parses as a vertex component and maps to
        ``controlPoints``). Re-resolve so both paths agree and stay on the
        stable, cross-version canonical that mirrors the live geometry.

        No-op for non-aliases or plugs whose name isn't a renamed component
        plug, so it never perturbs ordinary attribute access.
        """
        if not (isinstance(attr, str) and attr in _COMPONENT_ALIASES):
            return plug
        name      = plug.partialName(False, False, False, False, False, True)
        canonical = _CANONICAL_COMPONENT_PLUG.get(name)
        if canonical is None:
            return plug
        try:
            return type(self)._raw_get_fn_set(self).findPlug(canonical, False)
        except RuntimeError:
            return plug

    def find_alias(self, alias: str, quiet: bool = False) -> Attribute | None:
        """Returns an attribute that has the given alias.
        Not using MFnDependencyNode.findAlias() as it doesn't work for multi attrs.

        Args:
            alias: An alias to search.
            quiet: If True, don't raise errors on failure.

        Returns:
            The attribute instance or None if no match was found.
        """
        alias_list = cmds.aliasAttr(f"{_name_of(self)}", query=True) or []
        for i in range(0, len(alias_list), 2):
            if alias_list[i] == alias:
                sel       = OpenMaya.MSelectionList()
                attr_name = alias_list[i + 1]
                sel.add(f"{_name_of(self)}.{attr_name}")
                # a plug of this node: checked through this node's handle, and
                # its attribute's, if dynamic
                plug   = sel.getPlug(0)
                handle = self.__dict__["_objhandle"]
                return _hold_if_element(
                    _new_attr(Attribute, plug, handle, _attr_handle(plug))
                )
        if not quiet:
            raise RuntimeError(f"Alias not found: {_name_of(self)}.{alias}")

    def has_attr(self, attr: Attribute | str) -> bool:
        """Checks if an attribute exists."""
        if type(attr) in _PLUG_TYPES:
            return not type(attr)._raw_get_mobject(attr).isNull()
        return type(self)._raw_get_fn_set(self).hasAttribute(attr)

    def set_attrs(self, skip_missing=False, **kwargs) -> None:
        """Gracefully sets attributes on a node from given kwargs."""

        # skip missing attributes (except for notes which are a special case)
        if skip_missing:
            kwargs = {
                k: v for k, v in kwargs.items() if (self.has_attr(k) or k == "notes")
            }

        for attr, value in kwargs.items():
            # special handling for notes which are visible in the attribute editor
            # but require an addAttr call if setting it for the first time.
            if attr == "notes" and not self.has_attr(attr):
                self.add_attr(attr, dt="string")

            # set the attribute
            a = self.find_attr(attr)
            if a is not None:
                a.set(value)

    def add_attr(self, long_name: str, **kwargs) -> Attribute | None:
        """Adds an attribute of a given name. Thin wrapper of cmds.addAttr().

        Args:
            long_name: The attribute long name.
            kwargs: Keyword arguments passed to cmds.addAttr().

        Returns:
            The attribute object created or None if a compound attr is requested.
        """
        # enforce long name
        kwargs["longName"] = long_name
        if "ln" in kwargs:
            kwargs.pop("ln")

        # a locked node takes no new attribute (refused before Maya's error)
        self._refuse_if_locked(f"add the attribute {long_name!r} to")

        # add attribute
        _cmds_edit.addAttr(_name_of(self), **kwargs)

        # compound attr are not actually created until all child attrs are added
        # there fore quiet is set to True so that find_attr won't fail
        return type(self)._raw_find_attr(self, long_name, quiet=True)

    def delete_attr(self, attr: Attribute | str) -> bool:
        """Deletes an attribute of a given name. Thin wrapper of cmds.deleteAttr()."""
        if self.has_attr(attr):
            if type(attr) in _PLUG_TYPES:
                attr = type(attr)._raw_get_name(attr)
            self._refuse_if_locked(f"delete the attribute {_name_of(attr)!r} of")
            _cmds_edit.deleteAttr(_name_of(self), attribute=attr)
            return True
        return False

    def rename_attr(self, old_name: Attribute | str, new_name: str) -> Attribute:
        """Renames a given attribute. Thin wrapper of cmds.renameAttr()."""
        if not self.has_attr(old_name):
            raise RuntimeError(f"Attribute not found: {_name_of(self)}.{old_name}")
        elif self.has_attr(new_name):
            raise RuntimeError(f"Attribute already exists: {_name_of(self)}.{new_name}")

        # an attr is renamed whatever its name (a Plug's `!=` builds a node)
        if isinstance(old_name, Attribute) or old_name != new_name:
            old_text = type(old_name)._raw_get_name(old_name) if isinstance(old_name, Attribute) else old_name
            self._refuse_if_locked(f"rename the attribute {_name_of(old_text)!r} of")
            if isinstance(old_name, Attribute):
                if type(old_name)._raw_get_node(old_name) != self:
                    raise RuntimeError(
                        f"Attribute {old_name} does not belong to {_name_of(self)}"
                    )
                _cmds_edit.renameAttr(_name_of(old_name), new_name)
            else:
                _cmds_edit.renameAttr(f"{_name_of(self)}.{old_name}", new_name)

        return self.find_attr(new_name)

    def list_attr(self, *args, **kwargs) -> list[Attribute]:
        """Lists attributes on this node. Thin wrapper of cmds.listAttr().

        Compound child names returned by ``cmds.listAttr`` for multi-of-
        compound attributes (e.g. ``publishedNodeInfo.publishedNode``)
        cannot be resolved into a plug without an element index -- the
        underlying ``MSelectionList.add(node.publishedNodeInfo.publishedNode)``
        call requires ``publishedNodeInfo[N].publishedNode``. These
        unresolvable child names are silently skipped (via
        ``find_attr(quiet=True)``) so that ``list_attr()`` returns the
        list of usable Attribute objects rather than raising.
        """
        attrs = [
            self.find_attr(x, quiet=True)
            for x in cmds.listAttr(_name_of(self), *args, **kwargs) or []
        ]
        return [a for a in attrs if a is not None]

    def list_connections(self, **kwargs) -> list[DGNode | Attribute]:
        """Lists what is connected to this node: the nodes at the other end, or
        their attrs with ``plugs=True``. Thin wrapper of cmds.listConnections()."""
        casted = {}
        result = []
        for each in cmds.listConnections(_name_of(self), **kwargs) or []:
            obj = casted.get(each)
            if not obj:
                obj          = _cast(each)
                casted[each] = obj
            result.append(obj)
        return result

    # copy this implementation from Attribute
    find_connected_nodes = Attribute.find_connected_nodes

    def _attr_data_type_fallback(self, attr: Attribute) -> str:
        """A hook for node classes to resolve the data type of an given attribute on this node.

        This is called by Attribute.get_data_type, when it fails to resolve the data type
        using cmds.getAttr(attr_name, type=True).

        cmds.getAttr should always work but it's not the case in practice. This method
        gives node classes a chance to correct any undesired Maya behavior.
        """
        # Attribute.get_data_type's own query still holds if its call ran this node's
        # class hook first, and that hook changes neither the scene nor the attr
        # before it gets here
        typ = _queried_data_type(attr, self)
        if typ is None or not _keeps_query(type(self)):
            typ = cmds.getAttr(_name_of(attr), type=True)
        # maintain consistent type string with cmds.addAttr()
        if typ == "TdataCompound":
            return "compound"
        return typ

    # --- misc

    def remove_from_all_sets(self) -> None:
        """Removes this node from all object sets."""
        result = cmds.listConnections(
            _name_of(self),
            source      = False,
            destination = True,
            type        = "objectSet",
            plugs       = True,
            connections = True,
        )
        if result:
            for i in range(0, len(result), 2):
                _cmds_edit.disconnectAttr(result[i], result[i + 1])


_PLAIN_CREATES.add(DGNode._create.__func__)
_DG_POST_CREATE = DGNode.post_create.__func__

# DGNode's own `find_attr`: `DGNode.__getattr__` asks its lookup directly (which
# says whether it built the attr just now) when the class's `find_attr` is this
# one, read before any patch of it can exist (the function: class access gives
# it, see `_raw_function`)
_FIND_ATTR           = _raw_function(DGNode.__dict__["find_attr"])
_OBJECT_GETATTRIBUTE = object.__dict__["__getattribute__"]
_CHECK_VALID         = DGNode.__dict__["_check_valid"]


def _ensure_valid(node: Any) -> None:
    """``node._check_valid()`` for rig's hot readers (``fn_set``, ``mobject``,
    ``mdagpath`` ...): DGNode's own check inline (the handle), else the method
    the node's class or the node itself has."""
    d      = node.__dict__
    handle = d.get("_objhandle")
    if (
        handle is None
        or not handle.isValid()
        or type(node)._check_valid is not _CHECK_VALID
        or "_check_valid" in d
    ):
        node._check_valid()

# Node classes whose data type fallback hook only reads the scene before it calls
# DGNode's, mapped to that hook. With DGNode's own hook nothing runs in between.
_BASE_FALLBACK_HOOK  = DGNode._attr_data_type_fallback
_QUERY_KEEPING_HOOKS = {}


def _keeps_query(node_cls: type) -> bool:
    """True if the fallback hook of `node_cls` reaches DGNode's with the scene and
    the attr unchanged, so the type Attribute.get_data_type queried still holds. Any
    other class or hook (a subclass override, a class-level patch) queries again;
    an instance hook is ruled out by `Attribute.get_data_type` itself."""
    hook = node_cls._attr_data_type_fallback
    if hook is _BASE_FALLBACK_HOOK:
        return True
    # the class's own hook, whose super() call reaches DGNode's unpatched hook
    return (
        _QUERY_KEEPING_HOOKS.get(node_cls) is hook
        and DGNode._attr_data_type_fallback is _BASE_FALLBACK_HOOK
    )


# `rig.nodetypes._base` reads the hook rule (`_vouched_hook`) and DGNode's naming
# (`_dg_named_owner`) through these, bound once DGNode exists, before any patch
# of them can
_base_module._KEEPS_QUERY = _keeps_query
_base_module._DG_NAMING = (
    DGNode.__dict__["_name"],
    DGNode.__dict__["__str__"],
    _CHECK_VALID,
)


# the class of a node-level method plug: rig._internal.plug._MethodPlug
_METHOD_PLUG_CLASS = None


def _method_plug(node: Any, name: str, bound: Any) -> Any:
    """``node.<name>`` where the node has a Maya attr ``name`` and its class a
    public method of that name: the plug ``node.<name>`` builds (the same
    lookup: owner, handles and path naming are a plug's), made a
    ``_MethodPlug`` whose call runs `bound`. When no exact Plug comes out (a
    child of an unindexed multi compound of that name, a ComponentPlug, a
    lookup that raises), `bound`: the bare name is then the method, and
    ``node.<name>()`` keeps working."""
    try:
        plug = type(node).__getattr__(node, name)
    except Exception:
        return bound
    if type(plug) is not _PLUG_CLASS or _METHOD_PLUG_CLASS is None:
        return bound
    return _as_method_plug(plug, _METHOD_PLUG_CLASS, bound)


_base_module._METHOD_PLUG_HOOK = _method_plug


# the public names (user decision 2026-10-17: import leaks hidden)
__all__ = [
    "DGNode",
    "get_short_name",
]
