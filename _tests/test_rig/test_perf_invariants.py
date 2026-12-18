"""Invariants the performance work must keep: the typed cast's dispatch through
the per-type class cache picks the same class, raises the same errors and follows
new class registrations like the name-based path does. A cast that skips the
type check builds the same node object as the constructor, and the node a plug
caches when it is first named behaves as before. ``Attribute.set`` passes the
same ``type`` argument, and raises the same errors, when it skips the type
query. ``Attribute.data_type`` shares a fixed-kind attr's or a typed array
root's type across nodes of a type, and keeps querying every type that can
change. ``Attribute.__init__``
leaves the same instance state without going through ``Plug.__setattr__``. A
plug holds the node object it was read from (the owner rule), and its
children and elements share it, so naming it casts nothing and it raises the
same errors as a fresh plug. ``Attribute.connect`` skips the ``isConnected``
query only for a destination it must find unconnected, with the same result,
errors and scene as the query path. DGNode's data type fallback hook reuses the
type ``Attribute.data_type`` just queried only when no code that could change it
ran in between, and queries again otherwise. ``Attribute.full_name`` reads a
plug owner's name property once (the owner is the node itself since the
round-4a class swap), with the same names and errors."""

import contextlib
import os
import shutil
import sys
import tempfile
from unittest import mock

from maya import cmds
from maya.api import OpenMaya
from rig import (
    AmbiguousNodeError,
    Container,
    InjectionError,
    Node,
    NodeLookupError,
    NodeNotFoundError,
    Plug,
    lock,
    unlock,
)
from rig.nodetypes import Choice, DAGNode, DGNode, Joint, Transform
from rig._internal import journal
from rig.nodetypes import _base
from rig.nodetypes import dg_node as dg_node_module
from rig.nodetypes._base import (
    CUSTOM_TYPE_ATTR,
    _cast,
    _cast_by_name,
    _mobject_to_str,
    get_custom_type,
    is_valid_maya_uid,
    set_custom_type,
)
from rig._internal.plug import ComponentPlug
from rig.spec import Float, Matrix, Vector
from rig._tests._base import MayaTestCase


def _mobject(name):
    sel = OpenMaya.MSelectionList()
    sel.add(name)
    return sel.getDependNode(0)


def _outcome(func, *args):
    """The class and name a cast returns, or the type and message it raises."""
    try:
        node = func(*args)
    except Exception as exc:
        return ("error", type(exc), str(exc))
    return ("ok", type(node), node.get_name())


def _holds_freed_node(plug):
    """True if the node object ``plug`` holds is a node that was freed (by a new
    scene or a reference unload), not just deleted to the undo queue. Only the
    node's handle is read: naming a freed node reads freed memory."""
    # re-pinned (round 4a M4, C8): the owner is the node object itself (no
    # wrapper to unwrap), so its handle is read from its __dict__ directly;
    # re-pinned (round 5 NW6): the handle is `_objhandle` (API 2.0)
    owner  = plug.__dict__["_node"]
    handle = getattr(owner, "__dict__", {}).get("_objhandle")
    return handle is not None and not handle.isAlive()


class TestCastDispatch(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        self._registered = dict(_base._NODE_CLASS_DICT)

    def tearDown(self):
        # drop any class a test registered, then the dispatch it cached
        _base._NODE_CLASS_DICT.clear()
        _base._NODE_CLASS_DICT.update(self._registered)
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        super().tearDown()

    def _sweep_scene(self):
        """About 30 node types plus namespaces, duplicate names and an instance."""
        names = []
        for node_type in (
            "multiplyDivide",
            "plusMinusAverage",
            "condition",
            "reverse",
            "blendColors",
            "clamp",
            "choice",
            "network",
            "objectSet",
            "displayLayer",
            "transform",
            "joint",
            "locator",
            "mesh",
            "nurbsCurve",
            "nurbsSurface",
            "follicle",
            "decomposeMatrix",
            "composeMatrix",
            "multMatrix",
            "remapValue",
            "setRange",
            "distanceBetween",
            "animCurveTL",
        ):
            names.append(cmds.createNode(node_type, name=f"n_{node_type}"))
        cube = cmds.polyCube(name="cube")[0]
        cmds.select(clear=True)
        jnt = cmds.joint(name="jnt")
        cmds.select(clear=True)
        names += [cube, cmds.listRelatives(cube, shapes=True)[0], jnt]
        names += cmds.lattice(cube, name="ffd")
        names += cmds.skinCluster(jnt, cube, name="skin")
        names += cmds.blendShape(cube, name="bs")
        names.append(cmds.polyCube(name="cube", constructionHistory=True)[1])
        cmds.namespace(add="ns")
        names.append(cmds.createNode("transform", name="ns:inNs"))
        names.append(cmds.createNode("transform", name="dup"))
        names.append(cmds.createNode("transform", name="dup", parent=cube))
        top = cmds.createNode("transform", name="T1")
        cmds.createNode("locator", name="S", parent=top)
        cmds.instance(top, name="T2")
        names += ["|T1|S", "T2|S", "time1", "lambert1", "initialShadingGroup"]
        return [cmds.ls(name, long=True)[0] for name in names]

    def test_alias_named_custom_type_attr_takes_legacy_dispatch(self):
        # attributeQuery(exists) matches the alias, so the legacy cast reads
        # the aliased string attr as the custom type and picks Transform
        jnt = cmds.createNode("joint", name="aliased")
        cmds.addAttr(jnt, longName="foo", dataType="string")
        cmds.setAttr(f"{jnt}.foo", "transform", type="string")
        cmds.aliasAttr(CUSTOM_TYPE_ATTR, f"{jnt}.foo")
        self.assertIs(type(Node(jnt)), Transform)
        self.assertEqual(get_custom_type(jnt), "transform")

        expected = type(_cast_by_name(jnt))
        self.assertIs(expected, Transform)
        for obj in (jnt, _mobject(jnt), OpenMaya.MDagPath.getAPathTo(_mobject(jnt))):
            with mock.patch.object(_base, "_cast_by_name", wraps=_cast_by_name) as legacy:
                self.assertIs(type(Node(obj)), expected)
            self.assertEqual(legacy.call_count, 1)

        plain = cmds.createNode("joint", name="plain")
        self.assertIs(type(Node(plain)), Joint)
        self.assertIsNone(get_custom_type(plain))

    def test_new_node_class_invalidates_dispatch_cache(self):
        node = cmds.createNode("multiplyDivide", name="md1")
        self.assertIs(type(Node(node)), DGNode)
        self.assertIs(type(Node(_mobject(node))), DGNode)
        self.assertTrue(_base._CLASS_BY_TYPE)

        class _MultiplyDivide(DGNode):
            NATIVE_NODE_TYPE = "multiplyDivide"

        self.assertFalse(_base._CLASS_BY_TYPE)
        self.assertFalse(_base._CASTABLE_TYPES)
        self.assertIs(type(Node(node)), _MultiplyDivide)
        self.assertIs(type(Node(_mobject(node))), _MultiplyDivide)

    def test_set_custom_type_after_wrap_redispatches(self):
        class _CustomTransform(Transform):
            CUSTOM_NODE_TYPE = "perfInvariantsCustom"

        xform = cmds.createNode("transform", name="xform")
        self.assertIs(type(Node(xform)), Transform)
        self.assertIs(type(Node(_mobject(xform))), Transform)

        set_custom_type(xform, "perfInvariantsCustom")
        self.assertIs(type(Node(xform)), _CustomTransform)
        self.assertIs(type(Node(_mobject(xform))), _CustomTransform)
        self.assertIs(type(Node(cmds.ls(xform, uuid=True)[0])), _CustomTransform)

        other = cmds.createNode("transform", name="other")
        self.assertIs(type(Node(other)), Transform)

    def test_dispatch_equivalence_sweep(self):
        names  = self._sweep_scene()
        inputs = []
        for name in names:
            mobj = _mobject(name)
            inputs.append((name, name))
            inputs.append((mobj, _mobject_to_str(mobj)))
            if mobj.hasFn(OpenMaya.MFn.kDagNode):
                for path in OpenMaya.MDagPath.getAllPathsTo(mobj):
                    inputs.append((path, path.partialPathName()))
        inputs.append(("dup", "dup"))
        inputs.append(("n_transform", "n_transform"))

        for label in ("cold", "warm"):
            if label == "cold":
                _base._CLASS_BY_TYPE.clear()
            for obj, legacy_name in inputs:
                with self.subTest(cache=label, obj=legacy_name, kind=type(obj).__name__):
                    self.assertEqual(
                        _outcome(_cast, obj),
                        _outcome(_cast_by_name, legacy_name),
                    )

    def test_warm_dispatch_makes_no_name_queries(self):
        node = cmds.createNode("multiplyDivide", name="md1")
        Node(node)
        probes = [
            mock.patch.object(cmds, name, wraps=getattr(cmds, name))
            for name in ("ls", "nodeType", "attributeQuery")
        ]
        mocks = [probe.start() for probe in probes]
        try:
            self.assertIs(type(Node(node)), DGNode)
            self.assertIs(type(Node(_mobject(node))), DGNode)
        finally:
            for probe in probes:
                probe.stop()
        self.assertEqual([m.call_count for m in mocks], [0, 0, 0])

    def test_cast_error_messages_unchanged(self):
        # re-pinned (round 4b NC1): the cast core's errors are unchanged, and
        # Node() raises the lookup family instead of the cast's Maya text
        # (each one still a TypeError and a ValueError)
        cmds.createNode("transform", name="dup")
        cmds.createNode("transform", name="dup", parent=cmds.createNode("transform"))
        for name, cls, text in (
            ("nope", NodeNotFoundError, "no node named 'nope'"),
            ("dup", AmbiguousNodeError, "'dup' is ambiguous: it names 2 nodes: "),
            ("", NodeNotFoundError, "no node named ''"),
            ("|", NodeNotFoundError, "no node named '|'"),
            ("du*", NodeLookupError, "'du*' is a pattern, not a node name"),
        ):
            with self.subTest(name=name):
                expected = _outcome(_cast_by_name, name)
                self.assertEqual(expected[0], "error")
                self.assertEqual(_outcome(_cast, name), expected)
                outcome = _outcome(Node, name)
                self.assertEqual(outcome[:2], ("error", cls))
                self.assertTrue(issubclass(cls, TypeError) and issubclass(cls, ValueError))
                self.assertTrue(outcome[2].startswith(text), outcome[2])

        for unknown in (
            "DEADBEEF-0000-4000-8000-000000000000",
            "abcdefabcdefabcdefabcdefabcdefab",
        ):
            with self.subTest(uid=unknown):
                self.assertTrue(is_valid_maya_uid(unknown))
                self.assertEqual(
                    _outcome(_cast, unknown),
                    ("error", TypeError, f"No object matches uuid: {unknown}."),
                )
                with self.assertRaises(TypeError) as ctx:
                    Node(unknown)
                self.assertIs(type(ctx.exception), NodeNotFoundError)
                self.assertEqual(str(ctx.exception), f"no node has the uuid {unknown!r}")

    def test_deleted_node_mobject_casts_by_name(self):
        cmds.undoInfo(state=True, infinity=True)
        Node(_mobject(cmds.createNode("multiplyDivide")))
        held = _mobject(cmds.createNode("multiplyDivide", name="foo"))
        cmds.delete("foo")
        self.assertEqual(
            _outcome(_cast, held),
            ("error", TypeError, "No object matches name: foo"),
        )
        cmds.createNode("transform", name="foo")
        self.assertEqual(_outcome(_cast, held), ("ok", Transform, "foo"))

        # a deleted node's type never caches the class of the node that took
        # its name
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        held = _mobject(cmds.createNode("multiplyDivide", name="bar"))
        cmds.delete("bar")
        cmds.createNode("transform", name="bar")
        self.assertEqual(_outcome(_cast, held), ("ok", Transform, "bar"))
        fresh = cmds.createNode("multiplyDivide", name="fresh")
        self.assertEqual(_outcome(_cast, fresh), ("ok", DGNode, "fresh"))
        self.assertEqual(_outcome(_cast, _mobject(fresh)), ("ok", DGNode, "fresh"))

    def test_undone_node_dag_path_casts_by_name(self):
        cmds.undoInfo(state=True, infinity=True)
        Node(cmds.createNode("transform"))
        cmds.undoInfo(openChunk=True)
        cmds.createNode("transform", name="undoneT")
        cmds.undoInfo(closeChunk=True)
        sel = OpenMaya.MSelectionList()
        sel.add("undoneT")
        path = sel.getDagPath(0)
        held = sel.getDependNode(0)
        cmds.undo()
        for obj in (path, held):
            self.assertEqual(
                _outcome(_cast, obj),
                ("error", TypeError, "No object matches name: undoneT"),
            )

    def test_deleted_joint_mobject_casts_the_node_that_took_its_name(self):
        cmds.undoInfo(state=True, infinity=True)
        Node(_mobject(cmds.createNode("joint")))
        jnt  = cmds.createNode("joint", name="foo")
        held = _mobject(jnt)
        plug = OpenMaya.MFnDependencyNode(held).findPlug("translateX", False)
        cmds.delete(jnt)
        cmds.createNode("transform", name="foo")
        self.assertEqual(_outcome(_cast, held), ("ok", Transform, "foo"))
        # re-pinned (round 3b review): a plug built from an MPlug of a node
        # deleted to the undo queue can take no handle of it (a deleted node is
        # not found by name), so it raises the deleted node's "already
        # deleted!" when it is built; it read the node that took the name
        # ("foo.translateX"), or another one once the deleted node was freed
        with self.assertRaises(RuntimeError) as ctx:
            Plug(plug)
        self.assertEqual(str(ctx.exception), "foo already deleted!")


def _node_state(node):
    """Everything a node object holds, in the order its constructor set it."""
    state = {
        "class": type(node),
        "keys":  list(vars(node)),
        "fn":    type(node._fn_set),
        "name":  node.get_name(),
        # re-pinned (round 5 NW6): the node handle (API 2.0), in place of the
        # API 1.0 fn set and handle: of the same node, and valid
        "handle": (node._objhandle.hashCode(), node._objhandle.isValid()),
        "attrs":  node._attr_dict,
    }
    if "_mdagpath" in vars(node):
        state["path"] = node._mdagpath.fullPathName()
    return state


class TestCheckedTypeConstruction(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        self._registered = dict(_base._NODE_CLASS_DICT)

    def tearDown(self):
        _base._NODE_CLASS_DICT.clear()
        _base._NODE_CLASS_DICT.update(self._registered)
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        super().tearDown()

    def test_checked_type_cast_matches_constructor(self):
        names = [
            cmds.createNode(node_type, name=f"n_{node_type}")
            for node_type in (
                "multiplyDivide",
                "network",
                "choice",
                "objectSet",
                "displayLayer",
                "transform",
                "joint",
                "locator",
                "follicle",
            )
        ]
        cube = cmds.polyCube(name="cube")[0]
        names += [cube, cmds.listRelatives(cube, shapes=True)[0]]
        cmds.namespace(add="ns")
        names.append(cmds.createNode("transform", name="ns:inNs"))
        names.append(cmds.createNode("transform", name="dup"))
        names.append(cmds.createNode("transform", name="dup", parent=cube))
        top = cmds.createNode("transform", name="T1")
        cmds.createNode("locator", name="S", parent=top)
        cmds.instance(top, name="T2")
        names += ["|T1|S", "T2|S"]
        for name in cmds.ls(names, long=True):
            with self.subTest(node=name):
                mobj  = _mobject(name)
                first = Node(mobj)
                again = Node(mobj)
                built = type(first)(_mobject_to_str(mobj))
                self.assertEqual(_node_state(again), _node_state(built))
                self.assertEqual(_node_state(again), _node_state(first))
                self.assertTrue(again._mobject == built._mobject)

    def test_checked_type_cast_skips_type_queries(self):
        for node_type, cls in (("transform", Transform), ("joint", Joint)):
            with self.subTest(node_type=node_type):
                first = cmds.createNode(node_type)
                other = cmds.createNode(node_type)
                Node(_mobject(first))
                probes = [
                    mock.patch.object(cmds, name, wraps=getattr(cmds, name))
                    for name in ("nodeType", "objectType", "attributeQuery")
                ]
                mocks = [probe.start() for probe in probes]
                try:
                    self.assertIs(type(Node(_mobject(other))), cls)
                finally:
                    for probe in probes:
                        probe.stop()
                self.assertEqual([m.call_count for m in mocks], [0, 0, 0])

    def test_first_cast_of_a_type_runs_the_constructor(self):
        xform = cmds.createNode("transform")
        Node(_mobject(xform))
        _base._CASTABLE_TYPES.clear()
        with mock.patch.object(cmds, "nodeType", wraps=cmds.nodeType) as node_type:
            self.assertIs(type(Node(_mobject(xform))), Transform)
        self.assertGreater(node_type.call_count, 0)
        with mock.patch.object(cmds, "nodeType", wraps=cmds.nodeType) as node_type:
            self.assertIs(type(Node(_mobject(xform))), Transform)
        self.assertEqual(node_type.call_count, 0)

    def test_class_with_its_own_constructor_or_type_check_runs_them(self):
        class _Network(DGNode):
            NATIVE_NODE_TYPE = "network"
            # re-pinned (user decision 2026-10-16, class data): a node class keeps
            # Python state under a '_' name
            _inits = 0

            def __init__(self, node):
                type(self)._inits += 1
                super().__init__(node)

        class _Condition(DGNode):
            NATIVE_NODE_TYPE = "condition"
            _checks          = 0

            @classmethod
            def is_type(cls, node_name, failfast=False, **kwargs):
                cls._checks += 1
                return super().is_type(node_name, failfast=failfast, **kwargs)

        for node_type, cls, counter in (
            ("network", _Network, "_inits"),
            ("condition", _Condition, "_checks"),
        ):
            with self.subTest(node_type=node_type):
                nodes = [cmds.createNode(node_type) for _ in range(2)]
                for name in nodes + nodes:
                    self.assertIs(type(Node(_mobject(name))), cls)
                self.assertEqual(getattr(cls, counter), 4)

    def test_plug_name_tracks_rename_reparent_namespace_instance(self):
        a    = cmds.createNode("transform", name="A")
        b    = cmds.createNode("transform", name="B")
        c    = cmds.createNode("transform", name="C", parent=a)
        plug = Node(c).tx
        held = Plug(plug.get_mplug())
        self.assertEqual(str(plug), "C.translateX")

        steps = (
            (lambda: cmds.rename(c, "C2"), "C2.translateX"),
            (lambda: cmds.parent("A|C2", b), "C2.translateX"),
            (
                lambda: cmds.createNode("transform", name="C2", parent=a),
                "B|C2.translateX",
            ),
            (lambda: cmds.namespace(add="ns"), "B|C2.translateX"),
            (lambda: cmds.rename("B|C2", "ns:C3"), "ns:C3.translateX"),
            (lambda: cmds.instance(b), "B|ns:C3.translateX"),
        )
        for change, expected in steps:
            change()
            with self.subTest(expected=expected):
                self.assertEqual(str(plug), expected)
                self.assertEqual(str(held), expected)
                self.assertEqual(str(Plug(plug.get_mplug())), expected)

        top = cmds.createNode("transform", name="T1")
        cmds.createNode("transform", name="S", parent=top)
        other = cmds.createNode("transform", name="T2")
        cmds.parent("T1|S", other, add=True, relative=True)
        self.assertEqual(str(Node("|T2|S").visibility), "T2|S.visibility")
        self.assertEqual(Node("|T2|S").visibility.get_node().get_long_name(), "|T2|S")

    def test_named_plug_keeps_its_node_after_delete(self):
        cmds.undoInfo(state=True, infinity=True)
        for node_type, attr in (("multiplyDivide", "input1X"), ("transform", "tx")):
            with self.subTest(node_type=node_type):
                Node(_mobject(cmds.createNode(node_type)))
                name  = cmds.createNode(node_type, name=f"gone_{node_type}")
                named = Plug(f"{name}.{attr}")
                fresh = Plug(named.get_mplug())
                str(named)
                owner = named.get_node()
                cmds.delete(name)

                # (re-pinned, user decision 6C 2026-10-17: a plug's name as rig reads it, `_name_of`; str() is marked)
                with self.assertRaises(RuntimeError) as ctx:
                    _base._name_of(named)
                self.assertEqual(str(ctx.exception), f"{name} already deleted!")
                self.assertEqual(str(named), f"{name}.{attr} (deleted)")
                self.assertIs(named.get_node(), owner)
                self.assertFalse(owner.is_valid())
                # re-pinned (round 3b): a plug built from an MPlug, never asked
                # for its node, checks the handle of its node it took and raises
                # the deleted node's "already deleted!" (it raised a TypeError or
                # a ValueError casting the deleted node)
                with self.assertRaises(RuntimeError) as ctx:
                    _base._name_of(fresh)  # (re-pinned, user decision 6C 2026-10-17: rig's name reader; str() is marked)
                self.assertEqual(str(ctx.exception), f"{name} already deleted!")

                cmds.undo()
                self.assertTrue(str(named).startswith(f"{name}."))
                self.assertIs(named.get_node(), owner)

    def test_uncastable_owner_still_raises(self):
        cube  = cmds.polyCube(name="cube")[0]
        shape = cmds.listRelatives(cube, shapes=True)[0]
        empty = cmds.createNode("mesh", name="emptyShape")
        for _ in range(2):
            self.assertEqual(str(Plug(f"{shape}.visibility")), f"{shape}.visibility")
            with self.assertRaises(ValueError) as ctx:
                str(Plug(f"{empty}.visibility"))
            self.assertEqual(
                str(ctx.exception), "object is incompatible with MFnMesh constructor"
            )

    def test_plug_hash_is_one_key(self):
        # Round 3, decision D-B: a plug hashes by its Maya plug (no longer
        # v2.0.0a2's value), so a rename keeps the key (it was the node's name
        # plus the alias). Step S2 used the node's API 1.0
        # MObjectHandle hashCode, which Maya hands to a node made after a freed
        # one, so a plug of the freed node and one of the new node shared a key
        # (the review of 29a4128); the node part is now a serial that is never
        # reused (see `_node_serial`). The value is still pinned: every spelling
        # of one plug hashes the same.
        from rig.nodetypes._base import _node_serial

        def hash_code(node_name):
            return _node_serial(Node(node_name))

        md  = cmds.createNode("multiplyDivide", name="md1")
        grp = cmds.createNode("transform", name="grp")
        cmds.createNode("transform", name="dup")
        cmds.createNode("transform", name="dup", parent=grp)
        for plug, node_name, alias in (
            (Plug(f"{md}.input1X"), "md1", "input1X"),
            (Node("grp|dup").tx, "grp|dup", "translateX"),
            (Plug(Node("grp|dup").ty.get_mplug()), "grp|dup", "translateY"),
        ):
            with self.subTest(plug=node_name):
                self.assertEqual(hash(plug), hash((hash_code(node_name), alias)))


def _type_queries(probe):
    """The ``cmds.getAttr(..., type=True)`` calls a spy recorded."""
    return [call for call in probe.call_args_list if call.kwargs.get("type")]


class TestSetTypeArgument(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def _set_kwargs(self, attr, *args):
        """The keyword arguments ``attr.set(*args)`` hands to cmds.setAttr()."""
        with mock.patch.object(cmds, "setAttr", wraps=cmds.setAttr) as probe:
            attr.set(*args)
        return probe.call_args.kwargs

    def test_set_on_array_element_child_keeps_legacy_error(self):
        for node_type, attr in (
            ("timeEditorClip", "layer[0].layerWeight"),
            ("timeEditorTracks", "crossfade[0].crossfadeMode"),
        ):
            with self.subTest(node_type=node_type):
                try:
                    name = f"{cmds.createNode(node_type)}.{attr}"
                except RuntimeError:
                    self.skipTest(f"{node_type} is unavailable")
                try:
                    cmds.getAttr(name, type=True)
                except RuntimeError as exc:
                    message = str(exc)
                else:
                    self.skipTest(f"getAttr(type=True) resolves {name}")

                plug = Plug(name)
                with self.assertRaises(InjectionError) as ctx:
                    plug << 0.5
                self.assertEqual(str(ctx.exception), f"Cannot set {name!r}: {message}")
                with self.assertRaises(RuntimeError) as ctx:
                    plug.set(0.25)
                self.assertNotIsInstance(ctx.exception, InjectionError)
                self.assertEqual(str(ctx.exception), message)
                # Re-pinned (features step 3, lock): ``plug << lock`` is
                # ``plug.lock()``, ``setAttr -lock`` with no type query, so it
                # locks the plug the type query cannot read (v2.0.0a2's modifier
                # went through Attribute.set, logged that error at DEBUG and left
                # the plug unlocked)
                with self.assertNoLogs("rig.spec._base", level="DEBUG"):
                    self.assertIs(plug << lock, plug)
                self.assertTrue(cmds.getAttr(name, lock=True))
                self.assertIs(plug << unlock, plug)
                self.assertFalse(cmds.getAttr(name, lock=True))

    def test_lock_modifier_on_array_element_child(self):
        net = cmds.createNode("network", name="net")
        cmds.addAttr(net, ln="items", at="compound", nc=1, multi=True)
        cmds.addAttr(net, ln="weight", at="double", p="items")
        plug = Plug("net.items[3].weight")
        with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
            self.assertIs(plug << lock, plug)
        # re-pinned (features step 3, lock): 1 -> 0, ``plug.lock()`` reads no
        # attribute type (it was Attribute.set's type query)
        self.assertEqual(len(_type_queries(probe)), 0)
        self.assertTrue(cmds.getAttr("net.items[3].weight", lock=True))
        self.assertEqual(cmds.getAttr("net.items", multiIndices=True), [3])

    def test_scalar_set_makes_no_type_query(self):
        loc = Node.create("transform", name="loc")
        net = cmds.createNode("network", name="net")
        cmds.addAttr(net, ln="dbl", at="double")
        cmds.addAttr(net, ln="enm", at="enum", en="a:b")
        cmds.addAttr(net, ln="cmp", at="double3")
        for axis in "XYZ":
            cmds.addAttr(net, ln=f"cmp{axis}", at="double", p="cmp")
        net = Node(net)
        with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
            loc.tx.set(1.0)
            loc.ry.set(45.0)
            loc.v.set(False)
            net.dbl.set(2.5)
            net.enm.set(1)
            net.cmpY.set(3.0)
            net.cmp.set(1.0, 2.0, 3.0)
            loc.tz << lock
        self.assertEqual(_type_queries(probe),    [])
        self.assertEqual(cmds.getAttr("loc.tx"),  1.0)
        self.assertEqual(cmds.getAttr("net.cmp"), [(1.0, 2.0, 3.0)])
        self.assertEqual(cmds.getAttr("net.dbl"), 2.5)
        self.assertTrue(cmds.getAttr("loc.tz", lock=True))

    def test_matrix_set_still_passes_type(self):
        net = cmds.createNode("network", name="net")
        cmds.addAttr(net, ln="dtm", dt="matrix")
        cmds.addAttr(net, ln="atm", at="matrix")
        cmds.addAttr(net, ln="flm", at="fltMatrix")
        cmds.addAttr(net, ln="str", dt="string")
        cmds.addAttr(net, ln="dbl", at="double")
        net      = Node(net)
        identity = [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1]
        for attr, args, expected in (
            (net.dtm, identity, {"type": "matrix"}),
            (net.atm, identity, {"type": "matrix"}),
            (net.flm, identity, {"type": "matrix"}),
            (net.str, ["text"], {"type": "string"}),
            (net.dbl, [1.5], {}),
        ):
            # the cmds route's kwargs (R5 D3: a double's set takes the API, journaled)
            with self.subTest(attr=str(attr)), mock.patch.object(journal, "API_EDITS", False):
                self.assertEqual(self._set_kwargs(attr, *args), expected)
        self.assertEqual(cmds.getAttr("net.dtm")[12:15], [2.0, 3.0, 4.0])

    def test_set_on_a_readded_matrix_attr_passes_type(self):
        matrix = [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2, 3, 4, 1]
        net    = Node(cmds.createNode("network", name="net"))
        for spec in (Float("foo"), Vector("foo")):
            net << spec
            plug = net.foo
            # another type: replaced only when asked (round 4b NC8)
            net << Matrix("foo", overwrite=True)
            self.assertEqual(self._set_kwargs(plug, *matrix), {"type": "matrix"})
            self.assertEqual(cmds.getAttr("net.foo"), matrix)
            cmds.deleteAttr("net.foo")

        for flags in ({"dt": "matrix"}, {"at": "matrix"}, {"at": "fltMatrix"}):
            cmds.addAttr("net", ln="foo", at="double")
            plug = net.foo
            cmds.deleteAttr("net.foo")
            cmds.addAttr("net", ln="foo", **flags)
            plug.set(matrix)
            self.assertEqual(cmds.getAttr("net.foo"), matrix)
            cmds.deleteAttr("net.foo")

    def test_set_under_array_element_keeps_type_query(self):
        net = cmds.createNode("network", name="net")
        cmds.addAttr(net, ln="items", at="compound", nc=2, multi=True)
        cmds.addAttr(net, ln="weight", at="double", p="items")
        cmds.addAttr(net, ln="pos", at="double3", p="items")
        for axis in "XYZ":
            cmds.addAttr(net, ln=f"pos{axis}", at="double", p="pos")
        cmds.addAttr(net, ln="dbls", at="double", multi=True)
        for name in ("net.items[0].weight", "net.items[0].pos.posX", "net.dbls[2]"):
            plug = Plug(name)
            with self.subTest(plug=name):
                with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
                    plug.set(0.5)
                self.assertEqual(len(_type_queries(probe)), 1)
                self.assertEqual(cmds.getAttr(name), 0.5)

    def test_set_errors_match_the_type_query_path(self):
        def outcome(action):
            try:
                action()
            except Exception as exc:
                return (type(exc), str(exc))
            return None

        def network(name):
            node = cmds.createNode("network", name=name)
            cmds.addAttr(node, ln="dbl", at="double")
            cmds.addAttr(node, ln="cmp", at="double3")
            for axis in "XYZ":
                cmds.addAttr(node, ln=f"cmp{axis}", at="double", p="cmp")
            return node

        cmds.undoInfo(state=True, infinity=True)
        network("net")
        loc = Node.create("transform", name="loc")
        cmds.connectAttr("net.dbl", "loc.tx")
        # The deleted-node case gets a node of its own: deleting net would
        # also disconnect loc.tx and leave the other cases no node to set.
        gone = Plug(f"{network('gone')}.cmpY")
        str(gone)
        cmds.delete("gone")
        # re-pinned (user decision 2026-12-17, two additions to set): one number on a
        # compound of plain numbers sets every child, on both paths (it raised Maya's
        # "Error reading data element number 2"); two numbers for three children still raise
        cases = [
            (lambda: loc.tx.set(1.0), True),  # connected destination
            (lambda: Plug("net.dbl").set("text"), True),
            (lambda: Plug("net.cmp").set(1.0), False),
            (lambda: Plug("net.cmp").set(1.0, 2.0), True),
            (lambda: Plug("net.cmpX").set(1.0, 2.0), False),  # Maya drops the extra value
            (lambda: Plug("net.dbl").set(), False),  # no value: Maya sets nothing
            (lambda: gone.set(1.0), True),
        ]
        self.assertTrue(cmds.isConnected("net.dbl", "loc.tx"))
        for index, (action, raises) in enumerate(cases):
            with self.subTest(case=index):
                fast = outcome(action)
                with mock.patch.object(
                    _base.Attribute, "_is_fixed_kind_outside_array", return_value=False
                ):
                    legacy = outcome(action)
                self.assertEqual(fast, legacy)
                self.assertEqual(fast is not None, raises)
        self.assertTrue(cmds.isConnected("net.dbl", "loc.tx"))
        self.assertEqual(cmds.getAttr("net.cmp"), [(1.0, 1.0, 1.0)])

    def test_set_on_a_connected_destination_keeps_the_connection(self):
        net = cmds.createNode("network", name="net")
        cmds.addAttr(net, ln="dbl", at="double")
        cmds.setAttr("net.dbl", 7.0)
        loc = Node.create("transform", name="loc")
        cmds.connectAttr("net.dbl", "loc.tx")
        message = "setAttr: The attribute 'loc.translateX' is locked or connected and cannot be modified.\n"
        for lookup, plug in (
            ("loc.tx", loc.tx),
            ("Plug('loc.tx')", Plug("loc.tx")),
            ("Plug('loc.translateX')", Plug("loc.translateX")),
        ):
            with self.subTest(lookup=lookup):
                with self.assertRaises(RuntimeError) as ctx:
                    plug.set(1.0)
                self.assertEqual(str(ctx.exception), message)
                self.assertTrue(cmds.isConnected("net.dbl", "loc.tx"))
                self.assertEqual(cmds.getAttr("loc.tx"), 7.0)
        # ``<<`` breaks the incoming connection to assign the value
        self.assertEqual(str(loc.tx << 4.0), "loc.translateX")
        self.assertFalse(cmds.isConnected("net.dbl", "loc.tx"))
        self.assertEqual(cmds.getAttr("loc.tx"), 4.0)
        self.assertEqual(cmds.getAttr("net.dbl"), 7.0)


class TestStaticDataTypeCache(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        _base._STATIC_DATA_TYPE.clear()

    def _data_type(self, name):
        """The data type of a fresh ``Plug(name)`` and the type queries it made."""
        with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
            typ = Plug(name).get_data_type()
        return typ, len(_type_queries(probe))

    def test_static_data_type_cache_hit(self):
        first  = cmds.createNode("multiplyDivide")
        second = cmds.createNode("multiplyDivide")
        mult_a = cmds.createNode("multMatrix")
        mult_b = cmds.createNode("multMatrix")
        for attr in ("input1X", "input1", "operation", "message"):
            with self.subTest(attr=attr):
                expected = cmds.getAttr(f"{second}.{attr}", type=True)
                self.assertEqual(self._data_type(f"{first}.{attr}"), (expected, 1))
                self.assertEqual(self._data_type(f"{second}.{attr}"), (expected, 0))
        self.assertEqual(self._data_type(f"{mult_a}.matrixIn"),    ("compound", 1))
        self.assertEqual(self._data_type(f"{mult_b}.matrixIn"),    ("compound", 0))
        self.assertEqual(self._data_type(f"{mult_a}.matrixSum"),   ("matrix", 1))
        self.assertEqual(self._data_type(f"{mult_b}.matrixSum"),   ("matrix", 0))
        self.assertEqual(self._data_type(f"{mult_b}.matrixIn[0]"), ("matrix", 1))
        self.assertEqual(self._data_type(f"{mult_b}.matrixIn[0]"), ("matrix", 1))

    def test_choice_output_type_never_cached(self):
        pick = Node.create("choice", name="pick")
        loc  = Node.create("transform", name="loc")
        cmds.connectAttr("loc.translate", "pick.input[0]")
        cmds.connectAttr("loc.worldMatrix[0]", "pick.input[1]")
        self.assertIsNone(pick.output._static_type_key())
        for selector, expected in ((0, "double3"), (1, "matrix"), (0, "double3")):
            with self.subTest(selector=selector):
                pick.selector.set(selector)
                self.assertEqual(pick.output.get_data_type(), expected)
                typ, queries = self._data_type("pick.output")
                self.assertEqual(typ, expected)
                self.assertGreaterEqual(queries, 1)
        cmds.disconnectAttr("loc.translate", "pick.input[0]")
        cmds.connectAttr("loc.worldMatrix[0]", "pick.input[0]", force=True)
        pick.selector.set(0)
        self.assertEqual(pick.output.get_data_type(), "matrix")
        self.assertEqual(loc.worldMatrix.get_data_type(), "matrix")

    def test_dynamic_attr_readd_new_type(self):
        net = cmds.createNode("network", name="net")
        cmds.addAttr(net, ln="foo", at="double")
        held = Plug("net.foo")
        self.assertIsNone(held._static_type_key())
        self.assertEqual(held.get_data_type(), "double")
        cmds.deleteAttr("net.foo")
        cmds.addAttr(net, ln="foo", dt="string")
        self.assertEqual(self._data_type("net.foo"), ("string", 1))
        self.assertEqual(self._data_type("net.foo"), ("string", 1))

    def test_extension_attr_readd_new_type(self):
        def delete_extension():
            cmds.deleteExtension(
                nodeType="network", attribute="perfExt", forceDelete=True
            )

        try:
            cmds.addExtension(nodeType="network", longName="perfExt", at="double")
            cmds.createNode("network", name="netA")
            self.assertIsNone(Plug("netA.perfExt")._static_type_key())
            self.assertEqual(Plug("netA.perfExt").get_data_type(), "double")
            delete_extension()
            cmds.addExtension(nodeType="network", longName="perfExt", at="enum", en="a:b")
            cmds.createNode("network", name="netB")
            self.assertEqual(self._data_type("netB.perfExt"), ("enum", 1))
            self.assertEqual(self._data_type("netA.perfExt"), ("enum", 1))
        finally:
            if cmds.attributeQuery("perfExt", type="network", exists=True):
                delete_extension()
        md = cmds.createNode("multiplyDivide")
        self.assertIsNotNone(Plug(f"{md}.input1X")._static_type_key())

    def test_element_subtree_not_cached(self):
        # re-pinned in place by round 6 step S1 (the static type cache answers
        # for a numeric kind under an element): these plugs are now shared, one
        # query for the first, none after it, made element or new
        pma = cmds.createNode("plusMinusAverage", name="pma")
        cmds.setAttr("pma.input3D[2]", 1, 2, 3)
        for name, other in (
            ("pma.input3D[2]", "pma.input3D[7]"),
            ("pma.input3D[2].input3Dx", "pma.input3D[5].input3Dx"),
            ("pma.input1D[0]", "pma.input1D[3]"),
        ):
            with self.subTest(plug=name):
                self.assertIsNotNone(Plug(name)._static_type_key())
                expected = cmds.getAttr(name, type=True)
                self.assertEqual(self._data_type(name),          (expected, 1))
                self.assertEqual(self._data_type(name),          (expected, 0))
                self.assertEqual(cmds.getAttr(other, type=True), expected)
                self.assertEqual(self._data_type(other),         (expected, 0))
        self.assertIsNotNone(Plug(f"{pma}.input3D")._static_type_key())
        self.assertEqual(self._data_type("pma.input3D"), ("compound", 1))
        self.assertEqual(self._data_type("pma.input3D"), ("compound", 0))

    def test_element_numeric_kinds_answer_from_the_cache(self):
        # round 6, S1: a new and a made element, and a numeric child under an
        # element, answer as getAttr does, with no query after the first
        mul = cmds.createNode("multiply", name="mul")
        add = cmds.createNode("sum", name="add")
        pma = cmds.createNode("plusMinusAverage", name="pma")
        cmds.setAttr("mul.input[1]", 2.0)
        cmds.setAttr("add.input[0]", 1.0)
        cmds.setAttr("pma.input3D[0]", 1, 2, 3)
        groups = (
            ("mul.input[1]", "mul.input[4]"),     # made, then new
            ("add.input[6]", "add.input[0]"),     # new, then made
            ("pma.input3D[3]", "pma.input3D[0]"),
            ("pma.input3D[0].input3Dy", "pma.input3D[9].input3Dy"),
        )
        for first, second in groups:
            with self.subTest(plug=first):
                expected = cmds.getAttr(first, type=True)
                self.assertEqual(cmds.getAttr(second, type=True), expected)
                self.assertEqual(self._data_type(first),          (expected, 1))
                self.assertEqual(self._data_type(second),         (expected, 0))
                self.assertEqual(self._data_type(first),          (expected, 0))
        # the element key is not the root's
        self.assertNotEqual(
            Plug("mul.input")._static_type_key(), Plug("mul.input[0]")._static_type_key()
        )
        self.assertEqual(self._data_type("mul.input")[1], 1)

    def test_a_cache_hit_still_makes_a_missing_element(self):
        # round 6, S1: getAttr -type makes a missing element (it stays after an
        # undo); a cache hit makes the same elements, with no query
        cmds.undoInfo(state=True, infinity=True)
        cmds.createNode("plusMinusAverage", name="warm")
        # re-pinned in place (round 6 final fix, review finding 2): a hit repeats
        # what a query did in the same element state, so each warm query starts
        # from a missing element (input3D[1], not the input3D[0] just made)
        for name in ("warm.input1D[0]", "warm.input3D[0]", "warm.input3D[1].input3Dx"):
            self.assertEqual(self._data_type(name)[1], 1)
        for ref, hit in (("ref", "hit"), ("ref2", "hit2")):
            for node in (ref, hit):
                cmds.createNode("plusMinusAverage", name=node)
            for sub in ("input1D[4]", "input3D[7]", "input3D[9].input3Dx"):
                with self.subTest(sub=sub, undo=ref == "ref2"):
                    cmds.undoInfo(openChunk=True)
                    try:
                        expected = cmds.getAttr(f"{ref}.{sub}", type=True)
                        self.assertEqual(self._data_type(f"{hit}.{sub}"), (expected, 0))
                        cmds.setAttr(f"{ref}.nodeState", 0)
                        cmds.setAttr(f"{hit}.nodeState", 0)
                    finally:
                        cmds.undoInfo(closeChunk=True)
                    if ref == "ref2":
                        cmds.undo()
                    for array in ("input1D", "input3D"):
                        self.assertEqual(
                            cmds.getAttr(f"{hit}.{array}", multiIndices=True),
                            cmds.getAttr(f"{ref}.{array}", multiIndices=True),
                        )

    def test_a_cache_hit_makes_no_element_the_query_did_not_make(self):
        # round 6 final fix (review finding 2): getAttr -type on a deformer's
        # weightList[i].weights[j] makes no weightList element; a cache hit
        # makes none either (it made one through MPlug.asDouble)
        def deformer(kind):
            cube = cmds.polyCube()[0]
            if kind == "cluster":
                return cmds.cluster(cube)[0]
            if kind == "softMod":
                return cmds.softMod(cube)[0]
            if kind == "blendShape":
                return cmds.blendShape(cube)[0]
            return cmds.deformer(cube, type=kind)[0]

        for kind in ("cluster", "deltaMush", "softMod", "blendShape", "tension"):
            with self.subTest(kind=kind):
                warm = deformer(kind)
                self._data_type(f"{warm}.weightList[3].weights[2]")
                for sub in ("weightList[5].weights[2]", "weightList[0].weights[7]"):
                    ref, hit = deformer(kind), deformer(kind)
                    expected = cmds.getAttr(f"{ref}.{sub}", type=True)
                    self.assertEqual(Plug(f"{hit}.{sub}").get_data_type(), expected)
                    self.assertEqual(
                        cmds.getAttr(f"{hit}.weightList", multiIndices=True),
                        cmds.getAttr(f"{ref}.weightList", multiIndices=True),
                    )
                # a state seen before answers with no query
                ref, again = deformer(kind), deformer(kind)
                sub      = "weightList[6].weights[2]"
                expected = cmds.getAttr(f"{ref}.{sub}", type=True)
                self.assertEqual(self._data_type(f"{again}.{sub}"), (expected, 0))
                self.assertEqual(
                    cmds.getAttr(f"{again}.weightList", multiIndices=True),
                    cmds.getAttr(f"{ref}.weightList", multiIndices=True),
                )
        # a bare cluster (no geometry): the same
        for node in ("bare_warm", "bare_ref", "bare_hit"):
            cmds.createNode("cluster", name=node)
        self._data_type("bare_warm.weightList[3].weights[2]")
        expected = cmds.getAttr("bare_ref.weightList[4].weights[1]", type=True)
        self.assertEqual(self._data_type("bare_hit.weightList[4].weights[1]"), (expected, 0))
        self.assertEqual(
            cmds.getAttr("bare_hit.weightList", multiIndices=True),
            cmds.getAttr("bare_ref.weightList", multiIndices=True),
        )

    def test_element_other_kinds_still_query(self):
        # round 6, S1: matrix, generic, typed, message and dynamic kinds under
        # an element are never shared
        mm = cmds.createNode("multMatrix", name="mm")
        cmds.createNode("choice", name="pick")
        net = cmds.createNode("network", name="net")
        cmds.addAttr(net, ln="dyn", at="double", multi=True)
        cmds.setAttr("net.dyn[0]", 1.0)
        cmds.polyCube(name="cube")
        cluster = cmds.cluster("cube")[0]
        objset  = cmds.sets(empty=True, name="objs")
        for name in (
            f"{mm}.matrixIn[0]",
            "pick.input[0]",
            f"{cluster}.input[0].inputGeometry",
            f"{objset}.dagSetMembers[0]",
            "net.dyn[0]",
        ):
            with self.subTest(plug=name):
                self.assertIsNone(Plug(name)._static_type_key())
                expected = _legacy_data_type_outcome(Plug(name))
                for _ in range(2):
                    self.assertEqual(_data_type_outcome(Plug(name)), expected)
                    if not isinstance(expected, tuple):
                        self.assertEqual(self._data_type(name), (expected, 1))

    def test_plugin_load_clears_the_element_entries(self):
        for plugin in ("invertShape", "curveWarp", "quatNodes"):
            if not cmds.pluginInfo(plugin, query=True, loaded=True):
                break
        else:
            self.skipTest("no unloaded plug-in to load")
        cmds.createNode("multiply", name="mul")
        try:
            self.assertEqual(self._data_type("mul.input[0]")[1], 1)
            self.assertTrue(any(key[-1] for key in _base._STATIC_DATA_TYPE))
            cmds.loadPlugin(plugin, quiet=True)
            self.assertEqual(_base._STATIC_DATA_TYPE, {})
            self.assertEqual(_base._ELEMENT_MADE, {})
            # re-pinned in place (round 6 final fix, review finding 2): a hit
            # repeats what a query did in the same element state, so the warm
            # query is on a missing element (input[1], not the input[0] made above)
            self.assertEqual(self._data_type("mul.input[1]")[1], 1)
            self.assertEqual(self._data_type("mul.input[2]")[1], 0)
        finally:
            cmds.unloadPlugin(plugin)
        self.assertEqual(_base._STATIC_DATA_TYPE, {})
        self.assertEqual(self._data_type("mul.input[2]")[1], 1)

    def test_deleted_plug_raises_despite_cache(self):
        def outcome(plug):
            try:
                typ = plug.get_data_type()
            except Exception as exc:
                return (type(exc), str(exc))
            return typ

        cmds.undoInfo(state=True, infinity=True)
        cmds.createNode("multiplyDivide", name="warm")
        self.assertEqual(self._data_type("warm.input1X"), ("float", 1))
        name  = cmds.createNode("multiplyDivide", name="gone")
        named = Plug(f"{name}.input1X")
        fresh = Plug(named.get_mplug())
        str(named)
        cmds.delete(name)
        for plug in (named, fresh):
            with self.subTest(plug=plug is named):
                cached = outcome(plug)
                with mock.patch.object(
                    _base.Attribute, "_static_type_key", return_value=None
                ):
                    legacy = outcome(plug)
                self.assertEqual(cached, legacy)
                self.assertIsInstance(cached, tuple)
        self.assertEqual(outcome(named), (RuntimeError, f"{name} already deleted!"))

    def test_plugin_load_and_unload_clear_the_cache(self):
        for plugin in ("invertShape", "curveWarp", "quatNodes"):
            if not cmds.pluginInfo(plugin, query=True, loaded=True):
                break
        else:
            self.skipTest("no unloaded plug-in to load")
        cmds.createNode("multiplyDivide", name="md")
        try:
            Plug("md.input1X").get_data_type()
            self.assertTrue(_base._STATIC_DATA_TYPE)
            cmds.loadPlugin(plugin, quiet=True)
            self.assertEqual(_base._STATIC_DATA_TYPE, {})
            Plug("md.input1X").get_data_type()
            self.assertTrue(_base._STATIC_DATA_TYPE)
        finally:
            cmds.unloadPlugin(plugin)
        self.assertEqual(_base._STATIC_DATA_TYPE, {})


def _data_type_outcome(plug):
    """The data type of `plug`, or the type and message it raises."""
    try:
        return plug.get_data_type()
    except Exception as exc:
        return (type(exc), str(exc))


def _legacy_data_type_outcome(plug):
    """`_data_type_outcome` with the static data type cache bypassed."""
    with mock.patch.object(_base.Attribute, "_static_type_key", return_value=None):
        return _data_type_outcome(plug)


# A plug-in locator (DAG) node with world space matrix array roots: `wsMatIn` can
# be connected into, `wsMatOut` cannot.
_WS_MATRIX_PLUGIN = '''
import maya.api.OpenMaya as om
import maya.api.OpenMayaUI as omui


def maya_useNewAPI():
    pass


class PerfWsMatrixLoc(omui.MPxLocatorNode):
    kName = "perfWsMatrixLoc"
    kId   = om.MTypeId(0x0007F2A1)

    @staticmethod
    def creator():
        return PerfWsMatrixLoc()

    @staticmethod
    def initialize():
        for long, short, writable in (
            ("wsMatIn", "wmi", True),
            ("wsMatOut", "wmo", False),
        ):
            fn            = om.MFnTypedAttribute()
            attr          = fn.create(long, short, om.MFnData.kMatrix)
            fn.array      = True
            fn.worldSpace = True
            fn.writable   = writable
            PerfWsMatrixLoc.addAttribute(attr)


def initializePlugin(obj):
    om.MFnPlugin(obj).registerNode(
        PerfWsMatrixLoc.kName,
        PerfWsMatrixLoc.kId,
        PerfWsMatrixLoc.creator,
        PerfWsMatrixLoc.initialize,
        om.MPxNode.kLocatorNode,
    )


def uninitializePlugin(obj):
    om.MFnPlugin(obj).deregisterNode(PerfWsMatrixLoc.kId)
'''


class TestStaticTypedRootCache(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        _base._STATIC_DATA_TYPE.clear()

    def _data_type(self, plug):
        """The data type of `plug` and the type queries it made."""
        with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
            typ = plug.get_data_type()
        return typ, len(_type_queries(probe))

    def test_typed_array_root_cache_hit(self):
        first  = Node.create("choice", name="first")
        second = Node.create("choice", name="second")
        self.assertEqual(self._data_type(first.input),          ("compound", 1))
        self.assertEqual(self._data_type(second.input),         ("compound", 0))
        self.assertEqual(self._data_type(Plug("second.input")), ("compound", 0))
        one = Node.create("transform", name="one")
        two = Node.create("transform", name="two")
        for attr in (
            "worldMatrix",
            "worldInverseMatrix",
            "parentMatrix",
            "parentInverseMatrix",
        ):
            with self.subTest(attr=attr):
                self.assertTrue(getattr(one, attr).get_mplug().isArray)
                self.assertEqual(self._data_type(getattr(one, attr)), ("matrix", 1))
                self.assertEqual(self._data_type(getattr(two, attr)), ("matrix", 0))
                # an element is still queried every time
                element = getattr(two, attr)[0]
                self.assertIsNone(element._static_type_key())
                self.assertEqual(self._data_type(element), ("matrix", 1))
                self.assertEqual(self._data_type(element), ("matrix", 1))

    def test_typed_attr_outside_a_root_follows_its_data(self):
        loc  = Node.create("transform", name="loc")
        pick = Node.create("choice", name="pick")
        dist = [Node.create("distanceBetween", name=f"dist{i}") for i in range(2)]
        info = [Node.create("curveInfo", name=f"info{i}") for i in range(2)]
        cmds.connectAttr("loc.translate",      "pick.input[0]")
        cmds.connectAttr("loc.worldMatrix[0]", "pick.input[1]")
        cmds.connectAttr("pick.output",        "dist0.inMatrix1")
        cmds.connectAttr("pick.output",        "info0.inputCurve")
        plugs = [node.inMatrix1 for node in dist] + [node.inputCurve for node in info]
        for plug in plugs:
            self.assertIsNone(plug._static_type_key())
        self.assertEqual(self._data_type(dist[1].inMatrix1), ("matrix", 1))
        self.assertEqual(self._data_type(info[1].inputCurve), ("nurbsCurve", 1))
        for selector, expected in ((0, "double3"), (1, "matrix"), (0, "double3")):
            with self.subTest(selector=selector):
                pick.selector.set(selector)
                self.assertEqual(self._data_type(dist[0].inMatrix1), (expected, 1))
                self.assertEqual(self._data_type(dist[1].inMatrix1), ("matrix", 1))
        pick.selector.set(1)
        self.assertEqual(self._data_type(info[0].inputCurve), ("matrix", 1))
        self.assertEqual(self._data_type(info[1].inputCurve), ("nurbsCurve", 1))
        self.assertEqual(loc.worldMatrix.get_data_type(),     "matrix")

    def test_roots_that_report_their_data_are_not_shared(self):
        cmds.polyCube(name="cube")
        cmds.createNode("mesh", name="emptyShape")
        cluster = cmds.cluster("cube")[0]
        shape   = Node("cubeShape")
        # a world space root reports its first element's data
        self.assertIsNone(shape.worldMesh._static_type_key())
        self.assertIsNotNone(shape.worldMatrix._static_type_key())
        # an internal root, and a root with no declared data type
        for name in ("cubeShape.face", "emptyShape.face", f"{cluster}.outputGeometry"):
            with self.subTest(plug=name):
                plug = Plug(name)
                self.assertIsNone(plug._static_type_key())
                expected = _legacy_data_type_outcome(plug)
                for _ in range(2):
                    self.assertEqual(_data_type_outcome(Plug(name)), expected)
        # the face root's query fails, so nothing is stored for it
        self.assertIsInstance(_data_type_outcome(Plug("emptyShape.face")), tuple)
        self.assertIsInstance(_data_type_outcome(Plug("cubeShape.face")), tuple)

    def test_choice_input_root_across_connections(self):
        src  = Node.create("transform", name="src")
        pick = Node.create("choice", name="pick")
        cmds.addAttr("src", ln="label", dt="string")
        cmds.polyCube(name="cube")
        cmds.circle(name="crv")
        sources = (
            "src.message",
            "src.translate",
            "src.translateX",
            "src.worldMatrix[0]",
            "src.label",
            "cubeShape.outMesh",
            "crvShape.worldSpace[0]",
        )
        self.assertEqual(self._data_type(pick.input), ("compound", 1))
        for index, source in enumerate(sources):
            with self.subTest(source=source):
                cmds.connectAttr(source, f"pick.input[{index}]")
                pick.selector.set(index)
                self.assertEqual(self._data_type(pick.input),           ("compound", 0))
                self.assertEqual(self._data_type(Plug("pick.input")),   ("compound", 0))
                self.assertEqual(cmds.getAttr("pick.input", type=True), "TdataCompound")
                element = pick.input[index]
                self.assertIsNone(element._static_type_key())
                self.assertEqual(
                    _data_type_outcome(element), _legacy_data_type_outcome(element)
                )
                self.assertEqual(
                    _data_type_outcome(pick.output),
                    _legacy_data_type_outcome(pick.output),
                )

    def test_held_typed_root_across_delete_rename_and_reuse(self):
        cmds.undoInfo(state=True, infinity=True)
        warm = Node.create("joint", name="warm")
        self.assertEqual(warm.worldMatrix.get_data_type(), "matrix")
        warm_pick = Node.create("choice", name="warmPick")
        self.assertEqual(warm_pick.input.get_data_type(), "compound")
        joint = Node.create("joint", name="jnt")
        pick  = Node.create("choice", name="pick")
        held  = [joint.worldMatrix, joint.worldInverseMatrix, pick.input]
        fresh = [Plug(plug.get_mplug()) for plug in held]
        for plug in held:
            str(plug)

        def rename():
            cmds.rename("jnt", "jnt2")
            cmds.rename("pick", "pick2")

        def reuse():
            cmds.delete("jnt2", "pick2")
            cmds.createNode("choice", name="jnt2")
            cmds.createNode("joint", name="pick2")

        steps = (
            ("live", lambda: None),
            ("deleted", lambda: cmds.delete("jnt", "pick")),
            ("undone", cmds.undo),
            ("renamed", rename),
            ("reused", reuse),
        )
        seen = {}
        for label, step in steps:
            step()
            for index, plug in enumerate(held + fresh):
                with self.subTest(step=label, plug=index):
                    cached = _data_type_outcome(plug)
                    self.assertEqual(cached, _legacy_data_type_outcome(plug))
                    seen[label, index] = cached
        self.assertEqual(
            [seen["live", index] for index in range(3)],
            ["matrix", "matrix", "compound"],
        )
        self.assertEqual(seen["deleted", 0], (RuntimeError, "jnt already deleted!"))
        self.assertEqual(seen["deleted", 2], (RuntimeError, "pick already deleted!"))
        self.assertEqual(
            [seen["undone", index] for index in range(3)],
            ["matrix", "matrix", "compound"],
        )
        self.assertEqual(seen["reused", 0], (RuntimeError, "jnt2 already deleted!"))

    def test_dynamic_and_extension_typed_roots_not_cached(self):
        net = cmds.createNode("network", name="net")
        cmds.addAttr(net, ln="mats", dt="matrix", multi=True)
        cmds.addAttr(net, ln="labels", dt="string", multi=True)
        for name in ("net.mats", "net.labels"):
            with self.subTest(plug=name):
                self.assertIsNone(Plug(name)._static_type_key())
                for _ in range(2):
                    self.assertEqual(self._data_type(Plug(name)), ("compound", 1))
        cmds.deleteAttr("net.mats")
        cmds.addAttr(net, ln="mats", at="double")
        self.assertEqual(self._data_type(Plug("net.mats")), ("double", 1))

        def delete_extension():
            cmds.deleteExtension(
                nodeType="choice", attribute="perfExt", forceDelete=True
            )

        try:
            cmds.addExtension(
                nodeType="choice", longName="perfExt", dt="matrix", multi=True
            )
            cmds.createNode("choice", name="pickA")
            self.assertIsNone(Plug("pickA.perfExt")._static_type_key())
            self.assertEqual(self._data_type(Plug("pickA.perfExt")), ("compound", 1))
            cmds.delete("pickA")
            delete_extension()
            cmds.addExtension(nodeType="choice", longName="perfExt", at="double")
            cmds.createNode("choice", name="pickB")
            self.assertEqual(self._data_type(Plug("pickB.perfExt")), ("double", 1))
        finally:
            if cmds.attributeQuery("perfExt", type="choice", exists=True):
                delete_extension()

    def test_connectable_world_space_matrix_root_not_shared(self):
        # a world space root reports its first element, which a generic source
        # connected into it can hand another type
        folder = tempfile.mkdtemp(prefix="rig_ws_matrix_")
        path   = os.path.join(folder, "perfWsMatrixLoc.py")
        with open(path, "w") as fh:
            fh.write(_WS_MATRIX_PLUGIN)
        try:
            cmds.loadPlugin(path, quiet=True)
            for wired_first in (False, True):
                with self.subTest(wired_first=wired_first):
                    cmds.file(new=True, force=True)
                    _base._STATIC_DATA_TYPE.clear()
                    for name in ("locA", "locB"):
                        cmds.createNode("perfWsMatrixLoc", name=name)
                    cmds.createNode("transform", name="src")
                    cmds.createNode("choice", name="pick")
                    cmds.connectAttr("src.translate", "pick.input[0]")
                    cmds.connectAttr("pick.output", "locB.wsMatIn[0]")
                    names = ["locB", "locA"] if wired_first else ["locA", "locB"]
                    plugs = [Node(name).wsMatIn for name in names + names]
                    self.assertEqual(
                        [_data_type_outcome(plug) for plug in plugs],
                        [_legacy_data_type_outcome(plug) for plug in plugs],
                    )
                    for plug in plugs:
                        self.assertIsNone(plug._static_type_key())
                    self.assertEqual(Node("locA").wsMatIn.get_data_type(), "matrix")
                    self.assertEqual(Node("locB").wsMatIn.get_data_type(), "double3")
                    self.assertEqual(
                        cmds.getAttr("locB.wsMatIn", type=True), "double3"
                    )
                    # a root nothing can connect into is still shared
                    self.assertIsNotNone(Node("locA").wsMatOut._static_type_key())
                    for name, queries in (("locA", 1), ("locB", 0)):
                        self.assertEqual(
                            self._data_type(Node(name).wsMatOut), ("matrix", queries)
                        )
        finally:
            cmds.file(new=True, force=True)
            cmds.flushUndo()
            if cmds.pluginInfo("perfWsMatrixLoc", query=True, loaded=True):
                cmds.unloadPlugin("perfWsMatrixLoc")
            shutil.rmtree(folder, ignore_errors=True)


# The instance state ``Attribute.__init__`` leaves, in the order it is stored.
# re-pinned (round 5 A6, S4 Q6 / F18): the caches of queried child attributes
# (``_Attribute__child_name_dict``, ``_Attribute__child_id_dict``) are made on
# first use, so they left the initial state
_ATTRIBUTE_STATE_KEYS = (
    "_mplug",
    "_mobject",
    "_fn_set",
    "_node",
    "_Attribute__component_type",
    "_geometry_attr_cache",
    "_polymorphic_owner_cache",
    "_static_key_cache",
    # re-pinned (round 3b): an attr with no owner keeps a handle of its node,
    # so it raises "already deleted!" once the node is deleted or freed;
    # re-pinned (round 5 NW6, F17): `_handle` (API 2.0), the owner's own handle
    # when the attr has an owner
    "_handle",
    # re-pinned (round 3b review): a dynamic attr keeps a handle of its
    # attribute, which a delete frees once it leaves the undo queue (None here);
    # re-pinned (round 5 NW6): `_attrh` (API 2.0)
    "_attrh",
)
_COMPONENT_STATE_KEYS = ("_comp_node", "_comp_alias", "_comp_ndims", "_comp_coords")


class TestAttributeInitState(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def _assert_fresh_state(self, attr, mplug):
        state = vars(attr)
        self.assertEqual(tuple(state), _ATTRIBUTE_STATE_KEYS)
        self.assertIs(state["_mplug"], mplug)
        # re-pinned (round 5 A6): `_mobject` to `_polymorphic_owner_cache`, the
        # child caches no longer between them
        for key in _ATTRIBUTE_STATE_KEYS[1:7]:
            self.assertIsNone(state[key])
        self.assertIs(state["_static_key_cache"], _base._STATIC_KEY_UNSET)

    def test_attribute_init_state_keys(self):
        md    = cmds.createNode("multiplyDivide", name="md")
        mplug = Plug(f"{md}.input1").get_mplug()
        for cls in (_base.Attribute, Plug):
            with self.subTest(cls=cls.__name__):
                self._assert_fresh_state(cls(mplug), mplug)
                named = cls(f"{md}.input1")
                self._assert_fresh_state(named, vars(named)["_mplug"])
                self.assertEqual(named.get_mplug(), mplug)
                self.assertEqual(named.get_full_name(), "md.input1")
                # every instance gets its own child caches (re-pinned (round 5
                # A6): once made, on first use)
                first, second = cls(mplug), cls(mplug)
                for each in (first, second):
                    each.child(0)
                    getattr(each, "input1X")
                for cache in ("_Attribute__child_name_dict", "_Attribute__child_id_dict"):
                    self.assertIsNot(vars(first)[cache], vars(second)[cache])
                self.assertIsNot(
                    vars(first)["_Attribute__child_name_dict"],
                    vars(first)["_Attribute__child_id_dict"],
                )
        surface = cmds.sphere(name="nurbsSphere1", constructionHistory=False)[0]
        handle  = Node(surface).cv
        element = handle[1, 2]
        for plug in (handle, element):
            self.assertIsInstance(plug, ComponentPlug)
            self.assertEqual(
                tuple(vars(plug)), _ATTRIBUTE_STATE_KEYS + _COMPONENT_STATE_KEYS
            )
        self.assertIsNone(handle._comp_coords)
        self.assertEqual(element._comp_coords, (1, 2))
        self.assertEqual(str(element), "nurbsSphere1Shape.cv[1][2]")

    def test_plug_init_makes_no_setattr_calls(self):
        cmds.createNode("multiplyDivide", name="md")
        names    = []
        original = Plug.__setattr__

        def counting(self, name, value):
            names.append(name)
            original(self, name, value)

        with mock.patch.object(Plug, "__setattr__", counting):
            plug = Plug("md.input1X")
            Plug(plug.get_mplug())
        self.assertEqual(names, [])
        # later state writes still go through ``Plug.__setattr__``
        with mock.patch.object(Plug, "__setattr__", counting):
            plug.get_node()
        self.assertIn("_node", names)

    def test_bad_source_error_unchanged(self):
        for source in (5, None, 1.5):
            with self.subTest(source=source):
                with self.assertRaises(ValueError) as ctx:
                    _base.Attribute(source)
                self.assertEqual(
                    str(ctx.exception), f"{source} is not a string or MPlug."
                )


def _owner(plug):
    """The name, owner classes and owner path a plug reports, or what it raises."""
    try:
        name = _base._name_of(plug)  # (re-pinned, user decision 6C 2026-10-17: a plug's name as rig reads it, `_name_of`; str() is marked)
        node = plug.get_node()
        path = node._mdagpath.fullPathName() if "_mdagpath" in vars(node) else None
    except Exception as exc:
        return ("error", type(exc), str(exc))
    return ("ok", name, type(plug.get_node()), type(node), node.get_long_name(), path)


class TestPlugNodeReuse(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        self._registered = dict(_base._NODE_CLASS_DICT)

    def tearDown(self):
        _base._NODE_CLASS_DICT.clear()
        _base._NODE_CLASS_DICT.update(self._registered)
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        super().tearDown()

    def _casts(self, func):
        """The typed casts made while ``func`` runs: calls of the module global
        ``_base._cast``, the one cast core, which ``Attribute.node``'s lazy cast
        and the ``Node`` factory both call (R2)."""
        # re-pinned (round 4a M4, C8): Plug.node is gone, the lazy cast is
        # Attribute.node's, through the nodetypes._base global
        cast = mock.Mock(side_effect=_cast)
        with mock.patch.object(_base, "_cast", cast):
            func()
        return cast.call_count

    def _known_type(self, node_type):
        """A new node of a type the cast already cast from an MObject."""
        Node(_mobject(cmds.createNode(node_type)))
        return cmds.createNode(node_type)

    def test_lookup_child_and_element_plugs_share_the_node(self):
        node = Node(self._known_type("transform"))
        pma  = Node(self._known_type("plusMinusAverage"))
        for plug, expected in (
            (node.tx, "transform2.translateX"),
            (node.t[0], "transform2.translateX"),
            (node.t[-1], "transform2.translateZ"),
            (node.t.translateY, "transform2.translateY"),
            (node.t.ty, "transform2.translateY"),
            (node.t[:][2], "transform2.translateZ"),
            (node.translate.child(1), "transform2.translateY"),
            (pma.input1D[3], "plusMinusAverage2.input1D[3]"),
            (pma.input1D[0:2][1], "plusMinusAverage2.input1D[1]"),
            (pma.input3D[1].input3Dx, "plusMinusAverage2.input3D[1].input3Dx"),
        ):
            with self.subTest(plug=expected):
                self.assertEqual(self._casts(lambda: str(plug)), 0)
                self.assertEqual(str(plug), expected)
                # re-pinned (round 4a M4, C8): the owner is the typed node
                self.assertIsInstance(plug.get_node(), Node)
                self.assertIs(plug.get_node(), pma if expected.startswith("plus") else node)
                fresh = Plug(plug.get_mplug())
                self.assertEqual(self._casts(lambda: str(fresh)), 1)
                self.assertEqual(_owner(plug), _owner(fresh))
        # a parent that holds no node hands none on and is not resolved
        held = Plug(node.rotate.get_mplug())
        self.assertIsNone(held.child(0)._node)
        self.assertIsNone(held.rotateY._node)
        self.assertIsNone(held._node)
        str(held)
        self.assertEqual(self._casts(lambda: str(held.rotateX)), 0)
        self.assertEqual(self._casts(lambda: str(held[2])), 0)

    def test_first_plug_on_a_type_makes_no_cast(self):
        # the owner rule (round 3, D-A): the first plug on a type casts nothing
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        node = Node(cmds.createNode("multiplyDivide"))
        plug = node.input1X
        # the plug holds the node it was read from, so naming it casts nothing
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        self.assertEqual(self._casts(lambda: str(plug)), 0)
        self.assertEqual(self._casts(lambda: str(node.input1Y)), 0)

    def test_instanced_shape_plug_not_seeded(self):
        top = cmds.createNode("transform", name="T1")
        Node(_mobject(cmds.createNode("transform", name="S", parent=top)))
        other = cmds.createNode("transform", name="T2")
        cmds.parent("T1|S", other, add=True, relative=True)
        # Owner rule (C3): a plug holds the node it was read from, so building
        # and naming it casts nothing, and it is named through that path.
        # re-pinned (round 4a M4, C8): the Node factory casts through the same
        # _cast global (R2), so the node is built outside the counted call
        held_t2 = Node("|T2|S")
        for attr, lookup in (
            ("visibility", lambda: held_t2.visibility),
            ("translateX", lambda: held_t2.t[0]),
        ):
            with self.subTest(plug=attr):
                names = []
                self.assertEqual(self._casts(lambda: names.append(str(lookup()))), 0)
                self.assertEqual(names, [f"T2|S.{attr}"])
                plug = lookup()
                self.assertEqual(plug.get_name(), attr)
                self.assertEqual(str(plug), f"T2|S.{attr}")
                self.assertEqual(plug.get_node().get_long_name(), "|T2|S")
        held_t1 = Node("|T1|S")
        self.assertEqual(self._casts(lambda: str(held_t1.visibility)), 0)

    def test_instanced_plug_names_follow_the_path_read_through(self):
        # the |T2|S subTests are named through T2 under the owner rule (round 3,
        # D-A), no longer as on v2.0.0a2; the |T1|S ones and the Plug-from-string
        # ones still match v2.0.0a2.
        top = cmds.createNode("transform", name="T1")
        cmds.createNode("transform", name="S", parent=top)
        other = cmds.createNode("transform", name="T2")
        cmds.parent("T1|S", other, add=True, relative=True)
        for path in ("|T1|S", "|T2|S"):
            for lookup, get, attr in (
                ("visibility", lambda n: n.visibility, "visibility"),
                ("v", lambda n: n.v, "visibility"),
                ("t", lambda n: n.t, "translate"),
                ("tx", lambda n: n.tx, "translateX"),
                ("t[0]", lambda n: n.t[0], "translateX"),
                ("t.translateY", lambda n: n.t.translateY, "translateY"),
                ("t[:][2]", lambda n: n.t[:][2], "translateZ"),
                ("translate.child(1)", lambda n: n.translate.child(1), "translateY"),
            ):
                with self.subTest(path=path, lookup=lookup):
                    # Owner rule (C3): a plug is named through the path of the
                    # node it was read from ('|T1|S' as in v2.0.0a2, '|T2|S'
                    # through the second instance)
                    plug = get(Node(path))
                    self.assertEqual(str(plug), f"{path[1:]}.{attr}")
                    self.assertEqual(plug.get_full_name(), f"{path[1:]}.{attr}")
                    # re-pinned (round 4a M4, C8): the owner is the typed node
                    self.assertIsInstance(plug.get_node(), Node)
                    self.assertIs(type(plug.get_node()), Transform)
                    self.assertEqual(plug.get_node().get_long_name(), path)
        for name in ("|T2|S.visibility", "T1|S.visibility"):
            with self.subTest(name=name):
                self.assertEqual(str(Plug(name)), "T1|S.visibility")
        self.assertEqual(str(Node("|T2|S")), "T2|S")
        # the same Maya plug read through either path is one key
        first, second = Node("|T1|S").visibility, Node("|T2|S").visibility
        self.assertEqual(hash(first), hash(second))
        self.assertEqual(len({first: 1, second: 2}), 1)

    def test_user_chosen_class_not_seeded(self):
        # re-pinned (round 4b NC2): Transform(joint) is the reference, which
        # returns Joint; the exact-class wrapper is Transform._wrap
        plug = Node(Transform._wrap(self._known_type("joint"))).tx
        self.assertEqual(self._casts(lambda: str(plug)), 0)
        self.assertIs(type(plug.get_node()), Transform)

    def test_shape_attr_via_transform_gets_shape_node(self):
        points = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
        curve  = cmds.curve(point=points, name="crv")
        shape  = cmds.listRelatives(curve, shapes=True)[0]
        Node(_mobject(curve))
        Node(_mobject(shape))
        plug = Node(curve).controlPoints
        self.assertEqual(str(plug), f"{shape}.controlPoints")
        self.assertEqual(plug.get_node().get_name(), shape)
        self.assertEqual(_owner(plug), _owner(Plug(plug.get_mplug())))

    def test_child_plug_tracks_rename(self):
        node     = Node(self._known_type("transform"))
        children = (node.t[0], node.t.translateY, node.t[:][2])
        cmds.rename(str(node), "y")
        for child, attr in zip(children, ("translateX", "translateY", "translateZ")):
            with self.subTest(attr=attr):
                self.assertEqual(self._casts(lambda: str(child)), 0)
                self.assertEqual(str(child), f"y.{attr}")

    def test_container_plug_node_is_the_container(self):
        # the owner rule (round 3, D-A): the plug's node is the Container it was
        # read from
        Node(_mobject(cmds.container(name="box0")))
        ctn  = Container(cmds.container(name="box"))
        plug = ctn.blackBox
        self.assertEqual(self._casts(lambda: str(plug)), 0)
        self.assertIs(plug.get_node(), ctn)
        self.assertEqual(plug.get_node().get_name(), "box")

    def test_element_plug_shares_node(self):
        base   = cmds.polyCube(name="base")[0]
        target = cmds.polyCube(name="target")[0]
        bs     = cmds.blendShape(target, base, name="bs")[0]
        Node(_mobject(bs))
        for plug in (Node(bs).weight[0], Node(bs).w[0], Node(bs).weight[0:1][0]):
            with self.subTest(plug=plug.get_name()):
                self.assertEqual(self._casts(lambda: str(plug)), 0)
                self.assertEqual(plug.get_node().get_name(), Plug(f"{bs}.weight[0]").get_node().get_name())
                self.assertEqual(_owner(plug), _owner(Plug(f"{bs}.weight[0]")))

    def test_changes_after_lookup_match_a_fresh_plug(self):
        a    = cmds.createNode("transform", name="A")
        b    = cmds.createNode("transform", name="B")
        node = Node(cmds.parent(self._known_type("transform"), a)[0])
        steps = (
            lambda: cmds.rename("A|transform2", "C"),
            lambda: cmds.parent("A|C", b),
            lambda: cmds.createNode("transform", name="C", parent=a),
            lambda: cmds.instance(b),
            lambda: cmds.rename("B|C", "C2"),
            lambda: cmds.parent("B|C2", world=True),
        )
        for index, step in enumerate(steps):
            held = (node.tx, node.t[1], node.t.tz)
            step()
            for plug in held:
                with self.subTest(step=index, plug=plug.get_name()):
                    self.assertEqual(_owner(plug), _owner(Plug(plug.get_mplug())))
                    self.assertEqual(_owner(plug)[0], "ok")

    def test_custom_type_set_after_lookup(self):
        class _Probe(Transform):
            CUSTOM_NODE_TYPE = "perfReuseProbe"

        node = Node(self._known_type("transform"))
        held = (node.tx, node.t[0])
        set_custom_type(str(node), "perfReuseProbe")
        for plug in held:
            with self.subTest(plug=plug.get_name()):
                self.assertEqual(self._casts(lambda: str(plug)), 0)
                self.assertIs(type(plug.get_node()), Transform)
                # a fresh cast sees the custom type
                self.assertNotEqual(_owner(plug), _owner(Plug(plug.get_mplug())))

    def test_held_plug_of_a_deleted_reused_name_raises(self):
        # the owner rule (round 3, D-A): a held plug of a deleted node raises
        # '<name> already deleted!', also once a new node takes the name,
        # instead of retargeting to it (v2.0.0a2 named the new node).
        cmds.undoInfo(state=True, infinity=True)
        for node_type, attr, parent in (
            ("multiplyDivide", "input1X", "input1"),
            ("transform", "tx", "translate"),
        ):
            with self.subTest(node_type=node_type):
                name    = self._known_type(node_type)
                node    = Node(name)
                plugs   = (getattr(node, attr), getattr(node, parent)[1])
                deleted = ("error", RuntimeError, f"{name} already deleted!")
                cmds.delete(name)
                # a held plug's owner is the deleted node, not a new cast
                for plug in plugs:
                    self.assertEqual(_owner(plug), deleted)
                    # re-pinned (round 3b review): a plug built from the MPlug
                    # of a deleted node raises when it is built (it can take no
                    # handle of the node), no longer when it is named
                    self.assertEqual(_outcome(Plug, plug.get_mplug()), deleted)
                cmds.undo()
                for plug in plugs:
                    self.assertEqual(_owner(plug), _owner(Plug(plug.get_mplug())))
                    self.assertEqual(_owner(plug)[0], "ok")

                # the cast resolves the name, so it finds a newer node of that
                # name; a held plug does not retarget to it
                plugs = (getattr(node, attr), getattr(node, parent)[1])
                cmds.delete(name)
                cmds.createNode(node_type, name=name)
                for plug in plugs:
                    self.assertEqual(_owner(plug), deleted)
                    # re-pinned (round 3b review): it named the node that took
                    # the name ("ok"); a plug built from the MPlug of a deleted
                    # node now raises when it is built, as a held plug does
                    self.assertEqual(_outcome(Plug, plug.get_mplug()), deleted)

    def test_plug_node_is_the_node_it_was_read_from(self):
        # the owner rule (round 3, D-A): the plug's node is the user's own node
        # object, with its caches and Python attributes
        node   = Node(self._known_type("transform"))
        held   = node >> None
        cached = held.find_attr("tx")
        vars(held)["user_tag"] = "set on the user's node"
        for plug in (node.tx, node.t[0], node.t.translateY, node.rotate.child(0)):
            owner = plug.get_node() >> None
            self.assertIs(type(owner), Transform)
            self.assertIs(owner, held)
            self.assertIs(owner.get_mdagpath(), held.get_mdagpath())
            self.assertIs(owner.get_mobject(), held.get_mobject())
            self.assertIs(owner.get_fn_set(), held.get_fn_set())
            self.assertTrue(hasattr(owner, "user_tag"))
            self.assertIs(owner.find_attr("tx"), cached)
        # find_attr filters a lookup the user's node already cached
        self.assertIsNone(node.tx.get_node().find_attr("translateX", data_type="string"))

        cube  = cmds.polyCube(name="gc")[0]
        shape = cmds.listRelatives(cube, shapes=True)[0]
        Node(_mobject(shape))
        mesh  = Node(shape)
        local = (mesh >> None).get_output_attr()
        self.assertIs((mesh.outMesh.get_node() >> None).get_output_attr(), local)

    def test_plug_node_finds_a_readded_extension_attr(self):
        node = Node(self._known_type("transform"))
        try:
            cmds.addExtension(nodeType="transform", longName="perfExt", at="double")
            node.perfExt
            cmds.deleteExtension(
                nodeType="transform", attribute="perfExt", forceDelete=True
            )
            cmds.addExtension(nodeType="transform", longName="perfExt", dataType="string")
            plug = node.tx.get_node().perfExt
            self.assertEqual(str(plug), f"{node}.perfExt")
            self.assertEqual(plug.get_data_type(), "string")
        finally:
            if cmds.attributeQuery("perfExt", type="transform", exists=True):
                cmds.deleteExtension(
                    nodeType="transform", attribute="perfExt", forceDelete=True
                )


class TestCachedAttributeOwner(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def tearDown(self):
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        super().tearDown()

    def test_cached_attr_keeps_the_node_it_was_read_from(self):
        cmds.undoInfo(state=True, infinity=True)
        for node_type, attr in (("multiplyDivide", "input1X"), ("transform", "tx")):
            with self.subTest(node_type=node_type):
                Node(_mobject(cmds.createNode(node_type)))
                name = cmds.createNode(node_type, name=f"held_{node_type}")
                node = Node(name)
                getattr(node, attr)
                cached = node.find_attr(attr)
                owner  = cached._node
                # the node it was read from, whose attr cache holds it
                self.assertIs(owner, node)
                self.assertIsNone(owner.find_attr(attr, data_type="string"))

                cmds.delete(name)
                cmds.createNode(node_type, name=name)
                # (re-pinned, user decision 6C 2026-10-17: a plug's name as rig reads it, `_name_of`; str() is marked)
                for func in (_base._name_of, lambda a: a.get(), lambda a: a.set(3.0)):
                    with self.assertRaises(RuntimeError) as ctx:
                        func(cached)
                    self.assertEqual(str(ctx.exception), f"{name} already deleted!")
                # re-pinned (robustness run, user decision 2026-10-16 "Deleted
                # nodes in a List"): the repr answers, marked
                self.assertEqual(repr(cached), f'Attribute("{str.__str__(cached)}", deleted)')
                self.assertFalse(cached.get_node().is_valid())
                self.assertEqual(cmds.getAttr(f"{name}.{attr}"), 0.0)

    def test_cached_attr_of_an_instance_names_the_path_read_through(self):
        # the owner rule (round 3, D-A): the cached attr is named through the
        # path the node was read from (T2), not the first
        top = cmds.createNode("transform", name="T1")
        Node(_mobject(cmds.createNode("locator", name="S", parent=top)))
        cmds.instance(top, name="T2")
        node = Node("|T2|S")
        node.visibility
        cached = node.find_attr("visibility")
        # named through the path the node was read from
        self.assertEqual(cached._node._mdagpath.fullPathName(), "|T2|S")
        self.assertEqual(str(cached), "T2|S.visibility")


def _named(plug):
    """``plug`` once it has been named, as a plug in use would be."""
    str(plug)
    return plug


def _readded(node, source=None):
    """A plug held on ``node.dd`` across the attr being deleted and re-added,
    connected from ``source`` afterwards if given."""
    held = _named(Plug(f"{node}.dd"))
    cmds.deleteAttr(f"{node}.dd")
    cmds.addAttr(node, ln="dd", at="double")
    if source:
        cmds.connectAttr(source, f"{node}.dd")
    return held


def _undone(node):
    """A plug on a dynamic attr whose creation was undone."""
    cmds.addAttr(node, ln="undone", at="double")
    held = _named(Plug(f"{node}.undone"))
    cmds.undo()
    return held


def _deleted(node):
    """A plug on ``node.tx`` named before the node was deleted."""
    held = _named(Node(node).tx)
    cmds.delete(node)
    return held


def _renamed():
    held = _named(Node("b").tx)
    cmds.rename("b", "renamed")
    return held


def _delete_undone():
    held = _named(Node("b").tx)
    cmds.delete("b")
    cmds.undo()
    return held


def _component():
    """A NURBS surface CV, named after its component, not its MPlug."""
    cmds.nurbsPlane(name="plane")
    return Node("planeShape").cv[1][1]


def _unindexed_child():
    """An Attribute on ``pma.input3D.input3Dx`` without an element index."""
    mobject = _mobject("pma")
    fn      = OpenMaya.MFnDependencyNode(mobject)
    return _base.Attribute(OpenMaya.MPlug(mobject, fn.attribute("input3Dx")))


def _delete_extension():
    cmds.deleteExtension(
        nodeType="plusMinusAverage", attribute="perfConnect", forceDelete=True
    )


def _extension(delete):
    """A plug on the ``perfConnect`` extension attr, deleted if ``delete``."""
    cmds.addExtension(nodeType="plusMinusAverage", longName="perfConnect", at="double")
    held = _named(Node("pma").perfConnect)
    if delete:
        _delete_extension()
    return held


def _instance_scene():
    """``loc`` under ``t1``, instanced under ``t2``, and an ``other`` locator."""
    cmds.createNode("transform", name="t1")
    cmds.createNode("transform", name="t2")
    cmds.createNode("locator", name="loc", parent="t1")
    cmds.parent("t1|loc", "t2", add=True, shape=True)
    cmds.createNode("locator", name="other")
    # a bare ".attr" name resolves on the selection
    cmds.select(clear=True)


def _stale_instance(remove):
    """A plug named through ``t1|loc`` held across that instance being removed
    (``remove``) or its transform deleted: the shape lives on under ``t2``."""
    _instance_scene()
    held = _named(Plug("t1|loc.localPositionX"))
    if remove:
        cmds.parent("t1|loc", removeObject=True, shape=True)
    else:
        cmds.delete("t1")
    return held


def _instance_plug(name):
    """A factory of the plug ``name`` that sets up the instanced scene first."""

    def plug():
        _instance_scene()
        return Plug(name)

    return plug


def _wired_instance_element():
    """``instObjGroups[1]`` of the second instance, named ``t1|loc.instObjGroups``
    (its first instance's element), with that name connected from ``other``."""
    held = _named(Plug("t2|loc.instObjGroups[1]"))
    cmds.connectAttr("other.instObjGroups[0]", str(held))
    return held


def _plug(name):
    return lambda: Plug(name)


# (case, connections made first, source, destination, force, skips the query):
# the source and destination factories run in that order once the scene is set up.
_CONNECT_CASES = (
    ("plain", (), lambda: Node("a").tx, lambda: Node("b").tx, False, True),
    ("attribute", (), _plug("a.tx"), lambda: _base.Attribute("b.tx"), False, True),
    ("connected", [("a.tx", "b.tx")], _plug("a.tx"), _plug("b.tx"), False, False),
    ("connected_forced", [("a.tx", "b.tx")], _plug("a.tx"), _plug("b.tx"), True, False),
    ("occupied", [("a.ty", "b.tx")], _plug("a.tx"), _plug("b.tx"), False, False),
    ("occupied_forced", [("a.ty", "b.tx")], _plug("a.tx"), _plug("b.tx"), True, False),
    ("parent_connected", [("a.t", "b.t")], _plug("a.tx"), _plug("b.tx"), False, True),
    ("child_connected", [("a.tx", "b.tx")], _plug("a.t"), _plug("b.t"), False, True),
    ("reverse", [("b.tx", "a.tx")], _plug("a.tx"), _plug("b.tx"), False, True),
    ("unit_conversion", (), _plug("a.tx"), _plug("b.rx"), False, True),
    ("unit_again", [("a.tx", "b.rx")], _plug("a.tx"), _plug("b.rx"), True, False),
    ("new_element", (), _plug("a.tx"), lambda: Node("pma").input1D[5], False, True),
    ("new_child", (), _plug("a.tx"), _plug("pma.input3D[2].input3Dx"), False, True),
    ("element", [("a.tx", "pma.input1D[0]")], _plug("a.tx"), _plug("pma.input1D[0]"),
     False, False),
    ("array_root", (), _plug("a.tx"), _plug("pma.input1D"), False, True),
    ("alias", (), _plug("a.tx"), _plug("b.bar"), False, True),
    ("alias_wired", [("a.tx", "b.foo")], _plug("a.tx"), _plug("b.bar"), False, False),
    ("alias_source", (), _plug("b.bar"), _plug("a.tx"), False, True),
    ("type_mismatch", (), _plug("a.worldMatrix[0]"), _plug("b.tx"), False, True),
    ("locked", (), _plug("a.tx"), _plug("b.ty"), False, True),
    ("same_plug", (), _plug("a.tx"), _plug("a.tx"), False, True),
    ("string", (), _plug("a.tx"), lambda: "b.tx", False, False),
    ("string_missing", (), _plug("a.tx"), lambda: "b.nope", False, False),
    ("readded", (), _plug("a.tx"), lambda: _readded("b"), False, False),
    ("readded_wired", (), _plug("a.tx"), lambda: _readded("b", "a.tx"), False, False),
    ("readded_source", (), lambda: _readded("b"), _plug("a.tx"), False, False),
    ("undone", (), _plug("a.tx"), lambda: _undone("b"), False, False),
    ("undone_source", (), lambda: _undone("b"), _plug("a.tx"), False, False),
    ("deleted", (), _plug("a.tx"), lambda: _deleted("b"), False, False),
    ("deleted_source", (), lambda: _deleted("b"), _plug("a.tx"), False, False),
    ("renamed", (), _plug("a.tx"), _renamed, False, True),
    ("delete_undone", (), _plug("a.tx"), _delete_undone, False, True),
    ("component", (), _plug("a.t"), _component, False, False),
    ("component_source", (), _component, _plug("a.t"), False, False),
    ("unindexed_child", (), _plug("a.tx"), _unindexed_child, False, False),
    ("extension", (), _plug("a.tx"), lambda: _extension(False), False, True),
    ("extension_gone", (), _plug("a.tx"), lambda: _extension(True), False, False),
    ("instance", (), _plug("a.tx"), _instance_plug("t2|loc.lpx"), False, True),
    ("stale_instance", (), _plug("a.tx"), lambda: _stale_instance(False), False,
     True),
    ("stale_instance_source", (), lambda: _stale_instance(False), _plug("b.tx"),
     False, True),
    ("removed_instance", (), _plug("a.tx"), lambda: _stale_instance(True), False,
     True),
    ("removed_instance_source", (), lambda: _stale_instance(True), _plug("b.tx"),
     False, True),
    ("world_source", (), _plug("a.worldMatrix[0]"), _plug("b.offsetParentMatrix"),
     False, True),
    ("instance_world_source", (), _instance_plug("t2|loc.worldMatrix[1]"),
     _plug("b.offsetParentMatrix"), False, False),
    ("instance_element", (), _instance_plug("other.instObjGroups[0]"),
     _plug("t1|loc.instObjGroups[0]"), False, True),
    ("other_instance_element", (), _instance_plug("other.instObjGroups[0]"),
     _plug("t2|loc.instObjGroups[1]"), False, False),
    ("wired_instance_element", (), _instance_plug("other.instObjGroups[0]"),
     _wired_instance_element, False, False),
)


class TestConnectQuery(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def tearDown(self):
        if cmds.attributeQuery("perfConnect", type="plusMinusAverage", exists=True):
            _delete_extension()
        super().tearDown()

    def _scene(self):
        cmds.file(new=True, force=True)
        cmds.undoInfo(state=True, infinity=True)
        cmds.createNode("transform",        name="a")
        cmds.createNode("transform",        name="b")
        cmds.createNode("plusMinusAverage", name="pma")
        cmds.addAttr("b", ln="foo", at="double")
        cmds.aliasAttr("bar", "b.foo")
        cmds.addAttr("b", ln="dd", at="double")
        cmds.setAttr("b.ty", lock=True)

    def _connect(self, case, legacy):
        """What ``source.connect(destination)`` returns or raises, the scene it
        leaves and the isConnected queries it makes, from a fresh scene."""
        _, connections, source, destination, force, _ = case
        self._scene()
        for pair in connections:
            cmds.connectAttr(*pair)
        source      = source()
        destination = destination()
        query       = mock.patch.object(_base, "_names_own_plug", return_value=False)
        with mock.patch.object(cmds, "isConnected", wraps=cmds.isConnected) as probe:
            with query if legacy else contextlib.nullcontext():
                try:
                    outcome = source.connect(destination, force=force)
                except Exception as exc:
                    outcome = (type(exc), str(exc))
        wired = cmds.listConnections(
            cmds.ls(), connections=True, plugs=True, source=False
        ) or []
        state = (
            outcome,
            sorted(cmds.ls()),
            sorted(zip(wired[::2], wired[1::2])),
            cmds.getAttr("pma.input1D", multiIndices=True),
            cmds.getAttr("pma.input3D", multiIndices=True),
        )
        if cmds.attributeQuery("perfConnect", type="plusMinusAverage", exists=True):
            _delete_extension()
        return state, probe.call_count

    def test_connect_matches_the_query_path(self):
        for case in _CONNECT_CASES:
            with self.subTest(case=case[0]):
                fast, fast_queries     = self._connect(case, legacy=False)
                legacy, legacy_queries = self._connect(case, legacy=True)
                self.assertEqual(fast, legacy)
                self.assertEqual(fast_queries, 0 if case[5] else legacy_queries)

    def test_connect_outcomes(self):
        cases   = {case[0]: case for case in _CONNECT_CASES}
        missing = (ValueError, "No object matches name: b.undone")
        # a held path that went stale re-resolves to the surviving instance
        for name, expected in (
            ("plain", None),
            ("connected", None),
            ("readded_wired", None),
            ("undone", missing),
            ("undone_source", missing),
            ("stale_instance", None),
            ("stale_instance_source", None),
            ("removed_instance", None),
            ("removed_instance_source", None),
            ("wired_instance_element", None),
        ):
            with self.subTest(case=name):
                state, _ = self._connect(cases[name], legacy=False)
                self.assertEqual(state[0], expected)
        state, _ = self._connect(cases["plain"], legacy=False)
        self.assertIn(("a.translateX", "b.translateX"), state[2])

    def test_connect_names_each_plug_once(self):
        # re-pinned (round 5 D2): the cmds route, which this pins, is the one with the
        # API fast paths off (a free dst's connect goes through the API, unnamed)
        self._scene()
        names    = []
        original = _base.Attribute.get_full_name

        def full_name(attr):
            names.append(original(attr))
            return names[-1]

        source      = Node("a").tx
        destination = Node("b").tx
        with mock.patch.object(journal, "API_EDITS", False),                 mock.patch.object(_base.Attribute, "get_full_name", full_name):
            with mock.patch.object(cmds, "connectAttr") as connect:
                source.connect(destination)
                self.assertEqual(names, ["b.translateX", "a.translateX"])
                connect.assert_called_once_with(
                    "a.translateX", "b.translateX", force=False
                )
                del names[:]
                source.connect("b.ty", force=True)
                self.assertEqual(names, ["a.translateX"])

    def test_names_own_plug(self):
        self._scene()
        # re-pinned (round 3b review): the extension plug is made first. Its
        # addExtension flushes the undo queue, which freed the attributes of the
        # re-added and undone plugs made before it, and a plug of a freed
        # attribute now raises "already deleted!" when it is named: the
        # subtests are labelled by the str buffer, and a plug is named inside
        # its subtest, since the deleted extension attr's attribute is freed too
        # (naming it read freed memory)
        extension = _extension(True)
        for plug, expected in (
            (Node("a").tx, True),
            (_base.Attribute("pma.input3D[2].input3Dx"), True),
            (Plug("b.bar"), True),
            (Node("pma").input1D, True),
            ("a.tx", False),
            (_component(), False),
            (_unindexed_child(), False),
            (_readded("b"), False),
            (_undone("a"), False),
            (extension, False),
        ):
            with self.subTest(plug=str.__str__(plug)):
                try:
                    str(plug)  # named, as a plug in use would be
                except RuntimeError as exc:
                    self.assertFalse(expected)
                    self.assertTrue(str(exc).endswith("already deleted!"))
                self.assertIs(_base._names_own_plug(plug), expected)

    def test_names_own_plug_on_instances(self):
        self._scene()
        _instance_scene()
        for plug, expected in (
            (Plug("t2|loc.lpx"), True),
            (Node("t2|loc").lpx, True),
            (Plug("a.worldMatrix[0]"), True),
            (Plug("t1|loc.worldMatrix[0]"), True),
            (Plug("t1|loc.instObjGroups[0]"), True),
            (Plug("t2|loc.worldMatrix[1]"), False),
            (Plug("t2|loc.instObjGroups[1]"), False),
            (Plug("a.instObjGroups[3]"), False),
        ):
            with self.subTest(plug=plug.get_mplug().name()):
                self.assertIs(_base._names_own_plug(_named(plug)), expected)
        for remove in (False, True):
            with self.subTest(remove=remove):
                self._scene()
                self.assertIs(_base._names_own_plug(_stale_instance(remove)), False)


def _requery_outcome(plug):
    """`_data_type_outcome` with DGNode's fallback hook querying the type again."""
    with mock.patch.object(dg_node_module, "_keeps_query", return_value=False):
        return _data_type_outcome(plug)


def _connecting_hook(hook):
    """`hook` behind a step that connects src.translate into the attr first."""

    def connecting(self, attr):
        name = attr.get_full_name()
        if not cmds.listConnections(name, source=True, destination=False):
            cmds.connectAttr("src.translate", name, force=True)
        return hook(self, attr)

    return connecting


def _attr_type_queries(probe):
    """`_type_queries` on plugs other than a ``selector``."""
    return [
        call for call in _type_queries(probe) if not call.args[0].endswith(".selector")
    ]


class TestFallbackQueryReuse(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        self._registered = dict(_base._NODE_CLASS_DICT)

    def tearDown(self):
        # drop any class a test registered, then the dispatch it cached
        _base._NODE_CLASS_DICT.clear()
        _base._NODE_CLASS_DICT.update(self._registered)
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        super().tearDown()

    def _data_type(self, plug):
        """The data type outcome of `plug` and the type queries it made, leaving
        out the ones a choice's ``selector.get()`` makes."""
        with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
            outcome = _data_type_outcome(plug)
        self.assertIsNone(_base._FALLBACK_QUERY)
        return outcome, len(_attr_type_queries(probe))

    def _requery(self, plug):
        """`_data_type` with DGNode's fallback hook querying the type again."""
        with mock.patch.object(dg_node_module, "_keeps_query", return_value=False):
            return self._data_type(plug)

    def test_unresolved_choice_queries_once(self):
        # from an empty cache, whatever an earlier test stored (round 6, S4b)
        _base._STATIC_DATA_TYPE.clear()
        Node.create("transform", name="src")
        pick = Node.create("choice", name="pick")
        cmds.connectAttr("src.translate", "pick.input[1]")
        for selector in (0, 3, 1):
            pick.selector.set(selector)
            for index, plug in enumerate((
                pick.output,
                pick.input[0],
                pick.input[4],
                Plug("pick.input[2]"),
                _base.Attribute("pick.output"),
                _base.Attribute("pick.input[5]"),
            )):
                with self.subTest(selector=selector, plug=str(plug)):
                    resolved = selector == 1 and plug.get_name() == "output"
                    requery  = self._requery(plug)
                    if resolved and index == 0:
                        # re-pinned (round 6, S4b): the Choice-owned output is
                        # answered from its source, which the first read stored
                        # (patching `_keeps_query` leaves the rule's vouch, bound
                        # at load, on): one source query, then none
                        self.assertEqual(requery, ("double3", 1))
                        self.assertEqual(self._data_type(plug), ("double3", 0))
                    elif resolved:
                        self.assertEqual(requery[0], "double3")
                        self.assertEqual(self._data_type(plug), requery)
                    else:
                        self.assertEqual(requery, ("Tdata", 2))
                        self.assertEqual(self._data_type(plug), ("Tdata", 1))
        self.assertEqual(self._data_type(pick.input[1]), self._requery(pick.input[1]))
        self.assertEqual(pick.input[1].get_data_type(), "double3")

    def test_generic_attr_on_plain_node_queries_once(self):
        Node.create("transform", name="src")
        xform = Node.create("transform", name="xform")
        cmds.createNode("network", name="net")
        cmds.addAttr("net", ln="generic", at="typed")
        for plug in (
            xform.specifiedManipLocation,
            _base.Attribute("xform.specifiedManipLocation"),
            Plug("net.generic"),
            _base.Attribute("net.generic"),
        ):
            with self.subTest(plug=str(plug)):
                self.assertEqual(self._requery(plug), ("Tdata", 2))
                self.assertEqual(self._data_type(plug), ("Tdata", 1))
        # a source's type is the answer of the first query, with no hook
        cmds.connectAttr("src.worldMatrix[0]", "net.generic")
        self.assertEqual(self._data_type(Plug("net.generic")), ("matrix", 1))
        self.assertEqual(self._requery(Plug("net.generic")), ("matrix", 1))

    def test_nested_choice_chain(self):
        picks = [Node.create("choice", name=f"pick{i}") for i in range(3)]
        for index in range(2):
            cmds.connectAttr(f"pick{index}.output", f"pick{index + 1}.input[0]")
        # each output queries once; only the innermost reaches DGNode's hook
        self.assertEqual(self._data_type(picks[2].output),   ("Tdata", 3))
        self.assertEqual(self._requery(picks[2].output),     ("Tdata", 4))
        self.assertEqual(self._data_type(picks[2].input[0]), ("Tdata", 3))
        self.assertEqual(self._requery(picks[2].input[0]),   ("Tdata", 4))
        Node.create("transform", name="src")
        cmds.connectAttr("src.worldMatrix[0]", "pick0.input[0]")
        self.assertEqual(
            self._data_type(picks[2].output), self._requery(picks[2].output)
        )
        self.assertEqual(picks[2].output.get_data_type(), "matrix")

    def test_answer_is_only_for_the_running_call(self):
        pick = Node.create("choice", name="pick")
        attr = _base.Attribute("pick.output")
        node = pick
        self.assertIsNone(_base._queried_data_type(attr, node))
        with mock.patch.object(_base, "_FALLBACK_QUERY", (attr, "Tdata", node)):
            self.assertEqual(_base._queried_data_type(attr, node), "Tdata")
            self.assertIsNone(
                _base._queried_data_type(_base.Attribute("pick.output"), node)
            )
            self.assertIsNone(_base._queried_data_type(pick.output, node))
            # nor for a hook running on another node than the call's
            other = Node.create("choice", name="other")
            self.assertIsNone(_base._queried_data_type(attr, other))
            self.assertIsNone(_base._queried_data_type(attr, None))
        with mock.patch.object(_base, "_FALLBACK_QUERY", (attr, "Tdata", None)):
            self.assertIsNone(_base._queried_data_type(attr, node))
        # the hook called outside data_type queries the type itself
        with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
            self.assertEqual(Node("pick")._attr_data_type_fallback(attr), "Tdata")
        self.assertEqual(len(_attr_type_queries(probe)), 1)

    def test_hook_error_restores_state(self):
        pick = Node.create("choice", name="pick")
        with mock.patch.object(
            Choice, "_attr_data_type_fallback", side_effect=RuntimeError("boom")
        ):
            self.assertEqual(self._data_type(pick.output), ((RuntimeError, "boom"), 1))
        self.assertEqual(self._data_type(pick.output), ("Tdata", 1))

    def test_overriding_hooks_query_again(self):
        Node.create("transform", name="src")

        class _ConnectingChoice(Choice):
            CUSTOM_NODE_TYPE = "perfFallbackConnecting"

            # changes the attr, then skips Choice's source lookup
            _attr_data_type_fallback = _connecting_hook(
                DGNode._attr_data_type_fallback
            )

        class _PlainChoice(Choice):
            CUSTOM_NODE_TYPE = "perfFallbackPlain"

        for name, custom in (
            ("connecting", "perfFallbackConnecting"),
            ("plain", "perfFallbackPlain"),
        ):
            cmds.createNode("choice", name=name)
            set_custom_type(name, custom)
        self.assertIs(type(Node("connecting")), _ConnectingChoice)
        self.assertIs(type(Node("plain")), _PlainChoice)
        self.assertEqual(self._data_type(Plug("connecting.input[2]")), ("double3", 2))
        self.assertEqual(self._data_type(Plug("plain.input[2]")), ("Tdata", 2))

        # a class-level patch of Choice's hook, or of DGNode's under it
        cmds.createNode("choice", name="pick")
        choice_hook = Choice.__dict__["_attr_data_type_fallback"]
        base_hook   = DGNode.__dict__["_attr_data_type_fallback"]

        def forwarding(self, attr):
            return choice_hook(self, attr)

        with mock.patch.object(Choice, "_attr_data_type_fallback", forwarding):
            self.assertEqual(self._data_type(Plug("pick.input[4]")), ("Tdata", 2))
        connecting = _connecting_hook(base_hook)
        with mock.patch.object(DGNode, "_attr_data_type_fallback", connecting):
            self.assertEqual(self._data_type(Plug("pick.input[5]")), ("double3", 2))
        self.assertEqual(self._data_type(Plug("pick.input[6]")), ("Tdata", 1))

    def test_subclass_and_instance_hooks_query_again(self):
        Node.create("transform", name="src")
        for index in range(6):
            cmds.createNode("network", name=f"net{index}")
            cmds.addAttr(f"net{index}", ln="generic", at="typed")
        base_hook = DGNode._attr_data_type_fallback
        # the hook that runs first changes the attr, then reaches DGNode's hook
        connected = ("double3", 2)

        # re-pinned (round 4a M4, C8): the Node wrapper and its forwarding hook
        # are gone, so its two blocks patch and subclass the node class itself.
        # A class-level patch of DGNode's hook
        patched = mock.patch.object(
            DGNode, "_attr_data_type_fallback", _connecting_hook(base_hook)
        )
        with patched:
            self.assertEqual(self._data_type(Plug("net0.generic")), connected)

        # a DGNode subclass overriding the hook
        class _ConnectingNode(DGNode):
            _attr_data_type_fallback = _connecting_hook(base_hook)

        plug                   = Plug("net1.generic")
        plug.__dict__["_node"] = _ConnectingNode("net1")
        self.assertEqual(self._data_type(plug), connected)

        # a hook set on one node instance, owned directly or through a Node
        attr       = _base.Attribute("net2.generic")
        attr._node = Node("net2")
        plug       = _named(Plug("net3.generic"))
        for owned, owner in ((attr, attr._node), (plug, plug.get_node())):
            with self.subTest(owner=type(owned).__name__):
                hook = _connecting_hook(base_hook)
                instance = mock.patch.object(
                    owner,
                    "_attr_data_type_fallback",
                    lambda attr, owner=owner: hook(owner, attr),
                    create=True,
                )
                with instance:
                    self.assertEqual(self._data_type(owned), connected)
                self.assertNotIn("_attr_data_type_fallback", vars(owner))

        # unpatched, both kinds of owner reuse the query again
        attr       = _base.Attribute("net4.generic")
        attr._node = Node("net4")
        self.assertEqual(self._data_type(attr), ("Tdata", 1))
        self.assertEqual(self._data_type(Plug("net5.generic")), ("Tdata", 1))

    def test_held_plugs_across_delete_undo_rename_reuse(self):
        cmds.undoInfo(state=True, infinity=True)
        Node.create("transform", name="src")
        pick = Node.create("choice", name="pick")
        cmds.connectAttr("src.translate", "pick.input[1]")
        held = [
            pick.output,
            pick.input[0],
            _base.Attribute("pick.input[3]"),
            Plug("pick.input[1]"),
        ]
        for plug in held:
            str(plug)

        def rename():
            cmds.rename("pick", "pick2")

        def reuse():
            cmds.delete("pick2")
            cmds.createNode("transform", name="pick2")
            cmds.createNode("choice", name="pick")

        steps = (
            ("live", lambda: None),
            ("deleted", lambda: cmds.delete("pick")),
            ("undone", cmds.undo),
            ("renamed", rename),
            ("reused", reuse),
        )
        seen = {}
        for label, step in steps:
            step()
            for index, plug in enumerate(held):
                with self.subTest(step=label, plug=index):
                    # a freed node (new scene) is named from freed memory
                    self.assertFalse(_holds_freed_node(plug))
                    outcome = _data_type_outcome(plug)
                    self.assertEqual(outcome, _requery_outcome(plug))
                    self.assertIsNone(_base._FALLBACK_QUERY)
                    seen[label, index] = outcome
        live = ["Tdata", "Tdata", "Tdata", "double3"]
        for label in ("live", "undone", "renamed"):
            self.assertEqual([seen[label, index] for index in range(4)], live)
        self.assertEqual(seen["deleted", 0], (RuntimeError, "pick already deleted!"))
        self.assertEqual(seen["reused", 2], (RuntimeError, "pick2 already deleted!"))
        cmds.file(new=True, force=True)
        cmds.createNode("choice", name="pick")
        self.assertEqual(self._data_type(Plug("pick.input[0]")), ("Tdata", 1))


def _result(func):
    """What ``func()`` returns, or the type and message it raises."""
    try:
        return ("ok", func())
    except Exception as exc:
        return (type(exc), str(exc))


def _name_forwards(func):
    """What ``func()`` returns or raises, and the reads of the ``DGNode`` /
    ``DAGNode`` naming it makes: their private ``_name`` (re-pinned, user decision
    2026-10-16, the property ban: the ``name`` property is the method
    ``get_name``, and ``str(node)`` and a plug's name read ``_name``)."""
    # re-pinned (round 4a M4, C8): there is no Node.__getattr__ forwarding to
    # count any more; a plug's owner is the node, whose name property is read.
    # The constructor parts the casts compare the property with are bound first,
    # so they never capture the counting ones
    _base._construct_checked_type(DGNode, "")
    reads   = []
    patches = []
    for cls in (DGNode, DAGNode):
        reader = cls.__dict__["_name"]

        def counting(node, reader=reader):
            # a constructor's type check names the node it builds (the owner's
            # cast), which is not a read of the plug's name
            if sys._getframe(1).f_code.co_name != "__init__":
                reads.append(node)
            return reader(node)

        patches.append(mock.patch.object(cls, "_name", counting))
    with patches[0], patches[1]:
        result = _result(func)
    return result, len(reads)


def _name_raises():
    """A plug owned by a node whose ``get_name`` raises and that has a ``name``
    Maya attr. Re-pinned (user decision 2026-10-16, the property ban): a node
    class declares no ``name`` property; the plug is named by the node's private
    naming, which neither reaches."""

    class _NameRaises(Transform):
        NATIVE_NODE_TYPE = "perfFullNameProbe"

        def get_name(self):
            raise AttributeError("no name")

    cmds.createNode("transform", name="w")
    cmds.addAttr("w", longName="name", dataType="string")
    node = object.__new__(_NameRaises)
    node.__dict__.update(Node(_mobject("w")).__dict__)
    plug                   = Plug("w.tx")
    plug.__dict__["_node"] = Node(node)
    return plug


def _container_owner():
    ctr                    = cmds.container(name="ctr")
    plug                   = Plug(f"{ctr}.blackBox")
    plug.__dict__["_node"] = Container(ctr)
    return plug


def _reused():
    held = _named(Node("b").tx)
    cmds.delete("b")
    cmds.createNode("transform", name="b")
    return held


def _underworld():
    plane = cmds.nurbsPlane(name="plane")[0]
    cmds.curveOnSurface(plane, uv=[(0.1, 0.1), (0.5, 0.5), (0.9, 0.2)])
    surface = cmds.listRelatives(plane, shapes=True, fullPath=True)[0]
    curve = [
        name
        for name in cmds.listRelatives(surface, allDescendents=True, fullPath=True)
        if cmds.nodeType(name) == "nurbsCurve"
    ]
    return Node(curve[0]).visibility


def _instanced():
    cmds.createNode("transform", name="T1")
    cmds.createNode("transform", name="T2")
    cmds.createNode("locator", name="S", parent="T1")
    cmds.parent("T1|S", "T2", add=True, shape=True, relative=True)
    return Node("|T2|S").visibility


def _half_built_node():
    """A plug whose node object was never constructed."""
    # re-pinned (round 4a M4, C8): no wrapper; a half-built DGNode instead
    plug                   = Node("b").tx
    plug.__dict__["_node"] = DGNode.__new__(DGNode)
    return plug


_DELETED_B = (RuntimeError, "b already deleted!")

# (case, plug factory, full_name or (error type, message), the reads of the
# DGNode / DAGNode name property each full_name makes, and whether the fn-set
# oracle (`_fn_set_full_name`) names the plug too). No case holds a freed node:
# its "already deleted" message would be read from freed memory.
# Re-pinned (round 4a M4, C8): the rows counted the name lookups the Node
# wrapper forwarded (0 on the fast path, 1 through the forwarding); with the
# wrapper gone every owner is the node itself and full_name reads its name
# property once. A component is named after its component (not the oracle's
# MPlug name); a node whose name property raises is named by its fn set.
_FULL_NAME_CASES = (
    ("node_attr", lambda: Node("a").tx, "a.translateX", 1, True),
    ("compound", lambda: Node("a").t, "a.translate", 1, True),
    ("child", lambda: Node("a").t.tx, "a.translateX", 1, True),
    ("child_index", lambda: Node("a").t[1], "a.translateY", 1, True),
    ("string", _plug("a.tx"), "a.translateX", 1, True),
    ("mplug_child", _unindexed_child, "pma.input3D[-1].input3Dx", 1, True),
    ("new_element", lambda: Node("pma").input1D[3], "pma.input1D[3]", 1, True),
    ("element_child", _plug("pma.input3D[2].input3Dx"), "pma.input3D[2].input3Dx", 1,
     True),
    ("array_root", lambda: Node("pma").input1D, "pma.input1D", 1, True),
    ("alias", _plug("b.bar"), "b.bar", 1, True),
    ("alias_long", lambda: Node("b").foo, "b.bar", 1, True),
    ("world_matrix", lambda: Node("a").worldMatrix[0], "a.worldMatrix", 1, True),
    ("same_short_name", lambda: Node("|g1|dup").tx, "g1|dup.translateX", 1, True),
    ("namespace", lambda: Node("ns:n").tx, "ns:n.translateX", 1, True),
    ("shape", lambda: Node("locShape").localPositionX, "locShape.localPositionX", 1,
     True),
    ("choice", lambda: Node("pick").input[0], "pick.input[0]", 1, True),
    ("joint", lambda: Node("jnt").jointOrientX, "jnt.jointOrientX", 1, True),
    ("underworld", _underworld, "planeShape->curveShape1.visibility", 1, True),
    ("instanced", _instanced, "T2|S.visibility", 1, True),
    ("renamed", _renamed, "renamed.translateX", 1, True),
    ("delete_undone", _delete_undone, "b.translateX", 1, True),
    ("readded", lambda: _readded("b"), "b.dd", 1, True),
    ("undone", lambda: _undone("b"), "b.undone", 1, True),
    ("extension", lambda: _extension(False), "pma.perfConnect", 1, True),
    # re-pinned (round 3b review): deleteExtension frees the attribute, which the
    # name was read from ("pma."); the plug keeps a handle of it and raises
    ("extension_gone", lambda: _extension(True),
     (RuntimeError, "pma.perfConnect already deleted!"), 1, False),
    ("deleted", lambda: _deleted("b"), _DELETED_B, 1, False),
    ("reused", _reused, _DELETED_B, 1, False),
    ("component", _component, "planeShape.cv[1][1]", 1, False),
    ("attribute", lambda: _base.Attribute("b.tx"), "b.translateX", 1, True),
    ("container_owner", _container_owner, "ctr.blackBox", 1, True),
    # re-pinned (the property ban): named through `_name`, read once, was 0
    ("name_raises", _name_raises, "w.translateX", 1, True),
    # the half-built node's name property raises AttributeError, which Python
    # retries through DGNode.__getattr__ ("name"). Re-pinned (user decision
    # 2026-10-16, the property ban): get_full_name is a method, so its error is
    # not retried through Plug.__getattr__ (whose container query named the node
    # once more): one read, was two
    # Re-pinned again (the property ban): the name is the private `_name`, whose
    # validity check reads the missing handle: AttributeError '_objhandle'
    ("half_built_node", _half_built_node, (AttributeError, "_objhandle"), 1, False),
)


def _fn_set_full_name(plug):
    """The name of ``plug`` read without ``full_name``, ``name`` or ``alias``: its
    owner's fn set name (the cast of its MPlug's node when it holds none) and the
    MPlug's partial name."""
    owner = plug.__dict__["_node"] or Node(plug.__dict__["_mplug"].node())
    fn    = owner.__dict__["_fn_set"]
    name  = fn.partialPathName() if isinstance(fn, OpenMaya.MFnDagNode) else fn.name()
    attr  = plug.__dict__["_mplug"].partialName(False, False, False, True, False, True)
    return f"{name}.{attr}"


class TestChoiceOutputFromSource(MayaTestCase):
    """Round 6, S4: a Choice's output takes its selected input's source type
    when that source is a static cache hit (exact class, rig's own hook), with
    the answer getAttr and the hook give; every other case queries."""

    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        _base._STATIC_DATA_TYPE.clear()
        self._registered = dict(_base._NODE_CLASS_DICT)

    def tearDown(self):
        _base._NODE_CLASS_DICT.clear()
        _base._NODE_CLASS_DICT.update(self._registered)
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        super().tearDown()

    def _data_type(self, plug):
        """The data type outcome of `plug` and the type queries it made (not
        the ones a selector read makes)."""
        with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
            outcome = _data_type_outcome(plug)
        return outcome, len(_attr_type_queries(probe))

    def _legacy(self, name):
        """The outcome with the rule off: getAttr, then the hook."""
        with mock.patch.object(_base, "_CHOICE", None):
            return _data_type_outcome(Node(name.split(".")[0]).output)

    def _sources(self):
        src = Node.create("transform", name="src")
        cmds.addAttr("src", ln="dynDouble", at="double")
        cmds.addAttr("src", ln="dynString", dt="string")
        for node_type, name in (
            ("multiplyDivide", "md"),
            ("condition", "cond"),
            ("plusMinusAverage", "pma"),
            ("decomposeMatrix", "dm"),
            ("multiply", "mul"),
            ("sum", "sm"),
            ("choice", "chain"),
        ):
            cmds.createNode(node_type, name=name)
        cmds.connectAttr("src.translate", "chain.input[0]")
        cmds.polyCube(name="cube")
        cmds.circle(name="crv")
        return src, (
            "src.translate", "src.translateX", "src.rotate", "src.rotateX",
            "src.scale", "src.visibility", "src.rotateOrder", "src.message",
            "src.worldMatrix[0]", "src.matrix", "md.output", "md.outputX",
            "md.operation", "cond.outColor", "cond.outColorR", "pma.output3D",
            "pma.output1D", "pma.output2D", "dm.outputScale", "dm.outputQuat",
            "dm.outputTranslateX", "mul.output", "sm.output", "time1.outTime",
            "src.dynDouble", "src.dynString", "cubeShape.outMesh",
            "crvShape.worldSpace[0]", "chain.output",
        )

    def test_source_kind_matrix_matches_getattr_and_hook(self):
        _, sources = self._sources()
        cmds.createNode("multiplyDivide", name="drv")
        for index, source in enumerate(sources):
            for driven in (False, True):
                with self.subTest(source=source, driven=driven):
                    name = f"pick{index}{'d' if driven else 's'}"
                    Node.create("choice", name=name)
                    cmds.connectAttr(source,       f"{name}.input[0]")
                    cmds.connectAttr("md.outputY", f"{name}.input[1]")
                    cmds.connectAttr("src.scale",  f"{name}.input[2]")
                    if driven:
                        cmds.connectAttr("drv.outputX", f"{name}.selector")

                    def select(value, name=name, driven=driven):
                        if driven:
                            cmds.setAttr("drv.input1X", value)
                        else:
                            cmds.setAttr(f"{name}.selector", value)

                    # the source's static entry, when it has one
                    _data_type_outcome(Plug(source))
                    cached = Plug(source)._static_type_key() is not None
                    for value, evaluate in ((0, False), (0, True), (1, False), (2, True), (0, True)):
                        select(value)
                        if evaluate:
                            cmds.getAttr(f"{name}.output")
                        expected = self._legacy(f"{name}.output")
                        outcome, queries = self._data_type(Node(name).output)
                        self.assertEqual(outcome, expected)
                        if value == 0:
                            self.assertEqual(queries == 0, cached)

    def test_cases_that_still_query(self):
        Node.create("transform", name="src")
        cmds.addAttr("src", ln="dynDouble", at="double")
        pick  = Node.create("choice", name="pick")
        chain = Node.create("choice", name="chain")
        cmds.connectAttr("src.translate", "pick.input[0]")
        cmds.connectAttr("src.dynDouble", "pick.input[1]")
        cmds.connectAttr("pick.output",   "chain.input[0]")
        _data_type_outcome(Plug("src.translate"))
        self.assertEqual(self._data_type(pick.output), ("double3", 0))
        for selector in (1, 5):   # a dynamic source, an unmade input
            with self.subTest(selector=selector):
                pick.selector.set(selector)
                outcome, queries = self._data_type(pick.output)
                self.assertEqual(outcome, self._legacy("pick.output"))
                self.assertGreaterEqual(queries, 1)
        pick.selector.set(0)
        # a selector below 0 (only a connection can drive it there)
        cmds.createNode("multiplyDivide", name="drv")
        cmds.setAttr("drv.input1X", -1)
        cmds.connectAttr("drv.outputX", "pick.selector")
        outcome, queries = self._data_type(pick.output)
        self.assertEqual((outcome, queries > 0), (self._legacy("pick.output"), True))
        cmds.disconnectAttr("drv.outputX", "pick.selector")
        pick.selector.set(0)
        # a chained choice: its source, a choice output, has no static entry
        outcome, queries = self._data_type(chain.output)
        self.assertEqual((outcome, queries > 0), (self._legacy("chain.output"), True))
        # a plug with no owner queries as before
        self.assertEqual(self._data_type(Plug("pick.output")), ("double3", 1))

    def test_driven_selector_moves(self):
        Node.create("transform", name="src")
        cmds.createNode("multiplyDivide", name="drv")
        pick = Node.create("choice", name="pick")
        cmds.connectAttr("src.translate",  "pick.input[0]")
        cmds.connectAttr("src.translateX", "pick.input[1]")
        cmds.connectAttr("drv.outputX",    "pick.selector")
        for plug in ("src.translate", "src.translateX"):
            _data_type_outcome(Plug(plug))
        for value, expected in ((0, "double3"), (1, "doubleLinear"), (0, "double3")):
            with self.subTest(selector=value):
                cmds.setAttr("drv.input1X", value)
                self.assertEqual(self._data_type(pick.output), (expected, 0))
                self.assertEqual(self._legacy("pick.output"), expected)

    def test_user_hooks_still_query(self):
        Node.create("transform", name="src")
        _data_type_outcome(Plug("src.translate"))
        calls = []

        class _HookedChoice(Choice):
            CUSTOM_NODE_TYPE = "r6s4HookedChoice"

            def _attr_data_type_fallback(self, attr):
                calls.append(str(attr))
                return super()._attr_data_type_fallback(attr)

        cmds.createNode("choice", name="sub")
        set_custom_type("sub", "r6s4HookedChoice")
        pick = Node.create("choice", name="pick")
        for name in ("sub", "pick"):
            cmds.connectAttr("src.translateX", f"{name}.input[0]")
        _data_type_outcome(Plug("src.translateX"))
        sub = Node("sub")
        self.assertIs(type(sub), _HookedChoice)
        outcome, queries = self._data_type(sub.output)
        self.assertEqual((outcome, queries), ("doubleLinear", 1))
        self.assertEqual(calls, ["sub.output"])
        # a hook set on the node instance
        hook = mock.patch.object(
            pick, "_attr_data_type_fallback",
            lambda attr: Choice._attr_data_type_fallback(pick, attr), create=True,
        )
        with hook:
            self.assertEqual(self._data_type(pick.output), ("doubleLinear", 1))
        # a class-level patch of Choice's hook
        original = Choice.__dict__["_attr_data_type_fallback"]
        with mock.patch.object(
            Choice, "_attr_data_type_fallback",
            lambda self, attr: original(self, attr),
        ):
            self.assertEqual(self._data_type(pick.output), ("doubleLinear", 1))
        self.assertEqual(self._data_type(pick.output), ("doubleLinear", 0))


def _getattr_type(name):
    """``getAttr -type`` of `name` as `Attribute.get_data_type` reads it."""
    typ = cmds.getAttr(name, type=True)
    return "compound" if typ == "TdataCompound" else typ


class TestChoiceSourceFill(MayaTestCase):
    """Round 6, S4b: a Choice's output whose selected input's source has a
    static key but no `_STATIC_DATA_TYPE` entry queries the source once,
    stores it and answers from it; every other case queries the output."""

    TEST_START_NEW_SCENE = True

    # covered source kinds: (node type, attr) on a node named "s"
    COVERED = (
        ("normalize", "output"),
        ("decomposeMatrix", "outputScale"),
        ("plusMinusAverage", "output3D"),
        ("condition", "outColor"),
        ("transform", "translate"),
        ("transform", "translateX"),
        ("transform", "visibility"),
        ("multiplyDivide", "operation"),
        ("curveInfo", "knots[3]"),
        ("curveInfo", "controlPoints[1]"),
        ("curveInfo", "controlPoints[2].xValue"),
    )

    def setUp(self):
        super().setUp()
        _base._STATIC_DATA_TYPE.clear()
        _base._ELEMENT_MADE.clear()
        self._registered = dict(_base._NODE_CLASS_DICT)

    def tearDown(self):
        _base._NODE_CLASS_DICT.clear()
        _base._NODE_CLASS_DICT.update(self._registered)
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        super().tearDown()

    def _queries(self, plug):
        """The outcome of `plug`'s data type and the plugs it queried the type
        of (not the selector)."""
        with mock.patch.object(cmds, "getAttr", wraps=cmds.getAttr) as probe:
            outcome = _data_type_outcome(plug)
        return outcome, [call.args[0] for call in _attr_type_queries(probe)]

    def _legacy(self, name):
        """The outcome with the rule off: getAttr on the output, then the hook."""
        with mock.patch.object(_base, "_CHOICE", None):
            return _data_type_outcome(Node(name.split(".")[0]).output)

    def _choice(self, source, name):
        Node.create("choice", name=name)
        cmds.connectAttr(source, f"{name}.input[0]")
        cmds.connectAttr("md.outputY", f"{name}.input[1]")
        return Node(name)

    def test_covered_kinds_fill_from_the_source(self):
        for node_type, attr in self.COVERED:
            with self.subTest(source=f"{node_type}.{attr}"):
                cmds.file(new=True, force=True)
                _base._STATIC_DATA_TYPE.clear()
                _base._ELEMENT_MADE.clear()
                cmds.createNode("multiplyDivide", name="md")
                for name in ("s", "t"):
                    cmds.createNode(node_type, name=name)
                source = f"s.{attr}"
                pick   = self._choice(source, "pick")
                cmds.getAttr("pick.output")
                key = Plug(source)._static_type_key()
                self.assertIsNotNone(key)
                self.assertNotIn(key, _base._STATIC_DATA_TYPE)
                raw = _getattr_type("pick.output")
                outcome, queried = self._queries(pick.output)
                # one query, on the source, stored under its key
                self.assertEqual(queried, [source])
                self.assertEqual(_base._STATIC_DATA_TYPE.get(key), outcome)
                self.assertEqual(outcome, _getattr_type(source))
                self.assertEqual(_base._ELEMENT_MADE, {})
                # the answer getAttr gives (or, where it says typed, the hook)
                if raw not in ("typed", "Tdata"):
                    self.assertEqual(outcome, raw)
                self.assertEqual(outcome, self._legacy("pick.output"))
                # a second choice on the same source kind makes no query
                other = self._choice(f"t.{attr}", "other")
                self.assertEqual(self._queries(other.output), (outcome, []))
                # the source itself is now a static hit
                self.assertEqual(self._queries(Plug(source)), (outcome, []))

    def test_source_query_makes_nothing(self):
        # the source exists (it is connected); the query adds no node, no
        # element, no undo entry, and evaluates nothing
        cmds.createNode("multiplyDivide", name="md")
        cmds.createNode("transform",      name="drv")
        cmds.createNode("normalize",      name="s")
        cmds.createNode("curveInfo",      name="ci")
        cmds.connectAttr("drv.translate", "s.input")
        pick = self._choice("s.output", "pick")
        cmds.getAttr("pick.output")
        knot = self._choice("ci.knots[3]", "knot")
        cmds.undoInfo(state=True, infinity=True)
        cmds.flushUndo()

        def state():
            return (
                sorted(cmds.ls()),
                list(
                    OpenMaya.MSelectionList().add("ci.knots").getPlug(0)
                    .getExistingArrayAttributeIndices()
                ),
                cmds.undoInfo(q=True, undoName=True),
            )

        before = state()
        cmds.setAttr("drv.translateX", 2.0)
        self.assertTrue(cmds.isDirty("s.output"))
        self.assertEqual(self._queries(pick.output), ("double3", ["s.output"]))
        self.assertEqual(self._queries(knot.output)[1], ["ci.knots[3]"])
        # (the setAttr is not undoable here: flushUndo emptied the queue)
        cmds.flushUndo()
        self.assertEqual(state(), before)
        self.assertTrue(cmds.isDirty("s.output"))
        # the output query evaluates the source
        cmds.getAttr("pick.output", type=True)
        self.assertFalse(cmds.isDirty("s.output"))

    def test_uncovered_cases_query_the_output(self):
        cmds.createNode("multiplyDivide", name="md")
        Node.create("transform", name="src")
        cmds.addAttr("src", ln="dynDouble", at="double")
        cmds.createNode("network", name="net")
        cmds.addAttr("net", ln="value", at="double3")
        for axis in "XYZ":
            cmds.addAttr("net", ln=f"value{axis}", at="double", parent="value")
        cmds.polyCube(name="cube")
        cmds.circle(name="crv")
        cmds.createNode("choice", name="chain")
        cmds.connectAttr("src.translate", "chain.input[0]")
        cases = (
            "chain.output",            # generic (a chained choice)
            "cubeShape.outMesh",       # typed
            "crvShape.worldSpace[0]",  # typed under an element
            "src.matrix",              # matrix (with a static key)
            "src.worldMatrix[0]",      # matrix under an element
            "src.message",             # message
            "src.dynDouble",           # dynamic
            "net.value",               # dynamic compound (rail_spine's network.value)
        )
        for index, source in enumerate(cases):
            with self.subTest(source=source):
                _base._STATIC_DATA_TYPE.clear()
                name = f"pick{index}"
                pick = self._choice(source, name)
                outcome, queried = self._queries(pick.output)
                self.assertIn(f"{name}.output", queried)
                self.assertEqual(outcome, self._legacy(f"{name}.output"))
        # an unconnected selected input, a selector out of range, below 0
        pick = self._choice("src.translate", "pick")
        cmds.connectAttr("src.translateY", "pick.input[2]")
        cmds.disconnectAttr("src.translateY", "pick.input[2]")
        cmds.createNode("multiplyDivide", name="drv")
        cmds.setAttr("drv.input1X", -1)
        for selector in (2, 7, -1):
            with self.subTest(selector=selector):
                _base._STATIC_DATA_TYPE.clear()
                if selector < 0:
                    cmds.connectAttr("drv.outputX", "pick.selector")
                else:
                    pick.selector.set(selector)
                outcome, queried = self._queries(pick.output)
                self.assertEqual(queried[:1], ["pick.output"])
                self.assertEqual(outcome, self._legacy("pick.output"))

    def test_user_hooks_query_the_output(self):
        cmds.createNode("multiplyDivide", name="md")
        cmds.createNode("normalize", name="s")

        class _HookedChoice(Choice):
            CUSTOM_NODE_TYPE = "r6s4bHookedChoice"

            def _attr_data_type_fallback(self, attr):
                return super()._attr_data_type_fallback(attr)

        cmds.createNode("choice", name="sub")
        set_custom_type("sub", "r6s4bHookedChoice")
        cmds.connectAttr("s.output", "sub.input[0]")
        sub = Node("sub")
        self.assertIs(type(sub), _HookedChoice)
        # (an unevaluated output can say typed: the hook then reads the source)
        outcome, queried = self._queries(sub.output)
        self.assertEqual((outcome, queried[:1]), ("double3", ["sub.output"]))
        _base._STATIC_DATA_TYPE.clear()
        pick = self._choice("s.output", "pick")
        hook = mock.patch.object(
            pick, "_attr_data_type_fallback",
            lambda attr: Choice._attr_data_type_fallback(pick, attr), create=True,
        )
        with hook:
            outcome, queried = self._queries(pick.output)
            self.assertEqual((outcome, queried[:1]), ("double3", ["pick.output"]))
        _base._STATIC_DATA_TYPE.clear()
        original = Choice.__dict__["_attr_data_type_fallback"]
        with mock.patch.object(
            Choice, "_attr_data_type_fallback",
            lambda self, attr: original(self, attr),
        ):
            outcome, queried = self._queries(pick.output)
            self.assertEqual((outcome, queried[:1]), ("double3", ["pick.output"]))
        _base._STATIC_DATA_TYPE.clear()
        key = Plug("s.output")._static_type_key()
        self.assertNotIn(key, _base._STATIC_DATA_TYPE)
        # rig's own hook: the source, once
        self.assertEqual(self._queries(pick.output), ("double3", ["s.output"]))
        self.assertEqual(self._queries(pick.output), ("double3", []))

    def test_conversion_node_source_is_the_source(self):
        # the hook's source is the conversion node's output, not the plug
        # behind it: a time / double unit output is that output's type, a
        # unitConversion's generic output queries the choice output, with the
        # plug behind it cached or not
        cases = (
            ("transform", "translateX", "unitToTimeConversion", "time"),
            ("time", "outTime", "timeToUnitConversion", "double"),
            ("transform", "rotateX", "unitConversion", None),
            ("transform", "translateX", "unitConversion", None),
            ("transform", "visibility", "unitConversion", None),
            ("multiplyDivide", "operation", "unitConversion", None),
        )
        for node_type, attr, conversion, filled in cases:
            for warm in (False, True):
                with self.subTest(source=f"{node_type}.{attr}", via=conversion, warm=warm):
                    cmds.file(new=True, force=True)
                    _base._STATIC_DATA_TYPE.clear()
                    _base._ELEMENT_MADE.clear()
                    cmds.createNode("multiplyDivide", name="md")
                    cmds.createNode(node_type,        name="s")
                    cmds.createNode(conversion,       name="uc")
                    cmds.connectAttr(f"s.{attr}", "uc.input")
                    pick   = self._choice("uc.output", "pick")
                    legacy = self._legacy("pick.output")
                    _base._STATIC_DATA_TYPE.clear()
                    if warm:
                        # the plug behind the conversion node is a static hit
                        Plug(f"s.{attr}").get_data_type()
                    outcome, queried = self._queries(pick.output)
                    self.assertEqual(outcome, legacy)
                    self.assertEqual(outcome, _getattr_type("uc.output"))
                    if filled is None:
                        self.assertEqual(queried, ["pick.output", "uc.output"])
                    else:
                        self.assertEqual((outcome, queried), (filled, ["uc.output"]))

    def test_uncastable_source_raises_as_before(self):
        # an empty nurbsCurve shape: rig's cast of it raises, and so does the
        # hook that names the source; the output query raises it as before
        for attr in ("spans", "degree", "form"):
            with self.subTest(attr=attr):
                cmds.file(new=True, force=True)
                _base._STATIC_DATA_TYPE.clear()
                cmds.createNode("multiplyDivide", name="md")
                cmds.createNode("nurbsCurve", name="s")
                pick   = self._choice(f"s.{attr}", "pick")
                legacy = self._legacy("pick.output")
                self.assertIs(legacy[0], RuntimeError)
                _base._STATIC_DATA_TYPE.clear()
                outcome, queried = self._queries(pick.output)
                self.assertEqual(outcome, legacy)
                self.assertEqual(queried, ["pick.output"])
                self.assertEqual(_base._STATIC_DATA_TYPE, {})


class TestFullNameReadsTheOwner(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        self._registered = dict(_base._NODE_CLASS_DICT)

    def tearDown(self):
        if cmds.attributeQuery("perfConnect", type="plusMinusAverage", exists=True):
            _delete_extension()
        _base._NODE_CLASS_DICT.clear()
        _base._NODE_CLASS_DICT.update(self._registered)
        _base._CLASS_BY_TYPE.clear()
        _base._CASTABLE_TYPES.clear()
        super().tearDown()

    def _scene(self):
        cmds.file(new=True, force=True)
        cmds.undoInfo(state=True, infinity=True)
        if cmds.attributeQuery("perfConnect", type="plusMinusAverage", exists=True):
            _delete_extension()
        for name in ("a", "b", "g1", "g2"):
            cmds.createNode("transform", name=name)
        cmds.createNode("transform", name="dup",      parent="g1")
        cmds.createNode("transform", name="dup",      parent="g2")
        cmds.createNode("locator",   name="locShape", parent="a")
        cmds.createNode("plusMinusAverage", name="pma")
        cmds.createNode("choice",           name="pick")
        cmds.createNode("joint",            name="jnt")
        cmds.namespace(add="ns")
        cmds.createNode("transform", name="ns:n")
        cmds.addAttr("b", ln="foo", at="double")
        cmds.aliasAttr("bar", "b.foo")
        cmds.addAttr("b", ln="dd", at="double")

    def _full_name(self, factory):
        """What ``full_name`` and ``str`` give twice on the plug ``factory`` builds
        in a fresh scene, the class of the owner the plug then holds and the name
        property reads made."""
        self._scene()
        plug = factory()
        results, reads = _name_forwards(
            lambda: [
                # (re-pinned, user decision 6C 2026-10-17: a plug's name as rig reads it, `_name_of`; str() is marked)
                _result(lambda: plug.get_full_name()),
                _result(lambda: _base._name_of(plug)),
                _result(lambda: plug.get_full_name()),
                _result(lambda: _base._name_of(plug)),
            ]
        )
        return results, type(plug.__dict__["_node"]), reads

    def test_full_name_matches_the_owner_formula(self):
        # full_name reads the owner's name property once, and the oracle naming
        # the plug from the owner's fn set and the MPlug agrees with it
        for case, factory, expected, reads, oracle in _FULL_NAME_CASES:
            with self.subTest(case=case):
                results, owner_cls, count = self._full_name(factory)
                if not isinstance(expected, tuple):
                    expected = ("ok", expected)
                self.assertEqual(results, ("ok", [expected] * 4))
                self.assertTrue(issubclass(owner_cls, Node))
                self.assertEqual(count, 4 * reads)
                if oracle:
                    self._scene()
                    self.assertEqual(_fn_set_full_name(factory()), expected[1])

    def test_cases_hold_no_freed_node(self):
        # a freed node's message is arbitrary and naming it can crash Maya, so a
        # case may delete its node, to the undo queue, but not free it
        for case, factory, *_ in _FULL_NAME_CASES:
            with self.subTest(case=case):
                self._scene()
                self.assertFalse(_holds_freed_node(factory()))

    def test_full_name_matches_the_previous_formula(self):
        for case, factory, expected, _, _ in _FULL_NAME_CASES:
            if not isinstance(expected, str):
                continue
            with self.subTest(case=case):
                self._scene()
                plug = factory()
                # a node whose name property raises is named by its fn set, not
                # by its Maya attr of that name
                if type(plug) is not ComponentPlug and case != "name_raises":
                    self.assertEqual(plug.get_full_name(), f"{plug.get_node().get_name()}.{plug.get_alias()}")
                self.assertEqual(plug.get_full_name(), expected)

    def test_referenced_node(self):
        folder = tempfile.mkdtemp(prefix="rig_full_name_ref_")
        path   = os.path.join(folder, "rig_full_name_ref.ma")
        try:
            cmds.file(new=True, force=True)
            cmds.createNode("transform", name="refT")
            cmds.file(rename=path)
            cmds.file(save=True, type="mayaAscii", force=True)
            # re-pinned (round 4a M4, C8): the forwarded variant is gone; the
            # fn-set oracle names the plug without reading the name property
            for oracle in (False, True):
                with self.subTest(oracle=oracle):
                    cmds.file(new=True, force=True)
                    cmds.file(path, reference=True, namespace="ref")
                    plug = _named(Node("ref:refT").tx)
                    if oracle:
                        loaded = _name_forwards(lambda: _fn_set_full_name(plug))
                    else:
                        loaded = _name_forwards(lambda: plug.get_full_name())
                    self.assertEqual(
                        loaded, (("ok", "ref:refT.translateX"), int(not oracle))
                    )
                    # unloading frees the node, whose name is then read from freed
                    # memory, so the plug is not named again
                    reference = cmds.referenceQuery(path, referenceNode=True)
                    cmds.file(unloadReference=reference)
                    self.assertTrue(_holds_freed_node(plug))
        finally:
            cmds.file(new=True, force=True)
            shutil.rmtree(folder, ignore_errors=True)

    def test_plug_keeps_the_attribute_property(self):
        # re-pinned (user decision 2026-10-16, the property ban): the name is the
        # method get_full_name. `_names_own_plug` and the tests that wrap
        # `Attribute.get_full_name` still see the one function on Plug;
        # ComponentPlug names itself
        self.assertIs(Plug.get_full_name, _base.Attribute.get_full_name)
        self.assertIsNot(ComponentPlug.get_full_name, _base.Attribute.get_full_name)

class TestAnimCurveCost(MayaTestCase):
    """Features step 5: keys (``AnimCurve([...])``) cost the plain ``<<`` nothing measurable,
    and a big keying statement stays fast. ``Plug.__lshift__`` reaches the keys code through
    one identity test (``type(other) is _Keys``, after the spec branch): a value, a plug or a
    list runs no code of `rig._internal.anim_keys`. 100 transforms keyed on ``t`` (300 curves
    of 240 keys) in one statement took about 290 ms in the prototype and about 140 ms here."""

    TEST_START_NEW_SCENE = True

    def test_a_value_a_plug_or_a_list_runs_no_keys_code(self):
        from rig import List
        from rig._internal import anim_keys

        a      = Node.create("transform", name="a")
        b      = Node.create("transform", name="b")
        refuse = mock.Mock(side_effect=AssertionError("keys code ran"))
        with mock.patch.multiple(anim_keys, inject=refuse, inject_rows=refuse, fanout=refuse, _plan_plug=refuse):
            a.tx            << 5
            a.ty            << b.tx
            a.t             << [1, 2, 3]
            a.r             << b.r
            a.tz            << None
            List([a, b]).sx << 2
            List([a, b]).sy << [1, 2]
        self.assertEqual((cmds.getAttr("a.tx"), cmds.getAttr("b.sy")), (1, 2))

    def test_the_keys_branch_is_one_identity_test(self):
        import inspect

        from rig._internal import plug as plug_module

        source = inspect.getsource(plug_module.Plug.__lshift__.__wrapped__)
        self.assertEqual(source.count("_Keys"), 1)
        self.assertIn("if type(other) is _Keys:", source)
        # after the spec branch: a spec keeps its place on the hot path
        self.assertLess(source.index("_is_attribute_spec(other)"), source.index("type(other) is _Keys"))

    def test_a_three_hundred_curve_build_under_its_budget(self):
        import time

        import numpy as np
        from rig import AnimCurve, List

        nodes = List(Node.create("transform", name=f"n{i}") for i in range(100))
        data  = np.random.default_rng(5).random((240, 3))
        start = time.perf_counter()
        nodes.t << AnimCurve(data)
        built = time.perf_counter() - start
        self.assertEqual(len(cmds.ls(type="animCurveTL")), 300)
        self.assertLess(built, 1.0, f"300 curves x 240 keys took {built * 1e3:.0f} ms")
        start = time.perf_counter()
        nodes.t << AnimCurve(data)  # unchanged: read and compared, nothing written
        same = time.perf_counter() - start
        self.assertLess(same, 1.0, f"the unchanged re-run took {same * 1e3:.0f} ms")
