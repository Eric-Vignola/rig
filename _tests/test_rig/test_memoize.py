"""Tests for ``rig._internal.memoize``.

Covers both ``@memoize`` (caching with MObjectHandle staleness check)
and ``@vectorize`` (NumPy-style strict broadcasting).
"""

from unittest import mock

from maya import cmds
from maya.api import OpenMaya
from rig import List, Node, Plug
from rig._internal import memoize as memoize_module
from rig._internal.memoize import (
    _attribute_key,
    _broadcast_len,
    _node_identity,
    _stable_key,
    memoize,
    vectorize,
)
from rig._tests._base import MayaTestCase


class TestBroadcastLen(MayaTestCase):
    def test_scalars(self):
        self.assertEqual(_broadcast_len(5),        1)
        self.assertEqual(_broadcast_len(3.14),     1)
        self.assertEqual(_broadcast_len(None),     1)
        self.assertEqual(_broadcast_len("foo"),    1)
        self.assertEqual(_broadcast_len(b"bytes"), 1)

    def test_sequences(self):
        self.assertEqual(_broadcast_len([1, 2, 3]), 3)
        self.assertEqual(_broadcast_len((1,)),      1)
        self.assertEqual(_broadcast_len([]),        0)


class TestVectorizeStrictBroadcast(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def test_no_pluglist_calls_func_directly(self):
        # No List among the args => no vectorisation, raw call.
        @vectorize
        def f(a, b):
            return (a, b)

        # Plain list isn't a trigger.
        self.assertEqual(f(1, 2), (1, 2))
        self.assertEqual(f([1, 2, 3], 5), ([1, 2, 3], 5))

    def test_equal_length_pluglist_broadcasts(self):
        @vectorize
        def f(a, b):
            return a + b

        nodes_a = List([1, 2, 3])
        result  = f(nodes_a, [10, 20, 30])
        self.assertEqual(list(result), [11, 22, 33])

    def test_scalar_broadcasts_against_pluglist(self):
        @vectorize
        def f(a, b):
            return a + b

        nodes_a = List([1, 2, 3])
        result  = f(nodes_a, 5)
        self.assertEqual(list(result), [6, 7, 8])

    def test_length_one_list_broadcasts(self):
        @vectorize
        def f(a, b):
            return a + b

        nodes_a = List([1, 2, 3])
        result  = f(nodes_a, [100])
        self.assertEqual(list(result), [101, 102, 103])

    def test_mismatched_lengths_raises(self):
        @vectorize
        def f(a, b):
            return a + b

        nodes_a = List([1, 2, 3, 4, 5])
        with self.assertRaises(ValueError) as cm:
            f(nodes_a, [10, 20, 30])
        msg = str(cm.exception)
        self.assertIn("cannot broadcast", msg)
        self.assertIn("3", msg)
        self.assertIn("5", msg)

    def test_mismatched_kwargs_raises(self):
        @vectorize
        def f(a, b=None):
            return (a, b)

        nodes_a = List([1, 2, 3])
        with self.assertRaises(ValueError) as cm:
            f(nodes_a, b=[10, 20])
        msg = str(cm.exception)
        self.assertIn("cannot broadcast", msg)
        # Make sure the offending kwarg name appears.
        self.assertIn("b=", msg)

    def test_empty_list_with_non_empty_raises(self):
        @vectorize
        def f(a, b):
            return (a, b)

        nodes_a = List([])
        # Length-0 vs length-3 must error (NumPy-style strict).
        with self.assertRaises(ValueError):
            f(nodes_a, [1, 2, 3])

    def test_single_result_unwrapped(self):
        @vectorize
        def f(a):
            return a * 2

        result = f(List([5]))
        # One result => returned directly, not wrapped in List.
        self.assertEqual(result, 10)

    def test_multiple_results_wrapped_in_pluglist(self):
        @vectorize
        def f(a):
            return a * 2

        result = f(List([1, 2, 3]))
        self.assertIsInstance(result, List)
        self.assertEqual(list(result), [2, 4, 6])

    def test_favor_index_caps_iteration(self):
        @vectorize(favor_index=0)
        def f(a, b):
            return (a, b)

        # Even with longer matching lists, favor_index=0 caps to len(args[0]).
        nodes_a = List([1, 2])
        result  = f(nodes_a, [10, 20])  # both len 2 anyway
        self.assertEqual(list(result), [(1, 10), (2, 20)])

    def test_zero_args_calls_func(self):
        @vectorize
        def f():
            return "no-args"

        self.assertEqual(f(), "no-args")

    def test_falsy_returns_preserved(self):
        # Distinguishes mine from Eric's behaviour -- `0` is preserved.
        @vectorize
        def f(a):
            return 0 if a < 5 else a

        result = f(List([1, 2, 10]))
        self.assertEqual(list(result), [0, 0, 10])

    def test_none_returns_dropped(self):
        @vectorize
        def f(a):
            return None if a < 5 else a

        result = f(List([1, 2, 10]))
        # None is filtered; only the qualifying result remains.
        self.assertEqual(result, 10)


class TestMemoize(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def test_same_args_return_same_result(self):
        call_count = {"n": 0}

        @memoize
        def add(a, b):
            call_count["n"] += 1
            return a + b

        self.assertEqual(add(2, 3), 5)
        self.assertEqual(add(2, 3), 5)
        self.assertEqual(add(2, 3), 5)
        # Cached after first call.
        self.assertEqual(call_count["n"], 1)

    def test_different_args_different_result(self):
        @memoize
        def add(a, b):
            return a + b

        self.assertEqual(add(2, 3), 5)
        self.assertEqual(add(3, 4), 7)

    def test_int_and_float_collapse_to_same_key(self):
        # Memoize converts ints to floats when keying.
        call_count = {"n": 0}

        @memoize
        def add(a, b):
            call_count["n"] += 1
            return a + b

        add(2, 3)
        add(2.0, 3.0)
        # Same cache hit.
        self.assertEqual(call_count["n"], 1)

    def test_memoize_with_plug_args_caches(self):
        node       = Node.create("transform", name="cube1")
        call_count = {"n": 0}

        @memoize
        def double(plug):
            call_count["n"] += 1
            return str(plug)

        result1 = double(node.translateX)
        result2 = double(node.translateX)
        self.assertEqual(result1, result2)
        self.assertEqual(call_count["n"], 1)


class TestMemoizeKeyCollisions(MayaTestCase):
    """Calls whose cache keys merely share a hash must not share an entry.

    CPython reserves -1 as an error code, so ``hash(-1) == hash(-2) == -2``
    (and the same for -1.0 / -2.0). The caches used to key on
    ``hash(key_tuple)``, so any two calls differing only by -1 vs -2 got the
    first call's result: ``n.tx * -2`` returned the ``n.tx * -1`` node.
    """

    TEST_START_NEW_SCENE = True

    def test_hashes_do_collide(self):
        # The premise: if this ever stops holding, the tests below still pin
        # the behaviour, they just no longer exercise a real hash collision.
        key = (("id", 1), "tx")
        self.assertEqual(hash(-1.0), hash(-2.0))
        self.assertEqual(hash((key, -1.0)), hash((key, -2.0)))

    def test_memoize_colliding_scalars(self):
        call_count = {"n": 0}

        @memoize
        def identity(a):
            call_count["n"] += 1
            return a

        self.assertEqual(identity(-1),         -1)
        self.assertEqual(identity(-2),         -2)
        self.assertEqual(call_count["n"],      2)
        self.assertEqual(len(identity._cache), 2)
        # Both entries still dedupe.
        self.assertEqual(identity(-1),    -1)
        self.assertEqual(identity(-2.0),  -2)
        self.assertEqual(call_count["n"], 2)

    def _assert_distinct_ops(self, make, expected):
        node = Node.create("transform", name="n")
        first, second = make(node)
        node.tx << 3
        self.assertNotEqual(str(first), str(second))
        self.assertAlmostEqual(cmds.getAttr(str(first)), expected[0])
        self.assertAlmostEqual(cmds.getAttr(str(second)), expected[1])

    def test_multiply_by_minus_one_then_minus_two(self):
        self._assert_distinct_ops(lambda n: (n.tx * -1, n.tx * -2), (-3.0, -6.0))

    def test_multiply_by_minus_two_then_minus_one(self):
        self._assert_distinct_ops(lambda n: (n.tx * -2, n.tx * -1), (-6.0, -3.0))

    def test_add_minus_one_then_minus_two(self):
        self._assert_distinct_ops(lambda n: (n.tx + -1, n.tx + -2), (2.0, 1.0))

    def test_identical_ops_still_dedupe(self):
        node = Node.create("transform", name="n")
        self.assertEqual(str(node.tx * -2), str(node.tx * -2))
        self.assertEqual(str(node.tx + -1), str(node.tx + -1))

    def test_random_seed_minus_one_then_minus_two(self):
        from rig import random as rrandom

        first  = rrandom.value(seed=-1)
        second = rrandom.value(seed=-2)
        self.assertNotEqual(str(first), str(second))
        # An explicit seed still dedupes.
        self.assertEqual(str(rrandom.value(seed=-1)), str(first))


class TestMemoizeNodeKeyHardening(MayaTestCase):
    """Node/attribute cache keys must survive Maya hashCode recycling.

    Maya recycles ``MObjectHandle.hashCode()`` after a node is deleted (the
    freed MObject slot is reused by the next node). A hashCode-only key
    therefore collides across a delete+recreate -- exactly the create_rail
    proxy-curve churn that produced last session's non-deterministic
    wrong-orient bug. The composite ``(uuid, hashCode)`` key distinguishes
    them because a fresh node always gets a fresh, never-recycled UUID.
    """

    TEST_START_NEW_SCENE = True

    def _force_hashcode_recycle(self, key_of):
        """Churn create+delete until Maya hands a fresh node the hashCode a
        deleted node held; return (old_node_key, recycled_node_key).

        Maya only reuses a freed MObject slot once nothing references it, and a
        live undo queue does: with the GUI default (undo on, infinite) 200
        cycles produce 200 distinct hashCodes and this helper cannot do its
        job. Flushing the queue after each delete releases the slot, so the
        recycle shows up within a handful of cycles regardless of the
        session's undo settings.
        """
        seen = {}
        for i in range(200):
            name = "recyc%d" % i
            node = Node.create("transform", name=name)
            # re-pinned (round 5 NW6): an API 2.0 handle (the same hashCode)
            sel = OpenMaya.MSelectionList()
            sel.add(name)
            mobj      = sel.getDependNode(0)
            hash_code = OpenMaya.MObjectHandle(mobj).hashCode()
            key       = key_of(node)
            if hash_code in seen:
                old_key = seen[hash_code]
                cmds.delete(node)
                cmds.flushUndo()
                return old_key, key
            seen[hash_code] = key
            cmds.delete(node)
            cmds.flushUndo()
        self.fail("Maya never recycled a hashCode in 200 create/delete cycles")

    def test_node_key_survives_hashcode_recycling(self):
        old_key, new_key = self._force_hashcode_recycle(_stable_key)
        self.assertNotEqual(
            old_key,
            new_key,
            "node key collided after Maya recycled the MObjectHandle hashCode",
        )

    def test_attribute_key_survives_hashcode_recycling(self):
        old_key, new_key = self._force_hashcode_recycle(
            lambda n: _stable_key(n.translateX)
        )
        self.assertNotEqual(
            old_key,
            new_key,
            "attribute key collided after Maya recycled the hashCode",
        )

    def test_node_key_embeds_uuid(self):
        node = Node.create("transform", name="cube1")
        key  = _stable_key(node)
        # Shape is ("node", (uuid, hashCode)).
        self.assertEqual(key[0], "node")
        self.assertEqual(key[1][0], node.get_uuid())

    def test_attribute_key_embeds_uuid(self):
        node = Node.create("transform", name="cube1")
        key  = _stable_key(node.translateX)
        # Shape is ((uuid, hashCode), alias).
        self.assertEqual(key[0][0], node.get_uuid())

    def test_node_identity_unresolvable_raises_typeerror(self):
        # An unresolvable node must raise TypeError so the @memoize wrapper
        # falls through its existing un-hashable bypass and recomputes,
        # rather than synthesising a name-based (collision-prone) key.
        with self.assertRaises(TypeError):
            _node_identity("no_such_node_zzz_12345")

    def test_node_identity_falls_back_to_cmds_when_api_uuid_unavailable(self):
        # Should the API not give the uuid, the resolver must fall back to
        # cmds.ls(uuid=True) and still return the correct (uuid, hashCode).
        # Re-pinned (round 5 NW6): the resolver reads API 2.0, whose fn set is
        # the one made to fail
        Node.create("transform", name="cube1")
        expected_uuid = cmds.ls("cube1", uuid=True)[0]
        with mock.patch.object(
            OpenMaya, "MFnDependencyNode", side_effect=AttributeError("no uuid")
        ) as failing:
            uuid_str, hash_code = _node_identity("cube1")
        self.assertEqual(failing.call_count, 1)
        self.assertEqual(uuid_str, expected_uuid)
        self.assertIsInstance(hash_code, int)


def _name_based_key(attr):
    """The attribute key as built from the node name (the pre-MPlug path)."""
    return (_node_identity(attr.get_full_name().split(".", 1)[0]), attr.get_alias())


def _outcome(fn, *args):
    """``("ok", value)`` or ``("raise", exception type, message)`` of a call."""
    try:
        return ("ok", fn(*args))
    except Exception as exc:
        return ("raise", type(exc), str(exc))


class TestAttributeKeyFromPlug(MayaTestCase):
    """``_attribute_key`` reads the node identity from the attribute's MPlug;
    the key must be identical to the one resolved from the node name."""

    TEST_START_NEW_SCENE = True

    def test_attribute_key_matches_name_based_identity(self):
        # DG node, plain / element / compound child plugs.
        md  = Node.create("multiplyDivide", name="md1")
        pma = Node.create("plusMinusAverage", name="pma1")
        # DAG nodes sharing a short name under different parents.
        Node.create("transform", name="grp1")
        Node.create("transform", name="grp2")
        cmds.createNode("transform", name="dup", parent="grp1")
        cmds.createNode("transform", name="dup", parent="grp2")
        dup1 = Node("grp1|dup")
        dup2 = Node("grp2|dup")
        # Namespaced node.
        cmds.namespace(add="ns")
        cmds.createNode("transform", name="ns:thing")
        thing = Node("ns:thing")
        # Aliased attribute.
        cmds.addAttr("ns:thing", longName="custom", attributeType="double")
        cmds.aliasAttr("nick", "ns:thing.custom")
        # Multi-dimensional component plugs.
        surface = cmds.sphere(name="nurbsSphere1")[0]

        plugs = [
            md.input1X,
            md.input1,
            md.input1.input1Y,
            pma.input1D[3],
            dup1.translateX,
            dup2.translateX,
            dup1.translate.translateZ,
            thing.translateY,
            thing.nick,
            Node(surface).cv,
            Node(surface).cv[1, 2],
        ]
        for plug in plugs:
            with self.subTest(plug=str(plug)):
                self.assertEqual(_attribute_key(plug), _name_based_key(plug))
                self.assertEqual(_stable_key(plug),    _name_based_key(plug))
        self.assertEqual(thing.nick.get_alias(), "nick")
        # A live DG node's key never goes through the by-name resolution; a
        # DAG path can go stale, so a DAG node's key still does.
        with mock.patch(
            "rig._internal.memoize._node_identity", wraps=_node_identity
        ) as by_name:
            for plug in plugs[:4]:
                _attribute_key(plug)
        by_name.assert_not_called()
        self.assertNotEqual(
            _attribute_key(dup1.translateX), _attribute_key(dup2.translateX)
        )

    def test_attribute_key_of_deleted_node_matches_name_based_path(self):
        node = Node.create("transform", name="cube1")
        plug = node.translateX
        cmds.delete("cube1")
        self.assertEqual(
            _outcome(_attribute_key, plug), _outcome(_name_based_key, plug)
        )

    def test_recreated_node_same_name_misses_cache(self):
        call_count = {"n": 0}

        @memoize
        def probe(plug):
            call_count["n"] += 1
            return call_count["n"]

        node = Node.create("transform", name="cube1")
        self.assertEqual(probe(node.translateX), 1)
        self.assertEqual(probe(node.translateX), 1)
        old_key = _attribute_key(node.translateX)
        cmds.delete("cube1")
        cmds.flushUndo()
        node = Node.create("transform", name="cube1")
        self.assertNotEqual(_attribute_key(node.translateX), old_key)
        self.assertEqual(probe(node.translateX), 2)
        self.assertEqual(call_count["n"], 2)

    def test_attribute_key_of_a_deleted_node_makes_no_api2_call(self):
        # A node deleted with undo off is freed, and reading it through API 2.0
        # crashes Maya, so a used plug of a deleted node must raise from its
        # wrapper's handle (`_objhandle`, which its plug holds as `_handle`)
        # before any other API 2.0 call.
        cmds.undoInfo(state=True, infinity=True)
        for node_type, attr in (("transform", "tx"), ("multiplyDivide", "input1X")):
            node = Node.create(node_type, name="keep")
            plug = getattr(node, attr)
            str(plug)
            cmds.delete("keep")
            api2 = mock.MagicMock(wraps=memoize_module.OpenMaya)
            with mock.patch.object(memoize_module, "OpenMaya", api2):
                self.assertEqual(
                    _outcome(_attribute_key, plug),
                    ("raise", RuntimeError, "keep already deleted!"),
                )
            self.assertEqual(api2.mock_calls, [])

    def test_instance_whose_first_path_was_removed_is_keyed_through_the_surviving_path(self):
        call_count = {"n": 0}

        @memoize
        def probe(plug):
            call_count["n"] += 1
            return call_count["n"]

        cube  = cmds.polyCube(name="cube")[0]
        shape = cmds.listRelatives(cube, shapes=True, fullPath=True)[0]
        other = cmds.createNode("transform", name="other")
        cmds.parent(shape, other, add=True, shape=True)
        plug = Plug(shape + ".outMesh")
        str(plug)
        cmds.parent(shape, removeObject=True, shape=True)
        # the plug's node re-resolves its stale path to the surviving instance,
        # so the plug is named, and keyed, again
        self.assertEqual(_outcome(_attribute_key, plug)[0], "ok")
        self.assertEqual([probe(plug), probe(plug)], [1, 1])


def _stale_entries():
    """The memo entries (of every @memoize and NodeOp cache) whose nodes are gone."""
    holders = memoize_module._ALL_MEMOIZED + memoize_module._ALL_NODEOP_CACHES
    return [
        entry
        for holder in holders
        for entry in (getattr(holder, "_cache", None) or {}).values()
        if not all(h.isAlive() and h.isValid() for h in entry.handles)
    ]


class TestPruneOnNewScene(MayaTestCase):
    """Round 3, decision D-A: every new scene and file open prunes the memo
    caches, so their entries stop holding the Plugs (and, under the owner rule,
    the nodes and attr caches) of the scene that is gone."""

    TEST_START_NEW_SCENE = True

    def _build(self):
        from rig import constant

        a     = Node(cmds.createNode("transform", name="a"))
        b     = Node(cmds.createNode("transform", name="b"))
        built = (constant(42.0), a.tx + b.tx)
        entries = [
            entry
            for holder in memoize_module._ALL_MEMOIZED + memoize_module._ALL_NODEOP_CACHES
            for entry in (getattr(holder, "_cache", None) or {}).values()
            if any(entry.value is plug for plug in built)
        ]
        # one entry per memoizing layer that built them (at least one each)
        self.assertGreaterEqual(len(entries), 2)
        return entries

    def test_new_scene_prunes_the_caches(self):
        entries = self._build()
        cmds.file(new=True, force=True)
        self.assertEqual(_stale_entries(), [])
        live = [
            entry
            for holder in memoize_module._ALL_MEMOIZED + memoize_module._ALL_NODEOP_CACHES
            for entry in (getattr(holder, "_cache", None) or {}).values()
        ]
        for entry in entries:
            self.assertFalse(any(entry is other for other in live))
        # the functions build again in the new scene
        self._build()

    def test_file_open_prunes_the_caches(self):
        import os
        import shutil
        import tempfile

        folder = tempfile.mkdtemp(prefix="rig_prune_open_")
        path   = os.path.join(folder, "prune_open.ma").replace("\\", "/")
        try:
            cmds.createNode("transform", name="kept")
            cmds.file(rename=path)
            cmds.file(save=True, type="mayaAscii", force=True)
            self._build()
            cmds.file(path, open=True, force=True)
            self.assertEqual(_stale_entries(), [])
        finally:
            cmds.file(new=True, force=True)
            shutil.rmtree(folder, ignore_errors=True)

    def test_a_deleted_node_is_still_pruned_on_lookup_only(self):
        # a delete is not a new scene: its entry stays until a lookup or a
        # prune_memoize_caches() drops it, as before
        from rig import constant

        self._build()
        plug = constant(42.0)
        cmds.delete(str(plug).split(".")[0])
        stale = _stale_entries()
        self.assertGreaterEqual(len(stale), 1)
        self.assertTrue(all(entry.value is plug for entry in stale))
