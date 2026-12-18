"""Two additions to ``.set`` (user decision 2026-12-17).

``node.t.set(5)`` raised Maya's "Error reading data element number 2": setAttr reads one
number per child of a compound. One number (an int, a float, a bool or a numpy number, with
no ``type`` flag) given to a compound whose every child is a plain number now sets every
child, in one setAttr (`rig.nodetypes._base._flat_numeric_children`). It stays Maya's
setAttr: keys and a constraint are kept and give their value back at the next evaluation, and
a wired or locked child raises what ``node.t.set(5, 5, 5)`` raises, with nothing changed.

``List(...).tx.set(5)`` raised TypeError ("a method does not broadcast over a List"). A List
of plugs now has ``set`` (`rig._internal.list.List.set`): one value pairs with the elements as
``<<`` pairs it, several values or keywords go to each element as they are, an element Maya's
setAttr would refuse (locked or connected) raises before the first write, and the whole call
is one undo step. Any other List reads ``set`` as before.

* `TestCompoundSet`: one number on free compounds of every plain kind; int, float, bool and
  numpy numbers; keys and a constraint kept; a wired or a locked child raises as three
  numbers do; one undo step; a ``type`` flag, a str, several numbers and a compound with a
  child that is no plain number behave as before.
* `TestListSet`: one number for all; one vector for every compound; one value each; a length
  that fits nothing raises before any write; several values and keywords; keys and
  constraints kept; a wired, expression-driven, locked element, a compound element with such
  a child and a child under a compound connected whole are refused with nothing changed; a
  keyed child under a compound connected whole is set; one undo step and one redo, through
  ``API_EDITS`` True and False; enum names; a deleted element.
* `TestOtherLists`: a List that is not all plugs reads ``set`` as before.
"""

from unittest import mock

import numpy as np
from maya import cmds

from rig import List, Node
from rig._internal import journal
from rig.nodetypes import _base
from rig._tests._base import MayaTestCase
from rig._tests._undo import UndoWalk


def _cube(name):
    return Node(cmds.polyCube(name=name, ch=False)[0])


def _value(name):
    value = cmds.getAttr(name)
    return value[0] if isinstance(value, list) else value


def _inputs(name):
    return cmds.listConnections(name, source=True, destination=False, plugs=True) or []


def _outcome(call):
    """``(type, message)`` of what ``call()`` raises, or None."""
    try:
        call()
    except Exception as error:  # noqa: BLE001
        return type(error), str(error)
    return None


def _settle():
    """Evaluate the scene at another frame: a value the DG overrides is gone after it. Kept
    off the undo queue (``stateWithoutFlush``), so the undo walks step over statements only."""
    cmds.undoInfo(stateWithoutFlush=False)
    try:
        cmds.currentTime(4)
        cmds.dgdirty(allPlugs=True)
        cmds.currentTime(5)
    finally:
        cmds.undoInfo(stateWithoutFlush=True)


def _key(name):
    """Keys on the plug `name`: 1 at frame 0, 11 at frame 10."""
    cmds.setKeyframe(name, time=0, value=1)
    cmds.setKeyframe(name, time=10, value=11)


def _constrain(name, target):
    """`name` constrained to a new locator `target` placed at (3, 4, 6)."""
    cmds.spaceLocator(name=target)
    cmds.setAttr(target + ".t", 3, 4, 6)
    cmds.parentConstraint(target, name)


class _Case(UndoWalk, MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        cmds.autoKeyframe(state=False)
        cmds.currentTime(5)

    def each_route(self, body):
        """``body()`` in a new scene with an empty undo queue, with ``API_EDITS`` True, then
        False."""
        for api in (True, False):
            with self.subTest(api=api):
                self.new_scene()
                self.undo_queue_restore()
                self.undo_queue_on()
                cmds.currentTime(5)
                with mock.patch.object(journal, "API_EDITS", api):
                    body()


class TestCompoundSet(_Case):
    def test_one_number_on_free_compounds(self):
        a = _cube("a")
        a.t.set(5)
        a.r.set(30)
        a.s.set(2)
        self.assertEqual(_value("a.t"), (5.0, 5.0, 5.0))
        self.assertEqual([round(v, 6) for v in _value("a.r")], [30.0, 30.0, 30.0])
        self.assertEqual(_value("a.s"), (2.0, 2.0, 2.0))

    def test_every_plain_kind_of_child(self):
        n = cmds.createNode("transform", name="holder")
        cmds.addAttr(n, ln="mix", at="compound", nc=3)
        cmds.addAttr(n, ln="mixNumber", at="double", p="mix")
        cmds.addAttr(n, ln="mixEnum", at="enum", en="a:b:c", p="mix")
        cmds.addAttr(n, ln="mixBool",    at="bool",        p="mix")
        cmds.addAttr(n, ln="units",      at="compound",    nc=3)
        cmds.addAttr(n, ln="unitsLong",  at="long",        p="units")
        cmds.addAttr(n, ln="unitsAngle", at="doubleAngle", p="units")
        cmds.addAttr(n, ln="unitsTime",  at="time",        p="units")
        cmds.addAttr(n, ln="pair", at="double2")
        cmds.addAttr(n, ln="pairA", at="double", p="pair")
        cmds.addAttr(n, ln="pairB", at="double", p="pair")
        cmds.addAttr(n, ln="ints", at="long2")
        cmds.addAttr(n, ln="intsA", at="long", p="ints")
        cmds.addAttr(n, ln="intsB", at="long", p="ints")
        holder = Node(n)
        holder.mix.set(1)
        holder.units.set(2)
        holder.pair.set(0.5)
        holder.ints.set(7)
        self.assertEqual(_value("holder.mix"),  (1.0, 1.0, 1.0))
        self.assertEqual(_value("holder.pair"), (0.5, 0.5))
        self.assertEqual(_value("holder.ints"), (7, 7))
        self.assertEqual([round(v, 6) for v in _value("holder.units")], [2.0, 2.0, 2.0])

    def test_a_compound_element_of_a_multi(self):
        pma = Node(cmds.createNode("plusMinusAverage", name="pma"))
        pma.input3D[0].set(4)
        self.assertEqual(_value("pma.input3D[0]"), (4.0, 4.0, 4.0))

    def test_each_kind_of_number(self):
        a = _cube("a")
        for number, expected in (
            (3, 3.0), (2.5, 2.5), (True, 1.0), (np.int64(4), 4.0), (np.float32(0.5), 0.5),
            (np.bool_(True), 1.0),
        ):
            with self.subTest(number=repr(number)):
                cmds.setAttr("a.t", 0, 0, 0)
                a.t.set(number)
                self.assertEqual(_value("a.t"), (expected,) * 3)

    def test_keys_are_kept(self):
        a = _cube("a")
        for ch in "xyz":
            _key("a.t" + ch)
        _settle()
        driven = _value("a.t")
        a.t.set(5)
        self.assertEqual(_value("a.t"), (5.0, 5.0, 5.0))
        for ch in "XYZ":
            self.assertEqual(_inputs("a.translate" + ch), [f"a_translate{ch}.output"])
        _settle()
        self.assertEqual(_value("a.t"), driven)

    def test_a_constraint_is_kept(self):
        a = _cube("a")
        _constrain("a", "target")
        _settle()
        driven = _value("a.t")
        self.assertNotEqual(driven, (5.0, 5.0, 5.0))
        a.t.set(5)
        self.assertEqual(_value("a.t"), (5.0, 5.0, 5.0))
        self.assertTrue(_inputs("a.tx")[0].startswith("a_parentConstraint1."))
        _settle()
        self.assertEqual(_value("a.t"), driven)

    def test_a_wired_child_raises_as_three_numbers_do(self):
        a = _cube("a")
        cmds.spaceLocator(name="src")
        cmds.setAttr("src.ty", 3)
        cmds.connectAttr("src.ty", "a.ty")
        expected = _outcome(lambda: a.t.set(5, 5, 5))
        self.assertIsNotNone(expected)
        self.assertEqual(_outcome(lambda: a.t.set(5)), expected)
        self.assertIn("locked or connected", expected[1])
        self.assertEqual(_value("a.t"), (0.0, 3.0, 0.0))
        self.assertEqual(_inputs("a.ty"), ["src.translateY"])

    def test_a_locked_child_raises_as_three_numbers_do(self):
        a = _cube("a")
        cmds.setAttr("a.tz", lock=True)
        expected = _outcome(lambda: a.t.set(5, 5, 5))
        self.assertIsNotNone(expected)
        self.assertEqual(_outcome(lambda: a.t.set(5)), expected)
        self.assertEqual(_value("a.t"), (0.0, 0.0, 0.0))

    def test_one_undo_step(self):
        a = _cube("a")
        cmds.flushUndo()
        a.t.set(5)
        self.assertEqual(_value("a.t"), (5.0, 5.0, 5.0))
        self.undo_steps(1)
        self.assertEqual(_value("a.t"), (0.0, 0.0, 0.0))
        self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))
        self.redo_steps(1)
        self.assertEqual(_value("a.t"), (5.0, 5.0, 5.0))

    def test_several_numbers_as_before(self):
        a = _cube("a")
        a.t.set(1, 2, 3)
        self.assertEqual(_value("a.t"), (1.0, 2.0, 3.0))
        a.t.set([4, 5, 6])
        self.assertEqual(_value("a.t"), (4.0, 5.0, 6.0))

    def test_other_values_and_compounds_as_before(self):
        """guard: a ``type`` flag, a str, and a compound with a child that is no plain number
        (a string, a message, a compound) or an array root take the route they took (the
        compound look patched out gives the outcome of before), which is Maya's setAttr."""
        n = cmds.createNode("transform", name="holder")
        cmds.addAttr(n, ln="text",        at="compound", nc=2)
        cmds.addAttr(n, ln="textNumber",  at="double",   p="text")
        cmds.addAttr(n, ln="textString",  dt="string",   p="text")
        cmds.addAttr(n, ln="link",        at="compound", nc=2)
        cmds.addAttr(n, ln="linkNumber",  at="double",   p="link")
        cmds.addAttr(n, ln="linkMessage", at="message",  p="link")
        cmds.addAttr(n, ln="nest",        at="compound", nc=2)
        cmds.addAttr(n, ln="nestNumber",  at="double",   p="nest")
        cmds.addAttr(n, ln="nestPair",    at="double2",  p="nest")
        cmds.addAttr(n, ln="nestPairA",   at="double",   p="nestPair")
        cmds.addAttr(n, ln="nestPairB",   at="double",   p="nestPair")
        cmds.addAttr(n, ln="rows", at="compound", nc=2, multi=True)
        cmds.addAttr(n, ln="rowsA", at="double", p="rows")
        cmds.addAttr(n, ln="rowsB", at="double", p="rows")
        holder = Node(n)
        a      = _cube("a")
        cases = {
            "type flag":     (lambda: a.t.set(5, type="double3"), ("a.translate", 5), {"type": "double3"}),
            "str":           (lambda: a.t.set("5"), ("a.translate", "5"), {}),
            "string child":  (lambda: holder.text.set(5), ("holder.text", 5), {}),
            "message child": (lambda: holder.link.set(5), ("holder.link", 5), {}),
            "nested":        (lambda: holder.nest.set(5), ("holder.nest", 5), {}),
            "array root":    (lambda: holder.rows.set(5), ("holder.rows", 5), {}),
        }
        for label, (call, args, kwargs) in cases.items():
            with self.subTest(label):
                now = _outcome(call)
                with mock.patch.object(_base, "_flat_numeric_children", return_value=0):
                    before = _outcome(call)
                self.assertEqual(now, before)
                self.assertIsNotNone(now)
                self.assertEqual(now, _outcome(lambda: cmds.setAttr(*args, **kwargs)))
        self.assertEqual(_value("a.t"), (0.0, 0.0, 0.0))


class TestListSet(_Case):
    def setUp(self):
        super().setUp()
        self.names = ["a", "b", "c"]
        self.nodes = List([_cube(n) for n in self.names])

    def values(self, attr, names=None):
        return [_value(f"{n}.{attr}") for n in (names or self.names)]

    def test_one_number_for_all(self):
        def body():
            nodes = List([_cube(n) for n in self.names])
            self.assertIsNone(nodes.tx.set(5))
            self.assertEqual(self.values("tx"), [5.0, 5.0, 5.0])
            nodes.t.set(2)
            self.assertEqual(self.values("t"), [(2.0, 2.0, 2.0)] * 3)
        self.each_route(body)

    def test_one_vector_for_every_compound(self):
        self.nodes.t.set([0, 5, 0])
        self.assertEqual(self.values("t"), [(0.0, 5.0, 0.0)] * 3)
        two = List([Node("a"), Node("b")])
        two.t.set([1, 2, 3])
        self.assertEqual(self.values("t", ["a", "b", "c"]), [(1.0, 2.0, 3.0)] * 2 + [(0.0, 5.0, 0.0)])

    def test_one_value_each(self):
        self.nodes.tx.set([1, 2, 3])
        self.assertEqual(self.values("tx"), [1.0, 2.0, 3.0])
        self.nodes.ty.set(np.arange(3))
        self.assertEqual(self.values("ty"), [0.0, 1.0, 2.0])
        self.nodes.t.set([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.assertEqual(self.values("t"), [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0)])
        List([Node("a"), Node("b")]).tz.set((10, 20))
        self.assertEqual(self.values("tz", ["a", "b"]), [10.0, 20.0])

    def test_a_length_that_fits_nothing_raises_before_any_write(self):
        cmds.flushUndo()
        with self.assertRaises(ValueError) as caught:
            self.nodes.tx.set([1, 2])
        with self.assertRaises(ValueError) as shifted:
            self.nodes.tx << [1, 2]
        self.assertEqual(str(caught.exception), str(shifted.exception))
        with self.assertRaises(ValueError):
            List([Node("a")]).tx.set([1, 2])
        self.assertEqual(self.values("tx"), [0.0, 0.0, 0.0])
        self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))

    def test_several_values_and_keywords_go_to_each(self):
        self.nodes.t.set(1, 2, 3)
        self.assertEqual(self.values("t"), [(1.0, 2.0, 3.0)] * 3)
        for n in self.names:
            cmds.addAttr(n, ln="label", dt="string")
        self.nodes.label.set("x", type="string")
        self.assertEqual(self.values("label"), ["x", "x", "x"])

    def test_flags_alone_check_nothing(self):
        """``nodes.tx.set(lock=True)`` writes no value: a wired plug locks, as setAttr locks it."""
        cmds.spaceLocator(name="src")
        cmds.connectAttr("src.tx", "b.tx")
        self.nodes.tx.set(lock=True)
        self.assertEqual([cmds.getAttr(f"{n}.tx", lock=True) for n in self.names], [True] * 3)
        self.nodes.tx.set(lock=False)
        self.assertEqual([cmds.getAttr(f"{n}.tx", lock=True) for n in self.names], [False] * 3)

    def test_keys_and_constraints_are_kept(self):
        def body():
            nodes = List([_cube(n) for n in self.names])
            _key("b.tx")
            _constrain("c", "target")
            _settle()
            driven = self.values("tx")
            nodes.tx.set(5)
            self.assertEqual(self.values("tx"), [5.0, 5.0, 5.0])
            self.assertEqual(_inputs("b.tx"), ["b_translateX.output"])
            self.assertTrue(_inputs("c.tx")[0].startswith("c_parentConstraint1."))
            _settle()
            self.assertEqual(self.values("tx"), [5.0] + driven[1:])
        self.each_route(body)

    def test_keyed_compounds_are_kept(self):
        for n in ("a", "b"):
            for ch in "xyz":
                _key(f"{n}.t{ch}")
        _settle()
        driven = self.values("t", ["a", "b"])
        List([Node("a"), Node("b")]).t.set(5)
        self.assertEqual(self.values("t", ["a", "b"]), [(5.0, 5.0, 5.0)] * 2)
        _settle()
        self.assertEqual(self.values("t", ["a", "b"]), driven)

    def refused(self, plugs, message):
        """``plugs.set(5)`` raises RuntimeError `message` with nothing changed and nothing on
        the undo queue."""
        cmds.flushUndo()
        before = [_value(str(p)) for p in plugs]
        with self.assertRaises(RuntimeError) as caught:
            plugs.set(5)
        self.assertEqual(str(caught.exception), message)
        self.assertEqual([_value(str(p)) for p in plugs], before)
        self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))

    def test_a_wired_element_is_refused(self):
        def body():
            nodes = List([_cube(n) for n in self.names])
            cmds.spaceLocator(name="src")
            cmds.setAttr("src.tx", 3)
            cmds.connectAttr("src.tx", "b.tx")
            self.refused(
                nodes.tx,
                "List(...).set(...): element [1] b.translateX is locked or connected and "
                "cannot be modified; nothing was changed",
            )
            self.assertEqual(_inputs("b.tx"), ["src.translateX"])
        self.each_route(body)

    def test_an_expression_driven_element_is_refused(self):
        cmds.expression(string="c.tx = 3;", name="ex")
        self.refused(
            self.nodes.tx,
            "List(...).set(...): element [2] c.translateX is locked or connected and "
            "cannot be modified; nothing was changed",
        )

    def test_a_locked_element_is_refused(self):
        def body():
            nodes = List([_cube(n) for n in self.names])
            cmds.setAttr("c.tx", lock=True)
            self.refused(
                nodes.tx,
                "List(...).set(...): element [2] c.translateX is locked or connected and "
                "cannot be modified; nothing was changed",
            )
        self.each_route(body)

    def test_a_compound_element_with_a_refused_child(self):
        _key("a.tx")
        cmds.spaceLocator(name="src")
        cmds.connectAttr("src.ty", "b.ty")
        self.refused(
            self.nodes.t,
            "List(...).set(...): element [1] b.translate has a child, b.translateY, that is "
            "locked or connected and cannot be modified; nothing was changed",
        )
        cmds.disconnectAttr("src.ty", "b.ty")
        cmds.setAttr("c.tz", lock=True)
        self.refused(
            self.nodes.t,
            "List(...).set(...): element [2] c.translate has a child, c.translateZ, that is "
            "locked or connected and cannot be modified; nothing was changed",
        )

    def test_a_child_under_a_compound_connected_whole(self):
        cmds.spaceLocator(name="src")
        cmds.connectAttr("src.t", "b.t")
        self.refused(
            self.nodes.tx,
            "List(...).set(...): element [1] b.translateX is a child of b.translate, which "
            "is locked or connected and cannot be modified; nothing was changed",
        )
        self.refused(
            self.nodes.t,
            "List(...).set(...): element [1] b.translate is locked or connected and cannot "
            "be modified; nothing was changed",
        )

    def test_a_keyed_child_under_a_compound_connected_whole_is_set(self):
        """Maya's setKeyframe leaves two drivers there; setAttr takes the value, and so
        does the List (follows Maya)."""
        cmds.spaceLocator(name="src")
        cmds.connectAttr("src.t", "b.t")
        _key("b.tx")
        self.nodes.tx.set(5)
        self.assertEqual(self.values("tx"), [5.0, 5.0, 5.0])
        self.assertEqual(_inputs("b.t"),    ["src.translate"])
        self.assertEqual(_inputs("b.tx"),   ["b_translateX.output"])

    def test_one_undo_step_and_one_redo(self):
        def body():
            nodes = List([_cube(n) for n in self.names])
            _key("b.tx")
            _constrain("c", "target")
            cmds.flushUndo()
            _settle()
            before = self.values("tx")
            state0 = self.scene_state()
            nodes.tx.set(5)
            self.assertEqual(self.values("tx"), [5.0, 5.0, 5.0])
            state1 = self.scene_state()
            self.undo_steps(1)
            self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))
            self.assert_state_equal(self.scene_state(), state0, "undo")
            self.assertEqual(self.values("tx"), before)
            self.redo_steps(1)
            self.assert_state_equal(self.scene_state(), state1, "redo")
            self.assertEqual(self.values("tx"), [5.0, 5.0, 5.0])
            # compounds, one vector for each
            cmds.flushUndo()
            nodes.t.set([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
            self.undo_steps(1)
            self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))
            self.assertEqual(self.values("tx"), [5.0, 5.0, 5.0])
        self.each_route(body)

    def test_enum_names_are_read_first(self):
        self.nodes.ro.set("zyx")
        self.assertEqual(self.values("ro"), [5, 5, 5])
        with self.assertRaises(TypeError):
            self.nodes.ro.set(["xyz", "nope", "yzx"])
        self.assertEqual(self.values("ro"), [5, 5, 5])
        self.nodes.ro.set(["xyz", "yzx", "zxy"])
        self.assertEqual(self.values("ro"), [0, 1, 2])

    def test_a_deleted_element_as_with_lshift(self):
        plugs = self.nodes.tx
        cmds.delete("b")
        caught = _outcome(lambda: plugs.set(5))
        self.assertEqual(caught, _outcome(lambda: plugs << 5))
        self.assertIs(caught[0], RuntimeError)
        self.assertRegex(
            caught[1],
            r"^List element \[1\] .* belongs to a node that was deleted: this List can no "
            r"longer be used; build a new List$",
        )
        self.assertEqual([_value("a.tx"), _value("c.tx")], [0.0, 0.0])
        cmds.undo()  # the delete
        plugs.set(5)
        self.assertEqual(self.values("tx"), [5.0, 5.0, 5.0])

    def test_an_empty_list_sets_nothing(self):
        cmds.flushUndo()
        self.assertIsNone(List([]).set(5))
        self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))

    def test_it_is_a_statement(self):
        self.assertIs(List.set._rig_statement, True)


class TestOtherLists(_Case):
    """guard: a List that is not all plugs reads ``set`` through its elements, as before
    (``List(nodes).set`` is each node's Maya attr ``set``, or its error)."""

    def test_a_list_of_nodes(self):
        nodes = List([_cube("a"), _cube("b")])
        with self.assertRaisesRegex(AttributeError, r"^Attribute not found: a\.set$"):
            nodes.set(5)
        with self.assertRaisesRegex(AttributeError, r"^Attribute not found: a\.set$"):
            nodes.set
        self.assertFalse(hasattr(nodes, "set"))

    def test_nodes_with_a_maya_attr_named_set(self):
        nodes = List([_cube("a"), _cube("b")])
        for n in ("a", "b"):
            cmds.addAttr(n, ln="set", at="double")
        plugs = nodes.set
        self.assertEqual([str(p) for p in plugs], ["a.set", "b.set"])
        plugs << 2
        self.assertEqual([_value("a.set"), _value("b.set")], [2.0, 2.0])
        plugs.set(3)
        self.assertEqual([_value("a.set"), _value("b.set")], [3.0, 3.0])

    def test_numbers_and_mixed_lists(self):
        a = _cube("a")
        _cube("b")
        for items, kind, text in (
            ([1, 2], TypeError, "'List' object is not callable"),
            ([a.tx, 1], TypeError, "'List' object is not callable"),
            ([a.tx, Node("b")], AttributeError, "Attribute not found: b.set"),
        ):
            with self.subTest(items=repr(items)):
                with self.assertRaises(kind) as caught:
                    List(items).set(5)
                self.assertEqual(str(caught.exception), text)
        self.assertEqual(_value("a.tx"), 0.0)
