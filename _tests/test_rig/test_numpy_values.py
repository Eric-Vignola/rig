"""numpy values on the right of ``<<`` and in ``Attribute.set()``.

Maya's commands read no numpy int, float32 or bool: ``setAttr`` raises "embedded null
character" for an int or a bool and "bad argument type" for a float32 (a float64 is a
Python float, and always went through). ``nodes.tx << np.arange(3)`` raised the first, as
did ``node.tx << np.arange(3)[1]``: every item of an array given to a List or a multi is a
numpy scalar. rig sets the Python number each holds (``.item()``), on every route a value
takes to Maya: ``<<`` (`rig._internal.plug._inject_value`, `_set_or_connect`) and
``Attribute.set`` (`rig.nodetypes._base._python_values`).

* `TestOneValue`: each numpy number into a channel, an enum, a bool, a long and a compound.
* `TestArrays`: an array into a List, rows of one, a multi, a compound.
* `TestSet`: ``Attribute.set`` with a numpy scalar, an array, a list holding one.
* `TestAsBefore`: a float64, a generic slot, a complex number refused, undo.
"""

import numpy as np
from maya import cmds

from rig import List, Node, Typed
from rig._tests._base import MayaTestCase

INTS   = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)
FLOATS = (np.float16, np.float32, np.float64)


class _Case(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        for name in ("a", "b", "c"):
            cmds.createNode("transform", name=name)
        self.nodes = List(["a", "b", "c"])
        self.a     = Node("a")

    def values(self, attr):
        return [cmds.getAttr(f"{name}.{attr}") for name in ("a", "b", "c")]


class TestOneValue(_Case):
    def test_each_kind_into_a_channel(self):
        for kind in INTS + FLOATS:
            with self.subTest(kind=kind.__name__):
                self.a.tx << kind(3)
                self.assertEqual(cmds.getAttr("a.tx"), 3.0)
                cmds.setAttr("a.tx", 0)

    def test_an_item_of_an_array(self):
        # the report: an item of an int array, which is a numpy int
        self.a.tx << (np.arange(3) * 2)[1]
        self.assertEqual(cmds.getAttr("a.tx"), 2.0)

    def test_a_float32_keeps_its_value(self):
        self.a.tx << np.float32(0.1)
        self.assertEqual(cmds.getAttr("a.tx"), float(np.float32(0.1)))

    def test_an_enum(self):
        self.a.ro << np.int64(2)
        self.assertEqual(cmds.getAttr("a.ro"), 2)

    def test_a_bool(self):
        self.a.v << np.bool_(False)
        self.assertFalse(cmds.getAttr("a.v"))

    def test_a_long_attribute(self):
        cmds.addAttr("a", longName="count", attributeType="long")
        self.a.count << np.int64(7)
        self.assertEqual(cmds.getAttr("a.count"), 7)

    def test_a_compound_takes_it_on_each_child(self):
        self.a.t << np.int64(2)
        self.assertEqual(cmds.getAttr("a.t")[0], (2.0, 2.0, 2.0))


class TestArrays(_Case):
    def test_an_int_array_into_a_list(self):
        # the report: nodes.tx << np.arange(len(nodes))
        self.nodes.tx << np.arange(3)
        self.assertEqual(self.values("tx"), [0.0, 1.0, 2.0])

    def test_each_kind_of_array_into_a_list(self):
        for kind in INTS + FLOATS:
            with self.subTest(kind=kind.__name__):
                self.nodes.tx << np.arange(1, 4, dtype=kind)
                self.assertEqual(self.values("tx"), [1.0, 2.0, 3.0])
                self.nodes.tx << 0

    def test_a_bool_array_into_a_list(self):
        self.nodes.v << np.array([True, False, True])
        self.assertEqual(self.values("v"), [True, False, True])

    def test_an_int_array_into_enums(self):
        self.nodes.ro << np.arange(3)
        self.assertEqual(self.values("ro"), [0, 1, 2])

    def test_rows_into_a_list_of_compounds(self):
        self.nodes.t << np.arange(9).reshape(3, 3)
        self.assertEqual([t[0] for t in self.values("t")], [(0.0, 1.0, 2.0), (3.0, 4.0, 5.0), (6.0, 7.0, 8.0)])

    def test_an_int_array_into_a_multi(self):
        cmds.createNode("plusMinusAverage", name="pma")
        Node("pma").input1D << np.arange(3)
        self.assertEqual([cmds.getAttr(f"pma.input1D[{i}]") for i in range(3)], [0.0, 1.0, 2.0])

    def test_an_int_array_into_a_compound(self):
        self.a.t << np.array([1, 2, 3])
        self.assertEqual(cmds.getAttr("a.t")[0], (1.0, 2.0, 3.0))


class TestSet(_Case):
    def test_a_scalar(self):
        for kind in INTS + FLOATS + (np.bool_,):
            with self.subTest(kind=kind.__name__):
                self.a.tx.set(kind(1))
                self.assertEqual(cmds.getAttr("a.tx"), 1.0)
                cmds.setAttr("a.tx", 0)

    def test_an_array_into_a_compound(self):
        self.a.t.set(np.arange(1, 4))
        self.assertEqual(cmds.getAttr("a.t")[0], (1.0, 2.0, 3.0))

    def test_a_list_holding_a_numpy_number(self):
        self.a.t.set([np.int64(1), 2, np.float32(3)])
        self.assertEqual(cmds.getAttr("a.t")[0], (1.0, 2.0, 3.0))

    def test_a_double_array(self):
        cmds.addAttr("a", longName="weights", dataType="doubleArray")
        self.a.weights.set(np.arange(3))
        self.assertEqual(cmds.getAttr("a.weights"), [0.0, 1.0, 2.0])


class TestAsBefore(_Case):
    def test_a_float64_array(self):
        self.nodes.tx << np.arange(3.0)
        self.assertEqual(self.values("tx"), [0.0, 1.0, 2.0])

    def test_a_generic_slot(self):
        self.a     << Typed("mix")
        self.a.mix << np.int64(4)
        self.assertEqual(cmds.getAttr("a.mix"), 4.0)

    def test_a_complex_number_is_refused(self):
        with self.assertRaises(TypeError):
            self.a.tx << np.complex128(1 + 2j)
        self.assertEqual(cmds.getAttr("a.tx"), 0.0)

    def test_one_undo(self):
        self.undo_on()
        cmds.undoInfo(openChunk=True)
        try:
            self.nodes.tx << np.arange(1, 4)
        finally:
            cmds.undoInfo(closeChunk=True)
        self.assertEqual(self.values("tx"), [1.0, 2.0, 3.0])
        cmds.undo()
        self.assertEqual(self.values("tx"), [0.0, 0.0, 0.0])
