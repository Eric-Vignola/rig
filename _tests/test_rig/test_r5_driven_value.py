"""Features step 2 (decision D1), re-pinned by the kept-driver rule (the user's decision,
2026-12-17): ``plug << value`` sets the value as Maya's setAttr does.

In 2.0.0a5 a value over a plug driven by an animCurve, a constraint or a pairBlend was set and
read back the driver's value at the next evaluation (a keyed ``tx << 5`` read 4.52 a frame
later, a constrained one 3.0); only a plain connection or an expression, which make setAttr
fail, were broken and the value set. 2.0.0a6 (D1) removed whatever drove the plug before the
set. The user wants animation kept: over a driver Maya's setAttr takes a value over (an
animCurve by time or a driven key, a constraint, a pairBlend, an anim layer, a mute) the driver
is kept, the plug reads the value until its next evaluation, then the driver's, logged at INFO
(``keeping incoming connection(s)``). A plain connection or an expression is still replaced and
the value stays (INFO ``breaking incoming connection(s)``). Either way the statement is one
undo step (`rig._internal.plug._do_set`). The six kinds of kept driver, compounds, Lists and
auto key are in `test_kept_driver`.

The guards (they passed on 858ceab too): a plain connection, an expression, a locked plug, a
child of a connected compound, and ``Attribute.set``, which still refuses a wired plug.

* `TestAValueOverEachDriver`: ``<< 5`` on a keyed plug (linear and angular), a
  parentConstraint-driven plug, a pairBlend-driven plug (Maya's setKeyframe over a
  constraint), a plain connection and an expression, through ``API_EDITS`` True and False:
  the plug reads 5 right after; a curve, a constraint and a pairBlend are kept and read again
  after a dgdirty and a time change, a plain connection and an expression are gone and the
  plug keeps 5; the statement returns the plug; the constraint and the pairBlend keep their
  other channels; one undo gives the scene back and redo the statement's.
* `TestOtherValues`: an enum name, a bool and a compound scalar over keyed channels; a list
  over a compound whose children are driven by a curve and a constraint; a value over an
  element of a multi fed by a curve: each set, each driver kept.
* `TestTheGuards`: a locked keyed plug raises InjectionError with nothing changed; a child
  of a connected compound has that input split; ``Attribute.set`` keeps refusing a wired
  plug; a List broadcast over keyed plugs is one undo step; the INFO line names the driver.
"""

import logging
from unittest import mock

from maya import cmds

import rig
from rig import InjectionError, List, Node, Float
from rig._internal import journal
from rig._tests._base import MayaTestCase
from rig._tests._undo import UndoWalk


def _inputs(name):
    return cmds.listConnections(name, source=True, destination=False, plugs=True) or []


def _settle():
    """Evaluate the scene at another frame: a value the DG overrides is gone after it. The
    time changes and the dgdirty are kept off the undo queue (``stateWithoutFlush``), so the
    undo walks below step over the statements only."""
    cmds.undoInfo(stateWithoutFlush=False)
    try:
        cmds.currentTime(4)
        cmds.dgdirty(allPlugs=True)
        cmds.currentTime(5)
    finally:
        cmds.undoInfo(stateWithoutFlush=True)


def _cube(name):
    return Node(cmds.polyCube(name=name, ch=False)[0])


def _driven(kind):
    """``(node, plug name, the value the driver gives at frame 5, [other plugs it drives])``
    for one kind of driver; the undo queue is flushed after it."""
    cmds.currentTime(0)
    if kind in ("curve", "curve_angle"):
        n    = _cube("a")
        attr = "tx" if kind == "curve" else "rx"
        cmds.setKeyframe("a." + attr, t=0, v=1)
        cmds.setKeyframe("a." + attr, t=10, v=11)
        name, others = "a." + ("translateX" if kind == "curve" else "rotateX"), []
    elif kind == "constraint":
        c = _cube("c")
        n = _cube("a")
        c.t << [3, 4, 6]
        cmds.parentConstraint("c", "a")
        name, others = "a.translateX", ["a.translateY", "a.translateZ", "a.rotateX"]
    elif kind == "pairblend":
        c = _cube("c")
        n = _cube("a")
        c.t << [3, 4, 6]
        cmds.parentConstraint("c", "a")
        cmds.setKeyframe("a.tx", t=0, v=7)
        assert _inputs("a.tx")[0].startswith("pairBlend"), _inputs("a.tx")
        name, others = "a.translateX", ["a.translateY", "a.translateZ", "a.rotateX"]
    elif kind == "plain":
        c = _cube("c")
        n = _cube("a")
        c.ty << 4
        cmds.connectAttr("c.ty", "a.tx")
        name, others = "a.translateX", []
    elif kind == "expression":
        n = _cube("a")
        cmds.expression(s="a.tx = frame * 2;", name="ex")
        name, others = "a.translateX", []
    else:
        raise ValueError(kind)
    cmds.flushUndo()
    _settle()
    return n, name, cmds.getAttr(name), {o: (_inputs(o), cmds.getAttr(o)) for o in others}


KINDS = ("curve", "curve_angle", "constraint", "pairblend", "plain", "expression")
# the drivers Maya's setAttr refuses a value over: ``<< value`` replaces them
REPLACED = ("plain", "expression")


class _Case(UndoWalk, MayaTestCase):
    TEST_START_NEW_SCENE = True

    def each_route(self, body):
        """``body()`` in a new scene with an empty undo queue, with ``API_EDITS`` True, then
        False."""
        for api in (True, False):
            with self.subTest(api=api):
                self.new_scene()
                self.undo_queue_restore()
                self.undo_queue_on()
                with mock.patch.object(journal, "API_EDITS", api):
                    body()


class TestAValueOverEachDriver(_Case):
    def check(self, kind):
        def body():
            n, name, driven, others = _driven(kind)
            plug   = getattr(n, name.split(".")[1])
            inputs = _inputs(name)
            kept   = kind not in REPLACED
            # what the plug reads once the scene is evaluated again
            after = driven if kept else 5
            self.assertTrue(plug.get_inputs())
            self.assertNotEqual(driven, 5)
            state0 = self.scene_state()

            with rig.undo_chunk("value"):
                result = plug << 5
            self.assertEqual(str(result), name)
            self.assertAlmostEqual(cmds.getAttr(name), 5, 6)
            self.assertEqual(_inputs(name), inputs if kept else [])
            self.assertEqual(len(plug.get_inputs()), 1 if kept else 0)
            _settle()
            self.assertAlmostEqual(cmds.getAttr(name), after, 6)
            # the driver keeps its other channels
            for other, (other_inputs, value) in others.items():
                self.assertEqual(_inputs(other), other_inputs, other)
                self.assertAlmostEqual(cmds.getAttr(other), value, 6, other)
            state1 = self.scene_state()

            self.undo_steps(1)
            self.assert_state_equal(self.scene_state(), state0, "undo")
            _settle()
            self.assertAlmostEqual(cmds.getAttr(name), driven, 6)
            self.redo_steps(1)
            self.assert_state_equal(self.scene_state(), state1, "redo")
            self.assertAlmostEqual(cmds.getAttr(name), 5, 6)
            _settle()
            self.assertAlmostEqual(cmds.getAttr(name), after, 6)

            # a re-run of the statement sets the value again, with nothing to break
            with rig.undo_chunk("again"):
                plug << 5
            self.assertAlmostEqual(cmds.getAttr(name), 5, 6)
            _settle()
            self.assertAlmostEqual(cmds.getAttr(name), after, 6)
            self.assert_state_equal(self.scene_state(), state1, "re-run")
        self.each_route(body)


def _add_value_tests():
    for kind in KINDS:
        def test(self, kind=kind):
            self.check(kind)
        test.__name__ = f"test_{kind}"
        rule          = "replaced" if kind in REPLACED else "kept"
        guard         = "guard (858ceab broke this driver too): " if kind in REPLACED else ""
        test.__doc__  = f"{guard}``<< 5`` on a plug driven by: {kind} ({rule})."
        setattr(TestAValueOverEachDriver, test.__name__, test)


_add_value_tests()


class TestOtherValues(_Case):
    def test_an_enum_name_over_a_keyed_enum(self):
        """``n.mode << 'on'`` on a keyed enum attribute sets the field's int; the curve is
        kept and gives its own value at the next evaluation."""
        def body():
            n = _cube("a")
            cmds.addAttr("a", ln="mode", at="enum", en="off:on:auto", k=True)
            cmds.setKeyframe("a.mode", t=0, v=0)
            cmds.setKeyframe("a.mode", t=10, v=2)
            cmds.flushUndo()
            _settle()
            driven = cmds.getAttr("a.mode")
            self.assertNotEqual(driven, 1)
            state0 = self.scene_state()
            with rig.undo_chunk("enum"):
                n.mode << "on"
            self.assertEqual(cmds.getAttr("a.mode"), 1)
            self.assertEqual(_inputs("a.mode"),      ["a_mode.output"])
            _settle()
            self.assertEqual(cmds.getAttr("a.mode"), driven)
            self.undo_steps(1)
            self.assert_state_equal(self.scene_state(), state0, "undo")
        self.each_route(body)

    def test_a_bool_over_keyed_visibility(self):
        def body():
            n = _cube("a")
            cmds.setKeyframe("a.v", t=0, v=1)
            cmds.setKeyframe("a.v", t=10, v=1)
            cmds.flushUndo()
            state0 = self.scene_state()
            with rig.undo_chunk("bool"):
                n.v << False
            self.assertFalse(cmds.getAttr("a.v"))
            self.assertEqual(_inputs("a.v"), ["a_visibility.output"])
            _settle()
            self.assertTrue(cmds.getAttr("a.v"))
            self.undo_steps(1)
            self.assert_state_equal(self.scene_state(), state0, "undo")
        self.each_route(body)

    def test_a_list_over_driven_children(self):
        """``a.t << [5, 6, 7]``: tx keyed, ty from a constraint, tz free; each channel set, tx
        and ty keep their driver; one undo step."""
        def body():
            c = _cube("c")
            n = _cube("a")
            c.t << [3, 4, 6]
            cmds.pointConstraint("c", "a", skip=["x", "z"])
            cmds.setKeyframe("a.tx", t=0, v=1)
            cmds.setKeyframe("a.tx", t=10, v=2)
            cmds.flushUndo()
            inputs = [_inputs("a.translate" + ch) for ch in "XYZ"]
            self.assertEqual([len(i) for i in inputs], [1, 1, 0])
            state0 = self.scene_state()
            with rig.undo_chunk("list"):
                result = n.t << [5, 6, 7]
            self.assertEqual(str(result),            "a.translate")
            self.assertEqual(cmds.getAttr("a.t")[0], (5, 6, 7))
            self.assertEqual([_inputs("a.translate" + ch) for ch in "XYZ"], inputs)
            _settle()
            self.assertEqual([round(v, 6) for v in cmds.getAttr("a.t")[0]], [1.5, 4.0, 7.0])
            self.undo_steps(1)
            self.assert_state_equal(self.scene_state(), state0, "undo")
        self.each_route(body)

    def test_a_scalar_over_a_driven_compound(self):
        """``a.s << 7``: every child keyed; each is set and keeps its curve."""
        def body():
            n = _cube("a")
            for ch in "xyz":
                cmds.setKeyframe("a.s" + ch, t=0, v=1)
                cmds.setKeyframe("a.s" + ch, t=10, v=3)
            cmds.flushUndo()
            curves = sorted(cmds.listConnections("a", type="animCurve", s=True, d=False))
            self.assertEqual(len(curves), 3)
            with rig.undo_chunk("scalar"):
                n.s << 7
            self.assertEqual(cmds.getAttr("a.s")[0], (7, 7, 7))
            self.assertEqual(sorted(cmds.listConnections("a", type="animCurve", s=True, d=False)), curves)
            _settle()
            self.assertEqual([round(v, 6) for v in cmds.getAttr("a.s")[0]], [2, 2, 2])
        self.each_route(body)

    def test_a_value_over_a_keyed_multi_element(self):
        """``net.w[1] << 5`` on an element of a non-keyable Float multi fed by a curve: set,
        the curve kept, and the element's plug stays usable for the next set."""
        def body():
            n = Node.create("network", name="net")
            n      << Float("w", multi=True, keyable=False)
            n.w[1] << 0
            curve = cmds.createNode("animCurveTU", name="crv")
            cmds.setKeyframe(curve, t=0, v=1)
            cmds.setKeyframe(curve, t=10, v=3)
            cmds.connectAttr(curve + ".output", "net.w[1]")
            cmds.flushUndo()
            state0 = self.scene_state()
            slot   = n.w[1]
            with rig.undo_chunk("element"):
                slot << 5
            self.assertEqual(cmds.getAttr("net.w[1]"), 5)
            self.assertEqual(_inputs("net.w[1]"),      ["crv.output"])
            self.assertEqual(slot.get_mplug().name(),  "net.w[1]")
            _settle()
            self.assertAlmostEqual(cmds.getAttr("net.w[1]"), 2, 6)
            self.undo_steps(1)
            self.assert_state_equal(self.scene_state(), state0, "undo")
            self.redo_steps(1)
            slot << 6
            self.assertEqual(cmds.getAttr("net.w[1]"), 6)
            self.assertEqual(_inputs("net.w[1]"),      ["crv.output"])
        self.each_route(body)


class TestTheGuards(_Case):
    def test_a_locked_keyed_plug_raises_with_nothing_changed(self):
        """guard: the lock check comes before the set."""
        def body():
            n, name, driven, _others = _driven("curve")
            cmds.setAttr(name, lock=True)
            cmds.flushUndo()
            state0 = self.scene_state()
            with self.assertRaises(InjectionError):
                n.tx << 5
            self.assert_state_equal(self.scene_state(), state0, "locked")
            _settle()
            self.assertAlmostEqual(cmds.getAttr(name), driven, 6)
            self.assertTrue(cmds.getAttr(name, lock=True))
            self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))
        self.each_route(body)

    def test_a_locked_constraint_driven_plug_raises(self):
        """guard."""
        def body():
            n, name, driven, others = _driven("constraint")
            cmds.setAttr(name, lock=True)
            state0 = self.scene_state()
            with self.assertRaises(InjectionError):
                n.tx << 5
            self.assert_state_equal(self.scene_state(), state0, "locked")
        self.each_route(body)

    def test_a_child_of_a_connected_compound_splits_its_input(self):
        """Re-pinned by the review fix (it raised InjectionError at s2): ``g.tx`` has no
        input of its own when ``g.t`` is connected whole; ``g.tx << 5`` gives each child
        its own input from ``c.t``'s children, then replaces ``g.tx``'s, as ``g.tx <<
        c.ty`` and ``g.tx << AnimCurve(...)`` do: ty and tz keep following c. One undo
        brings the whole connection back."""
        def body():
            c = _cube("c")
            g = _cube("g")
            cmds.setAttr("c.t", 4, 5, 6)
            cmds.connectAttr("c.t", "g.t")
            cmds.flushUndo()
            state0 = self.scene_state()
            g.tx << 5
            self.assertEqual(_inputs("g.t"),         [])
            self.assertEqual(_inputs("g.tx"),        [])
            self.assertEqual(_inputs("g.ty"),        ["c.translateY"])
            self.assertEqual(_inputs("g.tz"),        ["c.translateZ"])
            self.assertEqual(cmds.getAttr("g.t")[0], (5.0, 5.0, 6.0))
            c.ty << 9
            self.assertEqual(cmds.getAttr("g.ty"), 9.0)
            self.undo_steps(2)
            self.assert_state_equal(self.scene_state(), state0, "one undo per statement")
        self.each_route(body)

    def test_attribute_set_still_refuses_a_wired_plug(self):
        """guard: only ``<<`` replaces a plain connection; ``Attribute.set`` is Maya's
        setAttr."""
        def body():
            n, name, _driven_value, _others = _driven("plain")
            with self.assertRaises(RuntimeError):
                n.tx.set(5)
            self.assertEqual(_inputs(name), ["c.translateY"])
        self.each_route(body)

    def test_a_list_broadcast_is_one_undo_step(self):
        """``List(xs).ry << 5`` over three keyed plugs: each set, each curve kept; one undo
        gives the scene back."""
        def body():
            xs = [_cube("l%d" % i) for i in range(3)]
            for x in xs:
                cmds.setKeyframe(str(x) + ".ry", t=0, v=0)
                cmds.setKeyframe(str(x) + ".ry", t=10, v=50)
            cmds.flushUndo()
            _settle()
            state0 = self.scene_state()
            with rig.undo_chunk("broadcast"):
                List(xs).ry << 5
            for i in range(3):
                self.assertAlmostEqual(cmds.getAttr("l%d.ry" % i), 5, 6)
                self.assertEqual(len(_inputs("l%d.ry" % i)), 1)
            _settle()
            for i in range(3):
                self.assertAlmostEqual(cmds.getAttr("l%d.ry" % i), 25, 6)
            self.undo_steps(1)
            self.assert_state_equal(self.scene_state(), state0, "undo")
            self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))
        self.each_route(body)

    def test_the_info_line_names_the_driver(self):
        """One INFO line: a kept constraint, a replaced plain connection."""
        def body():
            for kind, words, source in (
                ("constraint", "keeping incoming connection(s)", "a_parentConstraint1.constraintTranslateX"),
                ("plain",      "breaking incoming connection(s)", "c.translateY"),
            ):
                with self.subTest(kind=kind):
                    self.new_scene()
                    n, name, _value, _others = _driven(kind)
                    with self.assertLogs("rig._internal.plug", level=logging.INFO) as logs:
                        n.tx << 5
                    self.assertEqual(len(logs.records), 1)
                    self.assertIn(words,  logs.output[0])
                    self.assertIn(source, logs.output[0])
        self.each_route(body)
