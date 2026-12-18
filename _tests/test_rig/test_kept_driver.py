"""A value over a driven plug keeps a driver Maya sets a value over (the user's decision,
2026-12-17).

``plug << value`` sets as Maya's setAttr does (`rig._internal.plug._do_set`). Over an animCurve
by time, a driven key, a constraint, a pairBlend, an anim layer's blend node or a mute, setAttr
takes the value: the driver is kept, the plug reads the value until its next evaluation, then
the driver's. With auto key on Maya keys it at the current frame where the channel has keys of
its own (keyframes, a pairBlend's key over a constraint, a muted keyed channel), and adds none
over a driven key, a constraint or an anim layer (measured in raw Maya 2025). A plain
connection or an expression makes setAttr fail: it is replaced and the value stays. The same
rule per channel of a compound and per element of a List; each kept driver and each replaced
one is logged at INFO; one statement is one undo step. ``plug << None << 5`` removes the
driver and holds the value.
Every test runs through ``API_EDITS`` True and False (`_Case.each_route`).

* `TestEachKeptDriver`: the six kinds, ``Node(...).tx << 5`` and ``List([...]).tx << 5``.
* `TestCompounds`: ``t << 5``, ``t << [1, 2, 3]``, the mixed compound (x keyed, y wired, z
  free), a List of compounds, a locked keyed child.
* `TestReplacedDrivers`: a wire and an expression in one List broadcast.
* `TestAutoKey`: a key at the current frame on a keyed plug; over each kept driver, a key only
  where the channel has keys of its own.
* `TestTheInfoLines`: the two lines, worded exactly; the sources are read only for the line.
* `TestUndoRedo`: one step per bare statement, a List broadcast included; redo sets again.
* `TestTheOtherForms`: the assignment sugar, ``<< None << 5``, a refused value over a key.

Negative control: at ce8bc02 (2.0.0a20: the driver was removed before the set) 15 of the 19
tests fail; the 4 guards pass there too: the locked child, the replaced drivers, the replaced
wire's line and ``<< None << 5``.
"""

import logging

from maya import cmds

from rig import InjectionError, List, Node
from rig._tests.test_rig.test_r5_driven_value import _Case, _cube, _inputs, _settle

KEPT = ("keyed", "driven_key", "constraint", "pairblend", "layer", "mute")


def _keys(cube, attr="tx", first=1, last=11):
    cmds.setKeyframe(f"{cube}.{attr}", time=0, value=first)
    cmds.setKeyframe(f"{cube}.{attr}", time=10, value=last)


def _kept(kind, names):
    """Each of ``names`` a cube whose tx is driven by ``kind``; the scene at frame 5, the undo
    queue flushed. Returns the value each driver gives at frame 5."""
    for i, cube in enumerate(names):
        _cube(cube)
        tx = cube + ".tx"
        if kind in ("keyed", "layer", "mute"):
            _keys(cube)
            if kind == "mute":
                cmds.mute(tx)
        elif kind == "driven_key":
            drv = cmds.spaceLocator(name=f"drv{i}")[0]
            cmds.setDrivenKeyframe(tx, currentDriver=drv + ".ty", driverValue=0, value=1)
            cmds.setDrivenKeyframe(tx, currentDriver=drv + ".ty", driverValue=10, value=11)
            cmds.setAttr(drv + ".ty", 2)
        elif kind in ("constraint", "pairblend"):
            tgt = cmds.spaceLocator(name=f"tgt{i}")[0]
            cmds.setAttr(tgt + ".tx", 3)
            cmds.parentConstraint(tgt, cube)
            if kind == "pairblend":
                cmds.setKeyframe(tx, time=0, value=1)
        else:
            raise ValueError(kind)
    if kind == "layer":
        cmds.select(list(names))
        cmds.animLayer("L1", addSelectedObjects=True)
    cmds.select(clear=True)
    cmds.currentTime(5)
    cmds.flushUndo()
    _settle()
    return [cmds.getAttr(cube + ".tx") for cube in names]


def _t(cube):
    return [round(v, 6) for v in cmds.getAttr(cube + ".t")[0]]


def _keyed_t(cube):
    """``cube`` with tx, ty and tz keyed 1 at frame 0, 11 at frame 10 (6 at frame 5)."""
    _cube(cube)
    for ch in "xyz":
        _keys(cube, "t" + ch)


class TestEachKeptDriver(_Case):
    def check(self, kind):
        def body():
            for form in ("Node", "List"):
                with self.subTest(form=form):
                    self.new_scene()
                    names  = ("a",) if form == "Node" else ("a", "b")
                    want   = _kept(kind, names)
                    inputs = [_inputs(n + ".tx") for n in names]
                    self.assertTrue(all(inputs), inputs)
                    self.assertNotIn(5, [round(v, 6) for v in want])
                    state0 = self.scene_state()
                    if form == "Node":
                        self.assertEqual(str(Node("a").tx << 5), "a.translateX")
                    else:
                        List([Node(n) for n in names]).tx << 5
                    for name, before in zip(names, inputs):
                        self.assertAlmostEqual(cmds.getAttr(name + ".tx"), 5, 6, name)
                        self.assertEqual(_inputs(name + ".tx"), before, name)
                    _settle()
                    for name, value in zip(names, want):
                        self.assertAlmostEqual(cmds.getAttr(name + ".tx"), value, 6, name)
                    self.undo_steps(1)
                    self.assert_state_equal(self.scene_state(), state0, "one undo")
                    self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True), "one step")
        self.each_route(body)


def _add_kind_tests():
    for kind in KEPT:
        def test(self, kind=kind):
            self.check(kind)
        test.__name__ = f"test_{kind}"
        test.__doc__  = f"``<< 5`` over {kind}: set, the driver kept, read again after a time change."
        setattr(TestEachKeptDriver, test.__name__, test)


_add_kind_tests()


class TestCompounds(_Case):
    def test_a_scalar_and_a_list_over_keyed_channels(self):
        """``a.t << 5`` and ``a.t << [1, 2, 3]``: each channel set and keyed again after a
        time change; the three curves kept; one undo step."""
        def body():
            for rhs, now in ((5, [5, 5, 5]), ([1, 2, 3], [1, 2, 3])):
                with self.subTest(rhs=rhs):
                    self.new_scene()
                    _keyed_t("a")
                    cmds.flushUndo()
                    inputs = [_inputs("a.t" + ch) for ch in "xyz"]
                    state0 = self.scene_state()
                    self.assertEqual(str(Node("a").t << rhs), "a.translate")
                    self.assertEqual(_t("a"), now)
                    self.assertEqual([_inputs("a.t" + ch) for ch in "xyz"], inputs)
                    _settle()
                    self.assertEqual(_t("a"), [6, 6, 6])
                    self.undo_steps(1)
                    self.assert_state_equal(self.scene_state(), state0, "one undo")
                    self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True), "one step")
        self.each_route(body)

    def test_the_mixed_compound(self):
        """x keyed, y wired, z free: ``a.t << 5`` and ``a.t << [1, 2, 3]`` keep x's curve,
        replace y's wire and set z, in one undo step."""
        def body():
            for rhs, now, after in ((5, [5, 5, 5], [6, 5, 5]), ([1, 2, 3], [1, 2, 3], [6, 2, 3])):
                with self.subTest(rhs=rhs):
                    self.new_scene()
                    _cube("a")
                    _keys("a")
                    src = cmds.spaceLocator(name="src")[0]
                    cmds.setAttr(src + ".t", 3, 3, 3)
                    cmds.connectAttr(src + ".ty", "a.ty")
                    cmds.currentTime(5)
                    cmds.flushUndo()
                    curve  = _inputs("a.tx")
                    state0 = self.scene_state()
                    Node("a").t << rhs
                    self.assertEqual(_t("a"),         now)
                    self.assertEqual(_inputs("a.tx"), curve)
                    self.assertEqual(_inputs("a.ty"), [])
                    self.assertEqual(_inputs("a.tz"), [])
                    _settle()
                    self.assertEqual(_t("a"), after)
                    self.undo_steps(1)
                    self.assert_state_equal(self.scene_state(), state0, "one undo")
                    self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True), "one step")
        self.each_route(body)

    def test_a_list_of_compounds(self):
        """``List([a, b]).t << [1, 2, 3]`` and ``<< 5`` over keyed channels."""
        def body():
            for rhs, now in ((5, [5, 5, 5]), ([1, 2, 3], [1, 2, 3])):
                with self.subTest(rhs=rhs):
                    self.new_scene()
                    _keyed_t("a")
                    _keyed_t("b")
                    cmds.flushUndo()
                    state0 = self.scene_state()
                    List([Node("a"), Node("b")]).t << rhs
                    for cube in ("a", "b"):
                        self.assertEqual(_t(cube), now, cube)
                        self.assertEqual([len(_inputs(f"{cube}.t{ch}")) for ch in "xyz"], [1, 1, 1])
                    _settle()
                    self.assertEqual([_t("a"), _t("b")], [[6, 6, 6], [6, 6, 6]])
                    self.undo_steps(1)
                    self.assert_state_equal(self.scene_state(), state0, "one undo")
                    self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True), "one step")
        self.each_route(body)

    def test_a_locked_keyed_child_refuses_the_compound(self):
        """guard: a locked keyed ty makes ``a.t << 5`` raise InjectionError before the first
        set: nothing changed, nothing on the undo queue."""
        def body():
            _keyed_t("a")
            cmds.setAttr("a.ty", lock=True)
            cmds.currentTime(5)
            cmds.flushUndo()
            state0 = self.scene_state()
            with self.assertRaises(InjectionError):
                Node("a").t << 5
            self.assert_state_equal(self.scene_state(), state0, "refused")
            self.assertEqual(_t("a"), [6, 6, 6])
            self.assertTrue(cmds.getAttr("a.ty", lock=True))
            self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))
        self.each_route(body)


class TestReplacedDrivers(_Case):
    def test_a_wire_and_an_expression(self):
        """guard: ``List([a, b]).tx << 5`` over a plain connection and an expression replaces
        both, and the value stays; one undo brings both back."""
        def body():
            _cube("a")
            _cube("b")
            src = cmds.spaceLocator(name="src")[0]
            cmds.setAttr(src + ".tx", 3)
            cmds.connectAttr(src + ".tx", "a.tx")
            cmds.expression(string="b.tx = 3;", name="ex")
            cmds.currentTime(5)
            cmds.flushUndo()
            state0 = self.scene_state()
            List([Node("a"), Node("b")]).tx << 5
            self.assertEqual([_inputs("a.tx"), _inputs("b.tx")], [[], []])
            _settle()
            self.assertEqual([cmds.getAttr("a.tx"), cmds.getAttr("b.tx")], [5, 5])
            self.undo_steps(1)
            self.assert_state_equal(self.scene_state(), state0, "one undo")
            self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True), "one step")
        self.each_route(body)


class TestAutoKey(_Case):
    def test_a_key_at_the_current_frame(self):
        """With auto key on, Maya keys the value at the current frame on the curve the plug
        keeps (Maya's setAttr does), for a Node and a List; undoing the statement takes the
        key back."""
        def body():
            for form in ("Node", "List"):
                with self.subTest(form=form):
                    self.new_scene()
                    names = ("a",) if form == "Node" else ("a", "b")
                    for name in names:
                        _cube(name)
                        _keys(name)
                    cmds.currentTime(5)
                    curves = [_inputs(n + ".tx") for n in names]
                    was    = cmds.autoKeyframe(query=True, state=True)
                    cmds.autoKeyframe(state=True)
                    try:
                        cmds.flushUndo()
                        if form == "Node":
                            Node("a").tx << 5
                        else:
                            List([Node(n) for n in names]).tx << 5
                        for name, curve in zip(names, curves):
                            self.assertEqual(cmds.keyframe(name + ".tx", query=True, timeChange=True), [0, 5, 10])
                            self.assertEqual(_inputs(name + ".tx"), curve)
                        _settle()
                        for name in names:
                            self.assertAlmostEqual(cmds.getAttr(name + ".tx"), 5, 6)
                        self.undo_all()
                        for name in names:
                            self.assertEqual(cmds.keyframe(name + ".tx", query=True, timeChange=True), [0, 10])
                    finally:
                        cmds.autoKeyframe(state=was)
        self.each_route(body)

    def test_a_key_only_where_the_channel_has_keys(self):
        """``a.tx << 5`` with auto key on adds a key at the current frame where the channel
        has keys of its own (keyframes, a pairBlend's key over a constraint, a muted keyed
        channel), and none over a driven key, a constraint or an anim layer, whose value
        comes back at the next evaluation (raw Maya's setAttr, measured in Maya 2025)."""
        def counts():
            return sorted((c, cmds.keyframe(c, query=True, keyframeCount=True)) for c in cmds.ls(type="animCurve"))

        def body():
            for kind in KEPT:
                with self.subTest(kind=kind):
                    self.new_scene()
                    want   = _kept(kind, ("a",))[0]
                    before = counts()
                    was    = cmds.autoKeyframe(query=True, state=True)
                    cmds.autoKeyframe(state=True)
                    try:
                        Node("a").tx << 5
                        after = counts()
                    finally:
                        cmds.autoKeyframe(state=was)
                    if kind in ("keyed", "pairblend", "mute"):
                        added = [(c, n + 1) for c, n in before]
                        self.assertEqual(len(before), 1, before)
                        self.assertEqual(after, added)
                    else:
                        self.assertEqual(after, before)
                        _settle()
                        self.assertAlmostEqual(cmds.getAttr("a.tx"), want, 6)
        self.each_route(body)


class TestTheInfoLines(_Case):
    def line(self, statement):
        with self.assertLogs("rig._internal.plug", level=logging.INFO) as logs:
            statement()
        self.assertEqual(len(logs.records), 1, logs.output)
        return logs.records[0].getMessage()

    def test_a_kept_driver(self):
        def body():
            _cube("a")
            _keys("a")
            self.assertEqual(
                self.line(lambda: Node("a").tx << 5),
                "set a.translateX: keeping incoming connection(s) ['a_translateX.output'] "
                "(Maya sets a value over them)",
            )
        self.each_route(body)

    def test_a_replaced_wire(self):
        def body():
            _cube("a")
            _cube("c")
            cmds.connectAttr("c.ty", "a.tx")
            self.assertEqual(
                self.line(lambda: Node("a").tx << 5),
                "set a.translateX: breaking incoming connection(s) ['c.translateY'] to assign value",
            )
        self.each_route(body)

    def test_the_sources_are_read_only_for_the_line(self):
        """With INFO off, a set over a kept driver reads no connection: the line's sources
        are its one read (counted through the plug's own ``get_connected_attrs``, which
        shadows the class's)."""
        def body():
            logger = logging.getLogger("rig._internal.plug")
            saved  = logger.level
            counts = []
            for level in (logging.INFO, logging.WARNING):
                self.new_scene()
                _cube("a")
                _keys("a")
                plug  = Node("a").tx
                real  = plug.get_connected_attrs
                reads = []

                def counting(*args, real=real, reads=reads, **kwargs):
                    reads.append(args)
                    return real(*args, **kwargs)

                plug.__dict__["get_connected_attrs"] = counting
                logger.setLevel(level)
                try:
                    plug << 5
                finally:
                    logger.setLevel(saved)
                counts.append(len(reads))
                self.assertEqual(len(_inputs("a.tx")), 1)
            self.assertEqual(counts, [1, 0])
        self.each_route(body)


class TestUndoRedo(_Case):
    def test_one_step_per_statement(self):
        """Bare statements over keyed plugs: one undo gives the value back, redo sets it
        again; the curves never leave."""
        def body():
            def node_tx():
                Node("a").tx << 5

            def list_tx():
                List([Node("a"), Node("b"), Node("c")]).tx << 5

            def compound():
                Node("a").t << [5, 5, 5]

            def sugar():
                node    = Node("a")
                node.tx = 5

            for label, statement, plugs in (
                ("Node.tx << 5",      node_tx,  ["a.tx"]),
                ("List.tx << 5",      list_tx,  ["a.tx", "b.tx", "c.tx"]),
                ("t << [5, 5, 5]",    compound, ["a.tx", "a.ty", "a.tz"]),
                ("node.tx = 5",       sugar,    ["a.tx"]),
            ):
                with self.subTest(statement=label):
                    self.new_scene()
                    for cube in ("a", "b", "c"):
                        _keyed_t(cube)
                    cmds.flushUndo()
                    _settle()
                    inputs = [_inputs(p) for p in plugs]
                    state0 = self.scene_state()
                    statement()
                    state1 = self.scene_state()
                    self.assert_state_equal(state1, state0, "kept")
                    self.assertEqual([round(cmds.getAttr(p), 6) for p in plugs], [5] * len(plugs))
                    self.undo_steps(1)
                    self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True), "one step")
                    self.assertEqual([round(cmds.getAttr(p), 6) for p in plugs], [6] * len(plugs))
                    self.redo_steps(1)
                    self.assertEqual([round(cmds.getAttr(p), 6) for p in plugs], [5] * len(plugs))
                    self.assertEqual([_inputs(p) for p in plugs], inputs)
        self.each_route(body)


class TestTheOtherForms(_Case):
    def test_the_assignment_sugar(self):
        """``node.tx = 5`` is ``node.tx << 5``: a key is kept, a wire replaced."""
        def body():
            a = _cube("a")
            c = _cube("c")
            _keys("a")
            cmds.connectAttr("c.ty", "a.ty")
            cmds.currentTime(5)
            curve = _inputs("a.tx")
            a.tx  = 5
            a.ty  = 5
            self.assertEqual(_inputs("a.tx"), curve)
            self.assertEqual(_inputs("a.ty"), [])
            self.assertEqual([cmds.getAttr("a.tx"), cmds.getAttr("a.ty")], [5, 5])
            _settle()
            self.assertEqual([round(cmds.getAttr("a.tx"), 6), cmds.getAttr("a.ty")], [6, 5])
            del c
        self.each_route(body)

    def test_none_then_a_value_holds_it(self):
        """``a.tx << None << 5`` removes the curve and holds 5 (two statements, two undo
        steps)."""
        def body():
            a = _cube("a")
            _keys("a")
            cmds.currentTime(5)
            cmds.flushUndo()
            state0 = self.scene_state()
            a.tx << None << 5
            self.assertEqual(_inputs("a.tx"), [])
            _settle()
            self.assertEqual(cmds.getAttr("a.tx"), 5)
            self.undo_steps(2)
            self.assert_state_equal(self.scene_state(), state0, "two undos")
            self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))
        self.each_route(body)

    def test_a_refused_value_keeps_the_driver(self):
        """A value Maya refuses for another reason than the input (a str into a double) over a
        key raises InjectionError with the curve kept (ce8bc02 removed the curve, then
        raised)."""
        def body():
            a = _cube("a")
            _keys("a")
            cmds.currentTime(5)
            cmds.flushUndo()
            state0 = self.scene_state()
            with self.assertRaises(InjectionError):
                a.tx << "not_a_number"
            self.assert_state_equal(self.scene_state(), state0, "refused")
        self.each_route(body)
