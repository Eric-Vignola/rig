"""``Transform.serialize_clip`` records a hierarchy over a range of frames as a ClipData, and
``serialize_hierarchy`` / ``serialize_clip`` take ``type=`` and ``exclude=``
(rig/nodetypes/README.md, Serialisation and files).

* Speed first: the plugs to read are planned once, a frame is one time change and one raw read
  per channel (``rig.nodetypes._clip_sample``), and the clip is built once.
* ``type=`` and ``exclude=`` pick the nodes: a node left out goes with what is under it, the
  node the call is made on is kept, and one warning counts what that took of the nodes kept.
* ``channels="driven"`` (the default) reads what has an input, and the joints an ikHandle turns;
  ``"all"`` reads everything; a list of names reads those. What moves is animated in the clip
  (cgmath's rule), the rest is one static value, the first frame's.
* User attributes come across: a number, a bool, an enum, a double3 / float3. One that is not
  keyable comes across as it is where cgmath's clip holds it (``ClipData.user_channels``); on
  an older cgmath one that changes is keyable in the clip, with one warning.
* The scene is left as it was: the current time, the selection, the undo queue.
* With the evaluation manager on, what is read is what the manager computed (nothing is
  checked by default). ``verify_evaluation=True`` checks it against a time context, and when a
  channel fails every frame is read once more with the manager off.
* ``evaluation="parallel"`` or ``"dg"`` reads the frames in that mode and puts the session's
  back after, whatever happens; nothing is set when the session is in it, or when no frame is
  stepped.
* ``step=`` is the distance between two samples, in frames: a sample is a row of the clip on
  the frame it was read on, the clip at the scene's rate.
  A cgmath whose clip holds a row a frame only: a sample a frame, the rate divided by it, and
  one warning.
* A node moved by its ``offsetParentMatrix`` has the offset in its scale, rotate and translate.
* `create_hierarchy` and `key_hierarchy` key a clip's visibility and user attributes back.
* A channel one animation curve alone drives comes across with that curve's keys beside its
  rows (``clip.curves``, cgmath 4.2 on), and is keyed back as that curve: its keys, its
  tangents by name, its infinities. A hierarchy every recorded channel of which is such a
  curve is read off the curves, the timeline not stepped; the tests of the stepped read say so
  with `_stepping`.
* ``euler_filter=True`` puts each rotate row on the representation of its rotation nearest the
  row before, each node in its own rotate order (cgmath's ``euler_filter``: the values of Maya's
  ``filterCurve`` wherever that one keeps the pose within 0.000115 degree; where it would turn
  it further, on a row after one at gimbal lock, the pose is kept): every pose as it was, within
  0.000115 degree on a row after one at gimbal lock, the first row as read, a node that keeps
  the curve of a rotate axis left alone, a value the filter does not move the same to the bit.
"""

import unittest
from unittest import mock

import numpy as np
from cgmath import transforms
from cgmath.hierarchy import ClipData, HierarchyData
from maya import cmds
from maya.api import OpenMaya
from rig import Node
from rig._tests._base import MayaTestCase
from rig.nodetypes import Joint, Transform, _clip_curves, _clip_sample

_CHANNELS = ("scale", "rotate", "translate", "rotate_axis", "joint_orient")
_LOG      = "rig.nodetypes"
_NUMBERED = _clip_sample.holds_frame_numbers()
_OLDER    = "this cgmath's clip holds a row a frame only"
_CURVES   = _clip_curves.holds_curves()
_ROWS     = "this cgmath's clip holds rows only, no curve"


def _key(plug, keys):
    """Keys `plug` at each ``frame: value`` of `keys`."""
    node, attr = plug.split(".")
    for frame, value in keys.items():
        cmds.setKeyframe(node, attribute=attr, time=frame, value=value)


def _stepping():
    """The timeline stepped whatever drives the hierarchy: the read off its own curves
    (`_clip_sample._curve_read`) says it cannot be made, as it does for a constraint."""
    return mock.patch.object(_clip_sample, "_curve_read", return_value=None)


def _skeleton():
    """root > mid > tip, joints, the root's translate X and the mid's rotate Z keyed from frame
    1 to 10; root > grp > probe, a transform and a locator that stand still."""
    cmds.select(clear=True)
    cmds.joint(name="root", position=(0, 0, 0))
    cmds.joint(name="mid",  position=(4, 0, 0))
    cmds.joint(name="tip",  position=(8, 0, 0))
    cmds.createNode("transform", name="grp", parent="root")
    cmds.parent(cmds.spaceLocator(name="probe")[0], "grp")
    cmds.setAttr("grp.translate", 1, 2, 3)
    _key("root.translateX", {1: 0.0, 10: 9.0})
    _key("mid.rotateZ", {1: 0.0, 10: 90.0})
    cmds.select(clear=True)
    return Node("root")


def _moving(clip, channel):
    """The names of the nodes of `clip` whose `channel` changes along the frames."""
    block = np.asarray(getattr(clip, channel))
    moved = (block != block[:1]).any(axis=0)
    moved = moved.any(axis=1) if moved.ndim > 1 else moved
    return [node.name for node, moves in zip(clip.list, moved.tolist()) if moves]


def _offset_chain(scale=(1.0, 1.0, 1.0), kind="joint"):
    """root > mid > tip > end, nodes of `kind` (a joint's inverse scale wired to its parent's
    scale), and end > box, a transform whose offsetParentMatrix is set. The offset of mid is
    driven by a composeMatrix that moves and turns from frame 1 to 10 and scales by `scale`;
    mid's rotate and tip's rotate and scale are keyed too. The long names, parents first."""
    names, above = [], None
    for name, place in (("root", (0, 0, 0)), ("mid", (0, 3, 0)), ("tip", (0, 2, 0)), ("end", (1, 1, 0))):
        if above is None:
            cmds.createNode(kind, name=name)
        else:
            cmds.createNode(kind, name=name, parent=above)
            if kind == "joint":
                cmds.connectAttr(f"{above}.scale", f"{name}.inverseScale")
        cmds.setAttr(f"{name}.translate", *place)
        names.append(name if above is None else f"{names[-1]}|{name}")
        above = name
    if kind == "joint":
        cmds.setAttr("mid.jointOrient", 10, 20, 30)
        cmds.setAttr("tip.jointOrient", 0, 0, 25)
    cmds.createNode("transform", name="box", parent="end")
    cmds.setAttr("box.translate", 0, 0, 2)
    cmds.setAttr("box.offsetParentMatrix", _trs((1, 2, 3), (0, 40, 0)).ravel().tolist(), type="matrix")
    names.append(f"{names[-1]}|box")
    cmds.createNode("composeMatrix", name="offset")
    cmds.setAttr("offset.inputScale", *scale)
    _key("offset.inputTranslateX", {1: 0.0, 10: 10.0})
    _key("offset.inputRotateZ", {1: 0.0, 10: 90.0})
    cmds.connectAttr("offset.outputMatrix", "mid.offsetParentMatrix")
    _key("mid.rotateX", {1: 0.0, 10: 45.0})
    _key("tip.rotateY", {1: 0.0, 10: 30.0})
    _key("tip.scaleX",  {1: 1.0, 10: 1.5})
    cmds.select(clear=True)
    return names


def _trs(t=(0, 0, 0), r=(0, 0, 0), s=(1, 1, 1)):
    """The matrix of a translate, a rotate (degrees, xyz) and a scale, 4x4."""
    matrix = OpenMaya.MTransformationMatrix()
    matrix.setScale(s, OpenMaya.MSpace.kTransform)
    matrix.setRotation(OpenMaya.MEulerRotation([np.radians(v) for v in r]))
    matrix.setTranslation(OpenMaya.MVector(*t), OpenMaya.MSpace.kTransform)
    return np.array(matrix.asMatrix()).reshape(4, 4)


def _worlds(names, frames=range(1, 11)):
    """Maya's world matrix of each node of `names` on each frame, (F, N, 4, 4)."""
    return np.array([
        [np.array(cmds.getAttr(f"{name}.worldMatrix[0]", time=frame)).reshape(4, 4) for name in names]
        for frame in frames
    ])


class _Case(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def assert_frames(self, clip, root, frames=None, **keywords):
        """Each frame of `clip` is what `serialize_hierarchy` reads on that frame."""
        for frame in range(clip.start_frame, clip.end_frame + 1) if frames is None else frames:
            cmds.currentTime(frame)
            want = root.serialize_hierarchy(**keywords)
            got  = clip.at(frame)
            self.assertEqual([node.name for node in got.list], [node.name for node in want.list])
            for channel in _CHANNELS:
                np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9, err_msg=f"{channel} at {frame}")
            self.assertEqual([node.visibility for node in got.list], [node.visibility for node in want.list])


# ---------------------------------------------------------------------------------------------
class TestTheFrames(_Case):
    """One frame of the clip per frame of the timeline, at the scene's rate."""

    def test_a_keyed_hierarchy_frame_for_frame(self):
        root = _skeleton()
        clip = root.serialize_clip(1, 10)
        self.assertIsInstance(clip, ClipData)
        self.assertEqual((clip.frame_count, clip.start_frame, clip.end_frame), (10, 1, 10))
        self.assertEqual([node.name for node in clip.list], ["root", "mid", "tip", "grp", "probe"])
        self.assertEqual([node.node_type for node in clip.list], ["joint", "joint", "joint", "transform", "locator"])
        self.assert_frames(clip, root)
        np.testing.assert_allclose(clip["mid"].rotate[:, 2], [cmds.getAttr("mid.rotateZ", time=f) for f in range(1, 11)])

    def test_the_rate_is_the_scene_s(self):
        root = _skeleton()
        for unit, fps in (("film", 24.0), ("ntsc", 30.0)):
            with self.subTest(unit):
                cmds.currentUnit(time=unit, updateAnimation=False)
                self.assertEqual(root.serialize_clip(1, 3).fps, fps)

    def test_the_range_is_the_playback_range_taken_inward(self):
        root = _skeleton()
        cmds.playbackOptions(minTime=2.25, maxTime=7.75)
        clip = root.serialize_clip()
        self.assertEqual((clip.start_frame, clip.end_frame), (3, 7))
        cmds.playbackOptions(minTime=2, maxTime=7)
        clip = root.serialize_clip()
        self.assertEqual((clip.start_frame, clip.end_frame),       (2, 7))
        self.assertEqual(root.serialize_clip(end=4).end_frame,     4)
        self.assertEqual(root.serialize_clip(start=5).start_frame, 5)

    def test_one_frame(self):
        root = _skeleton()
        clip = root.serialize_clip(4, 4.0)
        self.assertEqual((clip.frame_count, clip.start_frame), (1, 4))
        self.assert_frames(clip, root)
        self.assertFalse(np.asarray(clip.keyed).any())

    def test_a_frame_that_is_no_whole_number(self):
        root = _skeleton()
        for start, end in ((1.5, 4), (1, 4.5), ("1", 4), (True, 4), (1, [4])):
            with self.subTest(start=start, end=end):
                with self.assertRaisesRegex(TypeError, r"serialize_clip: (start|end)= takes a whole frame"):
                    root.serialize_clip(start, end)

    def test_a_range_with_no_frame(self):
        root = _skeleton()
        with self.assertRaisesRegex(ValueError, r"serialize_clip: no whole frame from 5 to 4"):
            root.serialize_clip(5, 4)
        cmds.playbackOptions(minTime=2.25, maxTime=2.75)
        with self.assertRaisesRegex(ValueError, r"serialize_clip: no whole frame from 3 to 2"):
            root.serialize_clip()

    def test_the_scene_s_units(self):
        """Values come back in the scene's units, as `serialize_hierarchy` gives them."""
        root = _skeleton()
        cmds.addAttr("root", longName="reach", attributeType="doubleLinear", keyable=True)
        cmds.addAttr("root", longName="turn", attributeType="doubleAngle", keyable=True)
        _key("root.reach", {1: 0.0, 10: 9.0})
        _key("root.turn", {1: 0.0, 10: 90.0})
        self.addCleanup(cmds.currentUnit, linear="cm", angle="deg")
        cmds.currentUnit(linear="m", angle="rad")
        clip = root.serialize_clip(1, 10)
        self.assert_frames(clip, root)
        for name in ("reach", "turn"):
            want = [cmds.getAttr(f"root.{name}", time=frame) for frame in range(1, 11)]
            np.testing.assert_allclose(np.ravel(getattr(clip["root"], name)), want, atol=1e-12)


# ---------------------------------------------------------------------------------------------
class TestTheStep(_Case):
    """``step=``: the distance between two samples, in frames. A sample is a row of the clip,
    on the frame it was read on; the clip is at the scene's rate."""

    def setUp(self):
        super().setUp()
        mode = cmds.evaluationManager(query=True, mode=True)[0]
        self.addCleanup(cmds.evaluationManager, mode=mode)

    def assert_samples(self, clip, times):
        self.assertEqual(clip.frame_count, len(times))
        for name, attr, axis in (("mid", "rotate", 2), ("root", "translate", 0)):
            want = [cmds.getAttr(f"{name}.{attr}{'XYZ'[axis]}", time=time) for time in times]
            np.testing.assert_allclose(getattr(clip[name], attr)[:, axis], want, atol=1e-9, err_msg=f"{name}.{attr}")

    @unittest.skipUnless(_NUMBERED, _OLDER)
    def test_half_a_frame(self):
        root = _skeleton()
        cmds.keyTangent("mid", attribute="rotateZ", inTangentType="spline", outTangentType="spline")
        for mode in ("off", "parallel"):
            with self.subTest(mode):
                cmds.evaluationManager(mode=mode)
                with self.assertNoLogs(_LOG, level="WARNING"):
                    clip = root.serialize_clip(1, 10, step=0.5)
                self.assertEqual((clip.frame_count, clip.start_frame, clip.end_frame, clip.fps), (19, 1, 10, 24.0))
                self.assertEqual(clip.frame_numbers.tolist(), [1 + 0.5 * at for at in range(19)])
                self.assert_samples(clip, [1 + 0.5 * at for at in range(19)])

    @unittest.skipUnless(_NUMBERED, _OLDER)
    def test_every_other_frame(self):
        root = _skeleton()
        with self.assertNoLogs(_LOG, level="WARNING"):
            clip = root.serialize_clip(1, 10, step=2)
        self.assertEqual((clip.frame_count, clip.start_frame, clip.end_frame, clip.fps), (5, 1, 9, 24.0))
        self.assertEqual(clip.frame_numbers.tolist(), [1.0, 3.0, 5.0, 7.0, 9.0])  # 10 is past the last sample
        self.assert_samples(clip, [1, 3, 5, 7, 9])
        clip = root.serialize_clip(2, 10, step=2)
        self.assertEqual((clip.frame_count, clip.start_frame, clip.end_frame, clip.fps), (5, 2, 10, 24.0))
        self.assert_samples(clip, [2, 4, 6, 8, 10])

    @unittest.skipUnless(_NUMBERED, _OLDER)
    def test_a_sample_is_keyed_back_on_the_frame_it_was_read_on(self):
        root = _skeleton()
        clip = root.serialize_clip(1, 10, step=3)
        want = {frame: cmds.getAttr("mid.rotateZ", time=frame) for frame in (1, 4, 7, 10)}
        if _CURVES:
            # the clip holds Maya's own two keys beside its four rows, and keys those back
            # (`TestCurves`); with the curves let go, the rows are all it holds
            self.assertEqual(clip["mid"].curves["rotate_z"].times.tolist(), [1.0, 10.0])
            clip.clear_curves()
        self.new_scene()
        with self.assertNoLogs(_LOG, level="WARNING"):
            Transform.create_hierarchy(clip)
        self.assertEqual(cmds.keyframe("mid_rotateZ", query=True, timeChange=True), [1.0, 4.0, 7.0, 10.0])
        for frame, value in want.items():
            self.assertAlmostEqual(cmds.getAttr("mid.rotateZ", time=frame), value, places=9)
        # between two samples: the straight line the clip reads there
        self.assertAlmostEqual(cmds.getAttr("mid.rotateZ", time=5.5), float(clip.at(5.5)["mid"].rotate[2]), places=9)
        self.assertAlmostEqual(cmds.getAttr("mid.rotateZ", time=5.5), (want[4] + want[7]) / 2, places=9)

    def test_a_clip_that_holds_a_row_a_frame_only(self):
        """An older cgmath's clip: a sample is a frame of it, at the scene's rate divided by
        the step, and one warning says so."""
        root = _skeleton()
        with mock.patch.object(_clip_sample, "holds_frame_numbers", return_value=False):
            with self.assertLogs(_LOG, level="WARNING") as logs:
                clip = root.serialize_clip(1, 10, step=0.5)
            self.assertEqual(len(logs.records), 1)
            self.assertIn("step=0.5", logs.records[0].getMessage())
            self.assertIn("48 fps", logs.records[0].getMessage())
            self.assertEqual((clip.frame_count, clip.start_frame, clip.fps), (19, 2, 48.0))
            self.assert_samples(clip, [1 + 0.5 * at for at in range(19)])
            clip = root.serialize_clip(2, 10, step=2)
            self.assertEqual((clip.frame_count, clip.start_frame, clip.fps), (5, 1, 12.0))
            self.assert_samples(clip, [2, 4, 6, 8, 10])
            with self.assertNoLogs(_LOG, level="WARNING"):
                clip = root.serialize_clip(1, 10)
            self.assertEqual((clip.frame_count, clip.start_frame, clip.fps), (10, 1, 24.0))

    def test_one_is_every_frame(self):
        root = _skeleton()
        want = root.serialize_clip(1, 10)
        for step in (1, 1.0):
            with self.subTest(step=step):
                got = root.serialize_clip(1, 10, step=step)
                self.assertEqual((got.frame_count, got.start_frame, got.fps), (10, 1, 24.0))
                for channel in _CHANNELS:
                    np.testing.assert_array_equal(getattr(got, channel), getattr(want, channel))

    def test_a_step_longer_than_the_range(self):
        root = _skeleton()
        clip = root.serialize_clip(3, 6, step=10)
        self.assertEqual(clip.frame_count, 1)
        self.assert_samples(clip, [3])
        if _NUMBERED:
            self.assertEqual((clip.start_frame, clip.fps), (3, 24.0))

    def test_the_time_is_put_back(self):
        root = _skeleton()
        cmds.currentTime(6.5)
        root.serialize_clip(1, 10, step=0.25)
        self.assertEqual(cmds.currentTime(query=True), 6.5)

    def test_what_is_no_step(self):
        root = _skeleton()
        for step in ("2", None, True, [1]):
            with self.subTest(step=step):
                with self.assertRaisesRegex(TypeError, r"serialize_clip: step= takes a number of frames"):
                    root.serialize_clip(1, 10, step=step)
        for step in (0, -1, 0.0, float("nan"), float("inf")):
            with self.subTest(step=step):
                with self.assertRaisesRegex(ValueError, r"serialize_clip: step= takes a number of frames above 0"):
                    root.serialize_clip(1, 10, step=step)


# ---------------------------------------------------------------------------------------------
class TestWhatIsRead(_Case):
    """``channels=``: what is driven, everything, or the channels named."""

    def test_what_moves_is_animated_and_the_rest_is_static(self):
        root = _skeleton()
        _key("tip.rotateX", {1: 5.0, 10: 5.0})  # an input, and it never moves
        clip = root.serialize_clip(1, 10)
        self.assertEqual(_moving(clip, "translate"),      ["root"])
        self.assertEqual(_moving(clip, "rotate"),         ["mid"])
        self.assertEqual(_moving(clip, "scale"),          [])
        self.assertEqual(np.asarray(clip.keyed).tolist(), [True, True, False, False, False])
        np.testing.assert_allclose(np.asarray(clip["tip"].rotate), np.tile([5.0, 0.0, 0.0], (10, 1)))

    def test_only_what_is_driven_is_read(self):
        root = _skeleton()
        with _stepping(), mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
            root.serialize_clip(1, 10)
        plan = stepped.call_args.args[0]
        self.assertEqual(sorted(plug.name() for plug in plan.threes), ["mid.rotate", "root.translate"])
        self.assertEqual(plan.scalars, [])

    def test_nothing_driven_steps_no_frame(self):
        cmds.select(clear=True)
        cmds.joint(name="root")
        cmds.joint(name="tip", position=(3, 0, 0))
        cmds.currentTime(7)
        with mock.patch.object(_clip_sample, "_stepped") as stepped:
            clip = Node("root").serialize_clip(1, 10)
        stepped.assert_not_called()
        self.assertEqual(clip.frame_count, 10)
        self.assertFalse(np.asarray(clip.keyed).any())
        self.assertEqual(cmds.currentTime(query=True), 7.0)

    def test_a_constraint(self):
        root = _skeleton()
        cmds.spaceLocator(name="target")
        _key("target.translateY", {1: 0.0, 10: 6.0})
        _key("target.rotateX", {1: 0.0, 10: 80.0})
        cmds.parentConstraint("target", "grp")
        with self.assertNoLogs(_LOG, level="WARNING"):
            clip = root.serialize_clip(1, 10, exclude="*Constraint*")
        self.assertIn("grp", _moving(clip, "translate"))
        self.assertIn("grp", _moving(clip, "rotate"))
        self.assert_frames(clip, root, exclude="*Constraint*")

    def test_an_ik_chain_has_no_input_and_is_read(self):
        cmds.select(clear=True)
        cmds.joint(name="a", position=(0, 0, 0))
        cmds.joint(name="b", position=(4, 0, 1))
        cmds.joint(name="c", position=(8, 0, 0))
        cmds.joint(name="d", position=(10, 0, 0))
        handle = cmds.ikHandle(startJoint="a", endEffector="c", solver="ikRPsolver", name="handle")[0]
        _key(f"{handle}.translateY", {1: 0.0, 10: 5.0})
        self.assertFalse(cmds.listConnections("a.rotate", "b.rotate", source=True, destination=False))
        root = Node("a")
        clip = root.serialize_clip(1, 10, type="joint")
        self.assertEqual(_moving(clip, "rotate"), ["a", "b"])
        for name in "ab":
            want = [cmds.getAttr(f"{name}.rotate", time=frame)[0] for frame in range(1, 11)]
            np.testing.assert_allclose(np.asarray(clip[name].rotate), want, atol=1e-9)
        self.assertGreater(np.ptp(np.asarray(clip["a"].rotate)[:, 2]), 10.0)

    def test_all_reads_what_no_connection_shows(self):
        """A callback moves a node with no connection onto it: only ``channels="all"`` sees it."""
        root = _skeleton()
        plug = OpenMaya.MGlobal.getSelectionListByName("probe").getDependNode(0)
        plug = OpenMaya.MFnDependencyNode(plug).findPlug("translateY", False)

        def moved(time, _):
            plug.setDouble(time.value)

        # Maya keeps no reference to a callback: the test holds it until the callback is removed
        self.moved = moved
        self.addCleanup(OpenMaya.MMessage.removeCallback, OpenMaya.MDGMessage.addTimeChangeCallback(moved))
        driven = root.serialize_clip(1, 10)
        every  = root.serialize_clip(1, 10, channels="all")
        self.assertNotIn("probe", _moving(driven, "translate"))
        np.testing.assert_allclose(np.asarray(every["probe"].translate)[:, 1], np.arange(1.0, 11.0))
        with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
            root.serialize_clip(1, 3, channels="all")
        plan = stepped.call_args.args[0]
        self.assertEqual(len(plan.threes), 5 * 4 + 3)  # scale, rotate, translate, rotate axis; a joint's orient
        self.assertEqual(len(plan.visible), 5)

    def test_channels_by_name(self):
        root = _skeleton()
        clip = root.serialize_clip(1, 10, channels=["rotate"])
        self.assertEqual(_moving(clip, "rotate"), ["mid"])
        self.assertEqual(_moving(clip, "translate"), [])
        np.testing.assert_allclose(np.asarray(clip["root"].translate), np.zeros((10, 3)))  # the first frame's
        clip = root.serialize_clip(1, 10, channels="translate")
        self.assertEqual((_moving(clip, "rotate"), _moving(clip, "translate")), ([], ["root"]))
        _key("mid.rotateAxisX", {1: 0.0, 10: 30.0})
        _key("mid.jointOrientY", {1: 0.0, 10: 40.0})
        for names in (["rotateAxis", "jointOrient"], ["rotate_axis", "joint_orient"]):
            with self.subTest(names):
                clip = root.serialize_clip(1, 10, channels=names)
                self.assertEqual((_moving(clip, "rotate_axis"), _moving(clip, "joint_orient")), (["mid"], ["mid"]))
                self.assertEqual(_moving(clip, "rotate"), [])

    def test_a_name_no_node_has(self):
        root = _skeleton()
        cmds.currentTime(3)
        with self.assertRaisesRegex(ValueError, r"serialize_clip: channels= names 'flash', which no node recorded has"):
            root.serialize_clip(1, 10, channels=["rotate", "flash"])
        self.assertEqual(cmds.currentTime(query=True), 3.0)

    def test_channels_of_another_type(self):
        root = _skeleton()
        for channels in (None, 3, [], ["rotate", 3], ("rotate", None)):
            with self.subTest(channels=channels):
                with self.assertRaisesRegex(TypeError, r"serialize_clip: channels= takes 'driven', 'all' or a list"):
                    root.serialize_clip(1, 10, channels=channels)


# ---------------------------------------------------------------------------------------------
class TestUserAttributes(_Case):
    """A user attribute that is one number, or three, comes across frame by frame."""

    def test_the_numbers_a_clip_holds(self):
        root = _skeleton()
        cmds.addAttr("root", longName="flash", attributeType="double", keyable=True)
        cmds.addAttr("root", longName="lit", attributeType="bool", keyable=True)
        cmds.addAttr("root", longName="mode", attributeType="enum", enumName="off:low:high", keyable=True)
        cmds.addAttr("root", longName="count", attributeType="long", keyable=True)
        cmds.addAttr("root", longName="tint", attributeType="double3", keyable=True)
        for axis in "RGB":
            cmds.addAttr("root", longName=f"tint{axis}", attributeType="double", parent="tint", keyable=True)
        cmds.addAttr("root", longName="note", dataType="string")
        cmds.setAttr("root.note", "kept", type="string")
        _key("root.flash", {1: 0.0, 10: 4.5})
        _key("root.lit",   {1: 0, 5: 1})
        _key("root.mode",  {1: 0, 4: 1, 8: 2})
        _key("root.count", {1: 0, 10: 9})
        _key("root.tintG", {1: 0.0, 10: 1.0})
        clip = root.serialize_clip(1, 10)
        for name in ("flash", "lit", "mode", "count"):
            want = [float(cmds.getAttr(f"root.{name}", time=frame)) for frame in range(1, 11)]
            np.testing.assert_allclose(np.ravel(getattr(clip["root"], name)), want, atol=1e-12, err_msg=name)
        want = [cmds.getAttr("root.tint", time=frame)[0] for frame in range(1, 11)]
        np.testing.assert_allclose(np.asarray(clip["root"].tint), want, atol=1e-12)
        self.assertEqual(clip.list[0].user_defined_attributes["note"]["value"], "kept")
        self.assertEqual(float(np.ravel(clip["root"].flash)[-1]), 4.5)

    @unittest.skipIf(_clip_sample.holds_any_user_attribute(), "this cgmath's clip holds a user attribute keyable or not")
    def test_one_that_changes_and_is_not_keyable_is_keyable_in_the_clip(self):
        root = _skeleton()
        cmds.addAttr("root", longName="gain",   attributeType="double")
        cmds.addAttr("root", longName="held",   attributeType="double")
        cmds.addAttr("grp",  longName="source", attributeType="double")
        cmds.setAttr("grp.source", 70.0)
        cmds.connectAttr("grp.source", "root.held")  # driven, and it never moves
        _key("root.gain", {1: 1.0, 10: 3.0})
        with self.assertLogs(_LOG, level="WARNING") as logs:
            clip = root.serialize_clip(1, 10)
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], r"serialize_clip: 1 user attribute\(s\) change along the frames and are "
                                         r"not keyable.*keyable in the clip: root\.gain$")
        attrs = clip.list[0].user_defined_attributes
        self.assertTrue(attrs["gain"]["keyable"])
        self.assertFalse(attrs["held"]["keyable"])
        np.testing.assert_allclose(np.ravel(clip["root"].gain)[[0, -1]], [1.0, 3.0])
        self.assertEqual(attrs["held"]["value"], 70.0)
        self.assertFalse(cmds.getAttr("root.gain", keyable=True))  # the scene is not touched

    @unittest.skipUnless(_clip_sample.holds_any_user_attribute(), "this cgmath's clip holds a keyable user attribute only")
    def test_one_that_is_not_keyable_comes_across_as_it_is(self):
        root = _skeleton()
        cmds.addAttr("root", longName="gain",   attributeType="double")
        cmds.addAttr("root", longName="held",   attributeType="double")
        cmds.addAttr("grp",  longName="source", attributeType="double")
        cmds.setAttr("grp.source", 70.0)
        cmds.connectAttr("grp.source", "root.held")  # driven, and it never moves
        _key("root.gain", {1: 1.0, 10: 3.0})
        with self.assertNoLogs(_LOG, level="WARNING"):
            clip = root.serialize_clip(1, 10)
        attrs = clip.list[0].user_defined_attributes
        self.assertFalse(attrs["gain"]["keyable"])
        self.assertFalse(attrs["held"]["keyable"])
        np.testing.assert_allclose(np.ravel(clip["root"].gain)[[0, -1]], [1.0, 3.0])
        self.assertEqual(list(clip.user_channels[clip.list[0].uuid]), ["gain"])  # held is one value
        self.assertEqual(attrs["held"]["value"], 70.0)

    def test_a_user_attribute_by_name(self):
        root = _skeleton()
        cmds.addAttr("root", longName="flash", attributeType="double", keyable=True)
        _key("root.flash", {1: 0.0, 10: 4.5})
        clip = root.serialize_clip(1, 10, channels=["flash"])
        np.testing.assert_allclose(np.ravel(clip["root"].flash)[[0, -1]], [0.0, 4.5])
        self.assertEqual((_moving(clip, "rotate"), _moving(clip, "translate")), ([], []))

    def test_visibility(self):
        root = _skeleton()
        _key("grp.visibility", {1: 1, 4: 0, 8: 1})
        clip = root.serialize_clip(1, 10)
        want = [bool(cmds.getAttr("grp.visibility", time=frame)) for frame in range(1, 11)]
        self.assertEqual(np.asarray(clip["grp"].visibility).tolist(), want)
        self.assertEqual(_moving(clip, "visibility"), ["grp"])
        self.assertEqual(sum(want), 6)


# ---------------------------------------------------------------------------------------------
class TestTheNodesKept(_Case):
    """``type=`` and ``exclude=``, on `serialize_hierarchy` and `serialize_clip` alike."""

    def build(self):
        """root > mid > tip, joints; root > grp > probe; mid > helper__mid__1, a transform with
        a joint under it; ns:extra under root."""
        root = _skeleton()
        cmds.createNode("transform", name="helper__mid__1", parent="mid")
        cmds.createNode("joint", name="under", parent="helper__mid__1")
        cmds.namespace(add="ns")
        cmds.createNode("joint", name="ns:extra", parent="root")
        return root

    def names(self, data):
        return [node.name for node in data.list]

    def test_the_default_keeps_transforms_and_joints(self):
        root = self.build()
        want = ["root", "mid", "tip", "helper__mid__1", "under", "grp", "probe", "ns:extra"]
        with self.assertNoLogs(_LOG, level="WARNING"):
            self.assertEqual(self.names(root.serialize_hierarchy()), want)
            self.assertEqual(self.names(root.serialize_clip(1, 3)), want)

    def test_type(self):
        root = self.build()
        for call in (root.serialize_hierarchy, lambda **kw: root.serialize_clip(1, 3, **kw)):
            with self.assertLogs(_LOG, level="WARNING") as logs:
                self.assertEqual(self.names(call(type="joint")), ["root", "mid", "tip", "ns:extra"])
            self.assertEqual(len(logs.output), 1)
            self.assertRegex(logs.output[0], r"left out with the node above them, which type= or exclude= leaves "
                                             r"out: 1 joint$")
            with self.assertNoLogs(_LOG, level="WARNING"):
                self.assertEqual(self.names(call(type=["joint", "transform"])), self.names(call()))
            with self.assertLogs(_LOG, level="WARNING") as logs:  # the transform under mid, a joint
                self.assertEqual(self.names(call(type="transform")), ["root", "grp", "probe"])
            self.assertRegex(logs.output[0], r": 1 transform$")

    def test_exclude(self):
        root = self.build()
        for call in (root.serialize_hierarchy, lambda **kw: root.serialize_clip(1, 3, **kw)):
            with self.assertLogs(_LOG, level="WARNING") as logs:
                got = self.names(call(exclude="*helper__*"))
            self.assertEqual(got, ["root", "mid", "tip", "grp", "probe", "ns:extra"])
            self.assertRegex(logs.output[0], r": 1 joint$")
            with self.assertNoLogs(_LOG, level="WARNING"):
                self.assertEqual(self.names(call(exclude=["grp", "probe", "ns:*", "under"])), ["root", "mid", "tip", "helper__mid__1"])
                self.assertEqual(self.names(call(type="joint", exclude=["*helper__*", "under"])), ["root", "mid", "tip", "ns:extra"])
                self.assertEqual(self.names(call(exclude="GRP")), self.names(call()))    # case sensitive
                self.assertEqual(self.names(call(exclude="extra")), self.names(call()))  # the namespace is part of the name

    def test_the_node_itself_is_kept(self):
        root = self.build()
        with self.assertNoLogs(_LOG, level="WARNING"):
            self.assertEqual(self.names(Node("grp").serialize_hierarchy(type="joint")), ["grp"])
            self.assertEqual(self.names(Node("grp").serialize_clip(1, 3, exclude="g*")), ["grp", "probe"])
            self.assertEqual(self.names(Node("helper__mid__1").serialize_hierarchy(type="joint", exclude="hel*")), ["helper__mid__1", "under"])
        self.assertEqual(self.names(root.serialize_hierarchy(exclude="root")), self.names(root.serialize_hierarchy()))

    def test_a_node_left_out_is_not_read(self):
        root = self.build()
        _key("helper__mid__1.translateX", {1: 0.0, 10: 5.0})
        with _stepping(), mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
            root.serialize_clip(1, 10, type="joint", exclude="*helper__*")
        names = [plug.name() for plug in stepped.call_args.args[0].threes]
        self.assertEqual(sorted(names), ["mid.rotate", "root.translate"])

    def test_what_no_data_describes_is_still_skipped(self):
        root = self.build()
        cmds.spaceLocator(name="target")
        cmds.parentConstraint("target", "grp")
        with self.assertLogs(_LOG, level="WARNING") as logs:
            root.serialize_hierarchy()
        self.assertEqual(logs.output, ["WARNING:rig.nodetypes.transform:Skipped nodes that can't be serialized: 1 parentConstraint"])
        with self.assertNoLogs(_LOG, level="WARNING"):  # left out by the caller: by type, by name
            root.serialize_hierarchy(type=["joint", "transform"])
            root.serialize_hierarchy(exclude="*parentConstraint*")
            root.serialize_clip(1, 3, type="joint", exclude=["*helper__*", "under"])

    def test_the_order_key_hierarchy_pairs_by_is_unchanged(self):
        root = self.build()
        pose = root.serialize_hierarchy()
        self.assertEqual(len(root.key_hierarchy(pose)), len(pose))

    def test_a_type_no_data_describes(self):
        root = self.build()
        for call, method in ((root.serialize_hierarchy, "serialize_hierarchy"), (root.serialize_clip, "serialize_clip")):
            for kinds in ("mesh", ["joint", "parentConstraint"], "locator"):
                with self.subTest(method=method, kinds=kinds):
                    with self.assertRaisesRegex(ValueError, rf"{method}: type= takes the node types a TransformData describes"):
                        call(type=kinds)

    def test_a_filter_of_another_type(self):
        root = self.build()
        for call, method in ((root.serialize_hierarchy, "serialize_hierarchy"), (root.serialize_clip, "serialize_clip")):
            for kinds in (3, [], ["joint", 3], Joint):
                with self.subTest(method=method, kinds=kinds):
                    with self.assertRaisesRegex(TypeError, rf"{method}: type= takes a node type or a list of them"):
                        call(type=kinds)
            for exclude in (3, ["a", 3], Joint):
                with self.subTest(method=method, exclude=exclude):
                    with self.assertRaisesRegex(TypeError, rf"{method}: exclude= takes a name pattern or a list of them"):
                        call(exclude=exclude)

    def test_bindpose_takes_the_filter_too(self):
        root = self.build()
        cmds.polyCube(name="box")
        cmds.skinCluster("root", "mid", "tip", "box", toSelectedBones=True)
        cmds.setAttr("mid.rotateZ", lock=False)
        pose = root.serialize_hierarchy(True, type="joint", exclude="*helper__*")
        self.assertEqual(self.names(pose), ["root", "mid", "tip", "ns:extra"])
        self.assertIsInstance(pose, HierarchyData)


# ---------------------------------------------------------------------------------------------
class TestTheSceneIsLeftAsItWas(_Case):
    """The timeline is stepped and put back; the selection and the undo queue are not touched."""

    def test_time_selection_and_undo_queue(self):
        root = _skeleton()
        cmds.currentTime(6.5)
        cmds.select("mid", "grp")
        cmds.setAttr("probe.translateX", 2.0)
        self.undo_on()
        cmds.setAttr("probe.translateX", 3.0)  # the last entry of the undo queue
        before = (cmds.undoInfo(query=True, undoName=True), cmds.undoInfo(query=True, redoName=True))
        root.serialize_clip(1, 10, channels="all")
        self.assertEqual((cmds.undoInfo(query=True, undoName=True), cmds.undoInfo(query=True, redoName=True)), before)
        cmds.undo()
        self.assertEqual(cmds.getAttr("probe.translateX"), 2.0)
        self.assertEqual(cmds.currentTime(query=True),     6.5)
        self.assertEqual(cmds.ls(selection=True),          ["mid", "grp"])

    def test_the_time_is_put_back_when_a_read_fails(self):
        root = _skeleton()
        cmds.currentTime(6)
        with _stepping(), mock.patch.object(_clip_sample, "_stepped", side_effect=RuntimeError("no read")):
            with self.assertRaisesRegex(RuntimeError, "no read"):
                root.serialize_clip(1, 10)
        self.assertEqual(cmds.currentTime(query=True), 6.0)
        if not _CURVES:  # an older cgmath: the curves are not read
            return
        with mock.patch.object(_clip_sample, "_curve_read", side_effect=RuntimeError("no curve")):
            with self.assertRaisesRegex(RuntimeError, "no curve"):
                root.serialize_clip(1, 10)
        self.assertEqual(cmds.currentTime(query=True), 6.0)

    def test_nothing_is_read_before_the_arguments_are_checked(self):
        root = _skeleton()
        cmds.currentTime(6)
        with mock.patch.object(_clip_sample, "record") as record:
            for keywords in ({"verify_evaluation": 1}, {"verify_evaluation": None}, {"verify_evaluation": "yes"}):
                with self.subTest(**keywords):
                    with self.assertRaisesRegex(TypeError, r"serialize_clip: verify_evaluation= takes a bool"):
                        root.serialize_clip(1, 10, **keywords)
        record.assert_not_called()

    def test_the_viewports_are_suspended_where_there_are_some(self):
        root  = _skeleton()
        about = cmds.about

        def not_batch(*args, **keywords):
            return False if keywords.get("batch") else about(*args, **keywords)

        for label, failure in (("read", None), ("a read that fails", RuntimeError("no read"))):
            with self.subTest(label):
                with mock.patch.object(cmds, "about", side_effect=not_batch), mock.patch.object(cmds, "refresh") as refresh:
                    if failure is None:
                        root.serialize_clip(1, 3)
                    else:
                        with _stepping(), mock.patch.object(_clip_sample, "_stepped", side_effect=failure):
                            with self.assertRaises(RuntimeError):
                                root.serialize_clip(1, 3)
                self.assertEqual(refresh.call_args_list, [mock.call(suspend=True), mock.call(suspend=False)])
        with mock.patch.object(cmds, "refresh") as refresh:  # mayapy and maya -batch draw nothing
            if cmds.about(batch=True):
                root.serialize_clip(1, 3)
                refresh.assert_not_called()


# ---------------------------------------------------------------------------------------------
class TestTheEvaluationManager(_Case):
    """With the evaluation manager on, a stepped read is what the clip holds; with
    ``verify_evaluation=True`` it is checked against a time context first. The timeline is
    stepped in every test here (`_stepping`): a hierarchy read off its own curves evaluates
    nothing, and is `TestCurves`'s."""

    def setUp(self):
        super().setUp()
        mode = cmds.evaluationManager(query=True, mode=True)[0]
        self.addCleanup(cmds.evaluationManager, mode=mode)
        stepping = _stepping()
        stepping.start()
        self.addCleanup(stepping.stop)

    def test_parallel_gives_what_dg_gives(self):
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        cmds.currentTime(5)
        cmds.evaluationManager(mode="parallel")
        for keywords in ({}, {"verify_evaluation": False}, {"verify_evaluation": True}):
            with self.subTest(**keywords):
                with self.assertNoLogs(_LOG, level="WARNING"):
                    got = root.serialize_clip(1, 10, **keywords)
                for channel in _CHANNELS:
                    np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9)
                self.assertEqual(cmds.currentTime(query=True), 5.0)

    def test_right_after_the_mode_is_switched_on(self):
        """The first time change after a change of mode evaluates nothing (measured): the
        throwaway change takes it, with nothing verified too."""
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        for mode in ("parallel", "serial"):
            with self.subTest(mode):
                cmds.evaluationManager(mode="off")
                cmds.currentTime(7)
                cmds.evaluationManager(mode=mode)
                got = root.serialize_clip(1, 10)
                for channel in _CHANNELS:
                    np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9)

    def test_off_checks_nothing(self):
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        with mock.patch.object(_clip_sample, "_suspects") as suspects:
            root.serialize_clip(1, 10, verify_evaluation=True)
        suspects.assert_not_called()

    def lagging(self, seen=None):
        """A `_stepped` whose read of ``mid.rotate`` is one frame behind while the evaluation
        manager is on, as measured under serial evaluation; `seen` takes the mode of each call."""
        real = _clip_sample._stepped

        def stepped(plan, times, unit):
            threes, ones, moved = real(plan, times, unit)
            mode = cmds.evaluationManager(query=True, mode=True)[0]
            if seen is not None:
                seen.append(mode)
            if mode != "off":
                column             = [plug.name() for plug in plan.threes].index("mid.rotate")
                threes[1:, column] = threes[:-1, column].copy()
            return threes, ones, moved

        return mock.patch.object(_clip_sample, "_stepped", side_effect=stepped)

    def test_a_channel_that_lags_has_the_frames_read_with_the_manager_off(self):
        """A stepped read that is one frame behind on one channel is found where the channel
        moves: every frame is read once more with the manager off, the mode put back, and the
        channel named."""
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        for mode in ("parallel", "serial"):
            with self.subTest(mode):
                cmds.evaluationManager(mode=mode)
                cmds.currentTime(5)
                seen = []
                with self.lagging(seen):
                    with self.assertLogs(_LOG, level="WARNING") as logs:
                        got = root.serialize_clip(1, 10, verify_evaluation=True)
                self.assertEqual(seen, [mode, "off"])
                self.assertEqual(len(logs.output), 1)
                self.assertRegex(logs.output[0], rf"serialize_clip: under {mode} evaluation 1 channel\(s\) read off the "
                                                 r"timeline were not what a time context gives \(mid\.rotate\)")
                self.assertRegex(logs.output[0], r"read once more with the evaluation manager off")
                for channel in _CHANNELS:
                    np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9)
                self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], mode)
                self.assertEqual(cmds.currentTime(query=True), 5.0)

    def test_the_scene_is_right_once_the_mode_is_back(self):
        """The mode's graph is built again after the call: what the scene shows on the frame
        the timeline went back to is that frame's value."""
        root = _skeleton()
        cmds.evaluationManager(mode="parallel")
        cmds.currentTime(5)
        with self.lagging(), self.assertLogs(_LOG, level="WARNING"):
            root.serialize_clip(1, 10, verify_evaluation=True)
        self.assertAlmostEqual(cmds.getAttr("mid.rotateZ"), cmds.getAttr("mid.rotateZ", time=5))
        self.assertAlmostEqual(cmds.getAttr("root.translateX"), cmds.getAttr("root.translateX", time=5))

    def test_nothing_is_verified_by_default(self):
        """What the manager computes is what the clip holds, a channel that lags included."""
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        cmds.evaluationManager(mode="parallel")
        for keywords in ({}, {"verify_evaluation": False}):
            with self.subTest(**keywords):
                seen = []
                with self.lagging(seen), mock.patch.object(_clip_sample, "_suspects") as suspects:
                    with self.assertNoLogs(_LOG, level="WARNING"):
                        got = root.serialize_clip(1, 10, **keywords)
                suspects.assert_not_called()
                self.assertEqual(seen, ["parallel"])
                np.testing.assert_allclose(got["mid"].rotate[1:], want["mid"].rotate[:-1], atol=1e-9)  # what the manager gave
                self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], "parallel")

    def test_the_mode_is_put_back_when_the_second_read_fails(self):
        root = _skeleton()
        real = _clip_sample._stepped

        def failing(plan, times, unit):
            if cmds.evaluationManager(query=True, mode=True)[0] == "off":
                raise RuntimeError("no read")
            threes, ones, moved = real(plan, times, unit)
            threes[1:] = threes[:-1].copy()
            return threes, ones, moved

        cmds.evaluationManager(mode="parallel")
        cmds.currentTime(6)
        with mock.patch.object(_clip_sample, "_stepped", side_effect=failing):
            with self.assertRaisesRegex(RuntimeError, "no read"):
                root.serialize_clip(1, 10, verify_evaluation=True)
        self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], "parallel")
        self.assertEqual(cmds.currentTime(query=True), 6.0)

    def test_a_change_of_mode_is_no_undo_entry(self):
        root = _skeleton()
        cmds.setAttr("probe.translateX", 2.0)
        cmds.evaluationManager(mode="parallel")
        self.undo_on()
        cmds.setAttr("probe.translateX", 3.0)  # the last entry of the undo queue
        before = (cmds.undoInfo(query=True, undoName=True), cmds.undoInfo(query=True, redoName=True))
        with self.lagging(), self.assertLogs(_LOG, level="WARNING"):
            root.serialize_clip(1, 10, verify_evaluation=True)
        self.assertEqual((cmds.undoInfo(query=True, undoName=True), cmds.undoInfo(query=True, redoName=True)), before)
        cmds.undo()
        self.assertEqual(cmds.getAttr("probe.translateX"), 2.0)
        self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], "parallel")

    def test_a_simulation_is_recorded_as_dg_records_it(self):
        """Under the manager a rigid body's stepped values are the simulation's, as DG's are. It
        has no value at a time context: verified, its channel fails the check, and the frames
        read with the manager off are the simulation's too."""
        cmds.select(clear=True)
        cmds.joint(name="root")
        cmds.joint(name="bob")
        cmds.polyCube(name="brick")
        cmds.setAttr("brick.translateY", 20)
        cmds.rigidBody("brick", active=True, mass=1)
        field = cmds.gravity(position=(0, 0, 0), magnitude=9.8, directionX=0, directionY=-1, directionZ=0)[0]
        cmds.connectDynamic("brick", fields=field)
        cmds.pointConstraint("brick", "bob")
        cmds.playbackOptions(minTime=1, maxTime=20)
        cmds.currentTime(1)
        root = Node("root")
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 20, type="joint")["bob"].translate
        self.assertLess(want[-1, 1], want[0, 1] - 1.0)  # it falls
        cmds.evaluationManager(mode="parallel")
        with self.assertLogs(_LOG, level="WARNING") as logs:
            got = root.serialize_clip(1, 20, type="joint", verify_evaluation=True)["bob"].translate
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], r"1 channel\(s\) read off the timeline were not what a time context gives \(bob\.translate\)")
        np.testing.assert_allclose(got, want, atol=1e-6)
        self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], "parallel")
        with self.assertNoLogs(_LOG, level="WARNING"):  # by default: the manager's own values are the simulation's too
            got = root.serialize_clip(1, 20, type="joint")["bob"].translate
        np.testing.assert_allclose(got, want, atol=1e-6)

    def test_a_stale_first_frame_is_stepped_again(self):
        """The first time change after the evaluation graph is invalidated evaluates nothing
        (measured): a first frame that fails the check has the frames read once more."""
        root  = _skeleton()
        real  = _clip_sample._stepped
        calls = []

        def stale_once(plan, times, unit):
            threes, ones, moved = real(plan, times, unit)
            calls.append(len(times))
            if len(calls) == 1:
                threes[0] = threes[-1]
            return threes, ones, moved

        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        cmds.evaluationManager(mode="parallel")
        with mock.patch.object(_clip_sample, "_stepped", side_effect=stale_once):
            with self.assertNoLogs(_LOG, level="WARNING"):
                got = root.serialize_clip(1, 10, verify_evaluation=True)
        self.assertEqual(calls, [10, 10])
        self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], "parallel")
        for channel in _CHANNELS:
            np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9)

    def test_the_rows_checked(self):
        """The first row, then the rows that between them see the most channels move."""
        threes        = np.zeros((6, 3, 3))
        threes[3:, 0] = 1.0  # channel 0 moves at row 3
        threes[3:, 1] = 2.0  # channel 1 too
        threes[5:, 2] = 3.0  # channel 2 at row 5
        ones          = np.zeros((6, 0))
        none          = np.zeros((6, 0, 4, 4))
        self.assertEqual(_clip_sample._checked_rows(threes, ones, none), [0, 3, 5])
        self.assertEqual(_clip_sample._checked_rows(np.zeros((6, 3, 3)), ones, none), [0, 3])
        self.assertEqual(_clip_sample._checked_rows(np.zeros((1, 3, 3)), np.zeros((1, 0)), np.zeros((1, 0, 4, 4))), [0])
        many = np.zeros((9, 8, 3))
        for column in range(8):
            many[column + 1:, column] = 1.0
        self.assertEqual(len(_clip_sample._checked_rows(many, np.zeros((9, 0)), np.zeros((9, 0, 4, 4)))), 1 + _clip_sample._CHECKED)
        moved        = np.zeros((6, 1, 4, 4))
        moved[2:, 0] = np.eye(4)  # an offset that moves at row 2, and nothing else
        self.assertEqual(_clip_sample._checked_rows(np.zeros((6, 3, 3)), ones, moved), [0, 2])


# ---------------------------------------------------------------------------------------------
class TestTheEvaluationKeyword(_Case):
    """``evaluation="parallel"`` or ``"dg"``: the frames read off the timeline are read in that
    mode, set for them and put back after, whatever happens. Nothing is set when the session
    is in that mode already, or when no frame is stepped; None, the default, sets nothing. The
    timeline is stepped in every test here (`_stepping`) but the one that says otherwise."""

    def setUp(self):
        super().setUp()
        mode = cmds.evaluationManager(query=True, mode=True)[0]
        self.addCleanup(cmds.evaluationManager, mode=mode)
        self.stepping = _stepping()
        self.stepping.start()
        self.addCleanup(self.stepping.stop)

    def stepped(self, seen, lag=False):
        """`_stepped`, the mode of each call in `seen`; with `lag`, its read of ``mid.rotate``
        one frame behind while the evaluation manager is on, as measured under serial
        evaluation."""
        real = _clip_sample._stepped

        def stepped(plan, times, unit):
            threes, ones, moved = real(plan, times, unit)
            mode = cmds.evaluationManager(query=True, mode=True)[0]
            seen.append(mode)
            if lag and mode != "off":
                column             = [plug.name() for plug in plan.threes].index("mid.rotate")
                threes[1:, column] = threes[:-1, column].copy()
            return threes, ones, moved

        return mock.patch.object(_clip_sample, "_stepped", side_effect=stepped)

    def watched(self):
        """``(made, patch)``: while `patch` is on, `made` takes the mode of every
        ``evaluationManager`` call that sets one."""
        made = []
        real = cmds.evaluationManager

        def evaluation_manager(*args, **keywords):
            if not keywords.get("query") and "mode" in keywords:
                made.append(keywords["mode"])
            return real(*args, **keywords)

        return made, mock.patch.object(cmds, "evaluationManager", side_effect=evaluation_manager)

    def assert_dg(self, got, want):
        for channel in _CHANNELS:
            np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9, err_msg=channel)

    def test_what_is_no_evaluation(self):
        root  = _skeleton()
        words = r"serialize_clip: evaluation= takes None \(the session's mode\), 'dg' or 'parallel', not "
        with mock.patch.object(_clip_sample, "record") as record:
            for error, values in ((TypeError, (1, True, ["parallel"])), (ValueError, ("serial", "off", "DG", ""))):
                for value in values:
                    with self.subTest(value=value):
                        with self.assertRaisesRegex(error, words):
                            root.serialize_clip(1, 10, evaluation=value)
        record.assert_not_called()

    def test_the_default_sets_no_mode(self):
        root = _skeleton()
        for mode in ("off", "parallel", "serial"):
            with self.subTest(mode):
                cmds.evaluationManager(mode=mode)
                made, watched = self.watched()
                with watched:
                    root.serialize_clip(1, 10)
                    root.serialize_clip(1, 10, evaluation=None, verify_evaluation=True)
                self.assertEqual(made, [])

    def test_parallel_from_dg_or_serial(self):
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        for mode in ("off", "serial"):
            with self.subTest(mode):
                cmds.evaluationManager(mode=mode)
                cmds.currentTime(5)
                seen = []
                made, watched = self.watched()
                with watched, self.stepped(seen), self.assertNoLogs(_LOG, level="WARNING"):
                    got = root.serialize_clip(1, 10, evaluation="parallel")
                self.assertEqual(seen, ["parallel"])
                self.assertEqual(made, ["parallel", mode])
                self.assert_dg(got, want)
                self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], mode)
                self.assertEqual(cmds.currentTime(query=True), 5.0)

    def test_dg_from_parallel_or_serial(self):
        """Read with the manager off: a channel the manager would lag on is the frame's value."""
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        for mode in ("parallel", "serial"):
            with self.subTest(mode):
                cmds.evaluationManager(mode=mode)
                cmds.currentTime(5)
                seen = []
                made, watched = self.watched()
                with watched, self.stepped(seen, lag=True), self.assertNoLogs(_LOG, level="WARNING"):
                    got = root.serialize_clip(1, 10, evaluation="dg")
                self.assertEqual(seen, ["off"])
                self.assertEqual(made, ["off", mode])
                self.assert_dg(got, want)
                self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], mode)
                self.assertEqual(cmds.currentTime(query=True), 5.0)

    def test_the_session_s_own_mode_sets_nothing(self):
        root = _skeleton()
        for mode, asked in (("off", "dg"), ("parallel", "parallel")):
            with self.subTest(asked):
                cmds.evaluationManager(mode=mode)
                seen = []
                made, watched = self.watched()
                with watched, self.stepped(seen):
                    root.serialize_clip(1, 10, evaluation=asked)
                self.assertEqual(made, [])
                self.assertEqual(seen, [mode])

    def test_the_time_changes(self):
        """Every time change, and the mode it is made in: the first frame, for what is read
        once; the mode asked for, and one change thrown away; the frames; the session's mode
        back, one more change thrown away, and the frame the timeline was on."""
        root = _skeleton()
        real = _clip_sample.OpenMayaAnim.MAnimControl
        unit = OpenMaya.MTime.uiUnit()
        for mode, asked, want in (
            ("off", "parallel", [(1, "off"), (0, "parallel"), *[(f, "parallel") for f in range(1, 11)],
                                 (11, "off"), (5, "off")]),
            ("parallel", "dg", [(0, "parallel"), (1, "parallel"), (0, "off"), *[(f, "off") for f in range(1, 11)],
                                (11, "parallel"), (5, "parallel")]),
        ):
            with self.subTest(asked):
                cmds.evaluationManager(mode=mode)
                cmds.currentTime(5)
                changes = []

                class Control:
                    currentTime = staticmethod(real.currentTime)

                    @staticmethod
                    def setCurrentTime(time):
                        changes.append((time.asUnits(unit), cmds.evaluationManager(query=True, mode=True)[0]))
                        real.setCurrentTime(time)

                with mock.patch.object(_clip_sample.OpenMayaAnim, "MAnimControl", Control):
                    root.serialize_clip(1, 10, evaluation=asked)
                self.assertEqual(changes, want)

    def test_nothing_stepped_sets_no_mode(self):
        """A hierarchy read off its own curves, or one with nothing driven, steps no frame."""
        self.stepping.stop()
        for label in ("off its curves", "nothing driven"):
            with self.subTest(label):
                self.new_scene()
                root = _skeleton()
                if label == "nothing driven":
                    cmds.cutKey("root", "mid")
                elif not _CURVES:  # an older cgmath: the curves are not read
                    continue
                cmds.evaluationManager(mode="off")
                made, watched = self.watched()
                with watched, mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
                    root.serialize_clip(1, 10, evaluation="parallel")
                stepped.assert_not_called()
                self.assertEqual(made, [])

    def test_with_verify_evaluation(self):
        """The check follows the mode the frames are read in: under parallel, a channel that
        lags is read once more with the manager off, then the session's mode is put back; with
        the manager off nothing is checked."""
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        cmds.currentTime(5)
        seen = []
        made, watched = self.watched()
        with watched, self.stepped(seen, lag=True), self.assertLogs(_LOG, level="WARNING") as logs:
            got = root.serialize_clip(1, 10, evaluation="parallel", verify_evaluation=True)
        self.assertEqual(seen, ["parallel", "off"])
        self.assertEqual(made, ["parallel", "off", "parallel", "off"])
        self.assertRegex(logs.output[0], r"serialize_clip: under parallel evaluation 1 channel\(s\) read off the "
                                         r"timeline were not what a time context gives \(mid\.rotate\)")
        self.assertEqual(len(logs.output), 1)
        self.assert_dg(got, want)
        self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], "off")
        self.assertEqual(cmds.currentTime(query=True), 5.0)
        cmds.evaluationManager(mode="parallel")
        with mock.patch.object(_clip_sample, "_suspects") as suspects:
            got = root.serialize_clip(1, 10, evaluation="dg", verify_evaluation=True)
        suspects.assert_not_called()
        self.assert_dg(got, want)
        self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], "parallel")

    def test_the_mode_time_and_refresh_are_put_back_when_a_read_fails(self):
        root  = _skeleton()
        about = cmds.about
        real  = _clip_sample._stepped

        def not_batch(*args, **keywords):
            return False if keywords.get("batch") else about(*args, **keywords)

        def failing_unmanaged(plan, times, unit):  # lags under the manager, fails with it off
            if cmds.evaluationManager(query=True, mode=True)[0] == "off":
                raise RuntimeError("no read")
            threes, ones, moved = real(plan, times, unit)
            threes[1:] = threes[:-1].copy()
            return threes, ones, moved

        for mode, asked in (("off", "parallel"), ("parallel", "dg"), ("serial", "parallel")):
            for label, name, failure, keywords in (
                ("the frames", "_stepped", RuntimeError("no read"), {}),
                ("the check", "_suspects", RuntimeError("no read"), {"verify_evaluation": True}),
                ("the frames read with the manager off", "_stepped", failing_unmanaged, {"verify_evaluation": True}),
            ):
                if asked == "dg" and keywords:  # with the manager off nothing is checked
                    continue
                with self.subTest(mode=mode, failing=label):
                    cmds.evaluationManager(mode=mode)
                    cmds.currentTime(6)
                    failing = mock.patch.object(_clip_sample, name, side_effect=failure)
                    drawn   = mock.patch.object(cmds, "about", side_effect=not_batch)
                    with drawn, mock.patch.object(cmds, "refresh") as refresh, failing:
                        with self.assertRaisesRegex(RuntimeError, "no read"):
                            root.serialize_clip(1, 10, evaluation=asked, **keywords)
                    self.assertEqual(refresh.call_args_list, [mock.call(suspend=True), mock.call(suspend=False)])
                    self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], mode)
                    self.assertEqual(cmds.currentTime(query=True), 6.0)
                    self.assertAlmostEqual(cmds.getAttr("mid.rotateZ"), cmds.getAttr("mid.rotateZ", time=6))

    def test_the_scene_is_right_once_the_mode_is_back(self):
        """On the frame the timeline went back to, the last one read too, the scene shows that
        frame's value."""
        root = _skeleton()
        for mode, asked in (("parallel", "dg"), ("off", "parallel")):
            for frame in (5, 10):
                with self.subTest(asked=asked, frame=frame):
                    cmds.evaluationManager(mode=mode)
                    cmds.currentTime(frame)
                    root.serialize_clip(1, 10, evaluation=asked)
                    self.assertAlmostEqual(cmds.getAttr("mid.rotateZ"), cmds.getAttr("mid.rotateZ", time=frame))
                    self.assertAlmostEqual(cmds.getAttr("root.translateX"), cmds.getAttr("root.translateX", time=frame))

    def test_a_change_of_mode_is_no_undo_entry(self):
        root = _skeleton()
        cmds.setAttr("probe.translateX", 2.0)
        self.undo_on()
        for mode, asked in (("off", "parallel"), ("parallel", "dg")):
            with self.subTest(asked):
                cmds.evaluationManager(mode=mode)
                cmds.setAttr("probe.translateX", 3.0)  # the last entry of the undo queue
                before = (cmds.undoInfo(query=True, undoName=True), cmds.undoInfo(query=True, redoName=True))
                root.serialize_clip(1, 10, evaluation=asked)
                after = (cmds.undoInfo(query=True, undoName=True), cmds.undoInfo(query=True, redoName=True))
                self.assertEqual(after, before)
                cmds.undo()
                self.assertEqual(cmds.getAttr("probe.translateX"), 2.0)
                self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], mode)


# ---------------------------------------------------------------------------------------------
class TestOffsets(_Case):
    """A node moved by its offsetParentMatrix: the offset is in its scale, rotate and translate,
    so the clip places the node where Maya has it, and holds no offset."""

    def setUp(self):
        super().setUp()
        mode = cmds.evaluationManager(query=True, mode=True)[0]
        self.addCleanup(cmds.evaluationManager, mode=mode)

    def test_a_driven_offset_is_in_the_channels(self):
        names = _offset_chain()
        want  = _worlds(names)
        held  = (cmds.getAttr("mid.translate"), cmds.getAttr("mid.rotate", time=10), cmds.getAttr("mid.offsetParentMatrix", time=10))
        for mode in ("off", "parallel"):
            with self.subTest(mode):
                cmds.evaluationManager(mode=mode)
                with self.assertNoLogs(_LOG, level="WARNING"):
                    clip = Node("root").serialize_clip(1, 10)
                self.assertEqual([node.name for node in clip.list], ["root", "mid", "tip", "end", "box"])
                np.testing.assert_allclose(np.asarray(clip.world_matrix), want, atol=1e-9)
                self.assert_frames(clip, Node("root"))
        # nothing of the scene is edited: the node's own channels and its offset are as they were
        self.assertEqual((cmds.getAttr("mid.translate"), cmds.getAttr("mid.rotate", time=10), cmds.getAttr("mid.offsetParentMatrix", time=10)), held)
        self.assertTrue(cmds.isConnected("offset.outputMatrix", "mid.offsetParentMatrix"))

    def test_an_offset_that_is_set_stays_one_static_value(self):
        names = _offset_chain()
        clip  = Node("root").serialize_clip(1, 10)
        for channel in ("scale", "rotate", "translate"):
            self.assertNotIn("box", _moving(clip, channel))
        want = np.array(cmds.getAttr("box.dagLocalMatrix")).reshape(4, 4)
        np.testing.assert_allclose(np.asarray(clip.at(4)["box"].matrix), want, atol=1e-9)
        self.assertEqual(_moving(clip, "translate"), ["mid"])  # the offset moves it, its translate has no key

    def test_a_node_with_no_offset_reads_as_before(self):
        root = _skeleton()
        want = root.serialize_clip(1, 10)
        cmds.createNode("composeMatrix", name="still")
        cmds.connectAttr("still.outputMatrix", "mid.offsetParentMatrix")  # driven, and identity on every frame
        got = root.serialize_clip(1, 10)
        for channel in _CHANNELS:
            np.testing.assert_array_equal(getattr(got, channel), getattr(want, channel))

    def test_an_offset_that_scales_reaches_the_compensating_joints_under_it(self):
        """Maya's segment scale compensate takes out the parent's scale channel, never its
        offset's: the joints under a node an offset scales take that scale themselves."""
        names = _offset_chain(scale=(2.0, 2.0, 2.0))
        with self.assertNoLogs(_LOG, level="WARNING"):
            clip = Node("root").serialize_clip(1, 10)
        np.testing.assert_allclose(np.asarray(clip.world_matrix), _worlds(names), atol=1e-9)
        np.testing.assert_allclose(clip["mid"].scale, np.full((10, 3), 2.0), atol=1e-9)
        self.assert_frames(clip, Node("root"))

    def test_a_joint_an_offset_would_shear_is_named(self):
        _offset_chain(scale=(1.0, 2.0, 1.0))
        with self.assertLogs(_LOG, level="WARNING") as logs:
            Node("root").serialize_clip(1, 10)
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], r"serialize_clip: 2 node\(s\) cannot hold the transform an offsetParentMatrix "
                                         r"gives them, their own or one above them \(mid, tip\)")

    def test_a_transform_takes_the_shear(self):
        names = _offset_chain(scale=(1.0, 2.0, 1.0), kind="transform")
        want  = _worlds(names)
        with self.assertNoLogs(_LOG, level="WARNING"):
            clip = Node("root").serialize_clip(1, 10)
        np.testing.assert_allclose(np.asarray(clip.world_matrix), want, atol=1e-9)
        self.assertTrue(np.abs(np.asarray(clip.shear)).max() > 0.1)

    def test_built_back_it_holds_no_offset(self):
        for scale, kind in (((1.0, 1.0, 1.0), "joint"), ((2.0, 2.0, 2.0), "joint"), ((1.0, 2.0, 1.0), "transform")):
            with self.subTest(scale=scale, kind=kind):
                self.new_scene()
                names = _offset_chain(scale, kind)
                want  = _worlds(names)
                clip  = Node("root").serialize_clip(1, 10)
                self.new_scene()
                made = Transform.create_hierarchy(clip)
                np.testing.assert_allclose(_worlds([Transform.get_long_name(node) for node in made]), want, atol=1e-9)
                for node in made:
                    np.testing.assert_array_equal(np.array(cmds.getAttr(f"{node}.offsetParentMatrix")).reshape(4, 4), np.eye(4))

    def test_the_offset_is_read_whatever_channels_says(self):
        names = _offset_chain()
        cmds.cutKey("mid", attribute="rotateX", clear=True)  # the offset alone moves mid
        cmds.setAttr("mid.rotateX", 0.0)
        clip = Node("root").serialize_clip(1, 10, channels=["visibility"])
        self.assertEqual(_moving(clip, "translate"), ["mid"])
        np.testing.assert_allclose(np.asarray(clip.world_matrix)[:, 1], _worlds(names[1:2])[:, 0], atol=1e-9)

    def test_the_check_reads_the_offset(self):
        """An offset that lags a frame behind under the manager fails the check as a channel does."""
        names = _offset_chain()
        want  = _worlds(names)
        real  = _clip_sample._stepped

        def lagging(plan, times, unit):
            threes, ones, moved = real(plan, times, unit)
            if cmds.evaluationManager(query=True, mode=True)[0] != "off":
                moved[1:] = moved[:-1].copy()
            return threes, ones, moved

        cmds.evaluationManager(mode="parallel")
        with mock.patch.object(_clip_sample, "_stepped", side_effect=lagging):
            with self.assertLogs(_LOG, level="WARNING") as logs:
                clip = Node("root").serialize_clip(1, 10, verify_evaluation=True)
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], r"1 channel\(s\) read off the timeline were not what a time context gives "
                                         r"\(mid\.offsetParentMatrix\)")
        np.testing.assert_allclose(np.asarray(clip.world_matrix), want, atol=1e-9)

    def test_keyed_back_onto_nodes_that_hold_their_offset_is_one_warning(self):
        """`key_hierarchy` leaves an offset as it is: on the nodes the clip was read off, it
        counts twice, and the warning names them."""
        _offset_chain()
        clip = Node("root").serialize_clip(1, 10)
        with self.assertLogs(_LOG, level="WARNING") as logs:
            Node("root").key_hierarchy(clip)
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], r"Joint\.key_hierarchy: 2 node\(s\) keyed hold an offsetParentMatrix \(mid, box\)")
        self.assertTrue(cmds.isConnected("offset.outputMatrix", "mid.offsetParentMatrix"))


# ---------------------------------------------------------------------------------------------
def _keyed_rig():
    """root > hip > knee, joints, and prop, a transform under the hip with a user attribute of
    each kind: curves of every tangent Maya names, a weighted one with handles of its own, a
    cycle, a curve keyed on every frame, a visibility. ``{(node, attribute): curve}``."""
    cmds.select(clear=True)
    cmds.joint(name="root", position=(0, 0, 0))
    cmds.joint(name="hip",  position=(0, 4, 0))
    cmds.joint(name="knee", position=(0, 8, 0))
    cmds.createNode("transform", name="prop", parent="hip")
    cmds.addAttr("prop", longName="stretch", attributeType="double", keyable=True)
    cmds.addAttr("prop", longName="count",   attributeType="long",   keyable=True)
    cmds.addAttr("prop", longName="lit",     attributeType="bool",   keyable=True)
    cmds.addAttr("prop", longName="mode", attributeType="enum", enumName="a:b=4:c", keyable=True)
    cmds.addAttr("prop", longName="aim", attributeType="double3", keyable=True)
    for axis in "XYZ":
        cmds.addAttr("prop", longName=f"aim{axis}", attributeType="double", parent="aim", keyable=True)
    tangents = ("auto", "spline", "clamped", "plateau", "linear", "flat", "fast", "slow")
    values   = np.random.default_rng(7).normal(scale=30.0, size=(8, 4))
    for at, (node, attr) in enumerate((
        ("root", "rotateX"), ("root", "rotateY"), ("root", "translateY"), ("hip", "rotateZ"),
        ("hip", "translateX"), ("knee", "rotateX"), ("knee", "rotateY"), ("knee", "rotateZ"),
    )):
        _key(f"{node}.{attr}", dict(zip((1, 9 + at, 22, 40), values[at].tolist())))
        cmds.keyTangent(node, attribute=attr, inTangentType=tangents[at], outTangentType=tangents[at])
    _key("hip.scaleX", {1: 1.0, 10: 2.0, 25: 1.5, 40: 3.0})
    cmds.keyTangent("hip", attribute="scaleX", time=(10, 10), outTangentType="step")
    cmds.keyTangent(
        "hip", attribute="scaleX", time=(25, 25), inTangentType="fixed", outTangentType="fixed", inAngle=20, outAngle=-35
    )
    _key("hip.translateZ", {6: 0.0, 20: 2.0, 34: 0.0})
    cmds.setInfinity("hip", attribute="translateZ", preInfinite="oscillate", postInfinite="cycle")
    _key("knee.translateZ", {1: 0.0, 20: 3.0, 40: 1.0})
    cmds.keyTangent("knee", attribute="translateZ", edit=True, weightedTangents=True)
    cmds.keyTangent("knee", attribute="translateZ", weightLock=False, lock=False)
    cmds.keyTangent("knee", attribute="translateZ", time=(20, 20), inAngle=15, inWeight=9, outAngle=-10, outWeight=4)
    for frame in range(1, 41):
        cmds.setKeyframe("knee", attribute="scaleY", time=frame, value=1.0 + 0.01 * frame)
    _key("prop.visibility", {1: 1, 15: 0, 30: 1})
    _key("prop.stretch",    {1: 1.0, 20: 2.5, 40: 0.5})
    _key("prop.count",      {1: 2, 20: 7, 40: 3})
    _key("prop.lit",        {1: 1, 10: 0, 20: 1, 30: 0})
    _key("prop.mode",       {1: 4, 12: 0, 28: 5})
    _key("prop.aimY",       {1: 0.0, 18: 3.0, 40: -1.0})
    cmds.select(clear=True)
    return {
        (node, attr): cmds.listConnections(f"{node}.{attr}", source=True, destination=False, type="animCurve")[0]
        for node, attr in (
            ("root", "rotateX"), ("root", "rotateY"), ("root", "translateY"), ("hip", "rotateZ"), ("hip", "translateX"),
            ("knee", "rotateX"), ("knee", "rotateY"), ("knee", "rotateZ"), ("hip", "scaleX"), ("hip", "translateZ"),
            ("knee", "translateZ"), ("prop", "visibility"), ("prop", "stretch"), ("prop", "count"), ("prop", "lit"),
            ("prop", "mode"), ("prop", "aimY"),
        )
    }


_CHANNEL_OF = {
    "rotateX": "rotate_x", "rotateY": "rotate_y", "rotateZ": "rotate_z", "translateX": "translate_x",
    "translateY": "translate_y", "translateZ": "translate_z", "scaleX": "scale_x", "scaleY": "scale_y",
}


def _keys_of(curve):
    """What Maya holds of `curve`: its key times, values, tangent types, weighted flag and
    infinities."""
    return {
        "times":    cmds.keyframe(curve, query=True, timeChange=True),
        "values":   cmds.keyframe(curve, query=True, valueChange=True),
        "in":       cmds.keyTangent(curve, query=True, inTangentType=True),
        "out":      cmds.keyTangent(curve, query=True, outTangentType=True),
        "weighted": cmds.keyTangent(curve, query=True, weightedTangents=True)[0],
        "infinity": (cmds.getAttr(f"{curve}.preInfinity"), cmds.getAttr(f"{curve}.postInfinity")),
    }


def _played(curve, frames):
    """`curve` read on each of `frames`, its infinities with it, in the scene's units."""
    return np.array([cmds.getAttr(f"{curve}.output", time=float(frame)) for frame in frames])


@unittest.skipUnless(_CURVES, _ROWS)
class TestCurves(_Case):
    """A channel one animation curve alone drives: the curve's keys come across beside the
    rows, the rows are read off the curves where every channel is one, and the clip keys
    each curve back as it is."""

    FINE = np.arange(-20.0, 61.0, 0.25)

    def setUp(self):
        super().setUp()
        mode = cmds.evaluationManager(query=True, mode=True)[0]
        self.addCleanup(cmds.evaluationManager, mode=mode)

    def assert_same_rows(self, got, want, exact=True):
        compare = np.testing.assert_array_equal if exact else (lambda a, b, err_msg: np.testing.assert_allclose(a, b, atol=1e-9, err_msg=err_msg))
        for channel in _CHANNELS + ("visibility",):
            compare(np.asarray(getattr(got, channel), dtype=float), np.asarray(getattr(want, channel), dtype=float), err_msg=channel)
        for name in ("stretch", "count", "lit", "mode", "aim"):
            compare(np.asarray(getattr(got["prop"], name), dtype=float), np.asarray(getattr(want["prop"], name), dtype=float), err_msg=name)

    # --- read ---
    def test_the_rows_off_the_curves_are_the_stepped_rows(self):
        _keyed_rig()
        root = Node("root")
        with _stepping():
            want = root.serialize_clip(1, 40)
        cmds.currentTime(7)
        with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
            got = root.serialize_clip(1, 40)
            stepped.assert_not_called()
            half = root.serialize_clip(1, 40, step=0.5)
            stepped.assert_not_called()
        self.assert_same_rows(got, want)
        self.assertEqual(cmds.currentTime(query=True), 7.0)
        with _stepping():
            self.assert_same_rows(half, root.serialize_clip(1, 40, step=0.5))

    def test_the_evaluation_manager_changes_nothing_of_it(self):
        _keyed_rig()
        root = Node("root")
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 40)
        for mode in ("parallel", "serial"):
            with self.subTest(mode):
                cmds.evaluationManager(mode=mode)
                with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
                    with self.assertNoLogs(_LOG, level="WARNING"):
                        got = root.serialize_clip(1, 40)
                stepped.assert_not_called()
                self.assert_same_rows(got, want)

    def test_what_is_no_curve_of_its_own_steps_the_timeline(self):
        for label in ("a constraint", "a driven key", "an offset with an input", "every channel", "channels by name"):
            with self.subTest(label):
                self.new_scene()
                _keyed_rig()
                keywords = {}
                if label == "a constraint":
                    cmds.cutKey("knee", attribute=("rotateX", "rotateY", "rotateZ"))
                    cmds.orientConstraint(cmds.spaceLocator(name="target")[0], "knee")
                elif label == "a driven key":
                    cmds.cutKey("knee", attribute="rotateX")
                    cmds.setDrivenKeyframe("knee.rotateX", currentDriver="root.translateY")
                elif label == "an offset with an input":
                    _key(cmds.createNode("composeMatrix", name="lift") + ".inputTranslateY", {1: 0.0, 40: 3.0})
                    cmds.connectAttr("lift.outputMatrix", "hip.offsetParentMatrix")
                elif label == "every channel":
                    keywords = {"channels": "all"}
                else:
                    keywords = {"channels": ["rotate"]}
                with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
                    clip = Node("root").serialize_clip(1, 40, **keywords)
                stepped.assert_called_once()
                if label == "channels by name":
                    for frame in (1, 13, 40):
                        want = [cmds.getAttr(f"{name}.rotate", time=frame)[0] for name in ("root", "hip", "knee", "prop")]
                        np.testing.assert_allclose(np.asarray(clip.rotate)[frame - 1], want, atol=1e-9)
                elif label != "an offset with an input":  # the offset is in the channels: `TestOffsets`
                    self.assert_frames(clip, Node("root"), frames=(1, 13, 40))

    def test_the_scenes_time_warp_steps_the_timeline(self):
        """Under the scene's time warp the timeline plays a curve on another time than the
        frame's own, and neither the curve nor a time context says so (measured)."""
        _keyed_rig()
        warp = cmds.timeWarp(g=True, frame=[1, 40])
        cmds.timeWarp(warp, edit=True, moveFrame=(1, 22.0))
        cmds.setAttr("time1.enableTimewarp", True)
        want = []
        for frame in range(1, 41):
            cmds.currentTime(frame)
            want.append(cmds.getAttr("root.rotateX"))
        self.assertGreater(abs(want[20] - cmds.getAttr("root.rotateX", time=21)), 1e-3)  # the warp shows
        with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
            clip = Node("root").serialize_clip(1, 40)
        stepped.assert_called_once()
        np.testing.assert_allclose(np.asarray(clip["root"].rotate_x), want, atol=1e-9)
        self.assertNotIn("rotate_x", clip["root"].curves)  # the rows are not what the curve plays
        cmds.setAttr("time1.enableTimewarp", False)
        with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
            clip = Node("root").serialize_clip(1, 40)
        stepped.assert_not_called()
        self.assertIn("rotate_x", clip["root"].curves)

    def test_a_read_that_fails_its_check_steps_the_timeline(self):
        _keyed_rig()
        root = Node("root")
        with _stepping():
            want = root.serialize_clip(1, 40)
        real = _clip_sample._curve_read

        def off(plan, curves, tree, times, unit):
            threes, ones, moved = real(plan, curves, tree, times, unit)
            threes[1:] = threes[:-1].copy()  # a frame behind
            return threes, ones, moved

        with mock.patch.object(_clip_sample, "_curve_read", side_effect=off):
            with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
                got = root.serialize_clip(1, 40)
        stepped.assert_called_once()
        self.assert_same_rows(got, want)

    def test_a_rotation_maya_turns_as_a_quaternion_keeps_its_rows_alone(self):
        """Three rotate curves Maya turns as one quaternion: each still reads what its plug
        holds (measured), so the rows are Maya's, and no curve of the three says alone what
        lies between two keys."""
        made  = _keyed_rig()
        three = [made[("knee", f"rotate{axis}")] for axis in "XYZ"]
        cmds.rotationInterpolation(*three, convert="quaternionSlerp")
        root = Node("root")
        clip = root.serialize_clip(1, 40)
        self.assert_frames(clip, root, frames=(1, 5, 13, 30, 40))
        self.assertEqual(sorted(clip["knee"].curves), ["translate_z"])
        self.assertIn("rotate_x", clip["root"].curves)
        with mock.patch.object(_clip_curves, "turns_as_one", return_value=False):  # the rows say so by themselves
            self.assertEqual(sorted(root.serialize_clip(1, 40)["knee"].curves), ["translate_z"])

    def test_the_curves_come_across_beside_the_rows(self):
        made = _keyed_rig()
        for keywords in ({}, {"channels": "all"}):
            with self.subTest(**keywords):
                clip = Node("root").serialize_clip(1, 40, **keywords)
                self.assertTrue(clip.curves.valid, clip.curves.mismatches)
                for (node, attr), curve in made.items():
                    held = clip[node].curves[_CHANNEL_OF.get(attr, attr)]
                    want = _keys_of(curve)
                    np.testing.assert_allclose(held.times, want["times"], atol=1e-9, err_msg=f"{node}.{attr}")
                    np.testing.assert_allclose(held.values, np.array(want["values"]), atol=1e-9, err_msg=f"{node}.{attr}")
                    self.assertEqual(held.weighted, want["weighted"], f"{node}.{attr}")
                    # between two rows the clip reads what Maya plays there
                    np.testing.assert_allclose(
                        held.evaluate(np.arange(1.0, 40.25, 0.25)), _played(curve, np.arange(1.0, 40.25, 0.25)),
                        rtol=0, atol=1e-9 * max(1.0, np.abs(held.values).max()), err_msg=f"{node}.{attr}",
                    )
                # a curve with a key on every frame is the rows alone
                self.assertNotIn("scale_y", clip["knee"].curves)
                self.assertEqual(sum(len(held) for held in clip.curves.values()), len(made))

    def test_every_curve_goes_to_the_clip_in_one_call(self):
        made = _keyed_rig()
        root = Node("root")
        kind = type(root.serialize_clip(1, 40).curves)  # a clip's curves, whatever class cgmath gives them
        with mock.patch.object(kind, "attach", autospec=True, side_effect=kind.attach) as attach:
            clip = root.serialize_clip(1, 40)
        attach.assert_called_once()
        self.assertEqual(sum(len(held) for held in attach.call_args.args[1].values()), len(made))
        self.assertEqual(sum(len(held) for held in clip.curves.values()), len(made))

    def test_a_tangent_keeps_the_name_maya_gives_it(self):
        made = _keyed_rig()
        clip = Node("root").serialize_clip(1, 40)
        for (node, attr), name in {
            ("root", "rotateX"): "auto", ("root", "rotateY"): "spline", ("root", "translateY"): "clamped",
            ("hip", "rotateZ"): "plateau", ("hip", "translateX"): "linear", ("knee", "rotateX"): "flat",
        }.items():
            held = clip[node].curves[_CHANNEL_OF[attr]]
            self.assertEqual((set(held.in_tangents.tolist()), set(held.out_tangents.tolist())), ({name}, {name}), f"{node}.{attr}")
        # a tangent with no rule to work it out again holds the slope Maya plays
        for attr, name in (("rotateY", "fast"), ("rotateZ", "slow")):
            held = clip["knee"].curves[_CHANNEL_OF[attr]]
            self.assertEqual(set(held.out_tangents.tolist()), {name}, attr)
            self.assertEqual(set(held.tangent_kinds()[1].tolist()), {"fixed"}, attr)
        held = clip["hip"].curves["scale_x"]
        self.assertEqual(held.out_tangents.tolist()[1:3], ["step", "fixed"])
        held = clip["hip"].curves["translate_z"]
        self.assertEqual((held.pre_infinity, held.post_infinity), ("oscillate", "cycle"))
        self.assertTrue(made)

    def test_an_offset_put_into_the_channels_lifts_the_keys(self):
        _keyed_rig()
        offset        = np.eye(4)
        offset[3, :3] = (0.0, 3.0, 0.0)
        cmds.setAttr("root.offsetParentMatrix", offset.ravel().tolist(), type="matrix")
        clip = Node("root").serialize_clip(1, 40)
        held = clip["root"].curves["translate_y"]
        self.assertTrue(held.valid)
        np.testing.assert_allclose(held.values - 3.0, cmds.keyframe("root_translateY", query=True, valueChange=True), atol=1e-9)
        np.testing.assert_allclose(np.asarray(clip["root"].translate_y), held.evaluate(np.arange(1.0, 41.0)), atol=1e-6)

    def test_an_older_cgmath_holds_the_rows_alone(self):
        _keyed_rig()
        root = Node("root")
        want = root.serialize_clip(1, 40)
        with mock.patch.object(_clip_curves, "holds_curves", return_value=False):
            with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
                got = root.serialize_clip(1, 40)
            stepped.assert_called_once()
            self.assertEqual(len(got.curves), 0)
            self.assert_same_rows(got, want)
            self.new_scene()
            made = Transform.create_hierarchy(want)  # its curves are not read either: a key a row
            self.assertEqual(len(cmds.keyframe("root_rotateX", query=True, timeChange=True)), 40)
            self.assert_same_rows(made[0].serialize_clip(1, 40), want, exact=False)

    # --- keyed back ---
    def assert_curves_back(self, made, before, played, names):
        for (node, attr), was in before.items():
            curve = cmds.listConnections(f"{names[node]}.{attr}", source=True, destination=False, type="animCurve")[0]
            now   = _keys_of(curve)
            label = f"{node}.{attr}"
            np.testing.assert_allclose(now["times"], was["times"], atol=1e-9, err_msg=label)
            np.testing.assert_allclose(now["values"], was["values"], rtol=1e-9, atol=1e-9, err_msg=label)
            self.assertEqual((now["weighted"], now["infinity"]), (was["weighted"], was["infinity"]), label)
            if (node, attr) not in (("knee", "rotateY"), ("knee", "rotateZ")):  # fast, slow: back as fixed
                self.assertEqual((now["in"], now["out"]), (was["in"], was["out"]), label)
            else:
                self.assertEqual(set(now["out"]), {"fixed"}, label)
            # Maya holds a tangent in single precision: what it plays is the first scene's to that
            want = played[(node, attr)]
            near = 1e-6 * max(1.0, np.abs(want).max())
            np.testing.assert_allclose(_played(curve, self.FINE), want, rtol=0, atol=near, err_msg=label)

    def test_create_hierarchy_keys_each_curve_as_it_was(self):
        made   = _keyed_rig()
        before = {key: _keys_of(curve) for key, curve in made.items()}
        played = {key: _played(curve, self.FINE) for key, curve in made.items()}
        clip   = Node("root").serialize_clip(1, 40)
        self.new_scene()
        self.undo_on()
        with self.assertNoLogs(_LOG, level="WARNING"):
            nodes = Transform.create_hierarchy(clip)
        self.assert_curves_back(made, before, played, {str(node).rsplit("|", 1)[-1]: str(node) for node in nodes})
        self.assertEqual(len(cmds.keyframe("knee_scaleY", query=True, timeChange=True)), 40)  # rows alone: a key a row
        self.assert_same_rows(nodes[0].serialize_clip(1, 40), clip, exact=False)
        cmds.undo()                                                                           # one undo step, the fixed sides keyed again in it
        self.assertEqual(cmds.ls(type="animCurve"), [])
        self.assertFalse(cmds.objExists("root"))

    def test_key_hierarchy_keys_each_curve_as_it_was(self):
        made   = _keyed_rig()
        before = {key: _keys_of(curve) for key, curve in made.items()}
        played = {key: _played(curve, self.FINE) for key, curve in made.items()}
        clip   = Node("root").serialize_clip(1, 40)
        cmds.cutKey("root", "hip", "knee", "prop", clear=True)
        self.assertEqual(cmds.ls(type="animCurve"), [])
        Node("root").key_hierarchy(clip)
        self.assert_curves_back(made, before, played, {name: name for name in ("root", "hip", "knee", "prop")})

    def test_a_curve_the_rows_left_is_keyed_a_row(self):
        _keyed_rig()
        clip = Node("root").serialize_clip(1, 40)
        clip.at(5)["root"].rotate_x = 77.0  # a row between two keys: the rows stand, the curve steps back
        self.assertFalse(clip["root"].curves["rotate_x"].valid)
        rows = np.asarray(clip["root"].rotate_x).copy()
        self.new_scene()
        Transform.create_hierarchy(clip)
        self.assertEqual(len(cmds.keyframe("root_rotateX", query=True, timeChange=True)), 40)
        np.testing.assert_allclose([cmds.getAttr("root.rotateX", time=frame) for frame in range(1, 41)], rows, atol=1e-9)
        self.assertEqual(len(cmds.keyframe("root_rotateY", query=True, timeChange=True)), 4)  # the others: their curves

    def test_a_key_written_on_its_row_is_keyed_with_its_new_value(self):
        _keyed_rig()
        clip = Node("root").serialize_clip(1, 40)
        clip.at(22)["root"].rotate_x = 77.0  # a row on a key: the key takes it
        self.assertTrue(clip["root"].curves["rotate_x"].valid)
        self.new_scene()
        Transform.create_hierarchy(clip)
        self.assertEqual(cmds.keyframe("root_rotateX", query=True, timeChange=True), [1.0, 9.0, 22.0, 40.0])
        self.assertAlmostEqual(cmds.keyframe("root_rotateX", query=True, valueChange=True)[2], 77.0, places=9)
        self.assertEqual(set(cmds.keyTangent("root_rotateX", query=True, outTangentType=True)), {"auto"})


# ---------------------------------------------------------------------------------------------
class TestTheClipKeysBack(_Case):
    """What `serialize_clip` records, `create_hierarchy` and `key_hierarchy` key back."""

    def record(self):
        root = _skeleton()
        cmds.addAttr("root", longName="flash", attributeType="double", keyable=True)
        cmds.addAttr("root", longName="lit", attributeType="bool", keyable=True)
        cmds.addAttr("root", longName="mode", attributeType="enum", enumName="off:low:high", keyable=True)
        cmds.addAttr("root", longName="tint", attributeType="double3", keyable=True)
        for axis in "RGB":
            cmds.addAttr("root", longName=f"tint{axis}", attributeType="double", parent="tint", keyable=True)
        _key("root.flash",     {1: 0.0, 10: 4.5})
        _key("root.lit",       {1: 0, 5: 1})
        _key("root.mode",      {1: 0, 4: 1, 8: 2})
        _key("root.tintG",     {1: 0.0, 10: 1.0})
        _key("grp.visibility", {1: 1, 4: 0, 8: 1})
        return root.serialize_clip(1, 10)

    def assert_same(self, got, want):
        for channel in _CHANNELS + ("visibility",):
            np.testing.assert_allclose(np.asarray(getattr(got, channel), dtype=float),
                                       np.asarray(getattr(want, channel), dtype=float), atol=1e-9, err_msg=channel)
        for name in ("flash", "lit", "mode", "tint"):
            np.testing.assert_allclose(np.asarray(getattr(got[0], name)), np.asarray(getattr(want[0], name)), atol=1e-9, err_msg=name)

    def test_scene_to_clip_to_scene_to_clip(self):
        clip = self.record()
        self.new_scene()
        made = Transform.create_hierarchy(clip)
        self.assertEqual(sorted(cmds.ls(type="animCurve")), sorted([
            "grp_visibility", "mid_rotateZ", "root_flash", "root_lit", "root_mode", "root_tintG", "root_translateX",
        ]))
        self.assert_same(made[0].serialize_clip(1, 10), clip)

    def test_whole_numbers_step(self):
        clip = self.record()
        self.new_scene()
        Transform.create_hierarchy(clip)
        for curve in ("grp_visibility", "root_lit", "root_mode"):
            self.assertEqual(set(cmds.keyTangent(curve, query=True, outTangentType=True)), {"step"}, curve)
        self.assertNotIn("step", cmds.keyTangent("root_flash", query=True, outTangentType=True))
        self.assertEqual(cmds.getAttr("root.mode", time=7.9), 1)

    @unittest.skipUnless(_clip_sample.holds_any_user_attribute(), "this cgmath's clip holds a keyable user attribute only")
    def test_one_that_is_not_keyable_is_keyed_back_as_it_is(self):
        root = _skeleton()
        cmds.addAttr("root", longName="gain", attributeType="double")
        _key("root.gain", {1: 1.0, 10: 3.0})
        clip = root.serialize_clip(1, 10)
        self.new_scene()
        made = Transform.create_hierarchy(clip)
        self.assertFalse(cmds.getAttr("root.gain", keyable=True))
        self.assertIn("root_gain", cmds.ls(type="animCurve"))
        np.testing.assert_allclose(np.ravel(made[0].serialize_clip(1, 10)["root"].gain), np.ravel(clip["root"].gain), atol=1e-9)
        self.new_scene()
        root = _skeleton()
        cmds.addAttr("root", longName="gain", attributeType="double")  # it holds 0, with no key
        root.key_hierarchy(clip)
        self.assertAlmostEqual(cmds.getAttr("root.gain", time=1), 1.0)
        self.assertAlmostEqual(cmds.getAttr("root.gain", time=10), 3.0)
        self.assertFalse(cmds.getAttr("root.gain", keyable=True))

    def test_key_hierarchy_keys_them_on_the_nodes_that_have_them(self):
        clip = self.record()
        self.new_scene()
        cmds.select(clear=True)
        cmds.joint(name="root")
        cmds.joint(name="mid", position=(4, 0, 0))
        cmds.joint(name="tip", position=(8, 0, 0))
        cmds.createNode("transform", name="grp", parent="root")
        cmds.parent(cmds.spaceLocator(name="probe")[0], "grp")
        cmds.addAttr("root", longName="flash", attributeType="double", keyable=True)  # and no lit, mode or tint
        Node("root").key_hierarchy(clip)
        self.assertEqual(sorted(cmds.ls(type="animCurve")), ["grp_visibility", "mid_rotateZ", "root_flash", "root_translateX"])
        for frame in (1, 5, 10):
            self.assertAlmostEqual(cmds.getAttr("root.flash", time=frame), float(np.ravel(clip["root"].flash)[frame - 1]))
            self.assertEqual(bool(cmds.getAttr("grp.visibility", time=frame)), bool(np.asarray(clip["grp"].visibility)[frame - 1]))


# ---------------------------------------------------------------------------------------------
def _tumbling():
    """driver, a transform keyed to tumble from frame 1 to 30 (X a turn and more, Y past a
    half turn and back, Z nearly two turns), and root > spin0 ... spin5, a joint of each
    rotate order (0 xyz to 5 zyx) under root turned 30 degrees on X, each orient constrained
    to the driver. Maya solves each joint's rotate from the driver's rotation on every frame:
    it jumps by whole turns, and on every order to the other Euler solution of the same
    rotation, while no joint turns more than 44 degrees a frame (measured). The joints'
    names."""
    cmds.createNode("transform", name="driver")
    _key("driver.rotateX", {1: 0.0, 30: 400.0})
    _key("driver.rotateY", {1: 0.0, 15: 200.0, 30: -100.0})
    _key("driver.rotateZ", {1: 0.0, 30: 630.0})
    cmds.select(clear=True)
    cmds.joint(name="root")
    cmds.setAttr("root.rotate", 30, 0, 0)
    names = []
    for order in range(6):
        cmds.select("root")
        names.append(cmds.joint(name=f"spin{order}"))
        cmds.setAttr(f"spin{order}.rotateOrder", order)
        cmds.orientConstraint("driver", f"spin{order}")
    cmds.select(clear=True)
    return names


def _keyed_turns(parent):
    """Under `parent`, joints keyed on their rotate from frame 1 to 30: keyed, whose curves
    hold few keys and so come across beside the rows (X steps from 0 to 360 and back, Y turns
    twice, Z turns less than half a turn); part, X keyed so too and Z keyed on every frame (a
    bake: rows alone), stepping from 160 to -180 twice; baked, Z keyed so, and X on every
    frame from 401 to 430, past a turn from the first frame on."""
    for name in ("keyed", "part", "baked"):
        cmds.select(parent)
        cmds.joint(name=name)
    _key("keyed.rotateX", {1: 0.0, 10: 360.0, 20: 0.0})
    _key("keyed.rotateY", {1: 0.0, 30: 720.0})
    _key("keyed.rotateZ", {1: 0.0, 15: 90.0, 30: -30.0})
    _key("part.rotateX",  {1: 0.0, 10: 360.0})
    cmds.keyTangent("keyed", "part", attribute="rotateX", outTangentType="step")
    wrapped = {frame: float((20 * (frame - 1) + 180) % 360 - 180) for frame in range(1, 31)}
    _key("part.rotateZ",  wrapped)
    _key("baked.rotateZ", wrapped)
    _key("baked.rotateX", {frame: 400.0 + frame for frame in range(1, 31)})
    cmds.select(clear=True)


def _rotate_rows(clip, names):
    """The rotate rows of the nodes `names` of `clip`, (F, N, 3)."""
    return np.stack([np.asarray(clip[name].rotate, dtype=float) for name in names], axis=1)


def _played_rotate(names, frames=range(1, 31)):
    """Maya's rotate of each node of `names` on each of `frames`, (F, N, 3)."""
    return np.array([[cmds.getAttr(f"{name}.rotate", time=frame)[0] for name in names] for frame in frames])


def _rotations(rows, orders):
    """The local rotation of every row of `rows` ((F, N, 3), degrees), node n in the rotate
    order ``orders[n]``, by Maya's ``MEulerRotation``: (F, N, 3, 3)."""
    return np.array([
        [np.array(OpenMaya.MEulerRotation(*np.radians(row), int(order)).asMatrix()).reshape(4, 4)[:3, :3]
         for row, order in zip(frame, orders)]
        for frame in rows
    ])


def _step(rows):
    """The largest change of any axis of `rows` from one row to the next."""
    return float(np.abs(np.diff(rows, axis=0)).max())


def _leaves(value, path=""):
    """Every leaf of `value`, a clip's ``to_dict()``, by its path: an array as its type,
    shape and bytes, anything else as its repr (a float's tells -0.0 from 0.0)."""
    if isinstance(value, dict):
        return {leaf: held for key in value for leaf, held in _leaves(value[key], f"{path}/{key}").items()}
    if isinstance(value, (list, tuple)):
        return {leaf: held for at, item in enumerate(value) for leaf, held in _leaves(item, f"{path}[{at}]").items()}
    if isinstance(value, np.ndarray):
        held = repr(value.tolist()) if value.dtype == object else value.tobytes()
        return {path: (value.dtype.str, value.shape, held)}
    return {path: repr(value)}


class TestTheEulerFilter(_Case):
    """``euler_filter=True``: once the clip is built, each rotate row is the representation of
    its rotation nearest the row before, in its node's rotate order (cgmath's
    ``euler_filter``). Every pose is as it was, within 0.000115 degree on a row after one at
    gimbal lock, the first row as read, a node that keeps the curve of a rotate axis is left
    as its curve plays it, and a value the filter does not move keeps its bits. False, the
    default, is the clip as it was."""

    def setUp(self):
        super().setUp()
        mode = cmds.evaluationManager(query=True, mode=True)[0]
        self.addCleanup(cmds.evaluationManager, mode=mode)

    def assert_bits(self, got, want, msg=None):
        self.assertEqual(np.asarray(got).tobytes(), np.asarray(want).tobytes(), msg)

    def assert_same_clip(self, got, want):
        self.assertEqual(_leaves(got.to_dict()), _leaves(want.to_dict()))

    def assert_same_poses(self, got, want, orders):
        np.testing.assert_allclose(_rotations(got, orders), _rotations(want, orders), rtol=0, atol=1e-12)

    def test_the_default_leaves_a_jump_as_the_scene_has_it(self):
        names = _tumbling()
        root  = Node("root")
        clip  = root.serialize_clip(1, 30, type="joint")
        rows  = _rotate_rows(clip, names)
        np.testing.assert_array_equal(rows, _played_rotate(names))
        self.assertGreater(_step(rows), 300.0)  # the scene jumps
        self.assert_same_clip(root.serialize_clip(1, 30, type="joint", euler_filter=False), clip)

    def test_no_row_turns_the_long_way(self):
        names  = _tumbling()
        rows   = _rotate_rows(Node("root").serialize_clip(1, 30, type="joint", euler_filter=True), names)
        poses  = _rotations(rows, range(6))
        cosine = (np.einsum("fnij,fnij->fn", poses[:-1], poses[1:]) - 1.0) / 2.0
        self.assertLess(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max(), 90.0)  # no joint turns that fast
        self.assertLess(_step(rows), 180.0)

    def test_every_pose_is_as_it_was_in_every_rotate_order(self):
        for joint_orient in ((0.0, 0.0, 0.0), (10.0, 20.0, 30.0)):
            with self.subTest(joint_orient=joint_orient):
                self.new_scene()
                names = _tumbling()
                for name in names:
                    cmds.setAttr(f"{name}.jointOrient", *joint_orient)
                root   = Node("root")
                off    = root.serialize_clip(1, 30, type="joint")
                on     = root.serialize_clip(1, 30, type="joint", euler_filter=True)
                before = _rotate_rows(off, names)
                after  = _rotate_rows(on, names)
                orders = [cmds.getAttr(f"{name}.rotateOrder") for name in names]
                worlds = np.asarray(on.world_matrix), np.asarray(off.world_matrix)
                self.assertEqual(orders, list(range(6)))
                self.assert_same_poses(after, before, orders)
                np.testing.assert_allclose(*worlds, rtol=0, atol=1e-12)
                if joint_orient == (0.0, 0.0, 0.0):
                    # on every order a row is put on the other solution, every axis moved: there a wrong
                    # rotate order turns the pose
                    self.assertTrue((after != before).all(axis=2).any(axis=0).all())
                self.assert_bits(after[0], before[0])  # the first row as read
                left = np.abs(after - before) <= 1e-9
                self.assertTrue(left.any() and not left.all())
                self.assert_bits(after[left], before[left])  # a value the filter leaves keeps its bits
                for channel in ("scale", "translate", "rotate_axis", "joint_orient", "shear", "visibility"):
                    self.assert_bits(getattr(on, channel), getattr(off, channel), channel)

    def test_what_the_filter_leaves_keeps_its_bits(self):
        """A value goes through radians and back only where the filter moves it: some values in
        degrees do not come back to the bit."""
        unit  = OpenMaya.MAngle.internalToUI(1.0)
        tried = np.arange(1.0, 30.0, 0.01)
        apart = tried[(tried / unit) * unit != tried]
        self.assertGreater(len(apart), 18)
        cmds.select(clear=True)
        cmds.joint(name="root")
        clip = ClipData(Node("root").serialize_hierarchy(), frames=6)
        rows = apart[:18].reshape(6, 3).copy()
        rows[3:, 0] += 360.0  # a whole turn from the fourth row on, on X
        clip["root"].rotate = rows
        _clip_sample._filter_rotate(clip, set())
        held = np.asarray(clip["root"].rotate)
        np.testing.assert_allclose(held[3:, 0], rows[3:, 0] - 360.0, rtol=0, atol=1e-12)
        self.assert_bits(held[:3], rows[:3])
        self.assert_bits(held[:, 1:], rows[:, 1:])

    def test_maya_s_euler_filter_gives_the_same_rows(self):
        """``bakeResults`` and ``filterCurve`` (Maya's Euler filter) on the same joints."""
        for joint_orient in ((0.0, 0.0, 0.0), (10.0, 20.0, 30.0)):
            with self.subTest(joint_orient=joint_orient):
                self.new_scene()
                names = _tumbling()
                for name in names:
                    cmds.setAttr(f"{name}.jointOrient", *joint_orient)
                got = _rotate_rows(Node("root").serialize_clip(1, 30, type="joint", euler_filter=True), names)
                cmds.bakeResults(names, time=(1, 30), simulation=True, attribute=["rx", "ry", "rz"])
                plugs = [f"{name}.rotate{axis}" for name in names for axis in "XYZ"]
                cmds.filterCurve(cmds.listConnections(plugs, source=True, destination=False, type="animCurve"))
                want = _played_rotate(names)
                self.assertLess(_step(want), 180.0)
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)

    def test_a_rotate_with_no_jump_is_the_same_to_the_bit(self):
        root  = _skeleton()
        curve = mock.patch.object(_clip_sample, "_curve_read", wraps=_clip_sample._curve_read)
        for label, read in (("off its curves", curve), ("stepped", _stepping())):
            with self.subTest(label):
                with read, mock.patch.object(_clip_sample, "_filter_rotate", wraps=_clip_sample._filter_rotate) as run:
                    off = root.serialize_clip(1, 10)
                    on  = root.serialize_clip(1, 10, euler_filter=True)
                run.assert_called_once()
                self.assert_same_clip(on, off)

    def test_a_keyed_rotate_keeps_its_curve_and_its_rows(self):
        """A node that keeps the curve of a rotate axis is left as its curve plays it, a step of
        a whole turn too, and its other axes with it; a rotate keyed on every frame holds its
        rows alone, and is filtered."""
        for label in ("stepped", "off its curves"):
            with self.subTest(label):
                self.new_scene()
                spins = _tumbling() if label == "stepped" else []
                if not spins:
                    cmds.select(clear=True)
                    cmds.joint(name="root")
                _keyed_turns("root")
                root = Node("root")
                with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
                    off = root.serialize_clip(1, 30, type="joint")
                    on  = root.serialize_clip(1, 30, type="joint", euler_filter=True)
                self.assertEqual(stepped.called, bool(spins) or not _CURVES)
                if _CURVES:
                    self.assertEqual(sorted(on["keyed"].curves), ["rotate_x", "rotate_y", "rotate_z"])
                    self.assertEqual(sorted(on["part"].curves), ["rotate_x"])
                    self.assertTrue(on.curves.valid, on.curves.mismatches)
                    for name in ("keyed", "part"):
                        self.assertEqual(sorted(on[name].curves), sorted(off[name].curves))
                        for channel, held in on[name].curves.items():
                            self.assert_bits(held.times,  off[name].curves[channel].times,  f"{name}.{channel}")
                            self.assert_bits(held.values, off[name].curves[channel].values, f"{name}.{channel}")
                        self.assert_bits(on[name].rotate, off[name].rotate, name)
                    np.testing.assert_allclose(on["keyed"].rotate, _played_rotate(["keyed"])[:, 0], rtol=0, atol=1e-9)
                    self.assertEqual(_step(on["keyed"].rotate), 360.0)
                    self.assertGreater(_step(on["part"].rotate), 300.0)
                    self.assertNotIn("rotate_z", on["baked"].curves)
                before, after = np.asarray(off["baked"].rotate)[:, None], np.asarray(on["baked"].rotate)[:, None]
                self.assertGreater(_step(before), 300.0)
                self.assertLess(_step(after), 180.0)
                self.assert_same_poses(after, before, [0])
                self.assert_bits(after[0], before[0])  # the first row as read, a turn past 0
                if spins:
                    self.assertLess(_step(_rotate_rows(on, spins)), 180.0)

    def test_a_node_moved_by_a_driven_offset(self):
        """A joint whose rotate a constraint writes, jumping, under an offset that turns: the
        offset put into its channels is cgmath's solve, each row nearest the row before
        already, and the clip places the node where Maya has it, filtered or not."""
        _tumbling()
        cmds.select("root")
        cmds.joint(name="carried")
        cmds.setAttr("carried.rotateOrder", 1)
        cmds.orientConstraint("driver", "carried")
        cmds.createNode("composeMatrix", name="turn")
        _key("turn.inputRotateY", {1: 0.0, 30: 30.0})
        _key("turn.inputTranslateX", {1: 0.0, 30: 5.0})
        cmds.connectAttr("turn.outputMatrix", "carried.offsetParentMatrix")
        cmds.select(clear=True)
        want = _worlds(["carried"], range(1, 31))
        off  = Node("root").serialize_clip(1, 30, type="joint")
        on   = Node("root").serialize_clip(1, 30, type="joint", euler_filter=True)
        rows = np.asarray(off["carried"].rotate)[:, None], np.asarray(on["carried"].rotate)[:, None]
        self.assertGreater(_step(_played_rotate(["carried"])), 300.0)  # the scene's own rotate jumps
        self.assertLess(_step(rows[1]), 180.0)
        self.assert_same_poses(rows[1], rows[0], [1])
        at = [node.name for node in on.list].index("carried")
        np.testing.assert_allclose(np.asarray(on.world_matrix)[:, at], want[:, 0], rtol=0, atol=1e-9)

    def test_half_a_frame(self):
        names = _tumbling()
        root  = Node("root")
        off   = root.serialize_clip(1, 30, type="joint", step=0.5)
        on    = root.serialize_clip(1, 30, type="joint", step=0.5, euler_filter=True)
        self.assertEqual(on.frame_count, 59)
        if _NUMBERED:
            np.testing.assert_array_equal(on.frame_numbers, np.arange(1.0, 30.25, 0.5))
        before, after = _rotate_rows(off, names), _rotate_rows(on, names)
        self.assertGreater(_step(before), 180.0)
        self.assertLess(_step(after), 180.0)
        self.assert_same_poses(after, before, range(6))

    def test_parallel_from_a_dg_session(self):
        names = _tumbling()
        root  = Node("root")
        cmds.evaluationManager(mode="off")
        want = _rotate_rows(root.serialize_clip(1, 30, type="joint", euler_filter=True), names)
        got  = _rotate_rows(root.serialize_clip(1, 30, type="joint", euler_filter=True, evaluation="parallel"), names)
        self.assertEqual(cmds.evaluationManager(query=True, mode=True)[0], "off")
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9)
        self.assertLess(_step(got), 180.0)

    def test_once_on_what_the_clip_holds_last(self):
        """Under parallel evaluation with ``verify_evaluation=True``, a read that lags is read
        again with the manager off: the filter runs once, on that read."""
        names = _tumbling()
        root  = Node("root")
        cmds.evaluationManager(mode="off")
        want = _rotate_rows(root.serialize_clip(1, 30, type="joint", euler_filter=True), names)
        real = _clip_sample._stepped

        def lagging(plan, times, unit):
            threes, ones, moved = real(plan, times, unit)
            if cmds.evaluationManager(query=True, mode=True)[0] != "off":
                threes[1:] = threes[:-1].copy()
            return threes, ones, moved

        cmds.evaluationManager(mode="parallel")
        with mock.patch.object(_clip_sample, "_stepped", side_effect=lagging), self.assertLogs(_LOG, level="WARNING"):
            with mock.patch.object(transforms, "euler_filter", wraps=transforms.euler_filter) as euler_filter:
                got = root.serialize_clip(1, 30, type="joint", euler_filter=True, verify_evaluation=True)
        euler_filter.assert_called_once()
        np.testing.assert_allclose(_rotate_rows(got, names), want, rtol=0, atol=1e-9)

    def test_channels_by_name(self):
        """The rotate named is filtered as a driven one is; one not named is not read, one
        static value: nothing moves."""
        names = _tumbling()
        root  = Node("root")
        want  = root.serialize_clip(1, 30, type="joint", euler_filter=True)
        got   = root.serialize_clip(1, 30, type="joint", channels=["rotate"], euler_filter=True)
        np.testing.assert_array_equal(_rotate_rows(got, names), _rotate_rows(want, names))
        off = root.serialize_clip(1, 30, type="joint", channels=["translate"])
        on  = root.serialize_clip(1, 30, type="joint", channels=["translate"], euler_filter=True)
        self.assert_same_clip(on, off)

    def test_what_is_no_bool(self):
        root = _skeleton()
        with mock.patch.object(_clip_sample, "record") as record:
            for value in (1, 0, None, "yes", np.bool_(True)):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(TypeError, r"serialize_clip: euler_filter= takes a bool, not "):
                        root.serialize_clip(1, 10, euler_filter=value)
        record.assert_not_called()

    def test_a_cgmath_with_no_euler_filter(self):
        """True is refused before anything is read; False reads as ever."""
        root  = _skeleton()
        want  = root.serialize_clip(1, 10)
        words = r"serialize_clip: euler_filter=True needs a cgmath whose transforms hold euler_filter; this cgmath is "
        self.assertTrue(_clip_sample.holds_euler_filter())
        with mock.patch.object(_clip_sample, "holds_euler_filter", return_value=False):
            with mock.patch.object(_clip_sample, "record") as record:
                with self.assertRaisesRegex(ImportError, words):
                    root.serialize_clip(1, 10, euler_filter=True)
            record.assert_not_called()
            got = root.serialize_clip(1, 10, euler_filter=False)
        self.assert_same_clip(got, want)
