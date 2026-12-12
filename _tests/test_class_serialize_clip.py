"""``Transform.serialize_clip`` records a hierarchy over a range of frames as a ClipData, and
``serialize_hierarchy`` / ``serialize_clip`` take ``type=`` and ``exclude=`` (the user's decisions
of 2026-12-11; rig/nodetypes/README.md, Serialisation and files).

* Speed first: the plugs to read are planned once, a frame is one time change and one raw read
  per channel (``rig.nodetypes._clip_sample``), and the clip is built once.
* ``type=`` and ``exclude=`` pick the nodes: a node left out goes with what is under it, the
  node the call is made on is kept, and one warning counts what that took of the nodes kept.
* ``channels="driven"`` (the default) reads what has an input, and the joints an ikHandle turns;
  ``"all"`` reads everything; a list of names reads those. What moves is animated in the clip
  (cgmath's rule), the rest is one static value, the first frame's.
* User attributes come across: a number, a bool, an enum, a double3 / float3. One that is not
  keyable comes across as it is where cgmath's clip holds it (``ClipData.user_channels``,
  2026-12-11 on); on an older cgmath one that changes is keyable in the clip, with one warning.
* The scene is left as it was: the current time, the selection, the undo queue.
* With the evaluation manager on, what is read is checked against a time context, and a
  channel that is not its frame's value is read there.
* `create_hierarchy` and `key_hierarchy` key a clip's visibility and user attributes back.
"""

import unittest
from unittest import mock

import numpy as np
from cgmath.hierarchy import ClipData, HierarchyData
from maya import cmds
from maya.api import OpenMaya
from rig import Node
from rig._tests._base import MayaTestCase
from rig.nodetypes import Joint, Transform, _clip_sample

_CHANNELS = ("scale", "rotate", "translate", "rotate_axis", "joint_orient")
_LOG      = "rig.nodetypes"


def _key(plug, keys):
    """Keys `plug` at each ``frame: value`` of `keys`."""
    node, attr = plug.split(".")
    for frame, value in keys.items():
        cmds.setKeyframe(node, attribute=attr, time=frame, value=value)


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
        with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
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
        with mock.patch.object(_clip_sample, "_stepped", wraps=_clip_sample._stepped) as stepped:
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
        with mock.patch.object(_clip_sample, "_stepped", side_effect=RuntimeError("no read")):
            with self.assertRaisesRegex(RuntimeError, "no read"):
                root.serialize_clip(1, 10)
        self.assertEqual(cmds.currentTime(query=True), 6.0)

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
                        with mock.patch.object(_clip_sample, "_stepped", side_effect=failure):
                            with self.assertRaises(RuntimeError):
                                root.serialize_clip(1, 3)
                self.assertEqual(refresh.call_args_list, [mock.call(suspend=True), mock.call(suspend=False)])
        with mock.patch.object(cmds, "refresh") as refresh:  # mayapy and maya -batch draw nothing
            if cmds.about(batch=True):
                root.serialize_clip(1, 3)
                refresh.assert_not_called()


# ---------------------------------------------------------------------------------------------
class TestTheEvaluationManager(_Case):
    """With the evaluation manager on, a stepped read is checked against a time context."""

    def setUp(self):
        super().setUp()
        mode = cmds.evaluationManager(query=True, mode=True)[0]
        self.addCleanup(cmds.evaluationManager, mode=mode)

    def test_parallel_gives_what_dg_gives(self):
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        cmds.currentTime(5)
        cmds.evaluationManager(mode="parallel")
        with self.assertNoLogs(_LOG, level="WARNING"):
            got = root.serialize_clip(1, 10)
        for channel in _CHANNELS:
            np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9)
        self.assertEqual(cmds.currentTime(query=True), 5.0)

    def test_off_checks_nothing(self):
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        with mock.patch.object(_clip_sample, "_suspects") as suspects:
            root.serialize_clip(1, 10)
        suspects.assert_not_called()

    def test_a_channel_that_lags_is_read_at_a_time_context(self):
        """A stepped read that is one frame behind on one channel (measured under serial
        evaluation) is found where the channel moves, read again, and named."""
        root = _skeleton()
        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        real = _clip_sample._stepped

        def lagging(plan, frames, unit):
            threes, ones = real(plan, frames, unit)
            column             = [plug.name() for plug in plan.threes].index("mid.rotate")
            threes[1:, column] = threes[:-1, column].copy()
            return threes, ones

        cmds.evaluationManager(mode="parallel")
        with mock.patch.object(_clip_sample, "_stepped", side_effect=lagging):
            with self.assertLogs(_LOG, level="WARNING") as logs:
                got = root.serialize_clip(1, 10)
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], r"serialize_clip: under parallel evaluation 1 channel\(s\) read off the "
                                         r"timeline were not their frame's value \(mid\.rotate\)")
        for channel in _CHANNELS:
            np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9)

    def test_a_stale_first_frame_is_stepped_again(self):
        """The first time change after the evaluation graph is invalidated evaluates nothing
        (measured): a first frame that fails the check has the frames read once more."""
        root  = _skeleton()
        real  = _clip_sample._stepped
        calls = []

        def stale_once(plan, frames, unit):
            threes, ones = real(plan, frames, unit)
            calls.append(len(frames))
            if len(calls) == 1:
                threes[0] = threes[-1]
            return threes, ones

        cmds.evaluationManager(mode="off")
        want = root.serialize_clip(1, 10)
        cmds.evaluationManager(mode="parallel")
        with mock.patch.object(_clip_sample, "_stepped", side_effect=stale_once):
            with self.assertNoLogs(_LOG, level="WARNING"):
                got = root.serialize_clip(1, 10)
        self.assertEqual(calls, [10, 10])
        for channel in _CHANNELS:
            np.testing.assert_allclose(getattr(got, channel), getattr(want, channel), atol=1e-9)

    def test_the_rows_checked(self):
        """The first row, then the rows that between them see the most channels move."""
        threes        = np.zeros((6, 3, 3))
        threes[3:, 0] = 1.0  # channel 0 moves at row 3
        threes[3:, 1] = 2.0  # channel 1 too
        threes[5:, 2] = 3.0  # channel 2 at row 5
        ones          = np.zeros((6, 0))
        self.assertEqual(_clip_sample._checked_rows(threes, ones), [0, 3, 5])
        self.assertEqual(_clip_sample._checked_rows(np.zeros((6, 3, 3)), ones), [0, 3])
        self.assertEqual(_clip_sample._checked_rows(np.zeros((1, 3, 3)), np.zeros((1, 0))), [0])
        many = np.zeros((9, 8, 3))
        for column in range(8):
            many[column + 1:, column] = 1.0
        self.assertEqual(len(_clip_sample._checked_rows(many, np.zeros((9, 0)))), 1 + _clip_sample._CHECKED)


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
