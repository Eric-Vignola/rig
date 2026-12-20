"""``Transform.create_hierarchy`` and ``load_hierarchy`` key a ClipData (the decisions of
2026-10-30; rig/nodetypes/README.md, Serialisation and files).

* The type decides: a ClipData is built and keyed, with no keyword, by ``create_hierarchy`` (the
  object) and ``load_hierarchy`` (the object, or a file that holds one).
* Only what changes gets keys: a column of a node's scale, rotate, translate, rotate axis or joint
  orient with any difference across the frames gets one curve, a key on every frame; a flat one is
  a plain value, with no curve. A one-frame clip makes no curve.
* Frame for frame: a row's key lands on the row's frame number (``start_frame + k`` for a clip
  with a row a frame) whatever the scene's rate; a clip at another fps logs one warning naming
  both, keys or none; the time unit and the playback range are not touched.
* The tangents and the infinities are the clip's (the decisions of 2026-12-19): linear
  keys, as a clip reads a straight line between two rows, a step for a ``"step"`` clip, and the
  clip's ``pre_infinity`` and ``post_infinity``. Maya's global default tangent is not read. What
  Maya evaluates between two keys and past them is what ``clip.sample()`` reads there.
* One ``List(plugs) << [AnimCurve(...), ...]``, inside the build's one undo step. The curves join a
  container as the nodes do, and the selection behaves as it does without keys.
* ``parent=`` with ``world_space=True``: the roots are solved on every frame.
* A clip's joints evaluate what its world matrices hold: one whose segment scale compensate is on
  takes its parent's scale out, wired from a joint of the clip as ``cmds.parent`` wires it.
* The pose of one frame (``clip.frames[i]``, ``clip.at(n)``), a plain HierarchyData, builds
  without keys.
* ``create_hierarchy(world_space=)`` takes a bool, as ``load_hierarchy`` does.

On cgmath 4a9a226 (the decisions of 2026-11-19): a clip holds every frame and has no
current one, so what gets no key (a flat channel) takes the first frame's value; a part of a
clip (frames cut, nodes picked) is a clip and builds as one; one node of a clip is no
TransformData.

A node's visibility and its keyable user attributes, which a clip holds frame by frame, are
keyed where they change (the decision of 2026-12-11; ``test_class_serialize_clip``).

Each test failed against the source files of 39a3dbb, the commit before the feature (negative
control), except the guards.
"""

import os
import pathlib
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from cgmath.hierarchy import ClipData, HierarchyData, TransformData
from maya import cmds
from rig import AnimCurve, InjectionError, List, Node, container
from rig._internal import anim_keys
from rig._tests._base import MayaTestCase
from rig._tests._undo import UndoWalk
from rig import plugins
from rig.nodetypes import Joint, Transform, _clip_curves, _clip_sample

# the columns `_clip` moves, by node, as a clip's frames name them
_MOVING = {
    "root":  ("rotate_y", "translate_x", "translate_z"),
    "spine": ("rotate_x", "rotate_z", "joint_orient_y"),
    "arm":   ("rotate_x", "rotate_y", "rotate_z", "rotate_axis_x"),
    "grp":   ("rotate_y", "scale_x"),
    "probe": ("rotate_z", "translate_y"),
}
_NAMES = list(_MOVING)


def _attr(column):
    """The Maya attribute of a clip's column: ``rotate_axis_x`` is rotateAxisX."""
    head, *rest = column.split("_")
    return head + "".join(word.capitalize() for word in rest)


def _skeleton():
    """root > spine > arm, joints with orients, a rotate axis and rotate orders that are not xyz;
    root > grp > probe, a transform and a locator."""
    root = Joint.create(name="root")
    root.t.set(1, 2, 3)
    root.ro.set(3)
    spine = Joint.create(name="spine", parent=root)
    spine.t.set(0, 5, 0)
    spine.jointOrient.set(10, 20, 30)
    spine.ro.set(1)
    spine.rotateAxis.set(5, 0, -5)
    arm = Joint.create(name="arm", parent=spine)
    arm.t.set(3, 0, 1)
    arm.jointOrient.set(-40, 15, 70)
    arm.ro.set(5)
    grp = Transform.create(name="grp", parent=root)
    grp.t.set(-2, 1, 0)
    grp.ro.set(4)
    grp.rotateAxis.set(10, 20, 30)
    probe = Node(cmds.spaceLocator(name="probe")[0])
    probe.set_parent(grp)
    probe.t.set(0, 1, 1)
    return root


def _clip(frames=6, start_frame=1001, fps=24.0):
    """`_skeleton` as a clip, the columns of `_MOVING` moving, the scene left empty."""
    clip = ClipData(_skeleton().serialize_hierarchy(), frames=frames, start_frame=start_frame, fps=fps)
    rng  = np.random.default_rng(3)
    for name, columns in _MOVING.items():
        for column in columns:
            values = np.cumsum(rng.uniform(-9, 9, frames))
            setattr(clip[name], column, 1 + np.abs(values) / 9 if "scale" in column else values)
    cmds.delete("root")
    return clip


def _two_transforms(names=("a", "b"), frames=4):
    """A clip of transforms `names`, the second under the first, standing still, the scene left
    empty."""
    top   = Transform.create(name=names[0])
    below = Transform.create(name=names[1], parent=top)
    below.t.set(0, 2, 0)
    clip = ClipData(top.serialize_hierarchy(), frames=frames, start_frame=1)
    cmds.delete(names[0])
    return clip


def _curves():
    return sorted(cmds.ls(type="animCurve"))


def _moving_curves():
    return sorted(f"{name}_{_attr(column)}" for name, columns in _MOVING.items() for column in columns)


def _frames(curve):
    return cmds.keyframe(curve, query=True, timeChange=True)


def _worlds(nodes, clip):
    """(F, N, 4, 4): the world matrix Maya evaluates for `nodes` on each frame of `clip`."""
    names = [node.get_long_name() for node in nodes]
    return np.array([
        [np.reshape(cmds.getAttr(f"{name}.worldMatrix[0]", time=frame), (4, 4)) for name in names]
        for frame in range(clip.start_frame, clip.end_frame + 1)
    ])


class _Case(MayaTestCase):
    TEST_START_NEW_SCENE = True

    def assert_worlds(self, nodes, clip, want=None):
        """Every node's world matrix on every frame is `want`, by default the clip's own."""
        want = clip.frames.world_matrix if want is None else want
        self.assertLessEqual(np.abs(_worlds(nodes, clip) - want).max(), 1e-9)

    def make_folder(self):
        folder = tempfile.mkdtemp(prefix="rig_clip_")
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        return folder


# ---------------------------------------------------------------------------------------------
class TestTheTypeDecides(_Case):
    """A ClipData, the object or a file that holds one, is built and keyed, with no keyword."""

    def test_create_takes_no_path(self):
        """A file is load_hierarchy's: an error that says so, before anything is made."""
        before = cmds.ls()
        for path in ("walk.npz", pathlib.Path("walk.npz")):
            with self.subTest(type(path).__name__):
                with self.assertRaisesRegex(TypeError, r"Joint\.load_hierarchy\('walk\.npz'\) reads one"):
                    Joint.create_hierarchy(path)
        self.assertEqual(cmds.ls(), before)

    def test_the_object(self):
        calls = (
            ("Transform.create_hierarchy", Transform.create_hierarchy),
            ("Joint.create_hierarchy", Joint.create_hierarchy),
            ("Transform.load_hierarchy", Transform.load_hierarchy),
            ("Joint.load_hierarchy", Joint.load_hierarchy),
        )
        for label, call in calls:
            with self.subTest(label):
                self.new_scene()
                nodes = call(_clip())
                self.assertIsInstance(nodes, List)
                self.assertEqual([n.get_short_name() for n in nodes], _NAMES)
                self.assertEqual([type(n).__name__ for n in nodes], ["Joint"] * 3 + ["Transform"] * 2)
                self.assertEqual(_curves(), _moving_curves())

    def test_a_file_that_holds_one(self):
        folder = self.make_folder()
        for ext in ("npz", "json", "pkl"):
            with self.subTest(ext=ext):
                self.new_scene()
                clip = _clip()
                path = os.path.join(folder, f"clip.{ext}")
                clip.save(path)
                for load in (path, pathlib.Path(path)):
                    self.new_scene()
                    nodes = Transform.load_hierarchy(load)
                    self.assertEqual(_curves(), _moving_curves())
                    self.assert_worlds(nodes, clip)


# ---------------------------------------------------------------------------------------------
class TestOnlyWhatChanges(_Case):
    """A column with any difference across the frames gets one curve, a key on every frame; a flat
    one is a plain value, with no curve."""

    def test_a_curve_for_each_column_that_changes_a_key_on_every_frame(self):
        clip = _clip(frames=6)
        Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), _moving_curves())
        for curve in _curves():
            self.assertEqual(_frames(curve), [float(f) for f in range(1001, 1007)], curve)

    def test_each_curve_holds_its_column(self):
        clip = _clip()
        Transform.create_hierarchy(clip)
        for name, columns in _MOVING.items():
            for column in columns:
                with self.subTest(f"{name}.{column}"):
                    keys = cmds.keyframe(f"{name}_{_attr(column)}", query=True, valueChange=True)
                    np.testing.assert_allclose(keys, getattr(clip[name], column).ravel(), atol=1e-9)

    def test_a_flat_column_is_a_plain_value_that_holds(self):
        Transform.create_hierarchy(_clip())
        self.assertEqual(_curves(), _moving_curves())
        for plug, value in (("spine.ty", 5.0), ("spine.tx", 0.0), ("arm.tz", 1.0), ("root.ty", 2.0), ("grp.sy", 1.0)):
            with self.subTest(plug):
                self.assertIsNone(cmds.listConnections(plug, source=True, destination=False))
                held = [cmds.getAttr(plug, time=frame) for frame in (1001, 1003, 1006, 0)]
                np.testing.assert_allclose(held, value, atol=1e-12)

    def test_rotate_axis_and_joint_orient_are_keyed_only_where_they_change(self):
        Transform.create_hierarchy(_clip())
        self.assertEqual([c for c in _curves() if "jointOrient" in c], ["spine_jointOrientY"])
        self.assertEqual([c for c in _curves() if "rotateAxis" in c], ["arm_rotateAxisX"])
        self.assertAlmostEqual(cmds.getAttr("spine.jointOrientX", time=1003), 10.0, places=12)
        self.assertAlmostEqual(cmds.getAttr("arm.jointOrientZ", time=1003),   70.0, places=12)
        self.assertAlmostEqual(cmds.getAttr("grp.rotateAxisZ", time=1003),    30.0, places=12)

    def test_any_difference_is_a_key_on_every_frame(self):
        clip                  = _two_transforms(frames=5)
        clip["a"].translate_x = [1, 1, 1, 1, 1 + 1e-12]
        clip["b"].scale_z     = [1, 2, 1, 1, 1]
        Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), ["a_translateX", "b_scaleZ"])
        self.assertEqual(_frames("a_translateX"), [1, 2, 3, 4, 5])
        self.assertEqual(_frames("b_scaleZ"), [1, 2, 3, 4, 5])

    def test_a_transform_has_no_joint_orient_to_key(self):
        clip                     = _two_transforms(frames=3)
        clip["b"].joint_orient_y = [0, 10, 20]
        clip["b"].rotate_y       = [0, 10, 20]
        Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), ["b_rotateY"])

    def test_two_frames_are_enough(self):
        clip                  = _two_transforms(frames=2)
        clip["a"].translate_x = [1, 2]
        Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), ["a_translateX"])
        self.assertEqual(_frames("a_translateX"), [1, 2])

    def test_a_one_frame_clip_makes_no_curve(self):
        """guard: a one-frame clip is its plain values."""
        clip  = _clip(frames=1)
        nodes = Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), [])
        self.assert_worlds(nodes, clip)

    def test_a_clip_that_stands_still_makes_no_curve(self):
        """guard: no column differs."""
        clip = _two_transforms(frames=5)
        Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), [])
        self.assertEqual(cmds.getAttr("b.ty"), 2.0)

    def test_a_clip_with_no_frames_makes_no_curve(self):
        """guard: a clip made without ``frames=`` holds its nodes' one pose."""
        root = Transform.create(name="a")
        root.tx.set(4)
        clip = ClipData(root.serialize_hierarchy())
        cmds.delete("a")
        Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), [])
        self.assertEqual(cmds.getAttr("a.tx"), 4.0)

    def test_a_clip_with_no_frames_under_a_parent(self):
        """guard: it has no block to read a scale from."""
        root = Transform.create(name="a")
        root.tx.set(4)
        clip = ClipData(root.serialize_hierarchy())
        cmds.delete("a")
        for world_space, value in ((False, 4.0), (True, 2.0)):
            with self.subTest(world_space=world_space):
                self.new_scene()
                up    = Transform.create(name="up", sx=2, sy=2, sz=2)
                nodes = Transform.create_hierarchy(clip, parent=up, world_space=world_space)
                self.assertEqual(_curves(), [])
                self.assertEqual(nodes[0].tx.get(), value)


# ---------------------------------------------------------------------------------------------
class TestNames(_Case):
    """The keys go by node, not by name."""

    def test_a_name_maya_took(self):
        clip = _clip()
        Transform.create_hierarchy(clip)
        again = Transform.create_hierarchy(clip, uuids=False)
        self.assertEqual(again[0].get_short_name(), "root1")
        self.assertEqual(len(_curves()), 2 * len(_moving_curves()))
        self.assert_worlds(again, clip)

    def test_one_short_name_twice(self):
        body = Transform.create(name="body")
        for side in ("L", "R"):
            Transform.create(name="hand", parent=Transform.create(name=side, parent=body))
        clip = ClipData(body.serialize_hierarchy(), frames=3, start_frame=1)
        self.assertEqual(clip.name, ["body", "L", "hand", "R", "hand"])
        clip[[2]].translate_x = [1, 2, 3]
        clip[[4]].translate_x = [7, 8, 9]
        cmds.delete("body")
        nodes = Transform.create_hierarchy(clip)
        self.assertEqual(len(_curves()), 2)
        self.assertEqual(cmds.getAttr("body|L|hand.tx", time=2), 2.0)
        self.assertEqual(cmds.getAttr("body|R|hand.tx", time=2), 8.0)
        self.assert_worlds(nodes, clip)


# ---------------------------------------------------------------------------------------------
class TestWorldMatrices(_Case):
    """Every node's world matrix on every frame is the clip's (<= 1e-9)."""

    def test_joints_and_transforms_on_every_frame(self):
        clip  = _clip(frames=12)
        nodes = Transform.create_hierarchy(clip)
        self.assert_worlds(nodes, clip)
        self.assertGreater(np.ptp(_worlds(nodes, clip)[:, 2], axis=0).max(), 1.0)  # the arm moves

    def test_every_rotate_order(self):
        tops = []
        for order in range(6):
            for maker, prefix in ((Joint, "j"), (Transform, "t")):
                top = maker.create(name=f"{prefix}{order}")
                top.ro.set(order)
                top.rotateAxis.set(11, 22, 33)
                tops.append(top)
        data               = HierarchyData([node.copy() for top in tops for node in top.serialize_hierarchy()])
        clip               = ClipData(data, frames=5, start_frame=1)
        rng                = np.random.default_rng(5)
        clip.frames.rotate = rng.uniform(-170, 170, (5, 12, 3))
        cmds.delete([str(top) for top in tops])
        self.assert_worlds(Transform.create_hierarchy(clip), clip)

    def test_a_clip_has_no_current_frame(self):
        """Whatever frame was read last, the build is the same: every frame's world matrix is the
        clip's, and a flat channel its one value."""
        clip = _clip()
        clip.frames[4].world_matrix  # the pose of a frame, read: the clip is not moved
        nodes = Transform.create_hierarchy(clip)
        self.assert_worlds(nodes, clip)
        self.assertEqual(cmds.getAttr("root.ty"), 2.0)

    def test_visibility_and_user_attributes_are_keyed_where_they_change(self):
        """A clip holds a node's visibility and its keyable user attributes frame by frame, and
        rig keys the ones that change (the decision of 2026-12-11; until then each took
        the first frame's value), from `create_hierarchy` and `load_hierarchy`. `key_hierarchy`
        keys them too, a user attribute on a node that has one of its name, and writes no
        other user attribute. One that does not change is a plain value, the first frame's."""
        amounts = [0.25, 1.0, 1.5, 1.8]
        shown   = [False, True, True, False]
        top     = Transform.create(name="a")
        cmds.addAttr("a", longName="amount", attributeType="double", keyable=True)
        cmds.addAttr("a", longName="still", attributeType="double", keyable=True)
        cmds.setAttr("a.still", 2.0)
        Transform.create(name="b", parent=top)
        clip                 = ClipData(top.serialize_hierarchy(), frames=4, start_frame=1001)
        clip["a"].amount     = amounts
        clip["b"].visibility = shown
        clip["b"].rotate_y   = [0, 10, 20, 30]
        for label, call, still in (
            ("create_hierarchy", lambda: Transform.create_hierarchy(clip), 2.0),
            ("load_hierarchy", lambda: Transform.load_hierarchy(clip), 2.0),
            ("key_hierarchy", lambda: Transform("a").key_hierarchy(clip), 7.0),
        ):
            with self.subTest(label):
                if label != "key_hierarchy":  # which keys the two nodes the scene holds
                    self.new_scene()
                else:
                    cmds.delete(_curves())
                    cmds.setAttr("a.amount",     5.0)
                    cmds.setAttr("a.still",      7.0)
                    cmds.setAttr("b.visibility", True)
                call()
                self.assertEqual(_curves(), ["a_amount", "b_rotateY", "b_visibility"])
                for k, frame in enumerate(range(1001, 1005)):
                    self.assertEqual(cmds.getAttr("a.amount", time=frame),     amounts[k])
                    self.assertEqual(cmds.getAttr("b.visibility", time=frame), shown[k])
                    self.assertEqual(cmds.getAttr("a.still", time=frame),      still)
                self.assertEqual(set(cmds.keyTangent("b_visibility", query=True, outTangentType=True)), {"step"})
        np.testing.assert_array_equal(np.ravel(clip["a"].amount), amounts)

    def test_the_scene_evaluates_them_at_its_current_time(self):
        clip  = _clip()
        nodes = Transform.create_hierarchy(clip)
        want  = clip.frames.world_matrix
        for k in range(clip.frame_count):
            cmds.currentTime(clip.start_frame + k)
            for n, node in enumerate(nodes):
                got = np.array(node.get_matrix(world_space=True)).reshape(4, 4)
                np.testing.assert_allclose(got, want[k, n], atol=1e-9)


# ---------------------------------------------------------------------------------------------
class TestFrameForFrame(_Case):
    """Key k lands on frame ``start_frame + k`` whatever the scene's rate."""

    def test_key_k_lands_on_start_frame_plus_k(self):
        for start in (1001, 0, -5):
            with self.subTest(start=start):
                self.new_scene()
                clip                  = _two_transforms(frames=3)
                clip.start_frame      = start
                clip["a"].translate_x = [1, 2, 3]
                Transform.create_hierarchy(clip)
                self.assertEqual(_frames("a_translateX"), [start, start + 1, start + 2])

    def test_another_fps_logs_one_warning_naming_both(self):
        clip = _clip(fps=30.0)
        with self.assertLogs("rig.nodetypes.transform", level="WARNING") as logs:
            nodes = Transform.create_hierarchy(clip)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("30 fps", logs.records[0].getMessage())
        self.assertIn("24 fps", logs.records[0].getMessage())
        self.assertEqual(_frames("root_translateX"), [float(f) for f in range(1001, 1007)])
        self.assert_worlds(nodes, clip)

    def test_load_hierarchy_warns_too(self):
        with self.assertLogs("rig.nodetypes.transform", level="WARNING") as logs:
            Joint.load_hierarchy(_clip(fps=48.0))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("48 fps", logs.records[0].getMessage())

    def test_the_scene_s_own_rate_logs_nothing(self):
        clip = _clip(fps=24.0)
        with self.assertNoLogs("rig.nodetypes.transform", level="WARNING"):
            Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), _moving_curves())

    def test_a_clip_that_makes_no_key_warns_too(self):
        still  = _two_transforms()
        one    = _two_transforms(frames=1)
        orient = _two_transforms(frames=3)
        orient["b"].joint_orient_y = [0, 10, 20]  # a transform has none to key
        for label, clip in (("flat", still), ("one frame", one), ("no plug to key", orient)):
            with self.subTest(label):
                clip.fps = 30.0
                with self.assertLogs("rig.nodetypes.transform", level="WARNING") as logs:
                    Transform.create_hierarchy(clip)
                self.assertEqual(len(logs.records), 1)
                self.assertIn("30 fps", logs.records[0].getMessage())
                self.assertIn("24 fps", logs.records[0].getMessage())
        self.assertEqual(_curves(), [])

    def test_a_rate_near_the_scene_s_warns(self):
        clip = _clip(fps=23.976)
        with self.assertLogs("rig.nodetypes.transform", level="WARNING") as logs:
            Transform.create_hierarchy(clip)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("23.976 fps", logs.records[0].getMessage())

    def test_the_time_unit_and_the_playback_range_are_not_touched(self):
        clip = _clip(fps=30.0)
        cmds.playbackOptions(min=10, max=20, animationStartTime=5, animationEndTime=25)
        cmds.currentTime(12)
        with self.assertLogs("rig.nodetypes.transform", level="WARNING"):
            Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), _moving_curves())
        self.assertEqual(cmds.currentUnit(query=True, time=True), "film")
        self.assertEqual(cmds.playbackOptions(query=True, min=True), 10)
        self.assertEqual(cmds.playbackOptions(query=True, max=True), 20)
        self.assertEqual(cmds.playbackOptions(query=True, animationStartTime=True), 5)
        self.assertEqual(cmds.playbackOptions(query=True, animationEndTime=True), 25)
        self.assertEqual(cmds.currentTime(query=True), 12)

    def test_a_scene_at_another_rate(self):
        self.addCleanup(cmds.currentUnit, time="film")
        cmds.currentUnit(time="ntsc")
        clip = _clip(fps=30.0)
        with self.assertNoLogs("rig.nodetypes.transform", level="WARNING"):
            nodes = Transform.create_hierarchy(clip)
        self.assertEqual(_frames("root_translateX"), [float(f) for f in range(1001, 1007)])
        self.assert_worlds(nodes, clip)
        clip.fps = 24.0
        with self.assertLogs("rig.nodetypes.transform", level="WARNING") as logs:
            Transform.create_hierarchy(clip, uuids=False)
        self.assertIn("24 fps", logs.records[0].getMessage())
        self.assertIn("30 fps", logs.records[0].getMessage())

    def test_a_rate_written_short_is_the_scene_s(self):
        self.addCleanup(cmds.currentUnit, time="film")
        cmds.currentUnit(time="23.976fps")
        clip = _clip(fps=23.976)
        with self.assertNoLogs("rig.nodetypes.transform", level="WARNING"):
            Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), _moving_curves())


# ---------------------------------------------------------------------------------------------
class TestTangents(_Case):
    """The tangents are the clip's: linear, as a clip reads a straight line between two rows,
    whatever Maya's global default is (the decision of 2026-12-19)."""

    def setUp(self):
        super().setUp()
        kept = {
            "inTangentType":  cmds.keyTangent(query=True, g=True, inTangentType=True)[0],
            "outTangentType": cmds.keyTangent(query=True, g=True, outTangentType=True)[0],
        }
        self.addCleanup(cmds.keyTangent, g=True, **kept)

    def assert_tangents(self, in_type, out_type):
        self.assertEqual(_curves(), _moving_curves())
        for curve in _curves():
            self.assertEqual(set(cmds.keyTangent(curve, query=True, inTangentType=True)), {in_type}, curve)
            self.assertEqual(set(cmds.keyTangent(curve, query=True, outTangentType=True)), {out_type}, curve)

    def test_linear(self):
        Transform.create_hierarchy(_clip())
        self.assert_tangents("linear", "linear")

    def test_whatever_the_global_default(self):
        for in_type, out_type in (
            ("linear", "linear"), ("spline", "clamped"), ("flat", "step"), ("plateau", "stepnext"),
            ("autoease", "automix"), ("fast", "slow"), ("autocustom", "auto"),
        ):
            with self.subTest(in_type=in_type, out_type=out_type):
                self.new_scene()
                cmds.keyTangent(g=True, inTangentType=in_type, outTangentType=out_type)
                Transform.load_hierarchy(_clip())
                self.assert_tangents("linear", "linear")
                self.assertEqual(cmds.keyTangent(query=True, g=True, inTangentType=True), [in_type])  # left alone

    def test_key_hierarchy_keys_linear_too(self):
        clip = _clip()
        Transform.create_hierarchy(clip.frames[0])
        cmds.keyTangent(g=True, inTangentType="spline", outTangentType="clamped")
        Transform("root").key_hierarchy(clip)
        self.assert_tangents("linear", "linear")

    @unittest.skipUnless(_clip_sample.holds_frame_numbers(), "this cgmath's clip holds a row a frame only")
    def test_a_step_clip_steps(self):
        clip               = _clip()
        clip.interpolation = "step"
        Transform.create_hierarchy(clip)
        self.assert_tangents("linear", "step")


# ---------------------------------------------------------------------------------------------
class TestOneStatement(_Case):
    """Every curve in one ``List(plugs) << [AnimCurve(...), ...]``: every row planned first, and a
    clip no key can hold refused before any node is made."""

    def test_every_curve_is_one_list_statement(self):
        clip = _clip()
        with mock.patch.object(anim_keys, "inject_rows", wraps=anim_keys.inject_rows) as rows:
            Transform.create_hierarchy(clip)
        rows.assert_called_once()
        self.assertEqual(len(rows.call_args.args[0]), len(_moving_curves()))
        self.assertEqual(_curves(), _moving_curves())

    def test_a_nan_refuses_with_nothing_made(self):
        clip                 = _clip()
        clip["arm"].rotate_x = [0, 1, np.nan, 3, 4, 5]
        nodes                = sorted(cmds.ls())
        with self.assertRaisesRegex(ValueError, "AnimCurve values must be finite"):
            Transform.create_hierarchy(clip)
        self.assertEqual(sorted(cmds.ls()), nodes)

    def test_without_the_undo_plugin_nothing_is_made(self):
        clip  = _clip()
        nodes = sorted(cmds.ls())
        with mock.patch.object(plugins, "_fast_path_ready", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "undo plug-in"):
                Transform.create_hierarchy(clip)
        self.assertEqual(sorted(cmds.ls()), nodes)


# ---------------------------------------------------------------------------------------------
class TestOneUndoStep(UndoWalk, _Case):
    """The curves and their keys are in the build's one undo step."""

    def test_one_undo_takes_nodes_and_curves_and_redo_brings_them_back(self):
        for label, call, step in (
            ("create_hierarchy", Transform.create_hierarchy, "rig.Transform.create_hierarchy"),
            ("Joint.create_hierarchy", Joint.create_hierarchy, "rig.Joint.create_hierarchy"),
            ("load_hierarchy", Transform.load_hierarchy, "rig.Transform.load_hierarchy"),
            ("Joint.load_hierarchy", Joint.load_hierarchy, "rig.Joint.load_hierarchy"),
        ):
            with self.subTest(label):
                self.new_scene()
                clip = _clip()
                cmds.flushUndo()
                before = self.scene_state()
                nodes  = call(clip)
                after  = self.scene_state()
                self.assertEqual(_curves(), _moving_curves())
                self.assertEqual(self.undo_name(), step)
                self.undo_steps(1)
                self.assert_state_equal(self.scene_state(), before)
                self.assertEqual(_curves(), [])
                self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True))
                self.redo_steps(1)
                self.assert_state_equal(self.scene_state(), after)
                self.assert_worlds(nodes, clip)
                self.assertEqual(self.undo_name(), step)

    def test_a_walk_back_and_forth_ends_where_it_started(self):
        clip = _clip()
        cmds.flushUndo()
        nodes = Transform.create_hierarchy(clip, parent=Transform.create(name="grp1"), world_space=True)
        for _ in range(2):
            self.undo_all()
            self.assertEqual(cmds.ls(type="joint"), [])
            self.redo_all()
        self.assert_worlds(nodes, clip)


# ---------------------------------------------------------------------------------------------
class TestSelection(_Case):
    """The selection behaves as it does without keys."""

    def test_create_hierarchy_selects_its_nodes_not_the_curves(self):
        clip = _clip()
        Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), _moving_curves())
        self.assertEqual(cmds.ls(selection=True), _NAMES)

    def test_load_hierarchy_leaves_it_as_it_was(self):
        clip = _clip()
        for name in ("c", "b", "a"):
            Transform.create(name=name)
        cmds.select("c", "a")
        Transform.load_hierarchy(clip)
        self.assertEqual(_curves(), _moving_curves())
        self.assertEqual(cmds.ls(orderedSelection=True), ["c", "a"])


# ---------------------------------------------------------------------------------------------
class TestContainer(UndoWalk, _Case):
    """The curves join a ``with container()`` scope as the nodes do."""

    def assert_members(self, box):
        members = set(cmds.container(str(box), query=True, nodeList=True))
        self.assertEqual(members, {*_NAMES, "probeShape", *_moving_curves()})

    def test_the_curves_join_with_the_nodes(self):
        for label, call in (("create_hierarchy", Transform.create_hierarchy), ("load_hierarchy", Joint.load_hierarchy)):
            with self.subTest(label):
                self.new_scene()
                clip = _clip()
                with container("box") as box:
                    nodes = call(clip)
                self.assert_members(box)
                self.assert_worlds(nodes, clip)

    def test_one_undo_takes_them_out_and_redo_brings_them_back(self):
        clip = _clip()
        with container("box") as box:
            nodes = Transform.create_hierarchy(clip)
        self.undo_steps(1)
        self.assertEqual(_curves(), [])
        self.assertEqual(cmds.container(str(box), query=True, nodeList=True) or [], [])
        self.redo_steps(1)
        self.assert_members(box)
        self.assert_worlds(nodes, clip)

    def test_container_false_leaves_them_out_with_the_nodes(self):
        for label, call in (("create_hierarchy", Transform.create_hierarchy), ("load_hierarchy", Joint.load_hierarchy)):
            with self.subTest(label):
                self.new_scene()
                clip = _clip()
                with container("box") as box:
                    Transform.create(name="other")
                    call(clip, container=False)
                self.assertEqual(cmds.container(str(box), query=True, nodeList=True), ["other"])
                self.assertEqual(_curves(), _moving_curves())

    def test_container_false_in_a_locked_scope_makes_them_all(self):
        clip = _clip()
        with container("arm_rig"):
            cmds.lockNode("arm_rig", lock=True)
            try:
                Transform.create_hierarchy(clip, container=False)
            finally:
                cmds.lockNode("arm_rig", lock=False)
        self.assertEqual(_curves(), _moving_curves())

    def test_the_keys_of_a_create_follow_its_container_flag(self):
        with container("box") as box:
            Transform.create(name="joined", tx=AnimCurve([0, 1]))
            Transform.create(name="kept_out", container=False, tx=AnimCurve([0, 1]))
        self.assertEqual(sorted(cmds.container(str(box), query=True, nodeList=True)), ["joined", "joined_translateX"])
        self.assertEqual(_curves(), ["joined_translateX", "kept_out_translateX"])

    def test_the_keys_of_a_create_that_tracks_what_it_makes_join_with_it(self):
        data = Transform.create(name="a").serialize()
        cmds.delete("a")
        with container("box") as box:
            Transform.create(data, tx=AnimCurve([0, 1]))
        self.assertEqual(sorted(cmds.container(str(box), query=True, nodeList=True)), ["a", "a_translateX"])

    def test_keys_written_in_a_scope_join_it(self):
        """guard: outside a create, a new curve registers itself."""
        node = Transform.create(name="a")
        with container("box") as box:
            node.tx << AnimCurve([0, 1])
        self.assertEqual(cmds.container(str(box), query=True, nodeList=True), ["a_translateX"])

    def test_a_locked_scope_takes_nothing(self):
        """guard: refused before the create."""
        clip = _clip()
        with container("arm_rig"):
            cmds.lockNode("arm_rig", lock=True)
            try:
                nodes = sorted(cmds.ls())
                with self.assertRaisesRegex(InjectionError, "cannot add a node to 'arm_rig': it is locked"):
                    Transform.create_hierarchy(clip)
                self.assertEqual(sorted(cmds.ls()), nodes)
            finally:
                cmds.lockNode("arm_rig", lock=False)


# ---------------------------------------------------------------------------------------------
class TestParent(_Case):
    """``parent=``: the clip's values under it, or with ``world_space=True`` its world matrices,
    the roots solved on every frame."""

    @staticmethod
    def _rig_grp(scale=1):
        grp = Transform.create(name="rig_grp")
        grp.t.set(10, -3, 7)
        grp.r.set(30, 40, 50)
        grp.s.set(scale, scale, scale)
        return grp

    def test_world_space_is_the_clip_s_on_every_frame(self):
        for label, call in (("create_hierarchy", Transform.create_hierarchy), ("load_hierarchy", Joint.load_hierarchy)):
            for given in ("rig_grp", "the node"):
                with self.subTest(label, parent=given):
                    self.new_scene()
                    clip  = _clip()
                    grp   = self._rig_grp()
                    nodes = call(clip, parent=grp if given == "the node" else "rig_grp", world_space=True)
                    self.assertEqual(nodes[0].get_long_name(), "|rig_grp|root")
                    self.assert_worlds(nodes, clip)

    def test_world_space_takes_the_parent_s_scale_from_the_first_root_on(self):
        """cgmath lines a new node up in a clip's blocks when a solve first reads it, and that read
        takes its scale from the blocks before the line-up: a stand-in left to it loses the
        parent's scale on the first root's solve."""
        clip                  = _two_transforms(frames=3)
        clip["a"].rotate_y    = [0, 40, 80]
        clip["b"].translate_x = [1, 2, 3]
        nodes                 = Transform.create_hierarchy(clip, parent=self._rig_grp(scale=2), world_space=True)
        self.assert_worlds(nodes, clip)
        self.assertAlmostEqual(cmds.getAttr(f"{nodes[0].get_long_name()}.sy", time=2), 0.5, places=9)

    def test_world_space_with_a_joint_that_does_not_compensate(self):
        clip = _clip()
        for node in clip:
            node.segment_scale_compensate = False
        nodes = Transform.create_hierarchy(clip, parent=self._rig_grp(scale=2), world_space=True)
        self.assert_worlds(nodes, clip)
        self.assertEqual(len(_curves()), 17)

    def test_world_space_keys_the_channels_as_they_were_solved(self):
        clip               = _two_transforms(frames=3)
        clip["a"].rotate_y = [0, 40, 80]
        nodes              = Transform.create_hierarchy(clip, parent=self._rig_grp(), world_space=True)
        self.assert_worlds(nodes, clip)
        self.assertEqual(_curves(), ["a_rotateX", "a_rotateY", "a_rotateZ"])
        self.assertEqual(cmds.getAttr(f"{nodes[1].get_long_name()}.ty"), 2.0)

    def test_world_space_leaves_a_solve_s_round_off_flat(self):
        """A root that turns comes back with its scale 1 give or take 1e-15: no curve."""
        clip             = _two_transforms(frames=40)
        clip["a"].rotate = np.cumsum(np.random.default_rng(8).uniform(-30, 30, (40, 1, 3)), axis=0)
        nodes            = Transform.create_hierarchy(clip, parent=self._rig_grp(scale=2), world_space=True)
        self.assertEqual(_curves(), ["a_rotateX", "a_rotateY", "a_rotateZ"])
        self.assert_worlds(nodes, clip)

    def test_world_space_still_keys_what_really_changes(self):
        clip              = _two_transforms(frames=3)
        clip["a"].scale_x = [1, 1 + 1e-9, 1]
        Transform.create_hierarchy(clip, parent=self._rig_grp(), world_space=True)
        self.assertEqual(_curves(), ["a_scaleX"])

    def test_the_round_off_of_a_large_value_is_flat_too(self):
        """A root under a scale of 1e-5 holds a scale of 1e5, its round-off above 1e-12."""
        clip             = _two_transforms(frames=40)
        clip["a"].rotate = np.cumsum(np.random.default_rng(8).uniform(-30, 30, (40, 1, 3)), axis=0)
        nodes            = Transform.create_hierarchy(clip, parent=self._rig_grp(scale=1e-5), world_space=True)
        self.assertEqual(_curves(), ["a_rotateX", "a_rotateY", "a_rotateZ"])
        self.assert_worlds(nodes, clip)

    def test_only_a_solve_has_a_round_off(self):
        """Any difference still counts on a root the default takes as it is, and on a node below a
        root that is solved."""
        for label, name, world_space in (("the root, as it is", "a", False), ("below a solved root", "b", True)):
            with self.subTest(label):
                self.new_scene()
                clip                   = _two_transforms(frames=3)
                clip[name].translate_z = [0, 1e-13, 0]
                Transform.create_hierarchy(clip, parent=self._rig_grp(), world_space=world_space)
                self.assertEqual(_curves(), [f"{name}_translateZ"])

    def test_the_default_takes_the_clip_s_values_under_the_parent(self):
        clip  = _clip()
        grp   = self._rig_grp(scale=2)
        nodes = Transform.create_hierarchy(clip, parent=grp)
        self.assertEqual(_curves(), _moving_curves())
        self.assert_worlds(nodes, clip, clip.frames.world_matrix @ np.reshape(cmds.getAttr("rig_grp.wm[0]"), (4, 4)))

    def test_two_roots(self):
        one, two = _two_transforms(("a", "b")), _two_transforms(("c", "d"))
        data                  = HierarchyData([node.copy() for node in (*one.frames[0], *two.frames[0])])
        clip                  = ClipData(data, frames=3, start_frame=1)
        clip["a"].rotate_y    = [0, 40, 80]
        clip["d"].translate_x = [1, 2, 3]
        nodes                 = Transform.create_hierarchy(clip, parent=self._rig_grp(scale=3), world_space=True)
        self.assertEqual([n.get_long_name() for n in nodes[:2]], ["|rig_grp|a", "|rig_grp|a|b"])
        self.assert_worlds(nodes, clip)

    def test_a_parent_the_clip_was_taken_from(self):
        """The node keeps its uuid in the clip: the stand-in does not take the column it holds."""
        _skeleton()
        clip                   = ClipData(Node("root").serialize_hierarchy(), frames=4, start_frame=1)
        clip["spine"].rotate_y = [0, 30, 60, 90]
        clip.add_prefix("b_")
        cmds.setAttr("root.tx", 5)
        nodes = Transform.create_hierarchy(clip, parent="spine", world_space=True, uuids=False)
        self.assertEqual(nodes[0].get_long_name(), "|root|spine|b_root")
        self.assert_worlds(nodes, clip)

    def test_a_parent_that_moves_is_taken_where_it_is_at_the_build(self):
        clip               = _two_transforms(frames=5)
        clip["a"].rotate_y = [0, 20, 40, 60, 80]
        grp                = self._rig_grp()
        cmds.setKeyframe("rig_grp", attribute="translateX", time=1, value=0)
        cmds.setKeyframe("rig_grp", attribute="translateX", time=5, value=8)
        cmds.currentTime(3)
        nodes = Transform.create_hierarchy(clip, parent=grp, world_space=True)
        moved = [np.reshape(cmds.getAttr("rig_grp.wm[0]", time=frame), (4, 4)) for frame in range(1, 6)]
        taken = np.linalg.inv(moved[2]) @ np.array(moved)  # how far the parent is from the build's frame
        self.assert_worlds(nodes, clip, clip.frames.world_matrix @ taken[:, None])
        self.assertGreater(np.abs(taken[0] - np.eye(4)).max(), 1.0)

    def test_a_plain_hierarchy_under_a_parent(self):
        """guard: the stand-in's new uuid changes nothing for one pose."""
        root = _skeleton()
        data = root.serialize_hierarchy()
        cmds.delete("root")
        nodes = Transform.create_hierarchy(data, parent=self._rig_grp(), world_space=True)
        for node, source in zip(nodes, data):
            world = np.reshape(cmds.getAttr(f"{node.get_long_name()}.worldMatrix[0]"), (4, 4))
            np.testing.assert_allclose(world, source.world_matrix, atol=1e-9)


# ---------------------------------------------------------------------------------------------
class TestCompensation(UndoWalk, _Case):
    """A clip's joints evaluate what its world matrices hold: one whose segment scale compensate is
    on takes its parent's scale out, on every frame."""

    @staticmethod
    def _chain(frames=6):
        """root > spine > arm > hand, joints as ``Joint.create`` makes them (they compensate), the
        spine and the arm stretching, as a clip; the scene left empty."""
        root  = Joint.create(name="root")
        spine = Joint.create(name="spine", parent=root)
        arm   = Joint.create(name="arm",   parent=spine)
        hand  = Joint.create(name="hand",  parent=arm)
        root.t.set(1, 2, 3)
        spine.t.set(0, 5, 0)
        arm.t.set(3, 0, 1)
        hand.t.set(2, 0, 0)
        spine.jointOrient.set(10, 20, 30)
        clip                   = ClipData(root.serialize_hierarchy(), frames=frames, start_frame=1)
        line                   = np.linspace(0, 1, frames)
        clip["root"].rotate_y  = 120 * line
        clip["spine"].rotate_x = 40 * line
        clip["spine"].scale_x  = 1 + line
        clip["spine"].scale_y  = 1 + 2 * line
        clip["arm"].rotate_y   = 70 * line
        clip["arm"].scale_z    = 1 - 0.5 * line
        cmds.delete("root")
        return clip

    @staticmethod
    def _input(plug):
        return cmds.listConnections(plug, source=True, destination=False, plugs=True)

    def _chain_without_its_root_s_compensation(self):
        clip                                  = self._chain()
        clip["root"].segment_scale_compensate = False
        return clip

    def test_a_joint_under_a_joint_whose_scale_changes(self):
        for label, call in (("create_hierarchy", Transform.create_hierarchy), ("load_hierarchy", Joint.load_hierarchy)):
            with self.subTest(label):
                self.new_scene()
                clip  = self._chain()
                nodes = call(clip)
                self.assert_worlds(nodes, clip)
                self.assertIsNone(self._input("root.inverseScale"))
                for child, up in (("spine", "root"), ("arm", "spine"), ("hand", "arm")):  # as cmds.parent wires it
                    self.assertEqual(self._input(f"{child}.inverseScale"), [f"{up}.scale"], child)

    def test_a_joint_that_does_not_compensate_is_not_wired(self):
        clip                                 = self._chain()
        clip["arm"].segment_scale_compensate = False
        nodes                                = Transform.create_hierarchy(clip)
        self.assertIsNone(self._input("arm.inverseScale"))
        self.assertEqual(self._input("hand.inverseScale"), ["arm.scale"])
        self.assert_worlds(nodes, clip)

    def test_a_joint_under_a_transform_is_left_as_maya_leaves_it(self):
        """guard: ``cmds.parent`` wires no transform's scale, so the joint lands where it was. cgmath
        takes that scale out too, so it is not at the clip's ``world_matrix``."""
        grp = Transform.create(name="grp")
        grp.s.set(2, 2, 2)
        Joint.create(name="j", parent=grp, tx=1)
        Joint.create(name="k", parent="grp|j", tx=1)
        was  = cmds.getAttr("k.worldMatrix[0]")
        clip = ClipData(grp.serialize_hierarchy(), frames=3, start_frame=1)
        cmds.delete("grp")
        Transform.create_hierarchy(clip)
        self.assertIsNone(self._input("j.inverseScale"))
        self.assertEqual(cmds.getAttr("k.worldMatrix[0]"), was)
        self.assertGreater(np.abs(np.reshape(was, (4, 4)) - clip.frames.world_matrix[0, 2]).max(), 0.5)

    def test_world_space_under_any_scale(self):
        def group(scale):
            return Transform.create(name="up", tx=10, ry=30, sx=scale[0], sy=scale[1], sz=scale[2])

        def below(scale):
            return Transform.create(name="up", tx=5, rz=20, parent=group(scale))

        def joint(scale):
            return Joint.create(name="up", tx=3, sx=scale[0], sy=scale[1], sz=scale[2])

        def below_a_joint(scale):
            return Joint.create(name="low", tx=3, parent=joint(scale))

        for label, make, scale in (
            ("no scale", group, (1, 1, 1)), ("uniform", group, (2, 2, 2)), ("small", group, (0.01, 0.01, 0.01)),
            ("uneven", group, (2, 1, 3)), ("a mirror", group, (-1, 1, 1)), ("from above", below, (2, 2, 2)),
            ("a joint", joint, (2, 2, 2)), ("below a joint", below_a_joint, (2, 2, 2)),
        ):
            with self.subTest(label):
                self.new_scene()
                clip  = self._chain()
                nodes = Joint.create_hierarchy(clip, parent=make(scale), world_space=True)
                self.assert_worlds(nodes, clip)
                self.assertEqual(self._input(f"{nodes[1].get_long_name()}.inverseScale"), ["root.scale"])

    def test_a_solved_root_holds_the_scale_its_solve_took_out(self):
        """A plain value: with the scale from above, the parent's own plug does not hold it."""
        grp = Transform.create(name="up", parent=Transform.create(name="top", sx=2, sy=2, sz=2))
        got = Joint.create_hierarchy(self._chain(), parent=grp, world_space=True)[0].get_long_name()
        self.assertIsNone(self._input(f"{got}.inverseScale"))
        np.testing.assert_allclose(cmds.getAttr(f"{got}.inverseScale")[0], (2, 2, 2), atol=1e-12)
        np.testing.assert_allclose(cmds.getAttr(f"{got}.scale")[0], (1, 1, 1), atol=1e-12)
        self.assertEqual(cmds.getAttr(f"{got}.segmentScaleCompensate"), True)

    def test_a_solved_root_that_does_not_compensate(self):
        """The first joint of an FBX: its solve takes the parent's scale into its own, so its joints
        no longer find what they take out on its plug, and hold it. Plain here: 1."""
        clip  = self._chain_without_its_root_s_compensation()
        up    = Transform.create(name="up", sx=2, sy=2, sz=2)
        nodes = Joint.create_hierarchy(clip, parent=up, world_space=True)
        self.assert_worlds(nodes, clip)
        spine = nodes[1].get_long_name()
        self.assertIsNone(self._input(f"{spine}.inverseScale"))
        self.assertEqual(cmds.getAttr(f"{spine}.inverseScale")[0], (1, 1, 1))
        self.assertAlmostEqual(cmds.getAttr(f"{nodes[0].get_long_name()}.sx"), 0.5, places=12)
        self.assertEqual(cmds.getAttr(f"{spine}.segmentScaleCompensate"), True)

    def test_its_scale_is_keyed_on_the_joints_that_take_it_out(self):
        """A flat scale is a plain value there too, and its keys go in the one statement."""
        clip                 = self._chain_without_its_root_s_compensation()
        clip["root"].scale_y = 2.0
        clip["root"].scale_x = 1 + np.linspace(0, 1, 6)
        up                   = Transform.create(name="up", sx=2, sy=2, sz=2)
        with mock.patch.object(anim_keys, "inject_rows", wraps=anim_keys.inject_rows) as rows:
            nodes = Joint.create_hierarchy(clip, parent=up, world_space=True)
        rows.assert_called_once()
        self.assert_worlds(nodes, clip)
        spine = nodes[1].get_long_name()
        keys  = [str(curve) for curve in AnimCurve.of(nodes[1])]
        self.assertIn("spine_inverseScaleX", keys)
        self.assertNotIn("spine_inverseScaleY", keys)
        self.assertEqual(cmds.getAttr(f"{spine}.inverseScaleY"), 2.0)
        held = cmds.keyframe("spine_inverseScaleX", query=True, valueChange=True)
        np.testing.assert_allclose(held, clip["root"].scale_x.ravel())

    def test_a_held_scale_that_moves_late_takes_the_tangents_every_key_takes(self):
        """Keyed on every frame, the held ones too, with the tangents every key takes: the
        clip's, linear, whatever Maya's global default is."""
        kept = {
            "inTangentType":  cmds.keyTangent(query=True, g=True, inTangentType=True)[0],
            "outTangentType": cmds.keyTangent(query=True, g=True, outTangentType=True)[0],
        }
        self.addCleanup(cmds.keyTangent, g=True, **kept)
        cmds.keyTangent(g=True, inTangentType="flat", outTangentType="step")
        clip                 = self._chain_without_its_root_s_compensation()
        clip["root"].scale_x = [1, 1, 1, 1, 1, 2]
        up                   = Transform.create(name="up", sx=2, sy=2, sz=2)
        nodes                = Joint.create_hierarchy(clip, parent=up, world_space=True)
        self.assert_worlds(nodes, clip)
        curve = "spine_inverseScaleX"
        self.assertEqual(cmds.keyframe(curve, query=True, valueChange=True),           [1, 1, 1, 1, 1, 2])
        self.assertEqual(set(cmds.keyTangent(curve, query=True, inTangentType=True)),  {"linear"})
        self.assertEqual(set(cmds.keyTangent(curve, query=True, outTangentType=True)), {"linear"})

    def test_a_parent_that_leaves_the_scale_alone_keeps_the_wire(self):
        """Under no scale a root that does not compensate keeps its scale: its plug holds it."""
        clip  = self._chain_without_its_root_s_compensation()
        nodes = Joint.create_hierarchy(clip, parent=Transform.create(name="up", ry=40), world_space=True)
        self.assert_worlds(nodes, clip)
        self.assertEqual(self._input(f"{nodes[1].get_long_name()}.inverseScale"), ["root.scale"])

    def test_the_default_space_takes_nothing_from_the_parent(self):
        """The roots take the clip's values as they are: they hold no inverse scale, and each world
        matrix is the clip's under the parent's."""
        for label, make in (("a transform", Transform), ("a joint", Joint)):
            with self.subTest(label):
                self.new_scene()
                clip  = self._chain()
                up    = make.create(name="up", tx=3, sx=2, sy=2, sz=2)
                nodes = Joint.create_hierarchy(clip, parent=up)
                root  = nodes[0].get_long_name()
                self.assertIsNone(self._input(f"{root}.inverseScale"))
                self.assertEqual(cmds.getAttr(f"{root}.inverseScale")[0], (1, 1, 1))
                self.assert_worlds(nodes, clip, clip.frames.world_matrix @ np.reshape(cmds.getAttr("up.wm[0]"), (4, 4)))

    def test_one_undo_takes_them_out_and_redo_brings_them_back(self):
        clip = self._chain()
        grp  = Transform.create(name="up", sx=2, sy=2, sz=2)
        cmds.flushUndo()
        before = self.scene_state()
        nodes  = Joint.create_hierarchy(clip, parent=grp, world_space=True)
        after  = self.scene_state()
        self.undo_steps(1)
        self.assert_state_equal(self.scene_state(), before)
        self.redo_steps(1)
        self.assert_state_equal(self.scene_state(), after)
        self.assert_worlds(nodes, clip)
        np.testing.assert_allclose(cmds.getAttr(f"{nodes[0].get_long_name()}.inverseScale")[0], (2, 2, 2), atol=1e-12)

    def test_a_plain_hierarchy_wires_nothing(self):
        """guard: the page's gotcha stands for one pose, for a rest pose, and for a clip that holds
        no frames."""
        root = Joint.create(name="root")
        Joint.create(name="tip", parent=root, tx=1)
        data = root.serialize_hierarchy()
        cmds.delete("root")
        for label, pose in (("plain", data), ("no frames", ClipData(data))):
            with self.subTest(label):
                self.new_scene()
                up    = Transform.create(name="up", sx=2, sy=2, sz=2)
                nodes = Joint.create_hierarchy(pose, parent=up, world_space=True)
                self.assertIsNone(self._input(f"{nodes[1].get_long_name()}.inverseScale"))
                self.assertEqual(cmds.getAttr(f"{nodes[0].get_long_name()}.inverseScale")[0], (1, 1, 1))


# ---------------------------------------------------------------------------------------------
class TestTheClipIsLeftAsItWas(_Case):
    """The build works on a copy: the clip's blocks and names are as they were."""

    def test_after_a_build_under_a_parent(self):
        clip     = _clip()
        channels = ("scale", "rotate", "translate", "rotate_axis", "joint_orient")
        blocks   = {channel: np.array(getattr(clip.frames, channel)) for channel in channels}
        Transform.create_hierarchy(clip, parent=Transform.create(name="grp1"), world_space=True)
        self.assertEqual(len(_curves()), len(_moving_curves()))
        self.assertEqual(clip.name, _NAMES)
        self.assertIsNone(clip[0].parent_uuid)
        for channel in channels:
            np.testing.assert_array_equal(getattr(clip.frames, channel), blocks[channel], channel)

    def test_after_a_keying(self):
        """`key_hierarchy` too: the names of its copy hold the Maya nodes, the clip's its own."""
        clip   = _clip()
        nodes  = Transform.create_hierarchy(clip.frames[0])
        blocks = np.array(clip.frames.rotate)
        nodes[0].key_hierarchy(clip)
        self.assertEqual(clip.name, _NAMES)
        self.assertTrue(all(type(node.name) is str for node in clip.list))
        np.testing.assert_array_equal(clip.frames.rotate, blocks)


# ---------------------------------------------------------------------------------------------
class TestWithoutKeys(_Case):
    """A plain HierarchyData builds a clip without keys."""

    def test_a_locator_under_a_non_uniform_scale_takes_no_shear(self):
        """A plain build too: it goes under its parent as it is, so no solve of cmds.parent's
        leaves a shear that no value sets back (a turned parent over a non-uniform scale)."""
        root = _skeleton()
        data = root.serialize_hierarchy()
        cmds.delete("root")
        Transform.create_hierarchy(data, parent=Transform.create(name="up", sx=2, sy=1, sz=3, ry=40, rz=30))
        self.assertEqual(cmds.getAttr("probe.shear")[0], (0.0, 0.0, 0.0))
        self.assertEqual(cmds.getAttr("probe.t")[0], (0.0, 1.0, 1.0))

    def test_the_pose_of_one_frame(self):
        """The pose of one frame of a clip is a plain HierarchyData, by its index or by its frame
        number: the nodes as on that frame, no key, from `create_hierarchy` and `load_hierarchy`.
        The pose is a live view of the clip, and the build works on a copy: the clip is as it
        was."""
        root                     = _skeleton()
        clip                     = ClipData(root.serialize_hierarchy(), frames=3, start_frame=1001)
        clip["root"].translate_x = [1, 2, 3]
        cmds.delete("root")
        for label, pose, want in (("frames[i]", clip.frames[2], 3.0), ("at(n)", clip.at(1002), 2.0)):
            for build in (Transform.create_hierarchy, Transform.load_hierarchy):
                with self.subTest(label, build=build.__name__):
                    self.new_scene()
                    self.assertIsInstance(pose, HierarchyData)
                    nodes = build(pose)
                    self.assertEqual([n.get_short_name() for n in nodes], _NAMES)
                    self.assertEqual(_curves(), [])
                    self.assertEqual(nodes[0].tx.get(), want)
        self.assertEqual(clip.name, _NAMES)
        np.testing.assert_array_equal(np.ravel(clip["root"].translate_x), [1, 2, 3])

    def test_one_frame_of_the_clip(self):
        """guard: a cut of one frame is a one-frame clip."""
        clip                  = _two_transforms(frames=3)
        clip["a"].translate_x = [1, 2, 3]
        nodes                 = Transform.create_hierarchy(clip.frames[1:2])
        self.assertEqual(_curves(), [])
        self.assertEqual(nodes[0].tx.get(), 2.0)


# ---------------------------------------------------------------------------------------------
class TestAPartOfAClip(_Case):
    """A part of a clip is a clip (a view of it; the decision of 2026-11-19): frames cut
    or nodes picked build and key as a whole clip does, and the clip is left as it was."""

    def _moving(self):
        clip = _clip(frames=6)
        return clip, np.array(clip.frames.rotate)

    def test_frames_cut_keep_their_frame_numbers(self):
        clip, blocks = self._moving()
        part = clip.frames[2:5]
        self.assertIsInstance(part, ClipData)
        nodes = Transform.create_hierarchy(part)
        self.assertEqual(_curves(), _moving_curves())
        for curve in _curves():
            self.assertEqual(_frames(curve), [1003.0, 1004.0, 1005.0], curve)
        self.assertLessEqual(np.abs(_worlds(nodes, part) - clip.frames.world_matrix[2:5]).max(), 1e-9)
        np.testing.assert_array_equal(clip.frames.rotate, blocks)
        self.assertEqual((clip.frame_count, clip.start_frame), (6, 1001))

    def test_nodes_picked_build_alone_and_one_whose_parent_is_left_out_is_a_root(self):
        for label, pick in (("names", lambda clip: clip[["spine", "arm"]]), ("match", lambda clip: clip.match("*p*"))):
            with self.subTest(label):
                self.new_scene()
                clip, blocks = self._moving()
                part = pick(clip)
                self.assertIsInstance(part, ClipData)
                nodes = Transform.create_hierarchy(part)
                names = [node.get_long_name() for node in nodes]
                self.assertEqual(names, {"names": ["|spine", "|spine|arm"], "match": ["|spine", "|grp", "|grp|probe"]}[label])
                kept = [name.rsplit("|", 1)[-1] for name in names]
                self.assertEqual(_curves(), sorted(c for c in _moving_curves() if c.split("_")[0] in kept))
                for name in kept:
                    for column in _MOVING[name]:
                        keys = cmds.keyframe(f"{name}_{_attr(column)}", query=True, valueChange=True)
                        np.testing.assert_allclose(keys, np.ravel(getattr(clip[name], column)), atol=1e-9)
                np.testing.assert_array_equal(clip.frames.rotate, blocks)
                self.assertEqual(clip.name, _NAMES)

    def test_a_part_keys_the_nodes_it_names(self):
        """`key_hierarchy` takes a part as it takes a clip: by name, the picked nodes alone."""
        clip, _ = self._moving()
        nodes = Transform.create_hierarchy(clip.frames[0])
        keyed = nodes[0].key_hierarchy(clip[["spine", "arm"]], index=False)
        self.assertEqual([node.get_short_name() for node in keyed], ["spine", "arm"])
        self.assertEqual(_curves(), sorted(c for c in _moving_curves() if c.split("_")[0] in ("spine", "arm")))


# ---------------------------------------------------------------------------------------------
class TestOneNodeOfAClip(_Case):
    """``clip["hips"]`` is that node on every frame, no TransformData (the decision of
    2026-11-19): ``Transform.create`` refuses it naming the node on one frame, which it builds;
    ``List(clip)`` finds a clip's nodes as it finds a hierarchy's."""

    def _clip(self):
        clip                  = _two_transforms(frames=3)
        clip["b"].translate_x = [1, 2, 3]
        return clip

    def test_create_refuses_it_naming_the_node_on_one_frame(self):
        clip = self._clip()
        refusal = (
            r"^Transform\.create\(\) takes name= and parent= as keywords, or one TransformData "
            r"\(got <'b' on 3 frames of a clip>\): a node of a clip holds every frame; give it on one frame, "
            r"clip\.frames\[i\]\['b'\], or clip\.at\(n\)\['b'\] by frame number$"
        )
        before = cmds.ls()
        for label, node in (("by name", clip["b"]), ("by index", clip[1])):
            with self.subTest(label), self.assertRaisesRegex(TypeError, refusal):
                Transform.create(node)
        self.assertEqual(cmds.ls(), before)

    def test_what_is_no_node_of_a_clip_keeps_the_plain_refusal(self):
        """guard: a clip, a part of one, the pose of a frame and a number get no hint."""
        clip = self._clip()
        for label, given in (("clip", clip), ("part", clip[["b"]]), ("pose", clip.frames[0]), ("number", 3)):
            with self.subTest(label):
                with self.assertRaises(TypeError) as caught:
                    Transform.create(given)
                self.assertRegex(str(caught.exception), r"or one TransformData \(got .+\)$")
                self.assertNotIn("a node of a clip", str(caught.exception))

    def test_the_node_on_one_frame_builds(self):
        clip = self._clip()
        for label, node, want in (
            ("frames[i][name]", clip.frames[2]["b"], 3.0),
            ("[name].frames[i]", clip["b"].frames[1], 2.0),
            ("at(n)[name]", clip.at(1)["b"], 1.0),
        ):
            with self.subTest(label):
                self.new_scene()
                made = Transform.create(node)
                self.assertEqual(made.get_short_name(), "b")
                self.assertEqual(made.tx.get(),         want)
                self.assertEqual(_curves(),             [])

    def test_a_list_of_a_clip_is_its_nodes(self):
        clip  = self._clip()
        nodes = Transform.create_hierarchy(clip.frames[0])
        for label, given in (("clip", clip), ("part", clip[["b"]]), ("pose", clip.frames[1])):
            with self.subTest(label):
                found = List(given)
                self.assertEqual([str(node) for node in found], [str(node) for node in nodes][-len(found):])
                self.assertEqual(len(found), len(given))


# ---------------------------------------------------------------------------------------------
class TestUnderANonUniformScale(_Case):
    """A locator of a clip goes under its parent as it is: its values are its local values."""

    def test_it_takes_no_shear_in_either_space(self):
        for world_space in (False, True):
            with self.subTest(world_space=world_space):
                self.new_scene()
                clip = _clip()
                up   = Transform.create(name="up", sx=2, sy=1, sz=3, ry=40, rz=30)
                Transform.create_hierarchy(clip, parent=up, world_space=world_space)
                self.assertEqual(cmds.getAttr("probe.shear")[0], (0.0, 0.0, 0.0))

    def test_its_world_matrix_is_the_clip_s(self):
        clip  = _clip()
        up    = Transform.create(name="up", sx=2, sy=1, sz=3, ry=40, rz=30)
        nodes = Transform.create_hierarchy(clip, parent=up, world_space=True)
        probe = [node.get_long_name().endswith("|probe") for node in nodes].index(True)
        self.assert_worlds(nodes[probe:probe + 1], clip, clip.frames.world_matrix[:, probe:probe + 1])


# ---------------------------------------------------------------------------------------------
class TestSkippedNodes(_Case):
    """A node that cannot be built leaves with its column: the others' keys stay their own."""

    def test_the_keys_stay_lined_up(self):
        top               = _two_transforms(frames=3)
        data              = top.frames[0].copy()
        data[1].node_type = "parentConstraint"
        data.append(Transform.create(name="c").serialize())
        cmds.delete("c")
        clip                  = ClipData(data, frames=3, start_frame=1)
        clip["a"].translate_x = [1, 2, 3]
        clip["b"].translate_x = [4, 5, 6]
        clip["c"].translate_x = [7, 8, 9]
        with self.assertLogs("rig.nodetypes.transform", level="WARNING"):
            Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), ["a_translateX", "c_translateX"])
        self.assertEqual(cmds.keyframe("c_translateX", query=True, valueChange=True), [7, 8, 9])

    def test_under_a_parent_in_world_space(self):
        """The node dropped and the roots solved in one build: what is left keeps its own keys,
        solved against the parent, and its plain values (read while the parent stands in the
        data) are its own too."""
        top               = _two_transforms(frames=3)
        data              = top.frames[0].copy()
        data[1].node_type = "parentConstraint"
        data.append(Transform.create(name="c", ty=4).serialize())
        cmds.delete("c")
        clip                  = ClipData(data, frames=3, start_frame=1)
        clip["a"].translate_x = [1, 2, 3]
        clip["b"].translate_x = [4, 5, 6]
        clip["c"].translate_x = [7, 8, 9]
        with self.assertLogs("rig.nodetypes.transform", level="WARNING"):
            nodes = Transform.create_hierarchy(clip, parent=Transform.create(name="up", tx=10, ty=1), world_space=True)
        self.assertEqual([node.get_long_name() for node in nodes], ["|up|a", "|up|c"])
        self.assertEqual(_curves(), ["a_translateX", "c_translateX"])
        self.assertEqual(cmds.keyframe("a_translateX", query=True, valueChange=True), [-9, -8, -7])
        self.assertEqual(cmds.keyframe("c_translateX", query=True, valueChange=True), [-3, -2, -1])
        self.assertEqual((cmds.getAttr("a.ty"), cmds.getAttr("c.ty")), (-1.0, 3.0))
        for frame, (a, c) in zip((1, 2, 3), ((1, 7), (2, 8), (3, 9))):
            self.assertAlmostEqual(cmds.getAttr("a.worldMatrix[0]", time=frame)[12], a, places=9)
            self.assertAlmostEqual(cmds.getAttr("c.worldMatrix[0]", time=frame)[12], c, places=9)

    def test_a_clip_with_no_node_left(self):
        """guard: every node skipped, nothing to key."""
        data              = Transform.create(name="a").serialize_hierarchy()
        data[0].node_type = "parentConstraint"
        clip              = ClipData(data, frames=3)
        cmds.delete("a")
        with self.assertLogs("rig.nodetypes.transform", level="WARNING"):
            self.assertEqual(len(Transform.create_hierarchy(clip)), 0)


# ---------------------------------------------------------------------------------------------
class TestUnits(_Case):
    """Keys read the clip's values as a plain value does: in the scene's units."""

    def test_a_scene_in_millimetres(self):
        self.addCleanup(cmds.currentUnit, linear="cm")
        cmds.currentUnit(linear="mm")
        clip                  = _two_transforms(frames=3)
        clip["a"].translate_x = [10, 20, 30]
        clip["a"].translate_y = [5, 5, 5]
        Transform.create_hierarchy(clip)
        self.assertEqual(_curves(), ["a_translateX"])
        self.assertAlmostEqual(cmds.getAttr("a.tx", time=2), 20.0, places=9)
        self.assertAlmostEqual(cmds.getAttr("a.ty"), 5.0, places=9)


# ---------------------------------------------------------------------------------------------
class TestWorldSpaceTakesABool(_Case):
    """``create_hierarchy(world_space=)`` takes a bool, through `_files.space_flag`."""

    def test_anything_else_is_a_type_error_with_nothing_made(self):
        data = Transform.create(name="a").serialize_hierarchy()
        cmds.delete("a")
        nodes = sorted(cmds.ls())
        for cls in (Transform, Joint):
            for value in (None, 1, 0, "world"):
                with self.subTest(cls=cls.__name__, value=value):
                    with self.assertRaisesRegex(
                        TypeError,
                        rf"^{cls.__name__}\.create_hierarchy: world_space= takes True or False \(how the roots' "
                        rf"values read under parent: local, or world\), not {value!r}$",
                    ):
                        cls.create_hierarchy(data, world_space=value)
                    self.assertEqual(sorted(cmds.ls()), nodes)
        self.assertEqual(Transform.create_hierarchy(data, world_space=np.True_)[0].get_short_name(), "a")


# ---------------------------------------------------------------------------------------------
_NUMBERED = _clip_sample.holds_frame_numbers()
_OLDER    = "this cgmath's clip holds a row a frame only"

# Maya's preInfinity / postInfinity enum
_CONSTANT, _LINEAR, _CYCLE, _CYCLE_RELATIVE, _OSCILLATE = 0, 1, 3, 4, 5


def _keyed(numbers=(0, 8, 24), **settings):
    """A clip of two transforms, 'b' under 'a', with a row on each frame of `numbers`: every
    scale, rotate and translate its own values on every row, b shown on every other row, and
    on b a float, a long, a bool and an enum that change. `settings` are set on the clip."""
    pose = HierarchyData([TransformData("a"), TransformData("b")])
    b    = pose["b"]
    b.set_parent("a")
    b.add_user_attribute("weight", 0.5,  attribute_type="double")
    b.add_user_attribute("count",  3,    attribute_type="long")
    b.add_user_attribute("on",     True, attribute_type="bool")
    b.add_user_attribute("mode", 1, attribute_type="enum", enum_names="a:b:c")

    rng            = np.random.default_rng(5)
    clip           = ClipData(pose, frames=list(numbers), fps=24.0)
    count          = clip.frame_count
    clip.translate = rng.normal(scale=10.0, size=(count, 2, 3))
    clip.rotate    = rng.normal(scale=40.0, size=(count, 2, 3))
    clip.scale     = rng.uniform(0.5, 2.0, size=(count, 2, 3))

    clip["b"].visibility = np.arange(count) % 2 == 0
    clip["b"].weight     = rng.normal(size=count)
    clip["b"].count      = np.arange(count) * 3
    clip["b"].on         = np.arange(count) % 2 == 1
    clip["b"].mode       = np.arange(count) % 3
    for name, value in settings.items():
        setattr(clip, name, value)
    return clip


def _infinities(curve):
    return cmds.getAttr(f"{curve}.preInfinity"), cmds.getAttr(f"{curve}.postInfinity")


@unittest.skipUnless(_NUMBERED, _OLDER)
class TestBetweenTheKeys(_Case):
    """A clip's rows sit on frame numbers, and it reads between them and past them (cgmath's
    ``ClipData(rig, frames=[0, 8, 24])``, ``clip.sample()``, ``interpolation``, the two
    infinities). Its keys land on those frames, and what Maya evaluates between two keys and
    past them is what the clip reads there (the decisions of 2026-12-19)."""

    INSIDE = np.arange(0.0, 24.25, 0.25)
    FAR    = np.arange(-60.0, 90.25, 0.25)

    def assert_plays(self, clip, asked):
        """Maya's value of every channel on every frame of `asked` is the clip's, to 1e-9."""
        want = clip.sample(asked)
        for column, name in enumerate(("a", "b")):
            for attr in ("translate", "rotate", "scale"):
                block = np.asarray(getattr(want, attr))[:, column]
                for axis, letter in enumerate("XYZ"):
                    got = [cmds.getAttr(f"{name}.{attr}{letter}", time=float(frame)) for frame in asked]
                    np.testing.assert_allclose(got, block[:, axis], rtol=0, atol=1e-9, err_msg=f"{name}.{attr}{letter}")
        got = [bool(cmds.getAttr("b.visibility", time=float(frame))) for frame in asked]
        np.testing.assert_array_equal(got, np.asarray(want["b"].visibility, dtype=bool))
        held = want.user_channels[want["b"].uuid]
        for attr in ("weight", "count", "on", "mode"):
            got = [float(cmds.getAttr(f"b.{attr}", time=float(frame))) for frame in asked]
            np.testing.assert_allclose(got, np.asarray(held[attr], dtype=float)[:, 0], rtol=0, atol=1e-9, err_msg=attr)

    def test_a_key_lands_on_the_frame_of_its_row(self):
        clip = _keyed()
        with self.assertNoLogs("rig.nodetypes.transform", level="WARNING"):
            Transform.create_hierarchy(clip)
        self.assertEqual(len(_curves()), 23)  # 18 of scale, rotate and translate, and b's 5
        for curve in _curves():
            self.assertEqual(_frames(curve), [0.0, 8.0, 24.0], curve)
            self.assertEqual(_infinities(curve), (_CONSTANT, _CONSTANT), curve)
        self.assert_plays(clip, self.INSIDE)
        self.assert_plays(clip, self.FAR)

    def test_a_frame_between_two_whole_ones(self):
        clip = _keyed((0.5, 3.25, 7, 10.75))
        Transform.create_hierarchy(clip)
        self.assertEqual(_frames("a_translateX"), [0.5, 3.25, 7.0, 10.75])
        self.assert_plays(clip, np.arange(0.5, 10.76, 0.125))

    def test_a_row_a_frame_is_keyed_as_it_was(self):
        clip = _keyed(tuple(range(1001, 1007)))
        Transform.create_hierarchy(clip)
        self.assertEqual(_frames("b_rotateY"), [float(frame) for frame in range(1001, 1007)])
        self.assert_plays(clip, np.arange(1001.0, 1006.01, 0.25))

    def test_a_step_clip_holds_the_key_before(self):
        clip = _keyed(interpolation="step")
        Transform.create_hierarchy(clip)
        for curve in _curves():
            self.assertEqual(set(cmds.keyTangent(curve, query=True, outTangentType=True)), {"step"}, curve)
        self.assert_plays(clip, self.FAR)

    def test_what_holds_a_whole_number_steps(self):
        Transform.create_hierarchy(_keyed())
        for curve in _curves():
            out = "step" if curve in ("b_visibility", "b_count", "b_on", "b_mode") else "linear"
            self.assertEqual(set(cmds.keyTangent(curve, query=True, outTangentType=True)), {out}, curve)
            self.assertEqual(set(cmds.keyTangent(curve, query=True, inTangentType=True)), {"linear"}, curve)

    def test_each_infinity(self):
        kinds = (("linear", _LINEAR), ("cycle", _CYCLE), ("cycle_relative", _CYCLE_RELATIVE), ("oscillate", _OSCILLATE))
        for kind, code in kinds:
            for interpolation in ("linear", "step"):
                with self.subTest(kind=kind, interpolation=interpolation):
                    self.new_scene()
                    clip = _keyed(interpolation=interpolation, pre_infinity=kind, post_infinity=kind)
                    Transform.create_hierarchy(clip)
                    self.assert_plays(clip, self.FAR)
                    # a curve that steps has no slope to carry on: it holds, as the clip reads it
                    steps = _CONSTANT if kind == "linear" else code
                    runs  = steps if interpolation == "step" else code
                    self.assertEqual(_infinities("a_translateX"), (runs, runs))
                    self.assertEqual(_infinities("b_weight"),     (runs, runs))
                    self.assertEqual(_infinities("b_count"),      (steps, steps))
                    # what cannot climb cycles plainly where the cycle is relative
                    flat = _CYCLE if kind == "cycle_relative" else steps
                    for curve in ("b_visibility", "b_on", "b_mode"):
                        self.assertEqual(_infinities(curve), (flat, flat), curve)

    def test_each_side_has_its_own(self):
        clip = _keyed(pre_infinity="cycle", post_infinity="linear")
        Transform.create_hierarchy(clip)
        self.assertEqual(_infinities("a_rotateZ"), (_CYCLE, _LINEAR))
        self.assertEqual(_infinities("b_visibility"), (_CYCLE, _CONSTANT))
        self.assert_plays(clip, self.FAR)

    def test_a_linear_infinity_gives_the_end_key_a_spline_tangent(self):
        """Maya carries on the end key's outer tangent, and gives a linear one no slope: a
        spline one takes the slope of the end segment, which is what the clip carries on."""
        clip = _keyed(post_infinity="linear")
        Transform.create_hierarchy(clip)
        ins  = lambda curve: cmds.keyTangent(curve, query=True, inTangentType=True)
        outs = lambda curve: cmds.keyTangent(curve, query=True, outTangentType=True)
        self.assertEqual(ins("a_translateX"),  ["linear", "linear", "linear"])
        self.assertEqual(outs("a_translateX"), ["linear", "linear", "spline"])
        self.assertEqual(outs("b_count"),      ["step", "step", "step"])
        self.new_scene()
        Transform.create_hierarchy(_keyed(pre_infinity="linear"))
        self.assertEqual(ins("a_translateX"),  ["spline", "linear", "linear"])
        self.assertEqual(outs("a_translateX"), ["linear", "linear", "linear"])

    def test_an_arc_between_rows_set_apart_is_keyed_on_every_whole_frame(self):
        """A Maya curve runs one axis at a time: a clip that turns rotate along the shorter arc
        between rows set apart is keyed through its ``sample()``."""
        clip = _keyed((0, 6, 12), rotate_interpolation="quaternion")
        Transform.create_hierarchy(clip)
        self.assertEqual(_frames("a_rotateX"), [float(frame) for frame in range(13)])
        self.assertEqual(_frames("a_translateX"), [float(frame) for frame in range(13)])
        self.assert_plays(clip, np.arange(13.0))
        self.assertEqual(clip.frame_count, 3)  # the caller's clip is left as it was
        for label, other in (
            ("a row a frame", _keyed(tuple(range(4)), rotate_interpolation="quaternion")),
            ("a step clip", _keyed((0, 6, 12), rotate_interpolation="quaternion", interpolation="step")),
            ("axis by axis", _keyed((0, 6, 12))),
        ):
            with self.subTest(label):
                self.new_scene()
                Transform.create_hierarchy(other)
                self.assertEqual(_frames("a_rotateX"), np.asarray(other.frame_numbers).tolist())

    def test_key_hierarchy_keys_the_same(self):
        clip = _keyed(pre_infinity="oscillate", post_infinity="cycle_relative")
        Transform.create_hierarchy(clip.frames[0])
        self.assertEqual(_curves(), [])
        Transform("a").key_hierarchy(clip)
        self.assertEqual(_frames("b_scaleX"), [0.0, 8.0, 24.0])
        self.assertEqual(_infinities("b_scaleX"), (_OSCILLATE, _CYCLE_RELATIVE))
        self.assert_plays(clip, self.FAR)
        # and an arc set apart on every whole frame, there too
        self.new_scene()
        arc = _keyed((0, 6, 12), rotate_interpolation="quaternion")
        Transform.create_hierarchy(arc.frames[0])
        Transform("a").key_hierarchy(arc)
        self.assertEqual(_frames("a_rotateX"), [float(frame) for frame in range(13)])
        self.assert_plays(arc, np.arange(13.0))

    def test_on_a_cgmath_before_frame_numbers_a_key_lands_frame_for_frame(self):
        """What `_clip_rows` does where a clip holds a row a frame only: key k on frame
        ``start_frame + k``, linear, held past the ends."""
        clip = _keyed((0, 8, 24), pre_infinity="cycle", post_infinity="cycle")
        with mock.patch.object(_clip_sample, "holds_frame_numbers", return_value=False):
            Transform.create_hierarchy(clip)
        for curve in _curves():
            self.assertEqual(_frames(curve), [0.0, 1.0, 2.0], curve)
            self.assertEqual(_infinities(curve), (_CONSTANT, _CONSTANT), curve)
            self.assertEqual(set(cmds.keyTangent(curve, query=True, inTangentType=True)), {"linear"}, curve)


# ---------------------------------------------------------------------------------------------
_CURVES = _clip_curves.holds_curves()
_ROWS   = "this cgmath's clip holds rows only, no curve"


def _with_curves(frames=25):
    """A clip of two joints, 'b' under 'a', a row a frame, each channel named baked from a
    curve of its own (``clip.curves``, cgmath 4.2 on): a tangent by each of Maya's names,
    slopes given, weighted handles, a hold, infinities, a visibility and user attributes.
    The clip and ``{(node, attribute, channel): curve}``."""
    from cgmath.hierarchy import AnimCurveData

    pose = HierarchyData(
        [TransformData("a", node_type="joint"), TransformData("b", node_type="joint", translate=[0.0, 4.0, 0.0])]
    )
    b = pose["b"]
    b.set_parent("a", world_space=False)
    b.add_user_attribute("weight", 0.5, attribute_type="double")
    b.add_user_attribute("on", True, attribute_type="bool")
    last = frames - 1
    rng  = np.random.default_rng(11)
    made = {}
    for at, name in enumerate(("auto", "spline", "clamped", "plateau", "linear", "flat")):
        node, letter = ("a", "b")[at % 2], "XYZ"[at % 3]
        made[(node, f"rotate{letter}", f"rotate_{letter.lower()}")] = AnimCurveData(
            rng.normal(scale=40.0, size=4), [0, 7 + at, 16, last], tangents=name
        )
    made[("a", "translateX", "translate_x")] = AnimCurveData(
        [0.0, 3.0, -1.0, 2.0], [0, 8, 16, last], in_slopes=[0.0, 0.4, -0.1, 0.2], out_slopes=[0.3, -0.2, 0.5, 0.0]
    )
    made[("a", "translateY", "translate_y")] = AnimCurveData(
        [0.0, 3.0, 1.0], [0, 12, last], in_slopes=[0.0, 0.2, -0.1], out_slopes=[0.3, -0.2, 0.0],
        in_weights=[3.0, 5.0, 2.0], out_weights=[4.0, 2.0, 3.0],
    )
    made[("b", "translateZ", "translate_z")] = AnimCurveData(
        [0.0, 2.0, 0.0], [4, 12, 20], tangents="spline", pre_infinity="oscillate", post_infinity="cycle"
    )
    made[("b", "scaleX", "scale_x")] = AnimCurveData(
        [1.0, 2.0, 1.5, 3.0], [0, 6, 15, last], in_tangents="auto", out_tangents=["auto", "step", "auto", "auto"]
    )
    made[("b", "visibility", "visibility")] = AnimCurveData([1, 0, 1],        [0, 10, 20],   tangents="step")
    made[("b", "weight", "weight")]         = AnimCurveData([0.5, 2.0, -1.0], [0, 12, last], tangents="auto")
    made[("b", "on", "on")]                 = AnimCurveData([1, 0, 1],        [0, 8, 16],    tangents="step")
    clip                                    = ClipData(pose, frames=frames, fps=24.0)
    for (node, _, channel), curve in made.items():
        clip[node].curves[channel] = curve
    return clip, made


@unittest.skipUnless(_CURVES, _ROWS)
class TestTheClipsOwnCurves(_Case):
    """A channel whose rows are baked from a curve the clip holds is keyed as that curve: its
    keys, each tangent by its name, its handles, its infinities (the decisions of
    2026-12-19). What Maya plays is what the curve reads, between the keys and past them."""

    FAR = np.arange(-30.0, 55.0, 0.25)

    def assert_curves(self, made, names=None):
        for (node, attr, _), curve in made.items():
            name  = (names or {}).get(node, node)
            found = cmds.listConnections(f"{name}.{attr}", source=True, destination=False, type="animCurve")
            label = f"{node}.{attr}"
            self.assertTrue(found, label)
            times  = cmds.keyframe(found[0], query=True, timeChange=True)
            values = cmds.keyframe(found[0], query=True, valueChange=True)
            np.testing.assert_allclose(times, curve.times, atol=1e-9, err_msg=label)
            np.testing.assert_allclose(values, curve.values, atol=1e-9, err_msg=label)
            self.assertEqual(cmds.keyTangent(found[0], query=True, weightedTangents=True)[0], curve.weighted, label)
            want = curve.evaluate(self.FAR)
            if attr in ("visibility", "on"):
                want = np.abs(want) >= 0.5
            got = np.array([cmds.getAttr(f"{name}.{attr}", time=float(frame)) for frame in self.FAR], dtype=float)
            # Maya holds a tangent in single precision
            near = 1e-6 * max(1.0, np.abs(curve.values).max())
            np.testing.assert_allclose(got, np.asarray(want, dtype=float), rtol=0, atol=near, err_msg=label)

    def test_create_hierarchy_keys_each_curve_as_it_is(self):
        clip, made = _with_curves()
        with self.assertNoLogs("rig.nodetypes", level="WARNING"):
            Transform.create_hierarchy(clip)
        self.assert_curves(made)
        named = {"a.rotateX": "auto", "b.rotateY": "spline", "a.rotateZ": "clamped",
                 "b.rotateX": "plateau", "a.rotateY": "linear", "b.rotateZ": "flat"}
        for plug, name in named.items():
            curve = cmds.listConnections(plug, source=True, destination=False, type="animCurve")[0]
            sides = cmds.keyTangent(curve, query=True, inTangentType=True)
            sides += cmds.keyTangent(curve, query=True, outTangentType=True)
            self.assertEqual(set(sides), {name}, plug)
        self.assertEqual(set(cmds.keyTangent("a_translateX", query=True, outTangentType=True)), {"fixed"})
        self.assertEqual(cmds.keyTangent("b_scaleX", query=True, outTangentType=True)[1], "step")
        self.assertEqual(_infinities("b_translateZ"), (_OSCILLATE, _CYCLE))
        self.assertEqual(clip.curves.valid, True)  # the caller's clip is left as it was

    def test_key_hierarchy_keys_the_same(self):
        clip, made = _with_curves()
        Transform.create_hierarchy(clip.frames[0])
        self.assertEqual(_curves(), [])
        Transform("a").key_hierarchy(clip)
        self.assert_curves(made)

    def test_a_curve_keyed_twice_is_keyed_the_same(self):
        clip, made = _with_curves()
        Transform.create_hierarchy(clip)
        Transform("a").key_hierarchy(clip)
        self.assert_curves(made)

    def test_one_undo_step(self):
        clip, _ = _with_curves()
        self.undo_on()
        Transform.create_hierarchy(clip)
        self.assertTrue(_curves())
        cmds.undo()
        self.assertEqual(_curves(), [])
        self.assertFalse(cmds.objExists("a"))
        cmds.redo()
        self.assertEqual(len(cmds.keyframe("a_translateX", query=True, timeChange=True)), 4)

    def test_what_the_curve_does_not_say_alone_is_keyed_a_row(self):
        for label in ("rows written between the keys", "a part of the frames", "a clip that carries its end slope on"):
            with self.subTest(label):
                self.new_scene()
                clip, made = _with_curves()
                rows = 25
                if label == "rows written between the keys":
                    clip.at(3)["a"].translate_x = 9.0
                    self.assertFalse(clip["a"].curves["translate_x"].valid)
                elif label == "a part of the frames":
                    clip, rows = clip.frames[0:13], 13  # every curve but one holds a key past frame 12
                else:
                    clip.post_infinity = "linear"
                Transform.create_hierarchy(clip)
                self.assertEqual(len(cmds.keyframe("a_translateX", query=True, timeChange=True)), rows)
                want = np.asarray(clip["a"].translate_x)
                got  = [cmds.getAttr("a.translateX", time=float(frame)) for frame in np.asarray(clip.frame_numbers)]
                np.testing.assert_allclose(got, want, atol=1e-9)
                if label == "rows written between the keys":
                    # the others: their curves
                    self.assertEqual(len(cmds.keyframe("a_rotateX", query=True, timeChange=True)), 4)

    def test_an_older_cgmath_keys_a_row(self):
        clip, _ = _with_curves()
        with mock.patch.object(_clip_curves, "holds_curves", return_value=False):
            Transform.create_hierarchy(clip)
        self.assertEqual(len(cmds.keyframe("a_translateX", query=True, timeChange=True)), 25)
        self.assertEqual(set(cmds.keyTangent("a_rotateX", query=True, outTangentType=True)), {"linear"})

    def test_a_clip_off_an_fbx_file_keeps_the_files_keys(self):
        try:
            from cgmath.formats._fbx_io import load_sdk

            load_sdk()
        except Exception as error:  # noqa: BLE001
            self.skipTest(f"no fbx sdk: {error}")
        clip, made = _with_curves()
        folder = tempfile.mkdtemp(prefix="rig_clip_curves_")
        self.addCleanup(shutil.rmtree, folder, True)
        path = os.path.join(folder, "curves.fbx")
        clip.save_fbx(path)
        back = ClipData.load_fbx(path)
        Transform.create_hierarchy(back)
        for (node, attr, channel), curve in made.items():
            if attr in ("visibility", "on", "weight"):
                continue
            found = cmds.listConnections(f"{node}.{attr}", source=True, destination=False, type="animCurve")[0]
            label = f"{node}.{attr}"
            times = cmds.keyframe(found, query=True, timeChange=True)
            np.testing.assert_allclose(times, curve.times, atol=1e-6, err_msg=label)
            want = curve.evaluate(np.arange(0.0, 24.25, 0.25))
            got  = [cmds.getAttr(f"{node}.{attr}", time=float(frame)) for frame in np.arange(0.0, 24.25, 0.25)]
            near = (5e-4 if curve.weighted else 1e-5) * max(1.0, np.abs(curve.values).max())
            np.testing.assert_allclose(got, want, rtol=0, atol=near, err_msg=label)
