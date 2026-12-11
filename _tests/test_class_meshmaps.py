import logging
import os
from unittest import mock

import maya.cmds as cmds
import numpy as np
import rig.nodetypes.mesh as mesh_api
from rig.nodetypes import Axis
from cgmath.geometry import MapData
from rig._tests._base import MayaTestCase
from rig._tests._undo import UndoWalk

LOGGER = logging.getLogger(__name__)


class TestMeshMaps(MayaTestCase):
    def setUp(self):
        super().setUp()

        self._map_01_name            = "TESTMAP01"
        self._map_02_name            = "TESTMAP02"
        self._invalid_map_name       = "INVALIDMAPNAME"
        self._map_01_rename_name     = "RENAMEDTESTMAP01"
        self._map_test_category      = "TEST"
        self._scene_test_object_name = "TestCube"
        # cube only has 8 verts so values will always of size 8
        self._map_default_values     = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self._map_default_one_values = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self._map_01_default_values  = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        self._map_02_default_values  = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        map_size                     = len(self._map_default_values)

        self._map_smaller_sized_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        self._map_smaller_sized_compare_values = [
            0.1,
            0.2,
            0.3,
            0.4,
            0.5,
            0.6,
            0.0,
            0.0,
        ]

        self._map_larger_sized_values = [
            1.1,
            1.2,
            1.3,
            1.4,
            1.5,
            1.6,
            1.7,
            1.8,
            1.9,
            2.0,
        ]
        self._map_larger_sized_compare_values = [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]

        self._map_01_data = MapData(
            name       = self._map_01_name,
            categories = [self._map_test_category],
            indices    = np.fromiter(range(map_size), int),
            values     = np.array(self._map_01_default_values),
        )

        self._map_02_data = MapData(
            name       = self._map_02_name,
            categories = [self._map_test_category],
            indices    = np.fromiter(range(map_size), int),
            values     = np.array(self._map_02_default_values),
        )

        self._mirror_positive_dir_x_map_values = [
            0.7,
            0.7,
            0.5,
            0.5,
            0.3,
            0.3,
            0.1,
            0.1,
        ]
        self._mirror_positive_dir_y_map_values = [
            0.6,
            0.5,
            0.6,
            0.5,
            0.4,
            0.3,
            0.4,
            0.3,
        ]
        self._mirror_positive_dir_z_map_values = [
            0.8,
            0.7,
            0.6,
            0.5,
            0.6,
            0.5,
            0.8,
            0.7,
        ]
        self._mirror_negative_dir_x_map_values = [
            0.8,
            0.8,
            0.6,
            0.6,
            0.4,
            0.4,
            0.2,
            0.2,
        ]
        self._mirror_negative_dir_y_map_values = [
            0.8,
            0.7,
            0.8,
            0.7,
            0.2,
            0.1,
            0.2,
            0.1,
        ]
        self._mirror_negative_dir_z_map_values = [
            0.2,
            0.1,
            0.4,
            0.3,
            0.4,
            0.3,
            0.2,
            0.1,
        ]

    def open_scene_and_get_test_mesh(self, scene_mesh_name: str) -> mesh_api.Mesh:
        test_maya_file = os.path.splitext(__file__)[0] + ".ma"
        cmds.file(test_maya_file, f=True, o=True)
        return mesh_api.Mesh(scene_mesh_name)

    def test_add_rename_remove_map(self):
        test_mesh = self.open_scene_and_get_test_mesh(self._scene_test_object_name)

        # check attr isn't already there, add attr/map, check map name is the same
        self.assertFalse(test_mesh.has_attr(self._map_01_name))
        test_mesh.add_map(self._map_01_name, category=self._map_test_category)
        self.assertTrue(test_mesh.has_attr(self._map_01_name))

        # rename map, check old name doesn't exist anymore by trying to rename it again, check new name exists
        # (re-pinned, user decision 8A, 2026-10-17: a plug has no truth value; the
        # renamed attr is found)
        self.assertIsNotNone(
            test_mesh.rename_attr(
                self._map_01_name,
                self._map_01_rename_name,
            )
        )
        with self.assertRaises(RuntimeError):
            test_mesh.rename_attr(
                self._map_01_name,
                self._map_01_rename_name,
            )

        self.assertFalse(test_mesh.has_attr(self._map_01_name))
        self.assertTrue(test_mesh.has_attr(self._map_01_rename_name))

        self.assertTrue(len(test_mesh.get_map_attrs()) == 1)
        self.assertTrue(test_mesh.delete_attr(self._map_01_rename_name))
        self.assertTrue(len(test_mesh.get_map_attrs()) == 0)
        self.assertFalse(test_mesh.has_attr(self._map_01_rename_name))

        # now add by name then rename and remove by the create map mplug
        new_map_plug = test_mesh.add_map(
            self._map_01_name, category=self._map_test_category
        )
        self.assertTrue(new_map_plug is not None)
        self.assertTrue(test_mesh.has_attr(self._map_01_name))
        # (re-pinned, user decision 8A, 2026-10-17: a plug has no truth value; the
        # renamed attr is found)
        self.assertIsNotNone(
            test_mesh.rename_attr(
                new_map_plug,
                self._map_01_rename_name,
            )
        )
        self.assertTrue(test_mesh.has_attr(self._map_01_rename_name))
        self.assertTrue(new_map_plug.get_name() == self._map_01_rename_name)

        self.assertTrue(len(test_mesh.get_map_attrs()) == 1)
        self.assertTrue(test_mesh.delete_attr(new_map_plug))
        self.assertTrue(len(test_mesh.get_map_attrs()) == 0)
        self.assertFalse(test_mesh.has_attr(self._map_01_rename_name))

    def test_set_default_values_and_duplicate_map(self):
        test_mesh = self.open_scene_and_get_test_mesh(self._scene_test_object_name)

        # check attr isn't already there, add attr/map, check map name is the same
        self.assertFalse(test_mesh.has_attr(self._map_01_name))
        self.assertFalse(test_mesh.has_attr(self._map_02_name))
        self.assertTrue(len(test_mesh.get_map_attrs()) == 0)

        map_01_plug = test_mesh.add_map(
            self._map_01_name,
            category = self._map_test_category,
            values   = self._map_01_default_values,
        )
        self.assertTrue(test_mesh.has_attr(self._map_01_name))
        self.assertTrue(len(test_mesh.get_map_attrs()) == 1)
        self.assertListEqual(
            test_mesh.get_map_values(self._map_01_name), self._map_01_default_values
        )

        map_02_plug = test_mesh.duplicate_map(self._map_01_name, self._map_02_name)
        # self.assertTrue(test_mesh.has_attr(self._map_02_name))
        self.assertTrue(len(test_mesh.get_map_attrs()) == 2)

        self.assertListEqual(
            test_mesh.get_map_values(self._map_01_name),
            test_mesh.get_map_values(self._map_02_name),
        )

        with self.assertRaises(RuntimeError):
            test_mesh.duplicate_map(self._map_01_name, self._map_02_name)

        self.assertTrue(map_01_plug is not None)
        self.assertTrue(map_02_plug is not None)

        self.assertListEqual(
            test_mesh.get_map_values(map_01_plug),
            test_mesh.get_map_values(map_02_plug),
        )

        # cleanup
        self.assertTrue(test_mesh.delete_attr(map_01_plug))
        self.assertTrue(test_mesh.delete_attr(map_02_plug))
        self.assertTrue(len(test_mesh.get_map_attrs()) == 0)

    def test_set_map_values(self):
        test_mesh = self.open_scene_and_get_test_mesh(self._scene_test_object_name)

        self.assertFalse(test_mesh.has_attr(self._map_01_name))
        map_01_plug = test_mesh.add_map(
            self._map_01_name,
            category=self._map_test_category,
        )
        self.assertTrue(map_01_plug is not None)
        self.assertTrue(test_mesh.has_attr(self._map_01_name))

        self.assertListEqual(
            test_mesh.get_map_values(map_01_plug),
            self._map_default_values,
        )

        test_mesh.set_map_values(map_01_plug, self._map_01_default_values)
        self.assertListEqual(
            test_mesh.get_map_values(map_01_plug),
            self._map_01_default_values,
        )

        test_mesh.set_map_values(map_01_plug, 1.0)
        self.assertListEqual(
            test_mesh.get_map_values(map_01_plug),
            self._map_default_one_values,
        )

        self.assertListEqual(
            test_mesh.get_map_values(map_01_plug),
            self._map_default_one_values,
        )

        test_mesh.set_map_values(map_01_plug, self._map_smaller_sized_values)
        self.assertListEqual(
            test_mesh.get_map_values(map_01_plug),
            self._map_smaller_sized_compare_values,
        )

        test_mesh.set_map_values(map_01_plug, self._map_larger_sized_values)
        self.assertListEqual(
            test_mesh.get_map_values(map_01_plug),
            self._map_larger_sized_compare_values,
        )

        # cleanup
        self.assertTrue(test_mesh.delete_attr(map_01_plug))

    def test_gathering_map_data(self):
        test_mesh = self.open_scene_and_get_test_mesh(self._scene_test_object_name)

        map_01_plug = test_mesh.add_map(
            self._map_01_name,
            category = self._map_test_category,
            values   = self._map_01_default_values,
        )

        map_02_plug = test_mesh.add_map(
            self._map_02_name,
            category = self._map_test_category,
            values   = self._map_02_default_values,
        )

        map_01_data = test_mesh.get_map_data(map_01_plug)
        map_02_data = test_mesh.get_map_data(map_02_plug)

        self.assertEqual(map_01_data, self._map_01_data)
        self.assertEqual(map_02_data, self._map_02_data)

        raw_search_maps_data_dict = test_mesh.serialize_maps()
        raw_search_maps_data_dict = {x.name: x for x in raw_search_maps_data_dict}

        self.assertEqual(map_01_data, raw_search_maps_data_dict[self._map_01_name])
        self.assertEqual(map_02_data, raw_search_maps_data_dict[self._map_02_name])

        map_03_default_category_plug = test_mesh.add_map(
            self._map_01_rename_name,
            values=self._map_01_default_values,
        )

        maps_category_search_data_dict = test_mesh.serialize_maps(
            category=self._map_test_category
        )
        maps_category_search_data_dict = {
            x.name: x for x in maps_category_search_data_dict
        }
        self.assertTrue(len(maps_category_search_data_dict) == 2)

        map_02_data = test_mesh.get_map_data(self._map_02_name)
        self.assertEqual(map_02_data, maps_category_search_data_dict[self._map_02_name])

        second_raw_search_maps_data_dict = test_mesh.serialize_maps()
        second_raw_search_maps_data_dict = {
            x.name: x for x in second_raw_search_maps_data_dict
        }
        self.assertTrue(len(second_raw_search_maps_data_dict) == 3)
        self.assertEqual(
            second_raw_search_maps_data_dict[self._map_02_name],
            maps_category_search_data_dict[self._map_02_name],
        )

        # cleanup
        self.assertTrue(test_mesh.delete_attr(map_01_plug))
        self.assertTrue(test_mesh.delete_attr(map_02_plug))
        self.assertTrue(test_mesh.delete_attr(map_03_default_category_plug))

    def test_mirror_map(self):
        test_mesh = self.open_scene_and_get_test_mesh(self._scene_test_object_name)

        map_01_plug = test_mesh.add_map(
            self._map_01_name,
            category = self._map_test_category,
            values   = self._map_01_default_values,
        )
        map_02_plug = test_mesh.add_map(
            self._map_02_name,
            category = self._map_test_category,
            values   = self._map_01_default_values,
        )
        map_03_plug = test_mesh.add_map(
            self._map_01_rename_name,
            category = self._map_test_category,
            values   = self._map_01_default_values,
        )
        # mirror from positive direction
        test_mesh.mirror_map(map_01_plug, Axis.X)
        test_mesh.mirror_map(map_02_plug, Axis.Y)
        test_mesh.mirror_map(map_03_plug, Axis.Z)

        positive_x_mirror_values = test_mesh.get_map_values(map_01_plug)
        positive_y_mirror_values = test_mesh.get_map_values(map_02_plug)
        positive_z_mirror_values = test_mesh.get_map_values(map_03_plug)

        self.assertListEqual(
            positive_x_mirror_values, self._mirror_positive_dir_x_map_values
        )
        self.assertListEqual(
            positive_y_mirror_values, self._mirror_positive_dir_y_map_values
        )
        self.assertListEqual(
            positive_z_mirror_values, self._mirror_positive_dir_z_map_values
        )

        # reset values
        test_mesh.set_map_values(map_01_plug, self._map_01_default_values)
        test_mesh.set_map_values(map_02_plug, self._map_01_default_values)
        test_mesh.set_map_values(map_03_plug, self._map_01_default_values)

        # mirror from negative direction
        test_mesh.mirror_map(map_01_plug, Axis.X, True)
        test_mesh.mirror_map(map_02_plug, Axis.Y, True)
        test_mesh.mirror_map(map_03_plug, Axis.Z, True)

        negative_x_mirror_values = test_mesh.get_map_values(map_01_plug)
        negative_y_mirror_values = test_mesh.get_map_values(map_02_plug)
        negative_z_mirror_values = test_mesh.get_map_values(map_03_plug)

        self.assertListEqual(
            negative_x_mirror_values, self._mirror_negative_dir_x_map_values
        )
        self.assertListEqual(
            negative_y_mirror_values, self._mirror_negative_dir_y_map_values
        )
        self.assertListEqual(
            negative_z_mirror_values, self._mirror_negative_dir_z_map_values
        )

    def test_enter_paint_tool_selects_the_mesh_and_names_the_map(self):
        test_mesh = self.open_scene_and_get_test_mesh(self._scene_test_object_name)
        test_mesh.add_map(self._map_01_name)
        with mock.patch.object(mesh_api, "_mel_eval") as mel:
            test_mesh.enter_paint_tool(self._map_01_name)
        self.assertEqual(cmds.ls(selection=True, long=True), [test_mesh.get_long_name()])
        self.assertIn(
            f'"artAttrCtx", "mesh.{test_mesh.get_long_name()}.{self._map_01_name}"', mel.call_args.args[0]
        )

    def test_add_map_leaves_the_callers_category_list_alone(self):
        """add_map used to append PaintableMap to the list it was given."""
        test_mesh  = self.open_scene_and_get_test_mesh(self._scene_test_object_name)
        categories = [self._map_test_category]
        test_mesh.add_map(self._map_01_name, category=categories)
        test_mesh.add_map(self._map_01_name, category=categories, force=True)
        self.assertEqual(categories, [self._map_test_category])
        self.assertEqual(
            sorted(test_mesh.find_map_attr(self._map_01_name).get_categories()),
            sorted([self._map_test_category, mesh_api.MAP_DEFAULT_CATEGORY]),
        )
        # a tuple is taken too
        test_mesh.add_map(self._map_02_name, category=(self._map_test_category,))
        self.assertTrue(test_mesh.find_map_attr(self._map_02_name).has_category(self._map_test_category))

class TestMeshMapTransfer(MayaTestCase):
    """transfer_maps: the values (cgmath's resample_map normalizes a map to 1.0),
    the categories, and no paintable registration as a side effect."""

    TEST_START_NEW_SCENE = True

    @staticmethod
    def _plane(name, subdivisions):
        transform = cmds.polyPlane(name=name, sx=subdivisions, sy=subdivisions, w=2, h=2, ch=False)[0]
        return mesh_api.Mesh(cmds.listRelatives(transform, shapes=True)[0])

    def test_transfer_maps_onto_the_same_plane_keeps_every_value(self):
        src, dst = self._plane("src", 4), self._plane("dst", 4)
        ramp      = np.linspace(0.0, 1.0, src.get_vertex_count())
        ramp[::3] = 0.0
        src.add_map("XFER_RAMP", category="xfer", values=ramp.tolist())
        src.add_map("XFER_PART", values=[0.0] * 10 + [0.5, 0.25])  # the rest padded with 0
        src.add_map("XFER_ZERO", values=0.0)

        src.transfer_maps(["XFER_RAMP", "XFER_PART", "XFER_ZERO"], dst)

        for name in ("XFER_RAMP", "XFER_PART", "XFER_ZERO"):
            self.assertEqual(dst.get_map_values(name), src.get_map_values(name), name)
        self.assertEqual(dst.get_map_data("XFER_RAMP").categories, ["xfer"])
        self.assertEqual(dst.get_map_data("XFER_ZERO").categories, [])

    def test_transfer_maps_interpolates_onto_another_topology(self):
        """A map linear in x and z stays linear on a finer plane (bilinear sampling)."""
        src, dst = self._plane("src", 4), self._plane("dst", 6)

        def linear(mesh):
            points = np.array([[p.x, p.y, p.z] for p in mesh.get_points()])
            return 0.4 + 0.2 * points[:, 0] + 0.1 * points[:, 2]

        src.add_map("XFER_LINEAR", values=linear(src).tolist())
        src.transfer_maps("XFER_LINEAR", dst)
        np.testing.assert_allclose(dst.get_map_values("XFER_LINEAR"), linear(dst), rtol=0, atol=1e-12)

    def test_transfer_maps_leaves_the_paintable_state_alone(self):
        src, dst = self._plane("src", 2), self._plane("dst", 2)
        src.add_map("XFER_UNPAINTED", values=0.5)
        self.addCleanup(cmds.makePaintable, "mesh", "XFER_UNPAINTED", remove=True)

        src.transfer_maps("XFER_UNPAINTED", dst)

        self.assertFalse(any(cmds.makePaintable("mesh", "XFER_UNPAINTED", query=True) or []))

    def _transfer_all(self, src, dst, **kwargs):
        """transfer_maps, transfer_tags and SkinCluster.transfer_to_mesh
        from src onto dst: the map values, the tag contents, the skin's influences."""
        from rig.nodetypes import Joint, SkinCluster

        if not src.has_attr("XFER_UV"):
            src.add_map("XFER_UV", values=np.linspace(0.0, 1.0, src.get_vertex_count()).tolist())
            src.add_tag("xfer_uv")
            src.set_tag_contents("xfer_uv", [0, 1, 5], "v")
            skin = SkinCluster.create(src, Joint.create(name="xfer_uv_j"))
        else:
            skin = src.get_deformers(node_type="skinCluster")[0]
        src.transfer_maps("XFER_UV", dst, **kwargs)
        src.transfer_tags("xfer_uv", dst, **kwargs)
        target = skin.transfer_to_mesh(dst, **kwargs)
        return (
            dst.get_map_values("XFER_UV"),
            dst.get_tag_component_indices("xfer_uv").tolist(),
            [x.get_name() for x in target.get_influence_objects()],
        )

    def test_transfers_read_no_uvs_in_spatial_mode(self):
        """SPATIAL (the default) samples in space: no UV set is read. UV still reads them."""
        from unittest import mock
        from cgmath.geometry.resample import ResampleMode

        src, dst = self._plane("src", 4), self._plane("dst", 4)
        reads = []
        real  = mesh_api.Mesh.serialize_uv

        def serialize_uv(mesh, uv_set=None):
            reads.append(mesh.get_name())
            return real(mesh, uv_set)

        with mock.patch.object(mesh_api.Mesh, "serialize_uv", serialize_uv):
            values, tag, influences = self._transfer_all(src, dst)
            self.assertEqual(reads,      [])
            self.assertEqual(values,     src.get_map_values("XFER_UV"))
            self.assertEqual(tag,        [0, 1, 5])
            self.assertEqual(influences, ["xfer_uv_j"])
            self._transfer_all(src, dst, mode=ResampleMode.UV)
            self.assertEqual(sorted(set(reads)), ["dstShape", "srcShape"])

    def test_transfers_onto_a_mesh_without_uv_sets(self):
        """A mesh reporting no UV set (Maya keeps map1 on every mesh, so it is
        patched in): SPATIAL transfers work (uv_data[0] was an IndexError), UV
        is cgmath's refusal."""
        from unittest import mock
        from cgmath.geometry.resample import ResampleMode

        src, dst = self._plane("src", 4), self._plane("dst", 4)
        # (the property ban: uv_sets is the method get_uv_sets)
        with mock.patch.object(mesh_api.Mesh, "get_uv_sets", lambda self: ()):
            values, tag, influences = self._transfer_all(src, dst)
            self.assertEqual(values,     src.get_map_values("XFER_UV"))
            self.assertEqual(tag,        [0, 1, 5])
            self.assertEqual(influences, ["xfer_uv_j"])
            with self.assertRaisesRegex(RuntimeError, "UV data not supplied"):
                src.transfer_maps("XFER_UV", dst, mode=ResampleMode.UV)

    def test_uv_transfers_onto_and_from_an_empty_uv_set(self):
        """Maya's mesh with no UVs, an empty map1: by UV every transfer, both
        ways, is cgmath's refusal (a map or skin was a numpy ValueError or
        IndexError, a face tag came back empty); by SPATIAL they work."""
        from cgmath.geometry.resample import ResampleMode

        src, bare = self._plane("src", 4), self._plane("bare", 4)
        cmds.polyMapDel(f"{bare.get_name()}.f[*]")
        self.assertEqual(cmds.polyEvaluate(bare.get_name(), uvcoord=True), 0)
        self._transfer_all(src, bare)
        skin = src.get_deformers(node_type="skinCluster")[0]
        bare.add_tag("xfer_face")
        bare.set_tag_contents("xfer_face", [5], "f")
        src.add_tag("xfer_face")
        src.set_tag_contents("xfer_face", [5], "f")
        uv = {"mode": ResampleMode.UV}
        for label, call in (
            ("map onto", lambda: src.transfer_maps("XFER_UV", bare, **uv)),
            ("map from", lambda: bare.transfer_maps("XFER_UV", src, **uv)),
            ("vertex tag onto", lambda: src.transfer_tags("xfer_uv", bare, **uv)),
            ("face tag onto", lambda: src.transfer_tags("xfer_face", bare, **uv)),
            ("face tag from", lambda: bare.transfer_tags("xfer_face", src, **uv)),
            ("skin onto", lambda: skin.transfer_to_mesh(bare, **uv)),
        ):
            with self.subTest(label):
                with self.assertRaisesRegex(RuntimeError, "UV data not supplied"):
                    call()


class TestMeshTransferUndo(UndoWalk, MayaTestCase):
    """transfer_maps and transfer_tags are ONE undo step each
    (runs/r5/XFER/review/probe_undo.py: onto an existing map, transfer_maps was four
    unnamed steps and one undo left the map recreated at 0.0)."""

    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        self.src = TestMeshMapTransfer._plane("src", 4)
        self.dst = TestMeshMapTransfer._plane("dst", 4)

    def one_step(self, name, edit, read):
        """`edit()` is one undo step named `name`: one undo gives the scene and `read()`
        back and empties the queue, one redo gives the edit back, twice over."""
        cmds.flushUndo()
        before = (self.scene_state(), read())
        edit()
        after = (self.scene_state(), read())
        self.assertNotEqual(before[1], after[1])
        self.assertEqual(self.undo_name(), name)
        for cycle in range(2):
            self.undo_steps(1)
            self.assertEqual((self.scene_state(), read()), before, f"cycle {cycle} undo")
            self.assertTrue(cmds.undoInfo(query=True, undoQueueEmpty=True), f"cycle {cycle}: more than one step")
            self.redo_steps(1)
            self.assertEqual((self.scene_state(), read()), after, f"cycle {cycle} redo")

    def test_transfer_maps_onto_an_existing_map_is_one_step(self):
        self.src.add_map("XFER_A", category="catA", values=0.25)
        self.src.add_map("XFER_B", values=0.5)
        self.dst.add_map("XFER_A", category="catB", values=0.9)

        def read():
            return [
                (self.dst.get_map_values(m), sorted(self.dst.find_map_attr(m).get_categories()))
                if self.dst.has_attr(m) else None
                for m in ("XFER_A", "XFER_B")
            ]

        self.one_step("rig.Mesh.transfer_maps", lambda: self.src.transfer_maps(["XFER_A", "XFER_B"], self.dst), read)

    def test_transfer_tags_is_one_step(self):
        self.src.add_tag("xfer_new")
        self.src.set_tag_contents("xfer_new", [0, 1, 2], "v")
        self.src.add_tag("xfer_old")
        self.src.set_tag_contents("xfer_old", [7], "v")
        self.dst.add_tag("xfer_old")
        self.dst.set_tag_contents("xfer_old", [3, 4], "v")

        def read():
            return [
                self.dst.get_tag_component_indices(t).tolist() if self.dst.has_tag(t) else None
                for t in ("xfer_new", "xfer_old")
            ]

        self.one_step(
            "rig.Mesh.transfer_tags",
            lambda: self.src.transfer_tags(["xfer_new", "xfer_old"], self.dst),
            read,
        )


class TestMapReadsFitTheVertexCount(MayaTestCase):
    """Maya never resizes a stored map when the topology changes, so every read fits it to
    the vertex count, in one place (user decision 2026-10-30): ``get_map_values`` through
    ``_fit_map_values``, which ``get_map_data(sparse=False)``, ``serialize_maps`` and
    ``mirror_map`` read. A test named ``guard`` holds on the tree before it too: what stays."""

    TEST_START_NEW_SCENE = True

    def setUp(self):
        super().setUp()
        cmds.polyCube(name="box", constructionHistory=False)
        self.mesh   = mesh_api.Mesh("boxShape")
        self.stored = [0.1 * (i + 1) for i in range(8)]
        self.mesh.add_map("stale", values=self.stored)
        cmds.polySmooth("box", constructionHistory=False, divisions=1)
        self.padded = self.stored + [0.0] * 18

    def test_guard_maya_keeps_the_stored_count(self):
        self.assertEqual(self.mesh.get_vertex_count(), 26)
        self.assertEqual(len(cmds.getAttr("boxShape.stale")), 8)

    def test_get_map_values_pads_with_the_default(self):
        self.assertEqual(self.mesh.get_map_values("stale"), self.padded)

    def test_get_map_values_reads_a_plug_too(self):
        self.assertEqual(self.mesh.get_map_values(self.mesh.stale), self.padded)

    def test_a_read_writes_nothing(self):
        self.assertEqual(len(self.mesh.get_map_values("stale")), 26)
        self.assertEqual(len(cmds.getAttr("boxShape.stale")), 8)

    def test_get_map_data_reads_one_value_per_vertex(self):
        data = self.mesh.get_map_data("stale", sparse=False)
        self.assertEqual(data.indices.tolist(), list(range(26)))
        self.assertEqual(data.values.tolist(),  self.padded)
        self.assertEqual(data.indices.dtype,    np.int32)
        self.assertEqual(data.values.dtype,     np.float64)

    def test_serialize_maps_reads_the_same(self):
        data = self.mesh.serialize_maps(sparse=False)
        self.assertEqual([d.values.tolist() for d in data], [self.padded])

    def test_a_map_never_set_reads_the_defaults_from_both(self):
        self.mesh.add_attr(
            "never", storable=True, dataType=mesh_api.MAP_DATATYPE, category=mesh_api.MAP_DEFAULT_CATEGORY
        )
        self.assertIsNone(cmds.getAttr("boxShape.never"))
        self.assertEqual(self.mesh.get_map_values("never"), [0.0] * 26)
        data = self.mesh.get_map_data("never", sparse=False)
        self.assertEqual(data.indices.tolist(), list(range(26)))
        self.assertEqual(data.values.tolist(), [0.0] * 26)

    def test_mirror_map_after_a_topology_change(self):
        self.mesh.add_map("fitted", values=self.padded)
        self.mesh.mirror_map("fitted")
        self.mesh.mirror_map("stale")
        self.assertEqual(len(cmds.getAttr("boxShape.stale")), 26)
        self.assertEqual(self.mesh.get_map_values("stale"), self.mesh.get_map_values("fitted"))

    def test_guard_a_sparse_read_needs_no_padding(self):
        data = self.mesh.get_map_data("stale")
        self.assertEqual(data.indices.tolist(), list(range(8)))
        self.assertEqual(data.values.tolist(), self.stored)

    def test_guard_a_map_stored_longer_is_trimmed(self):
        cmds.polyPlane(name="sheet", subdivisionsWidth=2, subdivisionsHeight=2, constructionHistory=False)
        sheet = mesh_api.Mesh("sheetShape")
        sheet.add_map("long", values=list(range(9)))
        cmds.delete("sheet.f[3]")
        self.assertEqual(len(cmds.getAttr("sheetShape.long")), 9)
        self.assertEqual(sheet.get_map_values("long"), [float(i) for i in range(8)])
        self.assertEqual(sheet.get_map_data("long", sparse=False).values.tolist(), [float(i) for i in range(8)])
        self.assertEqual(sheet.get_map_data("long").indices.tolist(), list(range(1, 8)))

    def test_guard_a_map_that_fits_reads_as_stored(self):
        cmds.polyCube(name="fits", constructionHistory=False)
        fits = mesh_api.Mesh("fitsShape")
        fits.add_map("whole", values=self.stored)
        self.assertEqual(fits.get_map_values("whole"), self.stored)
        self.assertEqual(fits.get_map_data("whole", sparse=False).values.tolist(), self.stored)
