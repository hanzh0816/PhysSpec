"""Compile generated families and exercise their static/dynamic geometry."""

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from datagen.scenes import FAMILIES, generate_scene


class SceneTests(unittest.TestCase):
    def test_all_families_compile_and_step(self):
        for family in FAMILIES:
            for seed in range(3):
                with self.subTest(family=family, seed=seed):
                    model = mujoco.MjModel.from_xml_string(generate_scene(family, seed))
                    data = mujoco.MjData(model)
                    mujoco.mj_forward(model, data)
                    mujoco.mj_step(model, data, nstep=100)
                    self.assertTrue(np.isfinite(data.qpos).all())
                    self.assertTrue(np.isfinite(data.geom_xpos).all())
                    self.assertGreater(model.ngeom, 5)
                    self.assertGreaterEqual(
                        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"), 0
                    )
                    self.assertEqual(model.ncam, 0)

    def test_seeds_control_geometry(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                self.assertEqual(generate_scene(family, 11), generate_scene(family, 11))
                first = mujoco.MjModel.from_xml_string(generate_scene(family, 11))
                second = mujoco.MjModel.from_xml_string(generate_scene(family, 12))
                self.assertNotEqual(
                    first.geom_size.tobytes(), second.geom_size.tobytes()
                )

    def test_primitive_and_joint_coverage(self):
        model = mujoco.MjModel.from_xml_string(generate_scene("primitives", 0))
        expected = {
            mujoco.mjtGeom.mjGEOM_PLANE,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            mujoco.mjtGeom.mjGEOM_BOX,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        }
        self.assertEqual(set(model.geom_type), {int(kind) for kind in expected})
        articulated = mujoco.MjModel.from_xml_string(generate_scene("articulated", 0))
        self.assertEqual(
            set(articulated.jnt_type),
            {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)},
        )
        stack = mujoco.MjModel.from_xml_string(generate_scene("stack", 0))
        self.assertEqual(set(stack.jnt_type), {int(mujoco.mjtJoint.mjJNT_FREE)})
        # Blocks must retain independent motion in the source simulation.
        for body_id in stack.jnt_bodyid:
            self.assertEqual(stack.body_parentid[body_id], 0)

    def test_supported_items_have_separate_object_frames(self):
        for family, parent_name in (("tabletop", "table"), ("shelves", "shelf")):
            with self.subTest(family=family):
                xml = generate_scene(family, 0)
                parent = ET.fromstring(xml).find(
                    f"worldbody/body[@name='{parent_name}']"
                )
                items = parent.findall("body")
                self.assertGreaterEqual(len(items), 3)
                model = mujoco.MjModel.from_xml_string(xml)
                parent_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, parent_name
                )
                for item in items:
                    item_id = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_BODY, item.get("name")
                    )
                    self.assertEqual(model.body_parentid[item_id], parent_id)
                    self.assertGreaterEqual(model.body_geomnum[item_id], 1)
                    self.assertEqual(model.body_jntnum[item_id], 0)
                    if family == "tabletop":
                        board = parent.find("geom[@name='table_top']")
                    else:
                        level = item.get("name").split("_")[2]
                        board = parent.find(f"geom[@name='shelf_board_{level}']")
                    board_top = float(board.get("pos").split()[2]) + float(
                        board.get("size").split()[2]
                    )
                    self.assertAlmostEqual(
                        float(item.get("pos").split()[2]), board_top, places=5
                    )

    def test_bottle_parts_share_one_object_frame(self):
        root = ET.fromstring(generate_scene("tabletop", 0))
        bottle = root.find("worldbody/body[@name='table']/body[@name='table_bottle']")
        self.assertIsNotNone(bottle)
        parts = bottle.findall("geom")
        self.assertEqual(len(parts), 2)
        self.assertEqual([part.get("type") for part in parts], ["cylinder", "cylinder"])
        sizes = [np.fromstring(part.get("size"), sep=" ") for part in parts]
        positions = [np.fromstring(part.get("pos"), sep=" ") for part in parts]
        self.assertLess(sizes[1][0], sizes[0][0])
        self.assertAlmostEqual(positions[0][2] - sizes[0][1], 0, places=5)
        self.assertAlmostEqual(
            positions[0][2] + sizes[0][1], positions[1][2] - sizes[1][1], places=5
        )
        self.assertIsNone(root.find("asset"))


if __name__ == "__main__":
    unittest.main()
