"""Compile generated families and exercise their static/dynamic geometry."""

import unittest

import mujoco
import numpy as np

from physspec_data.scenes import FAMILIES, generate_scene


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
                    self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"), 0)
                    self.assertEqual(model.ncam, 0)

    def test_seeds_control_geometry(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                self.assertEqual(generate_scene(family, 11), generate_scene(family, 11))
                first = mujoco.MjModel.from_xml_string(generate_scene(family, 11))
                second = mujoco.MjModel.from_xml_string(generate_scene(family, 12))
                self.assertNotEqual(first.geom_size.tobytes(), second.geom_size.tobytes())

    def test_primitive_and_joint_coverage(self):
        model = mujoco.MjModel.from_xml_string(generate_scene("primitives", 0))
        expected = {
            mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_SPHERE,
            mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE,
            mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        }
        self.assertEqual(set(model.geom_type), {int(kind) for kind in expected})
        articulated = mujoco.MjModel.from_xml_string(generate_scene("articulated", 0))
        self.assertEqual(set(articulated.jnt_type), {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)})
        stack = mujoco.MjModel.from_xml_string(generate_scene("stack", 0))
        self.assertEqual(set(stack.jnt_type), {int(mujoco.mjtJoint.mjJNT_FREE)})


if __name__ == "__main__":
    unittest.main()
