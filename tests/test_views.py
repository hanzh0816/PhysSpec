"""Check rendered camera coverage and rejection of unusable observations."""

from collections import Counter
import copy
import unittest

import mujoco
import numpy as np

from datagen.render import Renderer
from datagen.scenes import generate_scene
from datagen.views import ViewSampler, sampling_settings


def scene(family, seed=42):
    model = mujoco.MjModel.from_xml_string(generate_scene(family, seed))
    model.vis.global_.fovy = 45
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def camera_metadata(position=(0, -4, 3), downward_degrees=30):
    angle = np.deg2rad(downward_degrees)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack(
        (
            [1, 0, 0],
            [0, -np.sin(angle), -np.cos(angle)],
            [0, np.cos(angle), -np.sin(angle)],
        )
    )
    transform[:3, 3] = position
    return {
        "position_world_m": list(position),
        "T_world_camera_cv": transform.tolist(),
    }


def quality_fixture(options=None):
    model = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody>
        <geom name="floor" type="plane" size="4 4 .1"/>
        <geom name="back_wall" type="box" pos="0 1.5 .8"
              size="1.5 .045 .8"/>
        <geom name="box" type="box" pos="-.4 0 .3" size=".2 .2 .3"/>
        <geom name="ball" type="sphere" pos=".4 0 .2" size=".2"/>
      </worldbody></mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sampler = ViewSampler(model, data, 12, 45, 42, options)
    ids = np.zeros((120, 160), dtype=np.int32)
    ids[35:85, 40:80] = 2
    ids[35:85, 80:120] = 3
    return sampler, {"geom_ids": ids, "camera": camera_metadata()}


class ViewSamplingTest(unittest.TestCase):
    def test_configuration_rejects_bev_upward_and_empty_view_sets(self):
        for elevation in ([-90, -70], [-60, -20], [-20, 10], [-5, 5], [-30, -30]):
            with self.subTest(elevation=elevation):
                with self.assertRaises(ValueError):
                    sampling_settings({"elevation_degrees": elevation})
        model, data = scene("primitives")
        for count in (0, -1, True, 1.0):
            with self.subTest(count=count):
                with self.assertRaisesRegex(ValueError, "views_per_scene"):
                    ViewSampler(model, data, count, 45, 42)

    def test_twelve_rendered_views_cover_elevation_bands_reproducibly(self):
        model, data = scene("primitives")
        sampler = ViewSampler(model, data, 12, 45, 123)
        replay = ViewSampler(model, data, 12, 45, 123)
        observations = []
        with Renderer(model, width=160, height=120) as renderer:
            for view in range(12):
                observation = sampler.sample(renderer, view)
                repeated = replay.sample(renderer, view)
                observations.append(observation)
                self.assertEqual(observation["camera"], repeated["camera"])
                # OpenGL color dithering can change a channel by one level even
                # with identical camera, segmentation and metric depth.
                np.testing.assert_allclose(
                    observation["rgb"], repeated["rgb"], atol=1, rtol=0
                )
                np.testing.assert_array_equal(
                    observation["geom_ids"], repeated["geom_ids"]
                )
                np.testing.assert_allclose(
                    observation["depth"], repeated["depth"], equal_nan=True
                )
                sampling = observation["camera"]["view_sampling"]
                quality = sampling["quality"]
                self.assertTrue(quality["passed"])
                self.assertGreaterEqual(quality["camera_height_m"], 0.15)
                self.assertGreaterEqual(quality["content_fraction"], 0.03)
                self.assertLessEqual(quality["border_fraction"], 0.005)
                self.assertTrue(quality["outside_scene_bounds"])
                self.assertGreaterEqual(quality["visible_content_geoms"], 2)
                self.assertGreaterEqual(sampling["attempts"], 1)
                self.assertLessEqual(sampling["attempts"], 32)
                transform = np.asarray(observation["camera"]["T_world_camera_cv"])
                self.assertLess(transform[2, 2], 0)
                self.assertAlmostEqual(
                    quality["downward_angle_degrees"],
                    -sampling["elevation_degrees"],
                    delta=1e-4,
                )
        sampling = [item["camera"]["view_sampling"] for item in observations]
        self.assertEqual(len(observations), 12)
        self.assertEqual(
            Counter(item["elevation_band"] for item in sampling), {0: 4, 1: 4, 2: 4}
        )
        # Each altitude layer should have cameras around the entire scene.
        for band in range(3):
            angles = np.sort(
                [item["azimuth_degrees"] for item in sampling
                 if item["elevation_band"] == band]
            )
            circular_gaps = np.diff(np.r_[angles, angles[0] + 360])
            self.assertLess(circular_gaps.max(), 180)
        positions = {
            tuple(np.round(item["camera"]["position_world_m"], 5))
            for item in observations
        }
        self.assertEqual(len(positions), 12)

    def test_room_views_stay_on_open_side_and_show_furniture(self):
        model, data = scene("room")
        sampler = ViewSampler(model, data, 12, 45, 321)
        geom_type = mujoco.mjtObj.mjOBJ_GEOM
        back = mujoco.mj_name2id(model, geom_type, "back_wall")
        left = mujoco.mj_name2id(model, geom_type, "left_wall")
        furniture = [
            geom_id for geom_id in range(model.ngeom)
            if (mujoco.mj_id2name(model, geom_type, geom_id) or "").startswith(
                ("desk_", "chair_", "cabinet", "low_bench")
            )
        ]
        self.assertGreater(len(furniture), 2)
        with Renderer(model, width=160, height=120) as renderer:
            for view in range(12):
                with self.subTest(view=view):
                    observation = sampler.sample(renderer, view)
                    eye = observation["camera"]["position_world_m"]
                    self.assertLess(
                        eye[1], data.geom_xpos[back, 1] - model.geom_size[back, 1]
                    )
                    self.assertGreater(
                        eye[0], data.geom_xpos[left, 0] + model.geom_size[left, 0]
                    )
                    visible_furniture = np.isin(observation["geom_ids"], furniture)
                    self.assertGreaterEqual(visible_furniture.mean(), 0.03)
                    self.assertGreaterEqual(
                        len(np.unique(observation["geom_ids"][visible_furniture])), 2
                    )
                    quality = observation["camera"]["view_sampling"]["quality"]
                    self.assertTrue(quality["passed"])
                    self.assertTrue(quality["inside_wall_boundary"])

    def test_quality_rejects_plane_wall_and_clipped_observations(self):
        sampler, baseline = quality_fixture()
        self.assertTrue(sampler.quality(baseline)["passed"])

        floor_only = copy.deepcopy(baseline)
        floor_only["geom_ids"][:] = 0
        wall_only = copy.deepcopy(baseline)
        wall_only["geom_ids"][wall_only["geom_ids"] > 0] = 1
        for name, observation in (("floor", floor_only), ("wall", wall_only)):
            with self.subTest(content=name):
                quality = sampler.quality(observation)
                self.assertEqual(quality["content_fraction"], 0)
                self.assertFalse(quality["passed"])

        clipped = copy.deepcopy(baseline)
        clipped["geom_ids"][0, :] = 2
        quality = sampler.quality(clipped)
        self.assertGreater(quality["border_fraction"], 0.005)
        self.assertLess(quality["foreground_fraction"], 0.9)
        self.assertGreater(quality["content_fraction"], 0.03)
        self.assertFalse(quality["passed"])

    def test_quality_rejects_underground_upward_bev_and_wall_exterior(self):
        sampler, baseline = quality_fixture()
        cases = {
            "underground": camera_metadata(position=(0, -4, -0.2)),
            "upward": camera_metadata(downward_degrees=-30),
            "bev": camera_metadata(downward_degrees=90),
            "behind_wall": camera_metadata(position=(0, 4, 3)),
            "inside_scene": camera_metadata(position=sampler.center),
        }
        for name, camera in cases.items():
            with self.subTest(camera=name):
                observation = baseline | {"camera": camera}
                quality = sampler.quality(observation)
                self.assertFalse(quality["passed"])
                self.assertGreater(quality["content_fraction"], 0.03)
        self.assertFalse(
            sampler.quality(baseline | {"camera": cases["behind_wall"]})[
                "inside_wall_boundary"
            ]
        )
        self.assertFalse(
            sampler.quality(baseline | {"camera": cases["inside_scene"]})[
                "outside_scene_bounds"
            ]
        )

    def test_exhausted_retries_fail_instead_of_dropping_a_view(self):
        sampler, observation = quality_fixture({"max_attempts": 3})
        observation["geom_ids"][:] = 0

        class FloorOnlyRenderer:
            calls = 0

            def render(self, data, camera):
                self.calls += 1
                return copy.deepcopy(observation)

        renderer = FloorOnlyRenderer()
        with self.assertRaisesRegex(
            RuntimeError, "view 5 after 3 attempts.*content_fraction"
        ):
            sampler.sample(renderer, 5)
        self.assertEqual(renderer.calls, 3)


if __name__ == "__main__":
    unittest.main()
