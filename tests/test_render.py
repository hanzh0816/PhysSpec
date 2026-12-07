"""Render and check camera geometry with MUJOCO_GL=egl."""

import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np
from PIL import Image

from datagen.render import Renderer, orbit_camera, save_observation


def model_and_data(camera_attributes='fovy="50"'):
    model = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <visual><quality offsamples="0"/></visual>
        <worldbody>
          <camera name="view" pos="0 0 3" {camera_attributes}/>
          <geom name="floor" type="plane" size="4 4 .1" rgba=".4 .5 .6 1"/>
          <geom name="box" type="box" pos=".45 -.2 .25" size=".2 .3 .25" group="5"/>
          <site pos="0 0 2" size="1" rgba="1 0 0 1"/>
        </worldbody>
      </mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class RenderTest(unittest.TestCase):
    def assert_ray_depths(self, model, data, result):
        """Independent physics ray intersections check pose, intrinsics and depth."""
        intrinsic = np.asarray(result["camera"]["K"])
        transform = np.asarray(result["camera"]["T_world_camera_cv"])
        geom_id = np.empty(1, dtype=np.int32)
        checked = 0
        for v in range(18, result["depth"].shape[0], 23):
            for u in range(18, result["depth"].shape[1], 29):
                ray_cv = np.linalg.solve(intrinsic, [u, v, 1])
                ray_cv /= np.linalg.norm(ray_cv)
                distance = mujoco.mj_ray(
                    model,
                    data,
                    transform[:3, 3].copy(),
                    transform[:3, :3] @ ray_cv,
                    np.ones(6, dtype=np.uint8),
                    1,
                    -1,
                    geom_id,
                )
                if distance >= 0 and geom_id[0] == result["geom_ids"][v, u]:
                    self.assertAlmostEqual(
                        float(result["depth"][v, u]), distance * ray_cv[2], delta=2e-4
                    )
                    checked += 1
        self.assertGreater(checked, 30)

    def test_named_camera_geometry_groups_and_ray_calibration(self):
        model, data = model_and_data()
        with Renderer(model, 320, 240) as renderer:
            result = renderer.render(data, "view")
        self.assertEqual(result["rgb"].dtype, np.uint8)
        self.assertEqual(result["depth"].dtype, np.float32)
        self.assertEqual(set(np.unique(result["geom_ids"])), {0, 1})
        np.testing.assert_allclose(
            result["camera"]["position_world_m"], [0, 0, 3], atol=1e-7
        )
        np.testing.assert_allclose(
            np.diag(result["camera"]["K"])[:2], 120 / np.tan(np.deg2rad(25)), rtol=1e-6
        )
        self.assert_ray_depths(model, data, result)

    def test_explicit_sensor_intrinsics_and_off_axis_center(self):
        model, data = model_and_data(
            'sensorsize=".036 .024" resolution="640 480" focal=".030 .025" principal=".003 -.002"'
        )
        with Renderer(model, 320, 240) as renderer:
            result = renderer.render(data, "view")
        intrinsic = np.asarray(result["camera"]["K"])
        np.testing.assert_allclose(
            intrinsic,
            [
                [320 * 0.030 / 0.036, 0, 159.5 - 320 * 0.003 / 0.036],
                [0, 240 * 0.025 / 0.024, 119.5 + 240 * 0.002 / 0.024],
                [0, 0, 1],
            ],
            rtol=1e-6,
        )
        self.assert_ray_depths(model, data, result)

    def test_free_camera_stereo_center_and_metadata_replay(self):
        model, data = model_and_data()
        model.vis.global_.ipd = 0.2
        camera = orbit_camera([0.1, -0.2, 0.1], 3.5, 35, -50)
        with Renderer(model, 320, 240) as renderer:
            result = renderer.render(data, camera)
            replay = renderer.render(data, json.loads(json.dumps(result["camera"])))
        self.assertAlmostEqual(
            np.linalg.norm(
                np.asarray(result["camera"]["position_world_m"]) - camera.lookat
            ),
            3.5,
            places=5,
        )
        self.assertGreater(
            np.linalg.norm(
                np.asarray(result["camera"]["render_cameras"][0]["pos"])
                - result["camera"]["position_world_m"]
            ),
            0.09,
        )
        np.testing.assert_array_equal(result["rgb"], replay["rgb"])
        np.testing.assert_allclose(result["depth"], replay["depth"], equal_nan=True)
        self.assert_ray_depths(model, data, result)

    def test_replay_with_changed_clip_planes(self):
        model, data = model_and_data()
        with Renderer(model, 320, 240) as renderer:
            result = renderer.render(data, "view")
            model.stat.extent *= 2
            replay = renderer.render(data, result["camera"])
        np.testing.assert_allclose(
            result["camera"]["K"], replay["camera"]["K"], rtol=1e-6
        )
        np.testing.assert_allclose(
            result["depth"], replay["depth"], atol=2e-5, equal_nan=True
        )

    def test_far_clipping_invalidates_depth_and_geom_ids(self):
        model, data = model_and_data()
        model.vis.map.zfar = 2.7 / model.stat.extent
        with Renderer(model, 160, 120) as renderer:
            result = renderer.render(data, "view")
        # The box front at 2.5 m remains visible; the floor at 3 m is clipped.
        self.assertEqual(set(np.unique(result["geom_ids"])), {-1, 1})
        valid = np.isfinite(result["depth"])
        self.assertTrue(np.all(result["depth"][valid] > 0))
        self.assertTrue(np.all(result["depth"][valid] < result["camera"]["clip_far_m"]))
        np.testing.assert_array_equal(result["geom_ids"] < 0, ~valid)

    def test_depth_encoding_ranges_and_millimeter_overflow(self):
        depth = np.asarray(
            [[np.nan, -1, 0, 0.05, 0.1, 5, 10, 65.535, 65.536]], dtype=np.float32
        )
        result = {
            "depth": depth,
            "rgb": np.zeros((*depth.shape, 3), dtype=np.uint8),
            "geom_ids": np.zeros(depth.shape, dtype=np.int32),
            "camera": {},
        }
        with tempfile.TemporaryDirectory() as temp:
            metadata = save_observation(result, temp, depth_range=(0.1, 5))
            with Image.open(Path(temp) / "depth_mm.png") as image:
                np.testing.assert_array_equal(
                    np.asarray(image), [[0, 0, 0, 50, 100, 5000, 10000, 65535, 0]]
                )
            with Image.open(Path(temp) / "depth.png") as image:
                np.testing.assert_array_equal(
                    np.asarray(image)[..., 0], [[0, 0, 0, 255, 255, 1, 1, 1, 1]]
                )
            self.assertEqual(metadata["depth_encoding"]["clipped_near"], 1)
            self.assertEqual(metadata["depth_encoding"]["clipped_far"], 3)

    def test_background_and_saved_depth_encoding(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><camera name="view" pos="0 0 3"/><geom type="box" size=".2 .2 .2"/></worldbody></mujoco>'
        )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with Renderer(model, 160, 120) as renderer:
            result = renderer.render(data, "view")
        self.assertTrue(np.isnan(result["depth"][0, 0]))
        self.assertEqual(result["geom_ids"][0, 0], -1)
        with tempfile.TemporaryDirectory() as temp:
            metadata = save_observation(result, temp, depth_range=(0.1, 5.0))
            directory = Path(temp)
            self.assertEqual(len(list(directory.iterdir())), 6)
            np.testing.assert_array_equal(
                np.load(directory / "depth_m.npy"), result["depth"]
            )
            with Image.open(directory / "depth.png") as image:
                gray = np.asarray(image)
            self.assertEqual(gray.shape, (120, 160, 3))
            np.testing.assert_array_equal(gray[..., 0], gray[..., 1])
            self.assertEqual(gray[0, 0, 0], 0)
            expected = round(1 + 254 * (1 - (2.8 - 0.1) / 4.9))
            self.assertEqual(gray[60, 80, 0], expected)
            with Image.open(directory / "depth_mm.png") as image:
                self.assertEqual(np.asarray(image)[60, 80], 2800)
            self.assertEqual(metadata["depth_encoding"]["range_m"], [0.1, 5.0])
            self.assertEqual(
                json.loads((directory / "camera.json").read_text()), metadata
            )


if __name__ == "__main__":
    unittest.main()
