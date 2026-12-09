import base64
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from recon import methods
from recon.__main__ import main
from recon.evaluate import check_static
from recon.interface import run_method
from recon.methods.deepseek import pipeline as deepseek


class SingleSceneTest(unittest.TestCase):
    def test_static_check_accepts_small_timestep_and_rejects_dynamic_scene(self):
        import mujoco

        static = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep="0.000001"/>'
            '<worldbody><geom type="box" size="1 1 1"/></worldbody></mujoco>'
        )
        self.assertTrue(check_static(static, mujoco, np)["passed"])
        dynamic = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/>'
            '<geom type="box" size="1 1 1"/></body></worldbody></mujoco>'
        )
        self.assertFalse(check_static(dynamic, mujoco, np)["passed"])

    def test_prepare_records_plane_only_scene_quality_without_failing(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            source = root / "plane.xml"
            source.write_text(
                '<mujoco><visual><headlight ambient="0 0 0" '
                'diffuse="0 0 0" specular="0 0 0"/></visual><worldbody>'
                '<camera name="demo" pos="0 -2 2" '
                'xyaxes="1 0 0 0 0.8660254 0.5"/>'
                '<geom type="plane" size="0 0 0.1" rgba="0.5 0.5 0.5 1"/>'
                '</worldbody></mujoco>'
            )
            output = root / "case"
            self.assertEqual(
                main([
                    "prepare", "--scene", str(source), "--snapshot-seconds", "0",
                    "--width", "160", "--height", "120", "--output-dir", str(output),
                ]),
                0,
            )
            report = json.loads((output / "validation.json").read_text())
            self.assertTrue(report["success"])
            self.assertFalse(report["quality"]["foreground_visible"])
            self.assertFalse(report["quality"]["nonblank_rgb"])

    def test_prepare_reconstruct_and_evaluate(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.chdir(tmp),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp)
            case, prediction, score = root / "case", root / "prediction", root / "score"
            self.assertEqual(
                main(
                    [
                        "prepare",
                        "--width",
                        "160",
                        "--height",
                        "120",
                        "--output-dir",
                        str(case),
                    ]
                ),
                0,
            )
            observation = case / "input"
            self.assertEqual(
                {p.name for p in observation.iterdir()},
                {"rgb.png", "depth_m.npy", "camera.json"},
            )
            # Supply the exact reference as the mock response for a zero-error control.
            reference_xml = (case / "reference/scene.xml").read_text()
            response = {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": reference_xml}}
                ]
            }
            with (
                patch.dict(os.environ, DEEPSEEK_API_KEY="offline"),
                patch.object(deepseek, "api_request", return_value=response) as request,
            ):
                self.assertEqual(
                    main(
                        [
                            "run",
                            "deepseek",
                            "--input",
                            str(observation),
                            "--output-dir",
                            str(prediction),
                            "--options",
                            '{"max_tokens":512}',
                        ]
                    ),
                    0,
                )
            payload = request.call_args.args[2]
            self.assertEqual(payload["max_tokens"], 512)
            content = payload["messages"][0]["content"]
            self.assertEqual(
                [item["type"] for item in content],
                ["text", "image_url", "image_url"],
            )
            self.assertEqual(
                content[0]["text"], (prediction / "prompt.txt").read_text()
            )
            self.assertIn('<camera name="demo"', content[0]["text"])
            self.assertIn('"u_pixels":', content[0]["text"])
            for item, image in zip(
                content[1:], (observation / "rgb.png", prediction / "depth_preview.png")
            ):
                encoded = item["image_url"]["url"].split(",", 1)[1]
                self.assertEqual(base64.b64decode(encoded), image.read_bytes())
            self.assertTrue((prediction / "response.json").is_file())
            self.assertEqual(
                main(
                    [
                        "evaluate",
                        "--xml",
                        str(prediction / "predicted.xml"),
                        "--reference-dir",
                        str(case),
                        "--output-dir",
                        str(score),
                    ]
                ),
                0,
            )
            report = json.loads((score / "evaluation.json").read_text())
            self.assertTrue(report["raw_static_check"]["passed"])
            self.assertEqual(report["metrics"]["foreground_silhouette_iou"], 1)
            self.assertEqual(report["metrics"]["depth_common_valid"]["mae_m"], 0)
            self.assertEqual(report["metrics"]["rgb_mae_0_to_255_all_pixels"], 0)

    def test_method_discovery_and_file_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            observation = root / "input"
            observation.mkdir()
            Image.new("RGB", (8, 6)).save(observation / "rgb.png")
            camera = {
                "width": 8,
                "height": 6,
                "K": [[8, 0, 3.5], [0, 8, 2.5], [0, 0, 1]],
                "position_world_m": [0, 0, 0],
                "rotation_camera_to_world": np.eye(3).tolist(),
            }
            (observation / "camera.json").write_text(json.dumps(camera))
            (observation / "target.xml").write_text("<mujoco/>")
            np.save(observation / "depth_m.npy", np.ones((6, 8), dtype=np.float64))
            method = root / "example_method"
            method.mkdir()
            (method / "pipeline.py").write_text(
                "def run(input_dir, output_dir, *, xml):\n"
                "    assert {p.name for p in input_dir.iterdir()} == {'rgb.png', 'depth_m.npy', 'camera.json'}\n"
                "    (output_dir / 'predicted.xml').write_text(xml)\n"
            )
            with patch.object(methods, "__path__", [str(root)]):
                xml = "<mujoco><worldbody/></mujoco>"
                path = run_method("example_method", observation, root / "ok", xml=xml)
                self.assertEqual(path.read_text(), xml)
                with self.assertRaisesRegex(ValueError, "mujoco"):
                    run_method(
                        "example_method", observation, root / "bad", xml="<wrong/>"
                    )
                np.save(observation / "depth_m.npy", np.ones((8, 6), dtype=np.float32))
                with self.assertRaisesRegex(ValueError, "depth_m.npy"):
                    run_method(
                        "example_method", observation, root / "bad_shape", xml=xml
                    )
