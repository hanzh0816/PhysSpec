"""Exercise the complete training-data contract, including a moved dataset."""

import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from datagen import __version__
from datagen.build import DEFAULTS, build_dataset, prompt, read_jsonl, scene_jobs

CHECK_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "data" / "check_dataset.py"
)
checker = runpy.run_path(str(CHECK_SCRIPT))
check_dataset = checker["check_dataset"]
load_label = checker["load_label"]


class DatasetTest(unittest.TestCase):
    def assert_flat_label(self, path, geom_count):
        model = load_label(path)
        self.assertEqual((model.nbody, model.nq, model.nv), (1, 0, 0))
        self.assertEqual(model.ngeom, geom_count)

    def test_scene_groups_split_by_family(self):
        config = DEFAULTS | {
            "families": ["primitives", "stairs"],
            "scenes_per_family": 10,
        }
        jobs = scene_jobs(config)
        self.assertEqual(len({job["group"] for job in jobs}), 20)
        for family in config["families"]:
            counts = {
                split: sum(
                    job["family"] == family and job["split"] == split for job in jobs
                )
                for split in ("train", "val", "test")
            }
            self.assertEqual(counts, {"train": 8, "val": 1, "test": 1})

    def test_end_to_end_after_moving_dataset(self):
        config = {
            "families": ["tabletop", "articulated"],
            "scenes_per_family": 3,
            "width": 160,
            "height": 120,
            "views_per_scene": 2,
            "snapshot_seconds": 0.15,
            "randomize_appearance": True,
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = build_dataset(config, root / "original")
            records = read_jsonl(output / "samples.jsonl")
            self.assertEqual(len(records), 12)
            saved_config = json.loads((output / "config.json").read_text())
            self.assertEqual(saved_config["pipeline_version"], __version__)
            for record in records:
                scene_dir = output / "scenes" / record["scene_id"]
                scene = json.loads((scene_dir / "scene.json").read_text())
                self.assertNotIn("objects", scene)
                self.assertNotIn("objects", record)
                self.assert_flat_label(scene_dir / "scene.xml", len(scene["geoms"]))
                view_dir = output / record["directory"]
                self.assert_flat_label(
                    view_dir / "target.xml", len(record["target_geom_ids"])
                )
                self.assertFalse((view_dir / "sample.json").exists())
                camera = json.loads((view_dir / "camera.json").read_text())
                self.assertNotIn("view_sampling", camera)
                self.assertNotIn("view_sampling", record)
            summary = json.loads((output / "summary.json").read_text())
            self.assertNotIn("view_quality", summary)
            source = read_jsonl(output / "train.jsonl")[0]
            user = source["messages"][0]["content"]
            self.assertIn("range_m", user)
            self.assertNotIn("source_name", user)
            self.assertNotIn("source_body_id", user)
            self.assertNotIn("origin_world_m", user)
            self.assertNotIn(source["messages"][1]["content"], user)
            self.assertNotIn("<geom", user)
            self.assertIn('<mujoco model="static_scene">', user)
            self.assertIn("each geom directly under worldbody", user)
            self.assertIn("pos in world coordinates", user)
            self.assertIn("plane, sphere, capsule, cylinder, ellipsoid, box", user)
            self.assertIn("Omit asset, mesh, and hfield", user)
            self.assertIn("only geoms with visible pixels", user)
            self.assertIn("partially occluded", user)
            camera_path = (output / source["images"][0]).with_name("camera.json")
            full_scene = prompt(json.loads(camera_path.read_text()), "all")
            self.assertIn("fully occluded geoms", full_scene)
            self.assertNotIn("only geoms with visible pixels", full_scene)
            for message in (user, full_scene):
                self.assertEqual(
                    message.splitlines()[:2],
                    ["RGB image: <image>", "Encoded metric depth image: <image>"],
                )
                self.assertEqual(message.count("<image>"), 2)
                self.assertNotRegex(message, r"[\u4e00-\u9fff]")
            moved = root / "moved"
            shutil.move(output, moved)
            # A depth offset in the first view should be reported without stopping the check.
            depth_path = moved / records[0]["directory"] / "depth_m.npy"
            np.save(depth_path, np.load(depth_path) + np.float32(0.005))
            subprocess.run(
                [sys.executable, str(CHECK_SCRIPT), str(moved), "--render-limit", "12"],
                cwd=temp,
                check=True,
            )
            report = json.loads((moved / "check.json").read_text())
            self.assertEqual(report["compiled_targets"], 12)
            self.assertEqual(report["rendered_targets"], 12)
            self.assertEqual(report["interior_depth_rmse_threshold_m"], 0.002)
            first_exceedance = report["interior_depth_rmse_exceedances"][0]
            self.assertEqual(first_exceedance["id"], records[0]["id"])
            self.assertGreater(first_exceedance["interior_depth_rmse_m"], 0.002)
            self.assertEqual(summary["groups"], 6)

            for split in ("train", "val", "test"):
                manifest = moved / f"{split}.jsonl"
                rows = read_jsonl(manifest)
                self.assertEqual(
                    len(rows), sum(record["split"] == split for record in records)
                )
                for row in rows:
                    for path in row["images"]:
                        self.assertFalse(Path(path).is_absolute())
                        self.assertTrue((manifest.parent / path).is_file())

    def test_cli_rejects_removed_commands(self):
        for command in ("pack", "convert"):
            with self.subTest(command=command):
                result = subprocess.run(
                    [sys.executable, "-m", "datagen", command, "--help"],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn(f"invalid choice: '{command}'", result.stderr)

    def test_label_structure_requires_flat_static_primitives(self):
        primitives = {
            "plane": "4 4 .1",
            "box": ".5 .5 .2",
            "capsule": ".1 .2",
            "cylinder": ".1 .2",
            "ellipsoid": ".1 .2 .3",
            "sphere": ".2",
        }
        geoms = [
            f'<geom name="g{i:04d}" type="{kind}" pos="{i} 0 .2" '
            f'quat="1 0 0 0" size="{size}"/>'
            for i, (kind, size) in enumerate(primitives.items())
        ]
        valid = f'<mujoco model="static_scene"><worldbody>{"".join(geoms)}</worldbody></mujoco>'
        sphere = geoms[-1]
        invalid_labels = {
            "asset": (
                valid.replace(
                    "<worldbody>", '<asset><material name="red"/></asset><worldbody>'
                ),
                "Training XML must contain only",
            ),
            "body": (
                valid.replace(
                    sphere, f'<body name="object" pos="1 0 0">{sphere}</body>'
                ),
                "Training XML only allows geom directly under worldbody",
            ),
            "joint": (
                valid.replace(sphere, '<joint type="hinge"/>' + sphere),
                "Training XML only allows geom directly under worldbody",
            ),
            "mesh": (
                valid.replace('type="sphere"', 'type="mesh"'),
                "Invalid primitive geom",
            ),
            "hfield": (
                valid.replace('type="sphere"', 'type="hfield"'),
                "Invalid primitive geom",
            ),
            "appearance": (
                valid.replace('name="g0005"', 'name="g0005" rgba="1 0 0 1"'),
                "Noncanonical geom attributes",
            ),
            "material": (
                valid.replace('name="g0005"', 'name="g0005" material="red"'),
                "Noncanonical geom attributes",
            ),
            "mass": (
                valid.replace('name="g0005"', 'name="g0005" mass="1"'),
                "Noncanonical geom attributes",
            ),
            "nested_geom": (
                valid.replace(sphere, sphere.replace("/>", f">{geoms[0]}</geom>")),
                "Invalid primitive geom",
            ),
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "label.xml"
            path.write_text(valid)
            self.assert_flat_label(path, len(primitives))
            for tag, (xml, message) in invalid_labels.items():
                with self.subTest(tag=tag):
                    path.write_text(xml)
                    with self.assertRaisesRegex(ValueError, message):
                        load_label(path)

    def test_checker_rejects_other_versions_before_writing_report(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            report = output / "check.json"
            archived_report = b'{"archived_report": true}\n'
            report.write_bytes(archived_report)
            for version in (None, "1.0.0", "1.1.0"):
                with self.subTest(version=version):
                    config = {} if version is None else {"pipeline_version": version}
                    (output / "config.json").write_text(json.dumps(config))
                    with self.assertRaisesRegex(ValueError, "regenerate"):
                        check_dataset(output)
                    self.assertEqual(report.read_bytes(), archived_report)

    def test_invalid_sampling_is_rejected_before_creating_dataset(self):
        invalid = (
            {"views_per_scene": 0},
            {"view_sampling": {"elevation_degrees": [-90, -70]}},
            {"families": ["primitives", "primitives"]},
            {"families": ["unknown_family"]},
        )
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "dataset"
            for options in invalid:
                with self.subTest(options=options):
                    with self.assertRaises(ValueError):
                        build_dataset({"families": ["primitives"]} | options, output)
                    self.assertFalse(output.exists())

    def test_generation_rejects_external_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "dataset"
            for families in ([], ["tabletop"]):
                with self.subTest(families=families):
                    config = {
                        "families": families,
                        "sources": [{"path": "external.xml"}],
                    }
                    with self.assertRaisesRegex(ValueError, "sources"):
                        build_dataset(config, output)
                    self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
