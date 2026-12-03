"""Exercise the complete training-data contract, including a moved dataset."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from physspec_data.check import check_dataset
from physspec_data.dataset import DEFAULTS, build_dataset, pack_dataset, read_jsonl, scene_jobs


class DatasetTest(unittest.TestCase):
    def test_snapshot_group_split(self):
        config = DEFAULTS | {"families": ["primitives", "stairs"], "scenes_per_family": 10,
            "sources": [{"path": "/tmp/scene.xml", "group": "same", "snapshot_times": [0, 1]},
                        {"path": "/tmp/other.xml", "group": "same", "split": "test"}]}
        jobs = scene_jobs(config)
        self.assertEqual({job["split"] for job in jobs if job["group"] == "same"}, {"test"})
        for family in config["families"]:
            counts = {split: sum(job["family"] == family and job["split"] == split for job in jobs)
                      for split in ("train", "val", "test")}
            self.assertEqual(counts, {"train": 8, "val": 1, "test": 1})

    def test_end_to_end_and_repack(self):
        config = {"families": ["primitives", "articulated"], "scenes_per_family": 3,
                  "width": 160, "height": 120, "views_per_scene": 2,
                  "snapshot_seconds": .15, "randomize_appearance": True}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = build_dataset(config, root / "original")
            records = read_jsonl(output / "samples.jsonl")
            self.assertEqual(len(records), 12)
            report = check_dataset(output, render_limit=12)
            self.assertEqual(report["compiled_targets"], 12)
            source = read_jsonl(output / "train.jsonl")[0]
            user = source["messages"][0]["content"]
            self.assertIn("range_m", user)
            self.assertNotIn("source_name", user)
            self.assertNotIn("<mujoco", user)
            moved = root / "moved"
            shutil.move(output, moved)
            pack_dataset(moved)
            self.assertTrue(all(Path(p).is_file() for row in read_jsonl(moved / "train.jsonl") for p in row["images"]))
            self.assertEqual(json.loads((moved / "summary.json").read_text())["groups"], 6)

    def test_import_at_multiple_times(self):
        scene = Path(__file__).resolve().parents[1] / "assets/scenes/smoke.xml"
        config = {"sources": [{"path": str(scene), "snapshot_times": [0, .6], "cameras": ["demo"]}],
                  "width": 160, "height": 120}
        with tempfile.TemporaryDirectory() as temp:
            output = build_dataset(config, Path(temp) / "import")
            report = check_dataset(output, render_limit=2)
            self.assertEqual(report["scene_groups"], 1)
            self.assertEqual(report["samples"], 2)
            a, b = [output / "scenes" / f"import_0000_{i:03d}" / "scene.xml" for i in range(2)]
            self.assertNotEqual(a.read_text(), b.read_text())

    def test_external_assets_are_embedded(self):
        scene = Path(__file__).resolve().parents[1] / "assets/scenes/import_assets/scene.xml"
        config = {"sources": [{"path": str(scene), "snapshot_times": [.1], "cameras": ["front"]}],
                  "width": 160, "height": 120}
        with tempfile.TemporaryDirectory() as temp:
            output = build_dataset(config, Path(temp) / "assets")
            report = check_dataset(output, render_limit=1)
            self.assertEqual(report["compiled_targets"], 1)
            text = (output / "scenes/import_0000_000/scene.xml").read_text()
            self.assertIn("vertex=", text)
            self.assertIn("elevation=", text)
            self.assertNotIn("file=", text)


if __name__ == "__main__":
    unittest.main()
