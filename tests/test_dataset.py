"""Exercise the complete training-data contract, including a moved dataset."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from datagen import __version__
from datagen.build import DEFAULTS, build_dataset, pack_dataset, read_jsonl, scene_jobs
from datagen.check import check_dataset, load_label


class DatasetTest(unittest.TestCase):
    def assert_flat_label(self, path, geom_count):
        model = load_label(path)
        self.assertEqual((model.nbody, model.nq, model.nv), (1, 0, 0))
        self.assertEqual(model.ngeom, geom_count)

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
        config = {"families": ["tabletop", "articulated"], "scenes_per_family": 3,
                  "width": 160, "height": 120, "views_per_scene": 2,
                  "snapshot_seconds": .15, "randomize_appearance": True}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = build_dataset(config, root / "original")
            records = read_jsonl(output / "samples.jsonl")
            self.assertEqual(len(records), 12)
            report = check_dataset(output, render_limit=12)
            self.assertEqual(report["compiled_targets"], 12)
            saved_config = json.loads((output / "config.json").read_text())
            self.assertEqual(saved_config["pipeline_version"], __version__)
            for record in records:
                scene_dir = output / "scenes" / record["scene_id"]
                scene = json.loads((scene_dir / "scene.json").read_text())
                self.assertNotIn("objects", scene)
                self.assertNotIn("objects", record)
                self.assert_flat_label(scene_dir / "scene.xml", len(scene["geoms"]))
                view_dir = output / record["directory"]
                self.assert_flat_label(view_dir / "target.xml", len(record["target_geom_ids"]))
                sample = json.loads((view_dir / "sample.json").read_text())
                self.assertEqual(sample, record)
            source = read_jsonl(output / "train.jsonl")[0]
            user = source["messages"][0]["content"]
            self.assertIn("range_m", user)
            self.assertNotIn("source_name", user)
            self.assertNotIn("source_body_id", user)
            self.assertNotIn("origin_world_m", user)
            self.assertNotIn(source["messages"][1]["content"], user)
            self.assertNotIn("<geom", user)
            self.assertIn('<mujoco model="static_scene">', user)
            self.assertIn("所有 geom 直接放在 worldbody 下", user)
            self.assertIn("geom pos 为世界位置", user)
            self.assertIn("只允许 plane、sphere、capsule、cylinder、ellipsoid、box 六种基本体", user)
            self.assertRegex(user, r"不输出[^。]*asset")
            moved = root / "moved"
            shutil.move(output, moved)
            pack_dataset(moved)
            self.assertTrue(all(Path(p).is_file() for row in read_jsonl(moved / "train.jsonl") for p in row["images"]))
            self.assertEqual(json.loads((moved / "summary.json").read_text())["groups"], 6)

    def test_label_structure_requires_flat_static_primitives(self):
        primitives = {"plane": "4 4 .1", "box": ".5 .5 .2", "capsule": ".1 .2",
                      "cylinder": ".1 .2", "ellipsoid": ".1 .2 .3", "sphere": ".2"}
        geoms = [f'<geom name="g{i:04d}" type="{kind}" pos="{i} 0 .2" '
                 f'quat="1 0 0 0" size="{size}"/>'
                 for i, (kind, size) in enumerate(primitives.items())]
        valid = f'<mujoco model="static_scene"><worldbody>{"".join(geoms)}</worldbody></mujoco>'
        sphere = geoms[-1]
        invalid_labels = {
            "asset": (valid.replace("<worldbody>", '<asset><material name="red"/></asset><worldbody>'),
                      "Training XML must contain only"),
            "body": (valid.replace(sphere, f'<body name="object" pos="1 0 0">{sphere}</body>'),
                     "Training XML only allows geom directly under worldbody"),
            "joint": (valid.replace(sphere, '<joint type="hinge"/>' + sphere),
                      "Training XML only allows geom directly under worldbody"),
            "mesh": (valid.replace('type="sphere"', 'type="mesh"'), "Invalid primitive geom"),
            "hfield": (valid.replace('type="sphere"', 'type="hfield"'), "Invalid primitive geom"),
            "appearance": (valid.replace('name="g0005"', 'name="g0005" rgba="1 0 0 1"'),
                           "Noncanonical geom attributes"),
            "material": (valid.replace('name="g0005"', 'name="g0005" material="red"'),
                         "Noncanonical geom attributes"),
            "mass": (valid.replace('name="g0005"', 'name="g0005" mass="1"'),
                     "Noncanonical geom attributes"),
            "nested_geom": (valid.replace(sphere, sphere.replace('/>', f'>{geoms[0]}</geom>')),
                            "Invalid primitive geom"),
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

    def test_dataset_commands_reject_other_versions_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            originals = {"train.jsonl": b'{"messages": [{"role": "assistant", "content": "archived XML"}]}\n',
                         "val.jsonl": b"old validation manifest\n", "test.jsonl": b"old test manifest\n",
                         "check.json": b'{"archived_report": true}\n'}
            for filename, content in originals.items():
                (output / filename).write_bytes(content)
            for version in (None, "1.0.0", "1.1.0"):
                config = {} if version is None else {"pipeline_version": version}
                (output / "config.json").write_text(json.dumps(config))
                for action in (pack_dataset, check_dataset):
                    with self.subTest(version=version, action=action.__name__):
                        with self.assertRaisesRegex(ValueError, "regenerate"):
                            action(output)
                        for filename, content in originals.items():
                            self.assertEqual((output / filename).read_bytes(), content)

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

    def test_external_asset_geometry_is_rejected_without_labels(self):
        scene = Path(__file__).resolve().parents[1] / "assets/scenes/import_assets/scene.xml"
        config = {"sources": [{"path": str(scene), "snapshot_times": [.1], "cameras": ["front"]}],
                  "width": 160, "height": 120}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "assets"
            with self.assertRaisesRegex(ValueError, "Unsupported geom type '(mesh|hfield)'"):
                build_dataset(config, output)
            self.assertEqual(list(output.rglob("scene.xml")), [])
            self.assertEqual(list(output.rglob("target.xml")), [])
            for filename in ("samples.jsonl", "train.jsonl", "val.jsonl", "test.jsonl"):
                self.assertFalse((output / filename).exists())


if __name__ == "__main__":
    unittest.main()
