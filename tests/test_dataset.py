"""Exercise the complete training-data contract, including a moved dataset."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import mujoco
import numpy as np

from datagen import __version__
from datagen.build import DEFAULTS, build_dataset, pack_dataset, read_jsonl, scene_jobs
from datagen.check import check_dataset, load_label


class DatasetTest(unittest.TestCase):
    def assert_object_mapping(self, path, objects, source, geom_ids):
        model = load_label(path)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        self.assertEqual(model.nbody - 1, len(objects))
        mapped = []
        for obj in objects:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj["name"])
            self.assertGreater(body_id, 0)
            parent_id = model.body_parentid[body_id]
            parent = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_id)
            self.assertEqual(obj["parent"], parent)
            np.testing.assert_allclose(data.xpos[body_id], obj["origin_world_m"], atol=1e-9)
            self.assertEqual(model.body_geomnum[body_id], len(obj["geom_ids"]))
            self.assertIn(obj["relation"], {"world", "source", "contact", "ancestor"})
            for geom_id in obj["geom_ids"]:
                self.assertEqual(source.geom_bodyid[geom_id], obj["source_body_id"])
            mapped.extend(obj["geom_ids"])
        finite_ids = [geom_id for geom_id in geom_ids
                      if source.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_PLANE]
        self.assertCountEqual(mapped, finite_ids)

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
                source_model = mujoco.MjModel.from_xml_path(str(scene_dir / "source.xml"))
                self.assertTrue(any(obj["parent"] != "world" for obj in scene["objects"]))
                self.assert_object_mapping(scene_dir / "scene.xml", scene["objects"],
                                           source_model, range(source_model.ngeom))
                view_dir = output / record["directory"]
                self.assert_object_mapping(view_dir / "target.xml", record["objects"],
                                           source_model, record["target_geom_ids"])
                sample = json.loads((view_dir / "sample.json").read_text())
                self.assertEqual(sample["objects"], record["objects"])
            source = read_jsonl(output / "train.jsonl")[0]
            user = source["messages"][0]["content"]
            self.assertIn("range_m", user)
            self.assertNotIn("source_name", user)
            self.assertNotIn("source_body_id", user)
            self.assertNotIn("origin_world_m", user)
            self.assertNotIn("<mujoco", user)
            self.assertIn("body pos 相对父 body 原点", user)
            self.assertIn("geom pos 相对所属 body 原点", user)
            self.assertIn("只允许 plane、sphere、capsule、cylinder、ellipsoid、box 六种基本体", user)
            self.assertRegex(user, r"不输出[^。]*asset")
            moved = root / "moved"
            shutil.move(output, moved)
            pack_dataset(moved)
            self.assertTrue(all(Path(p).is_file() for row in read_jsonl(moved / "train.jsonl") for p in row["images"]))
            self.assertEqual(json.loads((moved / "summary.json").read_text())["groups"], 6)

    def test_label_structure_requires_nested_static_objects(self):
        geom = '<geom name="g0001" type="sphere" pos="0 0 .2" quat="1 0 0 0" size=".2"/>'
        child = f'<body name="b0001" pos=".3 0 .4">{geom}</body>'
        box = '<geom name="g0000" type="box" pos="0 0 .2" quat="1 0 0 0" size=".5 .5 .2"/>'
        parent = f'<body name="b0000" pos="1 2 0">{box}{child}</body>'
        plane = '<geom name="floor" type="plane" pos="0 0 0" quat="1 0 0 0" size="4 4 .1"/>'
        valid = f'<mujoco><worldbody>{plane}{parent}</worldbody></mujoco>'
        invalid_labels = {
            "asset": (valid.replace("<worldbody>", '<asset><material name="red"/></asset><worldbody>'),
                      "Training XML must contain only"),
            "flat_sphere": (f'<mujoco><worldbody>{geom}</worldbody></mujoco>',
                            "Invalid geom placement/type"),
            "joint": (valid.replace(child, child.replace(geom, '<joint type="hinge"/>' + geom)),
                      "Training XML only allows body/geom"),
            "body_orientation": (valid.replace('name="b0001"', 'name="b0001" quat="1 0 0 0"'),
                                 "Noncanonical body attributes"),
            "appearance": (valid.replace('name="g0001"', 'name="g0001" rgba="1 0 0 1"'),
                           "Noncanonical geom attributes"),
            "nested_plane": (valid.replace(geom, plane), "Invalid geom placement/type"),
            "empty_parent": (valid.replace(box, ""), "Object body must contain its own geom"),
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "label.xml"
            path.write_text(valid)
            model = load_label(path)
            self.assertEqual((model.ngeom, model.nbody, model.nq), (3, 3, 0))
            for tag, (xml, message) in invalid_labels.items():
                with self.subTest(tag=tag):
                    path.write_text(xml)
                    with self.assertRaisesRegex(ValueError, message):
                        load_label(path)

    def test_repack_rejects_old_version_before_overwriting_conversations(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            original = b'{"messages": [{"role": "assistant", "content": "old flat XML"}]}\n'
            (output / "train.jsonl").write_bytes(original)
            for version in (None, "1.0.0"):
                with self.subTest(version=version):
                    config = {} if version is None else {"pipeline_version": version}
                    (output / "config.json").write_text(json.dumps(config))
                    with self.assertRaisesRegex(ValueError, "regenerate"):
                        pack_dataset(output)
                    self.assertEqual((output / "train.jsonl").read_bytes(), original)
                    self.assertFalse((output / "val.jsonl").exists())
                    self.assertFalse((output / "test.jsonl").exists())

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
