"""Launcher contract checks need no Torch installation or accelerator."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from finetune.cli import prepare_run
from finetune.config import apply_overrides, load_config
from finetune.data import prepare_split


def write_example(directory, image="rgb.png", extra=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "rgb.png").write_bytes(b"test-image")
    record = {
        "messages": [
            {"role": "user", "content": "Scene <image>"},
            {"role": "assistant", "content": "<mujoco/>"},
        ],
        "images": [image],
        "metadata": {"preserved": True},
    }
    record.update(extra or {})
    path = directory / "train.jsonl"
    path.write_text(json.dumps(record) + "\n")
    return path


class FinetuneTest(unittest.TestCase):
    def config(self, source):
        return {
            "name": "test",
            "dataset": {"train": str(source), "validation": None, "train_limit": None},
            "swift": {
                "model": "Qwen/Qwen3-VL-4B-Instruct",
                "learning_rate": 0.0001,
                "max_steps": 2,
            },
            "env": {},
        }

    def test_overrides_preserve_types_and_reject_namespace_typos(self):
        config = self.config("unused")
        resolved, changes = apply_overrides(
            config,
            [
                "swift.learning_rate=1e-5",
                "swift.max_steps=3",
                "swift.lora_rank=16",
                "dataset.train_limit=2",
                'env.CUDA_VISIBLE_DEVICES="0"',
            ],
        )
        self.assertEqual(resolved["swift"]["learning_rate"], 1e-5)
        self.assertEqual(resolved["swift"]["lora_rank"], 16)
        self.assertEqual(len(changes), 5)
        self.assertEqual(config["swift"]["max_steps"], 2)
        multiple, _ = apply_overrides(
            config, ['dataset.train=["first.jsonl", "second.jsonl"]']
        )
        self.assertEqual(multiple["dataset"]["train"], ["first.jsonl", "second.jsonl"])
        for expression in (
            "swfit.max_steps=2",
            "dataset.train_limt=1",
            "swift.max_steps=abc",
            "swift.max_steps=true",
            "swift.max_steps=1.5",
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                apply_overrides(config, [expression])

    def test_merge_resolves_each_source_and_preserves_original_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = write_example(root / "first")
            second = write_example(root / "second")
            originals = {path: path.read_bytes() for path in (first, second)}
            output = root / "run" / "train.jsonl"
            manifest = prepare_split([first, second], output)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(
                [row["images"][0] for row in rows],
                [str(path.parent / "rgb.png") for path in (first, second)],
            )
            self.assertTrue(rows[1]["metadata"]["preserved"])
            self.assertEqual(manifest["rows"], 2)
            self.assertEqual(
                manifest["sha256"], hashlib.sha256(output.read_bytes()).hexdigest()
            )
            for index, (path, contents) in enumerate(originals.items()):
                self.assertEqual(path.read_bytes(), contents)
                self.assertEqual(
                    manifest["sources"][index]["sha256"],
                    hashlib.sha256(contents).hexdigest(),
                )
            limited = prepare_split([first, second], root / "limited.jsonl", limit=1)
            self.assertEqual(limited["rows"], 1)
            self.assertEqual([item["rows"] for item in limited["sources"]], [1, 1])
            self.assertEqual(
                [item["selected_rows"] for item in limited["sources"]], [1, 0]
            )

    def test_remote_images_and_invalid_supervision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_example(root, "https://example.org/image.png")
            prepare_split([source], root / "normalized.jsonl")
            self.assertEqual(
                json.loads((root / "normalized.jsonl").read_text())["images"],
                ["https://example.org/image.png"],
            )
            for extra in (
                {"images": []},
                {"messages": [{"role": "user", "content": "<image>"}]},
            ):
                source = write_example(root, extra=extra)
                with self.assertRaises(ValueError):
                    prepare_split([source], root / "bad.jsonl")
            source = write_example(root, "missing.png")
            with self.assertRaises(FileNotFoundError):
                prepare_split([source], root / "missing.jsonl")

    def test_prepared_run_is_archived_without_training_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_example(root / "dataset")
            config_path = root / "config.json"
            config = self.config(source)
            config_path.write_text(json.dumps(config))
            with patch.dict("os.environ", {"WORLD_SIZE": "1"}):
                output = prepare_run(
                    config_path, ["swift.learning_rate=1e-5"], root / "run"
                )
                with self.assertRaises(FileExistsError):
                    prepare_run(config_path, output_dir=output)
            self.assertEqual(
                json.loads((output / "source_config.json").read_text()), config
            )
            resolved = json.loads((output / "resolved_config.json").read_text())
            self.assertEqual(resolved["swift"]["learning_rate"], 1e-5)
            self.assertEqual(
                resolved["swift"]["dataset"], [str(output / "data" / "train.jsonl")]
            )
            self.assertEqual(resolved["swift"]["split_dataset_ratio"], 0)
            self.assertFalse(resolved["swift"]["add_version"])
            self.assertEqual(
                json.loads((output / "status.json").read_text())["state"], "prepared"
            )
            self.assertTrue((output / "environment.json").is_file())
            self.assertTrue((output / "train.log").is_file())
            self.assertFalse((output / "args.json").exists())

    def test_managed_parameters_and_distributed_launcher_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_example(root / "dataset")
            config = self.config(source)
            config["swift"]["dataset"] = [str(source)]
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "manages"):
                load_config(config_path)
            with patch.dict("os.environ", {"WORLD_SIZE": "2"}):
                with self.assertRaisesRegex(ValueError, "torchrun"):
                    prepare_run(config_path, output_dir=root / "run")
            self.assertFalse((root / "run").exists())


if __name__ == "__main__":
    unittest.main()
