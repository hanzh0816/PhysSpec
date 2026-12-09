"""Launcher contract checks need no Torch installation or accelerator."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from finetune.cli import main, prepare_run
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
    def config(self, source, validation):
        return {
            "name": "test",
            "dataset": {
                "train": str(source),
                "validation": str(validation),
            },
            "swift": {
                "model": "Qwen/Qwen3-VL-4B-Instruct",
                "learning_rate": 0.0001,
                "max_steps": 2,
            },
        }

    def test_overrides_parse_values_and_reject_namespace_typos(self):
        config = self.config("unused", "unused-val")
        config["swift"]["report_to"] = ["tensorboard"]
        resolved = apply_overrides(
            config,
            [
                "swift.learning_rate=1e-5",
                "swift.max_steps=3",
                "swift.lora_rank=16",
                "swift.report_to=none",
                "dataset.train_limit=2",
            ],
        )
        self.assertEqual(resolved["swift"]["learning_rate"], 1e-5)
        self.assertEqual(resolved["swift"]["lora_rank"], 16)
        self.assertEqual(resolved["swift"]["report_to"], "none")
        self.assertEqual(resolved["dataset"]["train_limit"], 2)
        self.assertEqual(config["swift"]["max_steps"], 2)
        multiple = apply_overrides(
            config, ['dataset.train=["first.jsonl", "second.jsonl"]']
        )
        self.assertEqual(multiple["dataset"]["train"], ["first.jsonl", "second.jsonl"])
        for expression in (
            "swfit.max_steps=2",
            "dataset.train_limt=1",
            'env.CUDA_VISIBLE_DEVICES="0"',
        ):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                apply_overrides(config, [expression])

    def test_launcher_limits_are_validated_after_overrides(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_example(root / "dataset")
            config_path = root / "config.json"
            config_path.write_text(json.dumps(self.config(source, source)))
            for value in ("abc", "true", "1.5", "0"):
                with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "train_limit"
                ):
                    load_config(config_path, [f"dataset.train_limit={value}"])

    def test_validation_split_is_required_after_overrides(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_example(root / "train")
            validation = write_example(root / "val")
            config = self.config(source, validation)
            del config["dataset"]["validation"]
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, r"dataset\.validation is required"):
                load_config(config_path)
            resolved = load_config(config_path, [f"dataset.validation={validation}"])
            self.assertEqual(resolved["dataset"]["validation"], [str(validation.resolve())])
            self.assertNotIn("train_limit", resolved["dataset"])
            self.assertNotIn("validation_limit", resolved["dataset"])

    def test_local_paths_resolve_relative_to_project_and_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "project"
            source = write_example(root / "external-data")
            model = root / "external-model"
            model.mkdir()
            project.mkdir()
            (project / "data").symlink_to(source.parent, target_is_directory=True)
            (project / "models").symlink_to(model, target_is_directory=True)

            config = self.config("data/train.jsonl", "data/train.jsonl")
            config["swift"]["model"] = "./models"
            config_path = root / "training.json"
            config_path.write_text(json.dumps(config))
            with patch("finetune.config.PROJECT_ROOT", project):
                resolved = load_config(config_path)

            self.assertEqual(resolved["dataset"]["train"], [str(source.resolve())])
            self.assertEqual(resolved["dataset"]["validation"], [str(source.resolve())])
            self.assertEqual(resolved["swift"]["model"], str(model.resolve()))

    def test_merge_resolves_each_source_and_preserves_original_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = write_example(root / "first")
            second = write_example(root / "second")
            originals = {path: path.read_bytes() for path in (first, second)}
            output = root / "run" / "train.jsonl"
            prepare_split([first, second], output)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(
                [row["images"][0] for row in rows],
                [str(path.parent / "rgb.png") for path in (first, second)],
            )
            self.assertTrue(rows[1]["metadata"]["preserved"])
            for path, contents in originals.items():
                self.assertEqual(path.read_bytes(), contents)
            limited = root / "limited.jsonl"
            prepare_split([first, second], limited, limit=1)
            self.assertEqual(
                limited.read_text().splitlines(), output.read_text().splitlines()[:1]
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
            config_path = root / "config.json"
            config_path.write_text(json.dumps(self.config(source, source)))
            output = root / "run"
            with self.assertRaisesRegex(FileNotFoundError, "image not found"):
                prepare_run(config_path, output_dir=output)
            self.assertFalse((output / "status.json").exists())

    def test_prepared_run_is_archived_without_training_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_example(root / "train")
            validation = write_example(root / "val")
            config_path = root / "config.json"
            config = self.config(source, validation)
            config_path.write_text(json.dumps(config))
            with patch.dict("os.environ", {"NPROC_PER_NODE": "3"}):
                output, launch_config = prepare_run(
                    config_path,
                    [
                        "swift.learning_rate=1e-5",
                        "swift.per_device_train_batch_size=2",
                        "swift.gradient_accumulation_steps=4",
                    ],
                    root / "run",
                )
            with self.assertRaises(FileExistsError):
                prepare_run(config_path, output_dir=output)
            summary = json.loads((output / "config.json").read_text())
            self.assertEqual(summary["learning_rate"], 1e-5)
            self.assertEqual(summary["effective_batch_size"], 24)
            self.assertEqual(summary["dataset"]["train"], [str(source.resolve())])
            self.assertNotIn("nproc_per_node", summary)
            self.assertNotIn("swift", summary)
            self.assertNotIn("env", summary)
            swift = launch_config["swift"]
            self.assertEqual(
                swift["dataset"], [str(output / "data" / "train.jsonl")]
            )
            val_path = output / "data" / "val.jsonl"
            self.assertEqual(swift["val_dataset"], [str(val_path)])
            self.assertEqual(
                json.loads(val_path.read_text())["images"],
                [str((validation.parent / "rgb.png").resolve())],
            )
            self.assertEqual(swift["split_dataset_ratio"], 0)
            self.assertFalse(swift["add_version"])
            self.assertFalse((output / "dataset_manifest.json").exists())
            self.assertFalse((output / "status.json").exists())
            self.assertFalse((output / "train.log").exists())
            self.assertFalse((output / "args.json").exists())

    def test_main_delegates_launch_to_swift_cli(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            output = root / "run"
            config = self.config(write_example(root / "train"), write_example(root / "val"))
            config["swift"].update(
                target_modules=["q_proj", "v_proj"],
                model_kwargs={"image_max_token_num": 512},
                report_to=[],
                eval_steps=None,
            )
            config_path = root / "input.json"
            config_path.write_text(json.dumps(config))
            with (
                patch.dict(
                    "os.environ",
                    {"CUDA_VISIBLE_DEVICES": "0,1", "NPROC_PER_NODE": "2"},
                    clear=True,
                ),
                patch("finetune.cli.os.execve") as execve,
            ):
                main(["--config", str(config_path), "--output-dir", str(output)])

            executable, command, environment = execve.call_args.args
            self.assertEqual(
                command[:6],
                [executable, "-m", "swift.cli.main", "sft", "--output_dir", str(output)],
            )
            self.assertEqual(environment["NPROC_PER_NODE"], "2")
            self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "0,1")
            self.assertEqual(environment["SWANLAB_LOGDIR"], str(output / "swanlog"))
            self.assertIn("--report_to=none", command)
            self.assertIn("--add_version=False", command)
            self.assertIn('--model_kwargs={"image_max_token_num": 512}', command)
            self.assertFalse(any(arg.startswith("--eval_steps") for arg in command))
            target_index = command.index("--target_modules")
            self.assertEqual(command[target_index + 1 : target_index + 3], ["q_proj", "v_proj"])
            self.assertFalse((output / "command.json").exists())
            self.assertFalse((output / "train.log").exists())

    def test_managed_parameters_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_example(root / "dataset")
            config = self.config(source, source)
            config["swift"]["dataset"] = [str(source)]
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "manages"):
                load_config(config_path)


if __name__ == "__main__":
    unittest.main()
