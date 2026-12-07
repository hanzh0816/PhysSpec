"""Generate scene groups, render observations, and write SFT conversations."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import cache
from importlib.resources import files
import json
import multiprocessing
from pathlib import Path
import tomllib

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from utils.paths import OUTPUT_ROOT, OUTPUT_TIMEZONE

from . import __version__
from .export import export_xml, geom_records
from .render import Renderer, save_observation
from .scenes import FAMILIES, generate_scene
from .views import ViewSampler, sampling_settings

DEFAULTS = {
    "name": "v1",
    "seed": 42,
    "families": [],
    "scenes_per_family": 3,
    "snapshot_seconds": 0.0,
    "views_per_scene": 12,
    "width": 640,
    "height": 480,
    "fovy": 45,
    "depth_range": [0.1, 16.0],
    "target_scope": "visible",
    "min_visible_pixels": 1,
    "randomize_appearance": False,
    "split": [0.8, 0.1, 0.1],
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path, rows):
    with Path(path).open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_config(path):
    return DEFAULTS | json.loads(Path(path).read_text())


def split_groups(groups, ratios, rng):
    """Assign each scene to a split before rendering its views."""
    groups = list(dict.fromkeys(groups))
    order = rng.permutation(len(groups))
    n = len(groups)
    n_val = int(round(n * ratios[1]))
    n_test = int(round(n * ratios[2]))
    if n >= 3:
        n_val = max(int(ratios[1] > 0), n_val)
        n_test = max(int(ratios[2] > 0), n_test)
    n_train = n - n_val - n_test
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    return {groups[i]: label for i, label in zip(order, labels)}


def scene_jobs(config):
    rng = np.random.default_rng(config["seed"])
    jobs = []
    for family in config["families"]:
        ids = [f"{family}_{i:06d}" for i in range(config["scenes_per_family"])]
        splits = split_groups(ids, config["split"], rng)
        for i, scene_id in enumerate(ids):
            jobs.append(
                {
                    "id": scene_id,
                    "group": scene_id,
                    "family": family,
                    "seed": config["seed"] + i,
                    "split": splits[scene_id],
                    "time": config["snapshot_seconds"],
                }
            )
    return jobs


def randomize_appearance(model, rng):
    """Change only appearance. Geometry and the XML target stay fixed."""
    model.geom_rgba[:, :3] = rng.uniform(0.15, 0.9, (model.ngeom, 3))
    model.geom_rgba[:, 3] = 1
    model.geom_matid[:] = -1
    model.light_diffuse[:] = rng.uniform(0.45, 0.9, (model.nlight, 3))


def build_scene(job, config, output):
    output = Path(output)
    directory = output / "scenes" / job["id"]
    directory.mkdir(parents=True)
    source = generate_scene(job["family"], job["seed"])
    (directory / "source.xml").write_text(source)
    model = mujoco.MjModel.from_xml_string(source)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(round(job["time"] / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    (directory / "scene.xml").write_text(export_xml(model, data))
    write_json(
        directory / "scene.json",
        job | {"snapshot_time": float(data.time), "geoms": geom_records(model, data)},
    )
    model.vis.global_.fovy = config["fovy"]
    rng = np.random.default_rng(job["seed"] + 1000000)
    samples = []
    count = config["views_per_scene"]
    sampler = ViewSampler(
        model,
        data,
        count,
        config["fovy"],
        job["seed"] + 2000000,
        config.get("view_sampling"),
    )
    with Renderer(model, width=config["width"], height=config["height"]) as renderer:
        for view in range(count):
            if config["randomize_appearance"]:
                randomize_appearance(model, rng)
            try:
                observation = sampler.sample(renderer, view)
            except RuntimeError as exc:
                raise RuntimeError(f"Scene {job['id']}: {exc}") from exc
            view_dir = directory / "views" / f"{view:03d}"
            metadata = save_observation(
                observation, view_dir, depth_range=config["depth_range"]
            )
            ids, pixels = np.unique(observation["geom_ids"], return_counts=True)
            visible = ids[
                (ids >= 0) & (pixels >= config["min_visible_pixels"])
            ].tolist()
            selected = (
                visible
                if config["target_scope"] == "visible"
                else list(range(model.ngeom))
            )
            target_xml = export_xml(model, data, selected)
            (view_dir / "target.xml").write_text(target_xml)
            relative_dir = view_dir.relative_to(output)
            record = {
                "id": f"{job['id']}_{view:03d}",
                "scene_id": job["id"],
                "group": job["group"],
                "family": job["family"],
                "split": job["split"],
                "view": view,
                "directory": relative_dir.as_posix(),
                "visible_geom_ids": visible,
                "target_geom_ids": selected,
                "target_scope": config["target_scope"],
                "view_sampling": metadata["view_sampling"],
            }
            write_json(view_dir / "sample.json", record)
            conversation = {
                "messages": [
                    {
                        "role": "user",
                        "content": prompt(metadata, record["target_scope"]),
                    },
                    {"role": "assistant", "content": target_xml},
                ],
                "images": [
                    (relative_dir / "rgb.png").as_posix(),
                    (relative_dir / "depth.png").as_posix(),
                ],
            }
            samples.append((record, conversation))
    return samples


def _build_one(arguments):
    return build_scene(*arguments)


def _build_scenes(arguments, workers):
    if workers == 1:
        yield from map(_build_one, arguments)
    else:
        with ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            yield from pool.map(_build_one, arguments)


@cache
def _load_prompt_template():
    with files(__package__).joinpath("training_prompt.toml").open("rb") as stream:
        return tomllib.load(stream)


def prompt(camera, scope):
    depth = {
        key: camera["depth_encoding"][key]
        for key in (
            "range_m",
            "channels",
            "formula",
            "invalid_value",
            "near_value",
            "far_value",
        )
    }
    # Keep all input calibration explicit; no object metadata is sent to the VLM.
    calibration = {k: camera[k] for k in ("width", "height", "K", "T_world_camera_cv")}
    for key in ("K", "T_world_camera_cv"):
        calibration[key] = np.round(calibration[key], 6).tolist()
    template = _load_prompt_template()
    return template["template"].format(
        calibration=json.dumps(calibration, ensure_ascii=False, separators=(",", ":")),
        depth_encoding=json.dumps(depth, ensure_ascii=False, separators=(",", ":")),
        scope=template["scope"][scope],
    )


def make_preview(output, records, per_family=2):
    selected = []
    counts = Counter()
    for record in records:
        if counts[record["family"]] < per_family:
            selected.append(record)
            counts[record["family"]] += 1
    tile_w, tile_h = 320, 264
    columns = 4
    canvas = Image.new(
        "RGB",
        (tile_w * columns, tile_h * ((len(selected) + columns - 1) // columns)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for i, record in enumerate(selected):
        with Image.open(output / record["directory"] / "rgb.png") as source:
            tile = source.copy()
        tile.thumbnail((tile_w, 240))
        x, y = (i % columns) * tile_w, (i // columns) * tile_h
        canvas.paste(tile, (x, y + 24))
        draw.text(
            (x + 5, y + 5),
            f"{record['family']} / {record['split']} / {record['view']}",
            fill="black",
        )
    canvas.save(output / "preview.jpg")


def build_dataset(config, output=None, workers=1):
    config = DEFAULTS | config
    if config.pop("sources", []):
        raise ValueError(
            "The 'sources' option is unsupported. Select built-in scene families with 'families'."
        )
    if config["target_scope"] not in ("visible", "all"):
        raise ValueError("target_scope must be visible or all")
    for name in ("scenes_per_family", "views_per_scene"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (
        not isinstance(config["families"], list)
        or not all(isinstance(name, str) for name in config["families"])
        or len(set(config["families"])) != len(config["families"])
    ):
        raise ValueError("families must be a list of unique family names")
    unknown = set(config["families"]) - set(FAMILIES)
    if unknown:
        raise ValueError(f"Unknown scene families: {sorted(unknown)}")
    if not np.isfinite(config["fovy"]) or not 10 <= config["fovy"] <= 100:
        raise ValueError("fovy must be between 10 and 100 degrees")
    config["view_sampling"] = sampling_settings(config.get("view_sampling"))
    jobs = scene_jobs(config)
    if not jobs:
        raise ValueError(
            "Configure at least one procedural scene using families and scenes_per_family"
        )
    if output is None:
        now = datetime.now(OUTPUT_TIMEZONE)
        output = (
            OUTPUT_ROOT
            / now.strftime("%Y-%m-%d")
            / "datasets"
            / f"{now:%H%M%S}_{config['name']}"
        )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config | {"pipeline_version": __version__})
    arguments = [(job, config, str(output)) for job in jobs]
    records = []
    splits = {split: [] for split in ("train", "val", "test")}
    lengths = []
    for i, samples in enumerate(_build_scenes(arguments, workers), 1):
        for record, conversation in samples:
            records.append(record)
            splits[record["split"]].append(conversation)
            lengths.append(len(conversation["messages"][1]["content"]))
        if i % 10 == 0 or i == len(jobs):
            print(f"Scenes {i}/{len(jobs)}", flush=True)
    write_jsonl(output / "samples.jsonl", records)
    for split, rows in splits.items():
        write_jsonl(output / f"{split}.jsonl", rows)
    make_preview(output, records)
    qualities = [record["view_sampling"]["quality"] for record in records]
    summary = {
        "version": __version__,
        "scenes": len(jobs),
        "groups": len({job["group"] for job in jobs}),
        "samples": len(records),
        "splits": {split: len(rows) for split, rows in splits.items()},
        "families": dict(Counter(job["family"] for job in jobs)),
        "resolution": [config["width"], config["height"]],
        "target_scope": config["target_scope"],
        "views_per_scene": config["views_per_scene"],
        "view_quality": {
            "rejected_candidates": sum(
                record["view_sampling"]["attempts"] - 1 for record in records
            ),
            "min_content_fraction": min(item["content_fraction"] for item in qualities),
            "max_border_fraction": max(item["border_fraction"] for item in qualities),
            "min_camera_height_m": min(item["camera_height_m"] for item in qualities),
            "downward_angle_degrees": [
                min(item["downward_angle_degrees"] for item in qualities),
                max(item["downward_angle_degrees"] for item in qualities),
            ],
        },
        "target_chars": {
            "mean": int(np.mean(lengths)),
            "p95": int(np.percentile(lengths, 95)),
            "max": max(lengths),
        },
    }
    write_json(output / "summary.json", summary)
    print(
        json.dumps({"output": str(output)} | summary, ensure_ascii=False, indent=2),
        flush=True,
    )
    return output
