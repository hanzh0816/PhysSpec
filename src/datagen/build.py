"""Generate scene groups, render observations, and write SFT conversations."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from utils.paths import OUTPUT_ROOT, OUTPUT_TIMEZONE

from . import __version__
from .export import export_snapshot, geom_records, scene_bounds
from .render import Renderer, orbit_camera, save_observation
from .scenes import generate_scene


DEFAULTS = {
    "name": "v1", "seed": 42, "families": [], "scenes_per_family": 3,
    "sources": [], "snapshot_seconds": 0.0, "views_per_scene": 4,
    "width": 640, "height": 480, "fovy": 45, "depth_range": [0.1, 16.0],
    "target_scope": "visible", "min_visible_pixels": 1,
    "randomize_appearance": False, "split": [0.8, 0.1, 0.1],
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
    path = Path(path).resolve()
    config = DEFAULTS | json.loads(path.read_text())
    for source in config["sources"]:
        source["path"] = str((path.parent / source["path"]).resolve())
    return config


def split_groups(groups, ratios, rng):
    """Split scene identities, before creating views or time snapshots."""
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
            jobs.append({"id": scene_id, "group": scene_id, "family": family,
                         "seed": config["seed"] + i, "split": splits[scene_id],
                         "time": config["snapshot_seconds"]})
    sources = config["sources"]
    groups = [s.get("group", str(Path(s["path"]).resolve())) for s in sources]
    splits = split_groups(groups, config["split"], rng)
    # An explicit split applies to the whole group, including other snapshots.
    splits.update({g: s["split"] for s, g in zip(sources, groups) if "split" in s})
    for i, (source, group) in enumerate(zip(sources, groups)):
        for j, time in enumerate(source.get("snapshot_times", [config["snapshot_seconds"]])):
            jobs.append({"id": f"import_{i:04d}_{j:03d}", "group": group,
                         "family": "imported", "seed": config["seed"] + i,
                         "split": splits[group], "source": source["path"],
                         "time": time, "cameras": source.get("cameras", [])})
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
    if "source" in job:
        model = mujoco.MjModel.from_xml_path(job["source"])
    else:
        source = generate_scene(job["family"], job["seed"])
        (directory / "source.xml").write_text(source)
        model = mujoco.MjModel.from_xml_string(source)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for _ in range(round(job["time"] / model.opt.timestep)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    xml, objects = export_snapshot(model, data)
    (directory / "scene.xml").write_text(xml)
    write_json(directory / "scene.json", job | {"snapshot_time": float(data.time),
               "geoms": geom_records(model, data), "objects": objects})
    center, radius = scene_bounds(model, data)
    model.vis.global_.fovy = config["fovy"]
    rng = np.random.default_rng(job["seed"] + 1000000)
    records = []
    named_cameras = job.get("cameras", [])
    count = len(named_cameras) or config["views_per_scene"]
    base_azimuth = rng.uniform(0, 360)
    with Renderer(model, width=config["width"], height=config["height"]) as renderer:
        for view in range(count):
            if config["randomize_appearance"]:
                randomize_appearance(model, rng)
            if named_cameras:
                camera = named_cameras[view]
            else:
                distance = radius / np.sin(np.deg2rad(config["fovy"] / 2)) * rng.uniform(1.05, 1.2)
                camera = orbit_camera(center, distance,
                                      base_azimuth + view * 360 / count + rng.uniform(-15, 15),
                                      rng.uniform(-50, -25))
            observation = renderer.render(data, camera)
            view_dir = directory / "views" / f"{view:03d}"
            save_observation(observation, view_dir, depth_range=config["depth_range"])
            ids, pixels = np.unique(observation["geom_ids"], return_counts=True)
            visible = ids[(ids >= 0) & (pixels >= config["min_visible_pixels"])].tolist()
            selected = visible if config["target_scope"] == "visible" else list(range(model.ngeom))
            xml, objects = export_snapshot(model, data, selected)
            (view_dir / "target.xml").write_text(xml)
            record = {"id": f"{job['id']}_{view:03d}", "scene_id": job["id"],
                      "group": job["group"], "family": job["family"], "split": job["split"],
                      "view": view, "directory": str(view_dir.relative_to(output)),
                      "visible_geom_ids": visible, "target_geom_ids": selected,
                      "target_scope": config["target_scope"], "objects": objects}
            write_json(view_dir / "sample.json", record)
            records.append(record)
    return records


def _build_one(arguments):
    return build_scene(*arguments)


def prompt(camera, scope):
    depth = {key: camera["depth_encoding"][key] for key in
             ("range_m", "channels", "formula", "invalid_value", "near_value", "far_value")}
    # Keep all input calibration explicit; no object metadata is sent to the VLM.
    calibration = {k: camera[k] for k in
                   ("width", "height", "K", "T_world_camera_cv")}
    for key in ("K", "T_world_camera_cv"):
        calibration[key] = np.round(calibration[key], 6).tolist()
    return (
        "RGB：<image>\n米制深度编码图：<image>\n"
        "请重建场景，直接输出可编译的 MuJoCo MJCF XML，不要解释或 Markdown。\n"
        "世界坐标单位为米，+Z 向上。相机坐标遵循 OpenCV：+X 向右、+Y 向下、+Z 向前。"
        "T_world_camera_cv 将相机坐标转换到世界坐标。深度是光轴方向距离。\n"
        f"相机标定：{json.dumps(calibration, ensure_ascii=False, separators=(',', ':'))}\n"
        f"深度编码：{json.dumps(depth, ensure_ascii=False, separators=(',', ':'))}\n"
        + ("只输出有可见像素的 geom；部分遮挡的基本体补全为完整形状。\n" if scope == "visible"
           else "输出完整场景，包括被遮挡部分；这是完整场景补全任务。\n")
        + "使用静态嵌套 body 表达对象及其父子参照关系，同一对象的基本体归入同一 body。"
        "每个对象以本标签保留的自身 geom 的世界轴对齐包围盒底面中心为原点，不包含子对象。"
        "所有 body 坐标轴与世界轴对齐，省略 body quat；body pos 相对父 body 原点，"
        "geom pos 相对所属 body 原点，geom quat 为 wxyz 朝向，size 使用 MuJoCo 定义（box 为半尺寸）。"
        "plane 直接放在 worldbody 下，其余 geom 必须放在对象 body 中。"
        "完全没有保留 geom 的父对象折叠，子对象提升到最近保留祖先或 worldbody。"
        "同层 body 按世界原点 x/y/z、自身几何、子树内容排序；每层先 geom 再子 body。"
        "geom 按类型字母顺序、pos/size/quat 数值顺序排列；深度优先连续命名 b0000、g0000……。"
        "世界原点和世界 geom 中心先保留6位小数，再相减得到相对位置；数值去除末尾零。"
        "不输出相机、灯光、纹理、颜色、质量、摩擦或关节。"
        "只允许 plane、sphere、capsule、cylinder、ellipsoid、box 六种基本体。"
        "不输出 asset、mesh 或 hfield。"
    )


def pack_dataset(output):
    """Regenerate absolute image paths after a dataset is moved to another host."""
    output = Path(output).resolve()
    version = json.loads((output / "config.json").read_text()).get("pipeline_version")
    if version != __version__:
        raise ValueError(f"Dataset version {version!r} does not match {__version__}; regenerate the dataset. "
                         "pack cannot convert old flat XML labels to the nested schema")
    records = read_jsonl(output / "samples.jsonl")
    splits = {split: [] for split in ("train", "val", "test")}
    for record in records:
        directory = output / record["directory"]
        camera = json.loads((directory / "camera.json").read_text())
        splits[record["split"]].append({
            "messages": [
                {"role": "user", "content": prompt(camera, record["target_scope"])},
                {"role": "assistant", "content": (directory / "target.xml").read_text()},
            ],
            "images": [str(directory / "rgb.png"), str(directory / "depth.png")],
        })
    for split, rows in splits.items():
        write_jsonl(output / f"{split}.jsonl", rows)
    return {split: len(rows) for split, rows in splits.items()}


def make_preview(output, records, per_family=2):
    selected = []
    counts = Counter()
    for record in records:
        if counts[record["family"]] < per_family:
            selected.append(record)
            counts[record["family"]] += 1
    tile_w, tile_h = 320, 264
    columns = 4
    canvas = Image.new("RGB", (tile_w * columns, tile_h * ((len(selected) + columns - 1) // columns)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, record in enumerate(selected):
        with Image.open(output / record["directory"] / "rgb.png") as source:
            tile = source.copy()
        tile.thumbnail((tile_w, 240))
        x, y = (i % columns) * tile_w, (i // columns) * tile_h
        canvas.paste(tile, (x, y + 24))
        draw.text((x + 5, y + 5), f"{record['family']} / {record['split']} / {record['view']}", fill="black")
    canvas.save(output / "preview.jpg")


def build_dataset(config, output=None, workers=1):
    config = DEFAULTS | config
    if config["target_scope"] not in ("visible", "all"):
        raise ValueError("target_scope must be visible or all")
    jobs = scene_jobs(config)
    if not jobs:
        raise ValueError("Configure at least one family or source MJCF")
    if output is None:
        now = datetime.now(OUTPUT_TIMEZONE)
        output = OUTPUT_ROOT / now.strftime("%Y-%m-%d") / "datasets" / f"{now:%H%M%S}_{config['name']}"
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", config | {"pipeline_version": __version__})
    arguments = [(job, config, str(output)) for job in jobs]
    records = []
    if workers == 1:
        for i, args in enumerate(arguments, 1):
            records.extend(_build_one(args))
            if i % 10 == 0 or i == len(jobs):
                print(f"Scenes {i}/{len(jobs)}", flush=True)
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, result in enumerate(pool.map(_build_one, arguments), 1):
                records.extend(result)
                if i % 10 == 0 or i == len(jobs):
                    print(f"Scenes {i}/{len(jobs)}", flush=True)
    write_jsonl(output / "samples.jsonl", records)
    counts = pack_dataset(output)
    make_preview(output, records)
    lengths = [len((output / r["directory"] / "target.xml").read_text()) for r in records]
    summary = {"version": __version__, "scenes": len(jobs),
               "groups": len({job["group"] for job in jobs}), "samples": len(records),
               "splits": counts, "families": dict(Counter(job["family"] for job in jobs)),
               "resolution": [config["width"], config["height"]],
               "target_scope": config["target_scope"],
               "target_chars": {"mean": int(np.mean(lengths)), "p95": int(np.percentile(lengths, 95)),
                                "max": max(lengths)}}
    write_json(output / "summary.json", summary)
    print(json.dumps({"output": str(output)} | summary, ensure_ascii=False, indent=2), flush=True)
    return output
