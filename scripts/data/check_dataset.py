"""Check dataset split isolation, XML labels, and rendered depth."""

import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


def load_label(path):
    """Load flat, primitive-only training XML without appearance or assets."""
    import mujoco

    root = ET.parse(path).getroot()
    if (
        root.tag != "mujoco"
        or set(root.attrib) - {"model"}
        or [node.tag for node in root] != ["worldbody"]
    ):
        raise ValueError(f"Training XML must contain only <mujoco><worldbody>: {path}")
    world = root[0]
    if world.attrib:
        raise ValueError(f"Noncanonical worldbody attributes in training XML: {path}")
    kinds = {"plane", "sphere", "capsule", "cylinder", "ellipsoid", "box"}
    for geom in world:
        if geom.tag != "geom":
            raise ValueError(
                f"Training XML only allows geom directly under worldbody, got {geom.tag}: {path}"
            )
        if len(geom) or geom.get("type") not in kinds:
            raise ValueError(f"Invalid primitive geom in training XML: {path}")
        if set(geom.attrib) - {"name", "type", "pos", "quat", "size"}:
            raise ValueError(f"Noncanonical geom attributes in training XML: {path}")
    return mujoco.MjModel.from_xml_path(str(path))


def interior_pixels(ids):
    """Exclude the one-pixel boundary of each geom, independently of ID ordering."""
    interior = ids >= 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            interior &= ids == np.roll(ids, (dy, dx), axis=(0, 1))
    interior[[0, -1], :] = False
    interior[:, [0, -1]] = False
    return interior


def check_dataset(output, render_limit=16):
    import mujoco
    from datagen import __version__
    from datagen.build import read_jsonl, write_json
    from datagen.render import Renderer

    output = Path(output).resolve()
    version = json.loads((output / "config.json").read_text()).get("pipeline_version")
    if version != __version__:
        raise ValueError(
            f"Dataset version {version!r} does not match {__version__}; "
            "regenerate the dataset with the current flat XML pipeline"
        )
    records = read_jsonl(output / "samples.jsonl")
    groups = {}
    for record in records:
        groups.setdefault(record["group"], set()).add(record["split"])
    assert all(
        len(splits) == 1 for splits in groups.values()
    ), "Scene group crosses splits"
    for scene_id in {record["scene_id"] for record in records}:
        directory = output / "scenes" / scene_id
        model = load_label(directory / "scene.xml")
        assert model.nq == model.nv == 0
        scene = json.loads((directory / "scene.json").read_text())
        assert model.ngeom == len(scene["geoms"])
        assert model.nbody == 1
    for split in ("train", "val", "test"):
        conversations = read_jsonl(output / f"{split}.jsonl")
        split_records = [r for r in records if r["split"] == split]
        assert len(conversations) == len(split_records)
        for conversation, record in zip(conversations, split_records):
            directory = output / record["directory"]
            images = [output / path for path in conversation["images"]]
            assert images == [directory / "rgb.png", directory / "depth.png"], record[
                "id"
            ]
            for image in images:
                assert image.is_file(), image
            assert conversation["messages"][0]["content"].count("<image>") == 2
            assert (
                conversation["messages"][1]["content"]
                == (directory / "target.xml").read_text()
            )
    selected = set(
        np.linspace(0, len(records) - 1, min(render_limit, len(records)), dtype=int)
    )
    rendered = []
    for index, record in enumerate(records):
        directory = output / record["directory"]
        model = load_label(directory / "target.xml")
        assert model.nq == model.nv == 0, record["id"]
        assert model.ngeom == len(record["target_geom_ids"]), record["id"]
        assert model.nbody == 1, record["id"]
        camera = json.loads((directory / "camera.json").read_text())
        depth = np.load(directory / "depth_m.npy")
        shape = (camera["height"], camera["width"])
        assert depth.shape == shape and depth.dtype == np.float32
        with Image.open(directory / "rgb.png") as rgb:
            assert rgb.size == shape[::-1]
        if index not in selected:
            continue
        model.vis.map.znear = camera["clip_near_m"] / model.stat.extent
        model.vis.map.zfar = camera["clip_far_m"] / model.stat.extent
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        with Renderer(model, width=shape[1], height=shape[0]) as renderer:
            rebuilt = renderer.render(data, camera)
        source_ids = np.load(directory / "segmentation.npy")
        valid = np.isfinite(depth) & np.isin(source_ids, record["target_geom_ids"])
        predicted_valid = np.isfinite(rebuilt["depth"])
        common = valid & predicted_valid
        difference = rebuilt["depth"][common] - depth[common]
        interior = (
            common & interior_pixels(source_ids) & interior_pixels(rebuilt["geom_ids"])
        )
        interior_difference = rebuilt["depth"][interior] - depth[interior]
        scene = json.loads(
            (output / "scenes" / record["scene_id"] / "scene.json").read_text()
        )
        plane_ids = [geom["id"] for geom in scene["geoms"] if geom["type"] == "plane"]
        source_foreground = valid & ~np.isin(source_ids, plane_ids)
        target_plane_ids = np.flatnonzero(
            model.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE)
        )
        target_foreground = predicted_valid & ~np.isin(
            rebuilt["geom_ids"], target_plane_ids
        )
        foreground_union = (source_foreground | target_foreground).sum()
        interior_union = ((source_foreground | target_foreground) & interior).sum()
        metrics = {
            "id": record["id"],
            "pixels": int(common.sum()),
            "depth_mae_m": float(np.abs(difference).mean()) if common.any() else None,
            "depth_rmse_m": (
                float(np.sqrt(np.mean(difference**2))) if common.any() else None
            ),
            "valid_iou": float(common.sum() / max(1, (valid | predicted_valid).sum())),
            "interior_pixels": int(interior.sum()),
            "interior_depth_rmse_m": (
                float(np.sqrt(np.mean(interior_difference**2)))
                if interior.any()
                else None
            ),
            "foreground_iou": (
                float((source_foreground & target_foreground).sum() / foreground_union)
                if foreground_union
                else 1.0
            ),
            "foreground_interior_iou": (
                float(
                    (source_foreground & target_foreground & interior).sum()
                    / interior_union
                )
                if interior_union
                else 1.0
            ),
        }
        # Axis-symmetric shapes have identical analytic geometry after canonical
        # rotation, but MuJoCo's finite render tessellation can change edge pixels.
        assert metrics["interior_pixels"] > 0, metrics
        assert (
            metrics["valid_iou"] > 0.995 and metrics["foreground_interior_iou"] > 0.995
        ), metrics
        rendered.append(metrics)
    interior_depth_rmse_threshold_m = 0.002
    interior_depth_rmse_exceedances = [
        {"id": metrics["id"], "interior_depth_rmse_m": metrics["interior_depth_rmse_m"]}
        for metrics in rendered
        if metrics["interior_depth_rmse_m"] is not None
        and metrics["interior_depth_rmse_m"] > interior_depth_rmse_threshold_m
    ]
    report = {
        "samples": len(records),
        "compiled_targets": len(records),
        "compiled_scenes": len({record["scene_id"] for record in records}),
        "scene_groups": len(groups),
        "split_overlap": 0,
        "rendered_targets": len(rendered),
        "render_checks": rendered,
        "interior_depth_rmse_threshold_m": interior_depth_rmse_threshold_m,
        "interior_depth_rmse_exceedances": interior_depth_rmse_exceedances,
    }
    write_json(output / "check.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Generated dataset directory")
    parser.add_argument(
        "--render-limit",
        type=int,
        default=16,
        help="Maximum samples to re-render (default: 16, 0 skips re-rendering)",
    )
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = "egl"
    check_dataset(args.dataset, args.render_limit)


if __name__ == "__main__":
    main()
