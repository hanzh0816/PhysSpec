#!/usr/bin/env python3
"""Compile a predicted static MJCF, then compare calibrated RGB/depth renders.

The input XML is compiled unchanged. A separate evaluation_scene.xml copies only
reference cameras, lights, visual settings and statistic (clipping/shadow scale).
No reference geometry, materials, textures, body poses or physics are copied.
"""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

from physspec_data.paths import create_output_dir

os.environ.setdefault("MUJOCO_GL", "egl")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", required=True, type=Path)
    parser.add_argument("--reference-dir", type=Path, required=True,
                        help="Archived static-scene observation directory")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Empty output directory; default: outputs/YYYY-MM-DD/evaluation/HHMMSS_<source-run> (Asia/Shanghai)")
    return parser.parse_args()


def inspect_xml(path):
    """Reject external resources/plugins before invoking the MuJoCo compiler."""
    payload = path.read_bytes()
    if len(payload) > 2_000_000:
        raise ValueError("XML exceeds the 2 MB primitive-scene limit")
    upper = payload.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError("DTD/entity declarations are not allowed")
    root = ET.fromstring(payload)
    if root.tag != "mujoco":
        raise ValueError("Expected a <mujoco> root element")
    forbidden_tags = {"include", "plugin", "extension", "attach", "model",
                      "mesh", "hfield", "skin", "flex", "flexcomp"}
    primitive_types = {"plane", "sphere", "capsule", "ellipsoid", "cylinder", "box"}
    for node in root.iter():
        if node.tag in forbidden_tags:
            raise ValueError(f"Only self-contained MJCF primitives are allowed: <{node.tag}>")
        for attr in node.attrib:
            if attr.lower().startswith("file"):
                raise ValueError(f"External resource attribute is not allowed: {node.tag}.{attr}")
        if node.tag == "geom" and node.get("type", "sphere") not in primitive_types:
            raise ValueError(f"Non-primitive geom type: {node.get('type')}")
    return root, hashlib.sha256(payload).hexdigest()


def check_static(model, mujoco, np):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial_position = data.geom_xpos.copy()
    initial_rotation = data.geom_xmat.copy()
    step = float(model.opt.timestep)
    if not math.isfinite(step) or step <= 0:
        raise ValueError("Invalid simulation timestep")
    steps = math.ceil(0.5 / step)
    if steps > 100_000:
        raise ValueError("Timestep would require more than 100000 static-check steps")
    max_translation = 0.0
    max_rotation_matrix_delta = 0.0
    finite = True
    for _ in range(steps):
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        finite = finite and bool(np.isfinite(data.geom_xpos).all()
                                 and np.isfinite(data.geom_xmat).all()
                                 and np.isfinite(data.qpos).all()
                                 and np.isfinite(data.qvel).all())
        if not finite:
            break
        if model.ngeom:
            max_translation = max(max_translation, float(np.linalg.norm(
                data.geom_xpos - initial_position, axis=1).max()))
            max_rotation_matrix_delta = max(max_rotation_matrix_delta, float(np.abs(
                data.geom_xmat - initial_rotation).max()))
    warnings = {name: int(data.warning[int(getattr(mujoco.mjtWarning, name))].number)
                for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL")}
    passed = (model.nq == 0 and model.nv == 0 and finite
              and max_translation <= 1e-10 and max_rotation_matrix_delta <= 1e-10
              and all(value == 0 for value in warnings.values())
              and data.time >= 0.5 - 1e-10)
    return {
        "passed": bool(passed), "definition": "nq=nv=0; all geom poses unchanged over >=0.5 s",
        "nq": int(model.nq), "nv": int(model.nv), "nbody": int(model.nbody),
        "ngeom": int(model.ngeom), "steps": steps, "simulation_seconds": float(data.time),
        "maximum_geom_translation_m": max_translation,
        "maximum_geom_rotation_matrix_element_delta": max_rotation_matrix_delta,
        "finite_state": finite, "numerical_warnings": warnings,
    }


def make_calibrated_xml(raw_root, reference_root, output_path):
    """Build a clearly identified render-only copy; leave predicted objects intact."""
    root = copy.deepcopy(raw_root)
    reference_world = reference_root.find("worldbody")
    world = root.find("worldbody")
    if world is None or reference_world is None:
        raise ValueError("Prediction and reference must contain <worldbody>")
    reference_render_nodes = [node for node in reference_world if node.tag in {"camera", "light"}]
    if not any(node.tag == "camera" for node in reference_render_nodes):
        raise ValueError("Reference needs a worldbody camera")
    # Avoid inheriting generated camera/light defaults into reference calibration.
    removed = {"camera": 0, "light": 0, "visual": 0, "statistic": 0}
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag in {"camera", "light"} or (
                    parent is root and child.tag in {"visual", "statistic"}):
                removed[child.tag] += 1
                parent.remove(child)
    for tag in ("visual", "statistic"):
        node = reference_root.find(tag)
        if node is not None:
            root.insert(0, copy.deepcopy(node))
    for node in reference_render_nodes:
        world.append(copy.deepcopy(node))
    root.insert(0, ET.Comment(
        " EVALUATION COPY: reference camera/light/visual/statistic only; predicted geometry unchanged. "))
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)
    return {
        "enabled": True, "derived_xml": str(output_path),
        "copied_reference_fields": ["worldbody/camera", "worldbody/light", "visual", "statistic"],
        "removed_generated_render_elements": removed,
        "reference_geometry_or_materials_copied": False,
        "reason": "Fix viewing geometry, illumination, framebuffer and clipping/shadow scale for evaluation.",
        "boundary": "This render-only derivative is not the original model response; raw compilation/staticity are reported separately.",
    }


def render(model, camera_name, width, height, mujoco, np):
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=camera_name)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy().astype(np.float32)
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render().copy()
    geom_ids = segmentation[..., 0]
    is_geom = ((segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
               & (geom_ids >= 0) & (geom_ids < model.ngeom))
    valid = is_geom & np.isfinite(depth) & (depth > 0)
    foreground = np.zeros_like(valid)
    if model.ngeom:
        foreground[is_geom] = model.geom_type[geom_ids[is_geom]] != int(mujoco.mjtGeom.mjGEOM_PLANE)
    foreground &= valid
    depth[~valid] = np.nan
    return rgb, depth, valid, foreground


def verify_geometry_unchanged(original, calibrated, mujoco, np):
    checks = {name: getattr(original, name) == getattr(calibrated, name)
              for name in ("nbody", "ngeom", "nq", "nv", "nmat", "ntex")}
    for name in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_bodyid",
                 "geom_rgba", "geom_matid", "body_pos", "body_quat"):
        before, after = getattr(original, name), getattr(calibrated, name)
        checks[name] = before.shape == after.shape and bool(np.array_equal(before, after))
    before_data, after_data = mujoco.MjData(original), mujoco.MjData(calibrated)
    mujoco.mj_forward(original, before_data)
    mujoco.mj_forward(calibrated, after_data)
    for name in ("geom_xpos", "geom_xmat"):
        before, after = getattr(before_data, name), getattr(after_data, name)
        checks[name] = before.shape == after.shape and bool(np.allclose(before, after, rtol=0, atol=1e-12))
    if not all(checks.values()):
        raise RuntimeError("Render calibration unexpectedly changed predicted geometry: "
                           + ", ".join(name for name, value in checks.items() if not value))
    return checks


def depth_preview(depth, valid, near, far, np):
    if not 0 < near < far:
        raise ValueError("Invalid depth preview range")
    result = np.zeros(depth.shape, dtype=np.uint8)
    result[valid] = np.round(255 - 254 * np.clip(
        (depth[valid] - near) / (far - near), 0, 1)).astype(np.uint8)
    return result


def masked_depth_metrics(predicted, reference, mask, np):
    count = int(mask.sum())
    if not count:
        return {"pixels": 0, "mae_m": None, "rmse_m": None, "bias_m": None}
    error = predicted[mask].astype(np.float64) - reference[mask].astype(np.float64)
    return {"pixels": count, "mae_m": float(np.abs(error).mean()),
            "rmse_m": float(np.sqrt(np.mean(error ** 2))), "bias_m": float(error.mean())}


def write_comparison(reference_rgb, predicted_rgb, reference_depth_preview,
                     predicted_depth_preview, path, Image, ImageDraw):
    height, width = reference_rgb.shape[:2]
    label_height = 24
    canvas = Image.new("RGB", (width * 2, (height + label_height) * 2), "white")
    drawing = ImageDraw.Draw(canvas)
    for column, row, title, array in (
        (0, 0, "Reference RGB", reference_rgb), (1, 0, "Predicted RGB (fixed camera/light)", predicted_rgb),
        (0, 1, "Reference optical-axis depth", reference_depth_preview),
        (1, 1, "Predicted optical-axis depth (same range)", predicted_depth_preview),
    ):
        x, y = column * width, row * (height + label_height)
        drawing.text((x + 8, y + 5), title, fill="black")
        canvas.paste(Image.fromarray(array).convert("RGB"), (x, y + label_height))
    canvas.save(path)


def run(args, report):
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw

    report["mujoco_version"] = mujoco.__version__
    report["backend"] = os.environ["MUJOCO_GL"]
    report["phase"] = "input_validation"
    raw_root, digest = inspect_xml(args.xml)
    report["input"] = {"xml": str(args.xml), "sha256": digest,
                       "self_contained_primitives_preflight": True}
    report["phase"] = "raw_compilation"
    model = mujoco.MjModel.from_xml_path(str(args.xml))
    report["raw_compilation"] = {"passed": True, "compiled_unchanged": True}
    report["phase"] = "raw_static_check"
    report["raw_static_check"] = check_static(model, mujoco, np)

    report["phase"] = "reference_loading"
    camera = json.loads((args.reference_dir / "camera.json").read_text(encoding="utf-8"))
    width, height = int(camera["width"]), int(camera["height"])
    reference_rgb = np.asarray(Image.open(args.reference_dir / "rgb.png").convert("RGB"))
    reference_depth = np.load(args.reference_dir / "depth_m.npy", allow_pickle=False)
    reference_foreground = np.asarray(Image.open(args.reference_dir / "foreground_mask.png").convert("L")) > 0
    if (reference_rgb.shape != (height, width, 3) or reference_depth.shape != (height, width)
            or reference_foreground.shape != (height, width)):
        raise ValueError("Reference image/depth/mask shapes disagree with camera.json")
    reference_valid = np.isfinite(reference_depth) & (reference_depth > 0)
    reference_foreground &= reference_valid
    reference_root, reference_digest = inspect_xml(args.reference_dir / "scene.xml")
    report["reference"] = {"directory": str(args.reference_dir), "xml_sha256": reference_digest,
                           "camera_name": camera["camera_name"], "resolution": [width, height]}

    report["phase"] = "calibrated_rendering"
    evaluation_xml = args.output_dir / "evaluation_scene.xml"
    report["calibration_override"] = make_calibrated_xml(raw_root, reference_root, evaluation_xml)
    evaluation_model = mujoco.MjModel.from_xml_path(str(evaluation_xml))
    report["calibration_override"]["geometry_preservation_checks"] = verify_geometry_unchanged(
        model, evaluation_model, mujoco, np)
    rgb, depth, valid, foreground = render(
        evaluation_model, camera["camera_name"], width, height, mujoco, np)
    preview_settings = camera["depth"]["preview"]
    near, far = float(preview_settings["near_m"]), float(preview_settings["far_m"])
    predicted_preview = depth_preview(depth, valid, near, far, np)
    reference_preview = depth_preview(reference_depth, reference_valid, near, far, np)
    paths = {name: args.output_dir / filename for name, filename in {
        "rgb": "rgb.png", "depth_m": "depth_m.npy", "depth_preview": "depth_preview.png",
        "valid_mask": "valid_mask.png", "foreground_mask": "foreground_mask.png",
        "comparison": "comparison.png", "evaluation_xml": "evaluation_scene.xml",
    }.items()}
    Image.fromarray(rgb).save(paths["rgb"])
    np.save(paths["depth_m"], depth)
    Image.fromarray(predicted_preview).save(paths["depth_preview"])
    Image.fromarray(valid.astype(np.uint8) * 255).save(paths["valid_mask"])
    Image.fromarray(foreground.astype(np.uint8) * 255).save(paths["foreground_mask"])
    write_comparison(reference_rgb, rgb, reference_preview, predicted_preview,
                     paths["comparison"], Image, ImageDraw)
    report["artifacts"] = {key: str(value) for key, value in paths.items()}

    report["phase"] = "metrics"
    common_valid = valid & reference_valid
    foreground_union = foreground | reference_foreground
    foreground_intersection = foreground & reference_foreground
    union_count = int(foreground_union.sum())
    rgb_error = np.abs(rgb.astype(np.float32) - reference_rgb.astype(np.float32))
    report["metrics"] = {
        "depth_common_valid": masked_depth_metrics(depth, reference_depth, common_valid, np),
        "depth_common_valid_foreground_union": masked_depth_metrics(
            depth, reference_depth, common_valid & foreground_union, np),
        "foreground_silhouette_iou": (float(foreground_intersection.sum() / union_count)
                                      if union_count else None),
        "foreground_intersection_pixels": int(foreground_intersection.sum()),
        "foreground_union_pixels": union_count,
        "reference_foreground_pixels": int(reference_foreground.sum()),
        "predicted_foreground_pixels": int(foreground.sum()),
        "reference_valid_depth_pixels": int(reference_valid.sum()),
        "predicted_valid_depth_pixels": int(valid.sum()),
        "rgb_mae_0_to_255_all_pixels": float(rgb_error.mean()),
        "rgb_mae_0_to_255_foreground_union": (float(rgb_error[foreground_union].mean())
                                             if union_count else None),
        "definitions": {
            "valid_depth": "Finite positive optical-axis depth at a rendered MJCF geom; sky/background is NaN.",
            "common_valid": "Intersection of reference and prediction valid depth masks; missing surfaces excluded.",
            "foreground": "Visible geom whose MuJoCo geom type is not plane, independent of object names.",
            "foreground_union_depth": "Common-valid pixels inside either foreground silhouette.",
            "silhouette_iou": "Intersection/union of both non-plane silhouettes; null if both empty.",
            "rgb_mae": "Appearance-only absolute channel error, affected by generated color/material/background.",
            "boundary": "Single-view image agreement does not establish 3D or physical equivalence.",
        },
    }
    report["phase"] = "completed"
    report["evaluation_completed"] = True
    report["success"] = bool(report["raw_static_check"]["passed"])
    if not report["success"]:
        report["error"] = "Original XML compiled and was rendered, but failed the static-scene requirement"


def main():
    args = parse_args()
    args.xml = args.xml.expanduser().resolve()
    args.reference_dir = args.reference_dir.expanduser().resolve()
    args.output_dir = create_output_dir(args.output_dir, "evaluation", args.xml.parent.name)
    report_path = args.output_dir / "evaluation.json"
    report = {"success": False, "evaluation_completed": False,
              "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "raw_compilation": {"passed": False, "compiled_unchanged": False}}
    try:
        run(args, report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                               encoding="utf-8")
    print(json.dumps({"success": report["success"], "phase": report.get("phase"),
                      "evaluation": str(report_path), "artifacts": report.get("artifacts", {})}, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
