"""Bake one MuJoCo simulation state into static MJCF and export calibrated RGB-D.

Uses headless EGL by default. Only self-contained rigid-body MJCF is supported;
external assets, plugins, skins and flexes need a separate packaging/baking path.
Depth is camera-plane distance in metres, not Euclidean range. See official docs:
https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-camera
https://github.com/google-deepmind/mujoco/blob/main/python/mujoco/rendering/classic/renderer.py
"""

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import traceback
import xml.etree.ElementTree as ET

from utils.paths import PROJECT_ROOT, create_output_dir

from .observation import render_rgbd


def add_arguments(parser):
    parser.add_argument(
        "--scene", type=Path, default=PROJECT_ROOT / "assets/scenes/smoke.xml"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Empty output directory; default: outputs/YYYY-MM-DD/static_scene/HHMMSS_<scene> (Asia/Shanghai)",
    )
    parser.add_argument("--snapshot-seconds", type=float, default=0.6)
    parser.add_argument("--static-steps", type=int, default=100)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--camera", default="demo")
    parser.add_argument("--preview-near-m", type=float, default=None)
    parser.add_argument("--preview-far-m", type=float, default=None)


def validate_args(args):
    if not math.isfinite(args.snapshot_seconds) or args.snapshot_seconds < 0:
        raise ValueError("--snapshot-seconds must be finite and nonnegative")
    if min(args.width, args.height, args.static_steps) <= 0:
        raise ValueError("dimensions and --static-steps must be positive")
    for value in (args.preview_near_m, args.preview_far_m):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("preview depths must be finite and positive")


def numbers(values):
    return " ".join(format(float(value), ".17g") for value in values)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def set_pose(element, position, quaternion):
    for key in ("axisangle", "xyaxes", "zaxis", "euler", "fromto"):
        element.attrib.pop(key, None)
    element.set("pos", numbers(position))
    element.set("quat", numbers(quaternion))


def bake_static_xml(model, data, destination):
    """mj_saveLastXML saves model parameters; runtime poses must be baked explicitly."""
    import mujoco
    import numpy as np

    if any(int(getattr(model, field, 0)) for field in ("nflex", "nskin", "nplugin")):
        raise ValueError(
            "Static export currently supports rigid bodies without flexes, skins or plugins"
        )
    with tempfile.TemporaryDirectory(prefix="physspec-static-") as tempdir:
        canonical_path = Path(tempdir) / "canonical.xml"
        mujoco.mj_saveLastXML(str(canonical_path), model)
        tree = ET.parse(canonical_path)
    root = tree.getroot()
    if any(
        key == "file" or key.startswith("file")
        for element in root.iter()
        for key in element.attrib
    ):
        raise ValueError(
            "External asset files are not packaged by this primitive-scene exporter"
        )
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Canonical MJCF has no worldbody")
    bodies = list(worldbody.iter("body"))
    if len(bodies) != model.nbody - 1:
        raise ValueError(
            "Canonical XML body ordering does not match the compiled model"
        )
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("fusestatic", "false")
    # Extent influences clipping and shadow mapping; keep it unchanged on reload.
    statistic = root.find("statistic")
    if statistic is None:
        statistic = ET.SubElement(root, "statistic")
    for key in ("meaninertia", "meanmass", "meansize", "extent"):
        statistic.set(key, numbers([getattr(model.stat, key)]))
    statistic.set("center", numbers(model.stat.center))

    rotations = data.xmat.reshape(-1, 3, 3)
    for body_id, element in enumerate(bodies, 1):
        actual_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
        if element.get("name") != actual_name:
            raise ValueError(f"Body-order mismatch at body {body_id}")
        parent_id = int(model.body_parentid[body_id])
        parent_rotation = rotations[parent_id]
        local_position = parent_rotation.T @ (data.xpos[body_id] - data.xpos[parent_id])
        local_rotation = parent_rotation.T @ rotations[body_id]
        local_quaternion = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(local_quaternion, local_rotation.ravel())
        set_pose(element, local_position, local_quaternion)
        element.attrib.pop("mocap", None)
        for child in list(element):
            if child.tag in ("joint", "freejoint"):
                element.remove(child)

    # Restore full-precision local geom transforms (the canonical writer rounds).
    geoms = list(worldbody.iter("geom"))
    if len(geoms) != model.ngeom:
        raise ValueError(
            "Canonical XML geometry ordering does not match the compiled model"
        )
    for geom_id, element in enumerate(geoms):
        if element.get("name") != mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_GEOM, geom_id
        ):
            raise ValueError(f"Geometry-order mismatch at geom {geom_id}")
        set_pose(element, model.geom_pos[geom_id], model.geom_quat[geom_id])
        element.set("size", numbers(model.geom_size[geom_id]))

    # Bake tracked cameras/lights too, preserving the snapshot illumination/view.
    for camera_id, element in enumerate(worldbody.iter("camera")):
        parent_id = int(model.cam_bodyid[camera_id])
        rotation = rotations[parent_id]
        quaternion = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(
            quaternion, (rotation.T @ data.cam_xmat[camera_id].reshape(3, 3)).ravel()
        )
        set_pose(
            element,
            rotation.T @ (data.cam_xpos[camera_id] - data.xpos[parent_id]),
            quaternion,
        )
        element.set("mode", "fixed")
        element.attrib.pop("target", None)
    for light_id, element in enumerate(worldbody.iter("light")):
        parent_id = int(model.light_bodyid[light_id])
        rotation = rotations[parent_id]
        element.set(
            "pos",
            numbers(rotation.T @ (data.light_xpos[light_id] - data.xpos[parent_id])),
        )
        element.set("dir", numbers(rotation.T @ data.light_xdir[light_id]))
        element.set("mode", "fixed")
        element.attrib.pop("target", None)

    removed_sections = []
    for element in list(root):
        if element.tag in ("actuator", "sensor", "tendon", "equality", "keyframe"):
            removed_sections.append(element.tag)
            root.remove(element)
    root.set("model", "PhysSpec static runtime snapshot")
    root.insert(
        0,
        ET.Comment(
            f" Runtime poses baked at t={float(data.time):.17g} s; all joints removed. "
        ),
    )
    ET.indent(tree, space="  ")
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return {
        "removed_sections": removed_sections,
        "baked_bodies": len(bodies),
        "method": "runtime world poses converted to parent-relative pos/quat; all joints removed",
    }


def camera_metadata(model, data, args, preview_near, preview_far):
    import mujoco
    import numpy as np

    camera_id = model.camera(args.camera).id
    fovy = float(model.cam_fovy[camera_id])
    focal = 0.5 * args.height / math.tan(math.radians(fovy) / 2)
    quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quaternion, data.cam_xmat[camera_id])
    camera_xml = ET.Element(
        "camera",
        {
            "name": args.camera,
            "pos": numbers(data.cam_xpos[camera_id]),
            "quat": numbers(quaternion),
            "fovy": numbers([fovy]),
        },
    )
    return {
        "schema_version": 1,
        "width": args.width,
        "height": args.height,
        "camera_name": args.camera,
        "projection": "perspective",
        "fovy_degrees": fovy,
        "K": [
            [focal, 0, (args.width - 1) / 2],
            [0, focal, (args.height - 1) / 2],
            [0, 0, 1],
        ],
        "pixel_coordinates": "top-left pixel center is (u,v)=(0,0); u right, v down",
        "position_world_m": data.cam_xpos[camera_id].tolist(),
        "rotation_camera_to_world": data.cam_xmat[camera_id].reshape(3, 3).tolist(),
        "camera_quaternion_wxyz": quaternion.tolist(),
        "camera_axes": "+x right, +y up, -z forward (MuJoCo/OpenGL)",
        "world_up": "+z",
        "world_length_unit": "m",
        "unprojection": "p_camera=[(u-cx)*d/fx, -(v-cy)*d/fy, -d]; p_world=R_camera_to_world @ p_camera + position_world_m",
        "camera_mjcf": ET.tostring(camera_xml, encoding="unicode"),
        "clip_near_m": float(model.vis.map.znear * model.stat.extent),
        "clip_far_m": float(model.vis.map.zfar * model.stat.extent),
        "depth": {
            "quantity": "optical_axis_z",
            "unit": "m",
            "float32_background": "NaN",
            "meaning": "positive distance along camera forward axis; not Euclidean range",
            "preview": {
                "near_m": preview_near,
                "far_m": preview_far,
                "near_value": 255,
                "far_value": 1,
                "invalid_value": 0,
                "encoding": "valid pixels: round(1 + 254 * clip((far_m-depth_m)/(far_m-near_m),0,1)); background=0",
            },
        },
    }


def run(args, report):
    os.environ["MUJOCO_GL"] = "egl"
    import imageio.v2 as imageio
    import mujoco
    import numpy as np

    scene_path = args.scene.expanduser().resolve()
    output = args.output_dir
    (output / "input").mkdir()
    (output / "reference").mkdir()
    artifacts = {
        key: str(output / filename)
        for key, filename in {
            "rgb": "input/rgb.png",
            "depth_m": "input/depth_m.npy",
            "camera": "input/camera.json",
            "xml": "reference/scene.xml",
            "foreground_mask": "reference/foreground_mask.png",
            "validation": "validation.json",
        }.items()
    }
    report.update(
        {
            "source_scene": str(scene_path),
            "source_sha256": sha256(scene_path),
            "mujoco_version": mujoco.__version__,
            "numpy_version": np.__version__,
            "backend": os.environ["MUJOCO_GL"],
            "artifacts": artifacts,
            "requested_snapshot_seconds": args.snapshot_seconds,
        }
    )
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    model.vis.global_.offwidth, model.vis.global_.offheight = args.width, args.height
    camera = model.camera(args.camera)
    if model.cam_projection[
        camera.id
    ] != mujoco.mjtProjection.mjPROJ_PERSPECTIVE or np.any(
        model.cam_sensorsize[camera.id] != 0
    ):
        raise ValueError(
            "Snapshot export expects a perspective fovy camera without explicit sensorsize"
        )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    steps = 0
    while data.time + 1e-10 < args.snapshot_seconds:
        previous_time = float(data.time)
        mujoco.mj_step(model, data)
        steps += 1
        if (
            not np.isfinite(data.qpos).all()
            or not np.isfinite(data.qvel).all()
            or data.time <= previous_time
        ):
            raise RuntimeError(
                f"Simulation state invalid or time stalled at step {steps}"
            )
    mujoco.mj_forward(model, data)
    report.update(
        {
            "actual_snapshot_seconds": float(data.time),
            "simulation_steps": steps,
            "source_model": {
                key: int(getattr(model, key)) for key in ("nq", "nv", "nbody", "ngeom")
            },
        }
    )
    report["export"] = bake_static_xml(model, data, Path(artifacts["xml"]))
    source_rgb, source_depth, source_valid, _, source_gl = render_rgbd(
        model,
        data,
        args.camera,
        args.width,
        args.height,
        max_depth=model.vis.map.zfar * model.stat.extent * (1 - 1e-6),
    )
    static_model = mujoco.MjModel.from_xml_path(artifacts["xml"])
    static_data = mujoco.MjData(static_model)
    mujoco.mj_forward(static_model, static_data)
    rgb, depth, valid, foreground, opengl = render_rgbd(
        static_model,
        static_data,
        args.camera,
        args.width,
        args.height,
        max_depth=static_model.vis.map.zfar * static_model.stat.extent * (1 - 1e-6),
    )
    if not np.any(valid):
        raise RuntimeError("No valid depth pixels in rendered scene")
    report["opengl"] = opengl
    report["source_opengl"] = source_gl
    values = depth[valid]
    preview_near = (
        args.preview_near_m
        if args.preview_near_m is not None
        else math.floor(float(values.min()) * 10) / 10
    )
    preview_far = (
        args.preview_far_m
        if args.preview_far_m is not None
        else math.ceil(float(values.max()) * 10) / 10
    )
    if preview_far <= preview_near:
        raise ValueError("Depth preview far plane must exceed near plane")
    depth_m = np.where(valid, depth, np.nan).astype(np.float32)
    imageio.imwrite(artifacts["rgb"], rgb)
    np.save(artifacts["depth_m"], depth_m)
    imageio.imwrite(artifacts["foreground_mask"], foreground.astype(np.uint8) * 255)
    write_json(
        Path(artifacts["camera"]),
        camera_metadata(static_model, static_data, args, preview_near, preview_far),
    )

    if static_model.ngeom != model.ngeom or static_model.nbody != model.nbody:
        raise RuntimeError("Static compilation changed body/geometry counts")
    shared_valid = source_valid & valid
    if not np.any(shared_valid):
        raise RuntimeError("No shared valid pixels for snapshot roundtrip check")
    depth_error = np.abs(
        source_depth[shared_valid].astype(np.float64) - depth[shared_valid]
    )
    rgb_error = np.abs(source_rgb.astype(np.int16) - rgb.astype(np.int16))
    roundtrip = {
        "body_position_max_abs_error_m": float(
            np.max(np.abs(data.xpos - static_data.xpos))
        ),
        "geom_position_max_abs_error_m": float(
            np.max(np.abs(data.geom_xpos - static_data.geom_xpos))
        ),
        "geom_rotation_matrix_max_abs_error": float(
            np.max(np.abs(data.geom_xmat - static_data.geom_xmat))
        ),
        "rgb_mae_0_255": float(rgb_error.mean()),
        "rgb_max_abs_error_0_255": int(rgb_error.max()),
        "depth_shared_valid_mae_m": float(depth_error.mean()),
        "depth_shared_valid_max_abs_error_m": float(depth_error.max()),
        "valid_mask_mismatch_fraction": float(np.mean(source_valid != valid)),
    }
    initial_positions, initial_rotations = (
        static_data.geom_xpos.copy(),
        static_data.geom_xmat.copy(),
    )
    for _ in range(args.static_steps):
        mujoco.mj_step(static_model, static_data)
    mujoco.mj_forward(static_model, static_data)
    staticity = {
        "steps": args.static_steps,
        "elapsed_seconds": float(static_data.time),
        "geom_position_max_abs_change_m": float(
            np.max(np.abs(initial_positions - static_data.geom_xpos))
        ),
        "geom_rotation_matrix_max_abs_change": float(
            np.max(np.abs(initial_rotations - static_data.geom_xmat))
        ),
    }
    source_warnings = {
        str(i): int(item.number) for i, item in enumerate(data.warning) if item.number
    }
    checks = {
        "zero_degrees_of_freedom": static_model.nq == 0
        and static_model.nv == 0
        and static_model.njnt == 0,
        "no_mocap": static_model.nmocap == 0,
        "snapshot_time_reached": abs(float(data.time) - args.snapshot_seconds)
        <= model.opt.timestep + 1e-8,
        "source_no_numerical_warnings": not source_warnings,
        "roundtrip_body_pose": roundtrip["body_position_max_abs_error_m"] <= 1e-8,
        "roundtrip_geometry": roundtrip["geom_position_max_abs_error_m"] <= 1e-8
        and roundtrip["geom_rotation_matrix_max_abs_error"] <= 1e-8,
        "roundtrip_rgb": roundtrip["rgb_mae_0_255"] <= 0.25,
        "roundtrip_depth": roundtrip["depth_shared_valid_mae_m"] <= 1e-4,
        "roundtrip_valid_mask": roundtrip["valid_mask_mismatch_fraction"] <= 1e-4,
        "static_positions": staticity["geom_position_max_abs_change_m"] == 0,
        "static_rotations": staticity["geom_rotation_matrix_max_abs_change"] == 0,
        "finite_rendered_depth": bool(np.isfinite(depth).all()),
        "nonblank_rgb": float(rgb.std()) > 2,
        "foreground_visible": bool(np.any(foreground)),
        "depth_npy_roundtrip": bool(
            np.array_equal(np.load(artifacts["depth_m"]), depth_m, equal_nan=True)
        ),
    }
    report.update(
        {
            "static_model": {
                key: int(getattr(static_model, key))
                for key in ("nq", "nv", "njnt", "nmocap", "nbody", "ngeom")
            },
            "static_xml_sha256": sha256(Path(artifacts["xml"])),
            "roundtrip": roundtrip,
            "staticity": staticity,
            "source_warnings": source_warnings,
            "checks": checks,
            "depth": {
                "dtype": str(depth_m.dtype),
                "shape": list(depth_m.shape),
                "raw_finite_fraction": float(np.isfinite(depth).mean()),
                "valid_pixels": int(valid.sum()),
                "valid_fraction": float(valid.mean()),
                "foreground_pixels": int(foreground.sum()),
                "min_m": float(values.min()),
                "max_m": float(values.max()),
                "median_m": float(np.median(values)),
                "preview_near_m": preview_near,
                "preview_far_m": preview_far,
            },
        }
    )
    failures = [name for name, passed in checks.items() if not passed]
    if failures:
        raise RuntimeError("Static-scene validation failed: " + ", ".join(failures))


def main(args):
    validate_args(args)
    args.output_dir = create_output_dir(
        args.output_dir, "static_scene", args.scene.stem
    )
    report = {
        "success": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report_path = args.output_dir / "validation.json"
    try:
        run(args, report)
        report["success"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        write_json(report_path, report)
    print(
        json.dumps(
            {
                "success": report["success"],
                "validation": str(report_path),
                "artifacts": report.get("artifacts", {}),
            },
            indent=2,
        )
    )
    return 0 if report["success"] else 1
