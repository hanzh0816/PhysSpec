"""Headless RGB-D observations with calibration from MuJoCo's rendered camera."""

import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

_CAMERA_FIELDS = (
    "pos",
    "forward",
    "up",
    "frustum_bottom",
    "frustum_top",
    "frustum_center",
    "frustum_width",
    "frustum_near",
    "frustum_far",
    "orthographic",
)


def orbit_camera(center, radius, azimuth, elevation):
    """Make a free camera; angles are degrees, FOV is model.vis.global_.fovy."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = center
    camera.distance = radius
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def _camera_metadata(scene, width, height):
    # Mono rendering uses the average camera, not the left eye's displaced pose.
    camera = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
    if camera.orthographic:
        raise ValueError(
            "RGB-D training observations currently require a perspective camera"
        )
    near, top, bottom = camera.frustum_near, camera.frustum_top, camera.frustum_bottom
    halfwidth = camera.frustum_width or (top - bottom) * width / (2 * height)
    fx, fy = width * near / (2 * halfwidth), height * near / (top - bottom)
    cx = (width - 1) / 2 - width * camera.frustum_center / (2 * halfwidth)
    cy = (height - 1) / 2 + height * (top + bottom) / (2 * (top - bottom))
    forward = np.asarray(camera.forward, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera.up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rotation_gl = np.column_stack((right, up, -forward))
    transform_cv = np.eye(4)
    transform_cv[:3, :3] = np.column_stack((right, -up, forward))
    transform_cv[:3, 3] = camera.pos
    return {
        "width": width,
        "height": height,
        "projection": "perspective",
        "K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        "T_world_camera_cv": transform_cv.tolist(),
        "position_world_m": camera.pos.tolist(),
        "rotation_camera_to_world": rotation_gl.tolist(),
        "camera_axes": "rotation_camera_to_world: OpenGL (+x right, +y up, -z forward); T_world_camera_cv: OpenCV (+x right, +y down, +z forward)",
        "pixel_coordinates": "top-left pixel center is (u,v)=(0,0); u right, v down",
        "world_length_unit": "m",
        "fovy_degrees": float(np.degrees(2 * np.arctan((top - bottom) / (2 * near)))),
        "clip_near_m": float(near),
        "clip_far_m": float(camera.frustum_far),
        "unprojection": "p_camera_cv = depth_m * inv(K) @ [u,v,1]; p_world = T_world_camera_cv @ [p_camera_cv,1]",
        "depth": {"quantity": "optical_axis_z", "unit": "m", "background": "NaN"},
        "render_cameras": [
            {
                field: np.asarray(getattr(eye, field)).tolist()
                for field in _CAMERA_FIELDS
            }
            for eye in scene.camera
        ],
    }


class Renderer:
    """Render geometry only. Camera may be a name, MjvCamera or saved metadata."""

    def __init__(self, model, width=640, height=480):
        self.model, self.width, self.height = model, width, height
        model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
        model.vis.global_.offheight = max(height, model.vis.global_.offheight)
        self.renderer = mujoco.Renderer(
            model, height=height, width=width, max_geom=max(10000, model.ngeom + 100)
        )
        self.options = mujoco.MjvOption()
        self.options.flags[:] = 0
        self.options.flags[mujoco.mjtVisFlag.mjVIS_TEXTURE] = 1
        self.options.flags[mujoco.mjtVisFlag.mjVIS_STATIC] = 1
        self.options.geomgroup[:] = 1
        self.options.sitegroup[:] = 0
        self.options.jointgroup[:] = 0
        self.options.tendongroup[:] = 0
        self.options.actuatorgroup[:] = 0
        self.options.flexgroup[:] = 0
        self.options.skingroup[:] = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.renderer.close()

    def render(self, data, camera=-1):
        renderer = self.renderer
        renderer.update_scene(
            data,
            camera=-1 if isinstance(camera, dict) else camera,
            scene_option=self.options,
        )
        if isinstance(camera, dict):
            # Reuse exact projection/pose on a model without the original named camera.
            near = float(self.model.vis.map.znear * self.model.stat.extent)
            far = float(self.model.vis.map.zfar * self.model.stat.extent)
            for eye, saved in zip(renderer.scene.camera, camera["render_cameras"]):
                for field in _CAMERA_FIELDS:
                    setattr(eye, field, saved[field])
                scale = near / eye.frustum_near
                for field in (
                    "frustum_bottom",
                    "frustum_top",
                    "frustum_center",
                    "frustum_width",
                ):
                    setattr(eye, field, getattr(eye, field) * scale)
                eye.frustum_near, eye.frustum_far = near, far
            center = mujoco.mjv_averageCamera(*renderer.scene.camera)
            for light in renderer.scene.lights[: renderer.scene.nlight]:
                if light.headlight:
                    light.pos[:] = center.pos
                    light.dir[:] = center.forward
        metadata = _camera_metadata(renderer.scene, self.width, self.height)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        geom_ids = np.where(
            segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM),
            segmentation[..., 0],
            -1,
        ).astype(np.int32)
        valid = (
            (geom_ids >= 0)
            & np.isfinite(depth)
            & (depth > 0)
            & (depth < metadata["clip_far_m"])
        )
        depth[~valid] = np.nan
        geom_ids[~valid] = -1
        return {"rgb": rgb, "depth": depth, "geom_ids": geom_ids, "camera": metadata}


def save_observation(result, directory, depth_range=(0.1, 10.0)):
    """Save metric depth plus fixed-range RGB grayscale (near=255, far=1, invalid=0)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    depth = result["depth"]
    valid = np.isfinite(depth) & (depth > 0)
    near, far = map(float, depth_range)
    gray = np.zeros(depth.shape, dtype=np.uint8)
    gray[valid] = np.rint(
        1 + 254 * (1 - np.clip((depth[valid] - near) / (far - near), 0, 1))
    )
    millimeters = np.zeros(depth.shape, dtype=np.uint16)
    millimeter_valid = valid & (depth <= 65.535)
    millimeters[millimeter_valid] = np.rint(depth[millimeter_valid] * 1000).astype(
        np.uint16
    )
    Image.fromarray(result["rgb"]).save(directory / "rgb.png")
    Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(directory / "depth.png")
    Image.fromarray(millimeters).save(directory / "depth_mm.png")
    np.save(directory / "depth_m.npy", depth)
    np.save(directory / "segmentation.npy", result["geom_ids"])
    metadata = dict(result["camera"])
    metadata["depth_encoding"] = {
        "file": "depth.png",
        "range_m": [near, far],
        "channels": "RGB with identical channels",
        "formula": "g = round(1 + 254 * (1 - clip((depth_m - near_m)/(far_m - near_m), 0, 1)))",
        "invalid_value": 0,
        "near_value": 255,
        "far_value": 1,
        "clipping": "valid depths below near_m saturate at 255; above far_m saturate at 1; endpoints are inclusive",
        "clipped_near": int(np.count_nonzero(valid & (depth < near))),
        "clipped_far": int(np.count_nonzero(valid & (depth > far))),
        "depth_m.npy": "float32 optical-axis metres; NaN background; full rendered precision",
        "depth_mm.png": "uint16 rounded millimetres; 0 for invalid/background, depths above 65.535 m, or positive depths that round to 0 mm; no saturation",
    }
    (directory / "camera.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
