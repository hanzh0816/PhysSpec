"""Read and render calibrated single-scene RGB-D observations."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def validate_observation(directory: Path) -> None:
    camera = json.loads((directory / "camera.json").read_text(encoding="utf-8"))
    width, height = camera["width"], camera["height"]
    if any(type(value) is not int or value <= 0 for value in (width, height)):
        raise ValueError("Camera width and height must be positive integers")
    for field, shape in (
        ("K", (3, 3)),
        ("rotation_camera_to_world", (3, 3)),
        ("position_world_m", (3,)),
    ):
        values = np.asarray(camera[field])
        if (
            values.shape != shape
            or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid camera.json field: {field}")
    intrinsic = np.asarray(camera["K"])
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0:
        raise ValueError("Camera focal lengths must be positive")
    with Image.open(directory / "rgb.png") as rgb:
        if rgb.format != "PNG" or rgb.mode != "RGB" or rgb.size != (width, height):
            raise ValueError(
                "rgb.png must be an RGB PNG with the calibrated dimensions"
            )
        rgb.verify()
    depth = np.load(directory / "depth_m.npy", allow_pickle=False)
    if depth.dtype != np.float32 or depth.shape != (height, width):
        raise ValueError("depth_m.npy must be float32 with shape (height, width)")
    if np.isinf(depth).any() or (depth <= 0).any():
        raise ValueError("depth_m.npy must contain positive optical-axis metres or NaN")


def depth_preview(depth, near, far):
    if not (np.isfinite(near) and np.isfinite(far) and 0 <= near < far):
        raise ValueError("Invalid depth preview range")
    valid = np.isfinite(depth) & (depth > 0)
    result = np.zeros(depth.shape, dtype=np.uint8)
    result[valid] = np.rint(
        1 + 254 * np.clip((far - depth[valid]) / (far - near), 0, 1)
    )
    return result


def render_rgbd(model, data, camera, width, height, *, max_depth=np.inf):
    """Render aligned buffers at the supplied state and exclude planes from the foreground."""
    import mujoco
    from OpenGL import GL

    model.vis.global_.offwidth, model.vis.global_.offheight = width, height
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera=camera)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        segmentation = renderer.render().copy()
        opengl = {
            name: (GL.glGetString(token) or b"").decode("utf-8", errors="replace")
            for name, token in (
                ("vendor", GL.GL_VENDOR),
                ("renderer", GL.GL_RENDERER),
                ("version", GL.GL_VERSION),
            )
        }
    ids = segmentation[..., 0]
    valid = (
        (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        & (ids >= 0)
        & (ids < model.ngeom)
        & np.isfinite(depth)
        & (depth > 0)
        & (depth < max_depth)
    )
    foreground = np.zeros_like(valid)
    foreground[valid] = model.geom_type[ids[valid]] != int(mujoco.mjtGeom.mjGEOM_PLANE)
    return rgb, depth, valid, foreground, opengl
