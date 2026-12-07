#!/usr/bin/env python3
"""Render a MuJoCo scene to an H.264 video without a display server."""

import argparse
import json
import math
import os
from pathlib import Path

from utils.paths import PROJECT_ROOT, create_output_dir

# MuJoCo selects the rendering backend at import time.
os.environ["MUJOCO_GL"] = "egl"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", type=Path, default=PROJECT_ROOT / "assets/scenes/smoke.xml"
    )
    parser.add_argument(
        "--camera",
        default="demo",
        help="Named camera, or -1 for an automatic free camera",
    )
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Empty directory; default: outputs/YYYY-MM-DD/video/HHMMSS_<scene>",
    )
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.fps <= 0:
        parser.error("--seconds must be finite and positive; --fps must be positive")
    if round(args.seconds * args.fps) < 1:
        parser.error("The requested duration must contain at least one frame")
    if any(value < 2 or value % 2 for value in (args.width, args.height)):
        parser.error("--width and --height must be positive even integers for yuv420p")
    return args


def main():
    args = parse_args()
    import imageio.v2 as imageio
    import mujoco

    scene_path = args.scene.expanduser().resolve()
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    model.vis.global_.offwidth = args.width
    model.vis.global_.offheight = args.height
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = -1 if args.camera == "-1" else args.camera
    output_dir = create_output_dir(args.output_dir, "video", scene_path.stem)
    frame_count = round(args.seconds * args.fps)

    with mujoco.Renderer(model, height=args.height, width=args.width) as renderer:
        with imageio.get_writer(
            str(output_dir / "demo.mp4"),
            format="FFMPEG",
            mode="I",
            fps=args.fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            quality=8,
            output_params=["-movflags", "+faststart"],
        ) as writer:
            for frame_index in range(frame_count):
                while data.time + 1e-10 < frame_index / args.fps:
                    previous_time = float(data.time)
                    mujoco.mj_step(model, data)
                    if not math.isfinite(data.time) or data.time <= previous_time:
                        raise RuntimeError("Simulation time stopped advancing")
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                frame = renderer.render()
                writer.append_data(frame)
                if frame_index == 0:
                    imageio.imwrite(output_dir / "preview.png", frame)

    metadata = {
        "scene": str(scene_path),
        "camera": camera,
        "mujoco_version": mujoco.__version__,
        "backend": os.environ["MUJOCO_GL"],
        "resolution": [args.width, args.height],
        "fps": args.fps,
        "frames": frame_count,
        "requested_seconds": args.seconds,
        "video_seconds": frame_count / args.fps,
        "last_frame_simulation_seconds": float(data.time),
        "artifacts": {"video": "demo.mp4", "preview": "preview.png"},
    }
    (output_dir / "video.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(output_dir)


if __name__ == "__main__":
    main()
