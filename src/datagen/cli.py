"""Command line entry point; choose a GL backend before importing MuJoCo."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="PhysSpec data pipeline: nested static MJCF")
    parser.add_argument("--gl", choices=["egl", "osmesa", "glfw"],
                        default=os.environ.get("MUJOCO_GL", "egl"))
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="Generate a dataset from a JSON config")
    generate.add_argument("--config", type=Path, required=True)
    generate.add_argument("--output", type=Path)
    generate.add_argument("--workers", type=int, default=1)
    convert = sub.add_parser("convert", help="Convert existing MJCF files into RGB-D/XML pairs")
    convert.add_argument("scenes", type=Path, nargs="+")
    convert.add_argument("--times", nargs="+", type=float, default=[0.0])
    convert.add_argument("--cameras", nargs="+", default=[])
    convert.add_argument("--views", type=int, default=4, help="Number of automatic orbit views")
    convert.add_argument("--width", type=int, default=640)
    convert.add_argument("--height", type=int, default=480)
    convert.add_argument("--scope", choices=["visible", "all"], default="visible")
    convert.add_argument("--split", choices=["train", "val", "test"], default="train")
    convert.add_argument("--output", type=Path)
    convert.add_argument("--workers", type=int, default=1)
    pack = sub.add_parser("pack", help="Rewrite SFT JSONL image paths after moving a dataset")
    pack.add_argument("dataset", type=Path)
    check = sub.add_parser("check", help="Compile all targets and compare selected RGB-D observations")
    check.add_argument("dataset", type=Path)
    check.add_argument("--render-limit", type=int, default=16)
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = args.gl
    from .build import build_dataset, load_config, pack_dataset

    if args.command == "generate":
        build_dataset(load_config(args.config), args.output, args.workers)
    elif args.command == "convert":
        config = {"name": "v1_import", "views_per_scene": args.views,
                  "width": args.width, "height": args.height, "target_scope": args.scope,
                  "sources": [{"path": str(path.resolve()), "snapshot_times": args.times,
                               "cameras": args.cameras, "split": args.split}
                              for path in args.scenes]}
        build_dataset(config, args.output, args.workers)
    elif args.command == "pack":
        print(pack_dataset(args.dataset))
    else:
        from .check import check_dataset
        check_dataset(args.dataset, args.render_limit)
