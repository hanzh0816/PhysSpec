"""Command line entry point for the PhysSpec data pipeline."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="PhysSpec data pipeline: flat static MJCF"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="Generate a dataset from a JSON config")
    generate.add_argument("--config", type=Path, required=True)
    generate.add_argument("--output", type=Path)
    generate.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = "egl"
    from .build import build_dataset, load_config

    build_dataset(load_config(args.config), args.output, args.workers)
