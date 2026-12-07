"""Prepare, reconstruct and evaluate one calibrated RGB-D observation."""

import argparse
import json
from pathlib import Path

from . import evaluate, prepare
from .interface import run_method


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare.add_arguments(
        commands.add_parser("prepare", help="Export a scene observation and reference")
    )
    run = commands.add_parser("run", help="Run methods/<method>/pipeline.py")
    run.add_argument("method")
    run.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory with rgb.png, depth_m.npy and camera.json",
    )
    run.add_argument("--output-dir", type=Path)
    run.add_argument(
        "--options",
        type=json.loads,
        default={},
        metavar="JSON",
        help="Method-specific keyword arguments as a JSON object",
    )
    evaluate.add_arguments(
        commands.add_parser(
            "evaluate", help="Score a predicted MJCF against a prepared scene"
        )
    )
    args = parser.parse_args(argv)
    if args.command == "prepare":
        return prepare.main(args)
    if args.command == "evaluate":
        return evaluate.main(args)
    if not isinstance(args.options, dict):
        run.error("--options must be a JSON object")
    prediction = run_method(args.method, args.input, args.output_dir, **args.options)
    print(prediction)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
