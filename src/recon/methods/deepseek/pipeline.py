"""Send an RGB-D observation to DeepSeek and preserve its raw MJCF prediction.

Credentials are read only from DEEPSEEK_API_KEY. This script never reads the
reference scene XML, source scene, object annotations, or foreground labels.
"""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

from ...observation import depth_preview

API_BASE = "https://api.deepseek.com"


def api_request(path, key, payload=None, timeout=240):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        API_BASE + path,
        data=body,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")
        raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail[:2000]}") from None


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_prompt(calibration, depth):
    # Only observation/calibration fields enter the model request.
    keys = ("width", "height", "camera_name", "projection", "fovy_degrees", "K",
            "position_world_m", "rotation_camera_to_world", "world_up",
            "clip_near_m", "clip_far_m", "depth")
    camera = {name: calibration[name] for name in keys if name in calibration}
    # Exact pixel samples, not fitted primitives or privileged object parameters.
    us = np.rint(np.linspace(0, depth.shape[1] - 1, 24)).astype(int)
    vs = np.rint(np.linspace(0, depth.shape[0] - 1, 16)).astype(int)
    grid = [[round(float(depth[v, u]), 4) if np.isfinite(depth[v, u]) else None
             for u in us] for v in vs]
    rotation = np.array(camera["rotation_camera_to_world"])
    camera_node = ET.Element("camera", {
        "name": "demo", "mode": "fixed",
        "pos": " ".join(f"{v:.12g}" for v in camera["position_world_m"]),
        "xyaxes": " ".join(f"{v:.12g}" for v in np.r_[rotation[:, 0], rotation[:, 1]]),
    })
    fx, fy = camera["K"][0][0], camera["K"][1][1]
    dx = (camera["width"] - 1) / 2 - camera["K"][0][2]
    dy = (camera["height"] - 1) / 2 - camera["K"][1][2]
    if np.allclose([dx, dy, fx - fy], 0):
        fovy = camera.get("fovy_degrees", np.degrees(2 * np.arctan(camera["height"] / (2 * fy))))
        camera_node.set("fovy", str(fovy))
    else:
        camera_node.attrib.update(resolution=f"{camera['width']} {camera['height']}", sensorsize="1 1",
                                  focalpixel=f"{fx} {fy}", principalpixel=f"{dx} {dy}")
    camera_xml = ET.tostring(camera_node, encoding="unicode")
    prompt = f"""Reconstruct the static 3D scene in the two supplied aligned images as a standalone MuJoCo MJCF XML document.

Image 1 is RGB. Image 2 is an 8-bit metric-depth visualization, NOT a natural RGB image. Its exact near/far grayscale mapping and invalid value are in camera calibration below. Bright pixels are nearer; black is invalid background. A sparse table of the ORIGINAL metric depth is also provided. No reference object dimensions, positions, XML, or object list are supplied.

Goal: approximate the visible geometry, poses, spatial arrangement, and coarse colors using a compact set of box/sphere/capsule/cylinder/plane primitives. All objects must be static: no joint/freejoint, actuators, or moving bodies. Do not invent hidden dynamics or infer exact mass/friction from the images. Infer geometry from the observations. Preserve visible thin structures where feasible.

Coordinate conventions: distances are meters, the world is Z-up, the observed ground plane defines world z=0. Calibration gives the camera pose in this world frame. Camera local +X points right, +Y up, and viewing direction is -Z. Image pixels have u increasing right and v increasing down. Depth z is positive optical-axis depth, NOT radial distance. For a valid pixel use X=(u-cx)*z/fx, Y=-(v-cy)*z/fy, Z=-z in camera coordinates, then p_world=position_world_m+rotation_camera_to_world@[X,Y,Z].

MJCF requirements:
- Return only one complete <mujoco>...</mujoco> XML document; no Markdown or prose.
- Use <compiler angle="degree"/>. Put primitive geoms in <worldbody> or fixed bodies. Names must be unique.
- Box size is HALF extents. Sphere size is radius; cylinder/capsule size is radius and half-length. A capsule may instead use fromto plus radius. Quaternions are w x y z.
- Use explicit rgba for coarse colors. A simple plane for ground is sufficient. Avoid checkerboard texture overfitting.
- No external files, include, plugin, meshes, hfields, skins, flex, or embedded executable code. Do not reference unknown materials.
- Include this exact fixed camera under worldbody so the reconstruction can be rendered at the calibrated view:
{camera_xml}
- Include <visual><global offwidth="{camera['width']}" offheight="{camera['height']}"/></visual> and a reasonable light.

Camera calibration:
{json.dumps(camera, ensure_ascii=False)}

Sparse metric-depth samples (rows correspond to v_pixels, columns to u_pixels; null means no valid depth):
{json.dumps({'u_pixels': us.tolist(), 'v_pixels': vs.tolist(), 'depth_m': grid}, separators=(',', ':'))}
"""
    return prompt


def api_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Set DEEPSEEK_API_KEY to use the DeepSeek API")
    return key


def run(input_dir: Path, output_dir: Path, *, model="deepseek-flash", max_tokens=8192,
        reasoning_effort="none") -> None:
    if reasoning_effort not in ("none", "low", "high", "max") or max_tokens <= 0:
        raise ValueError("Expected a positive max_tokens and reasoning_effort in none/low/high/max")
    key = api_key()
    calibration = json.loads((input_dir / "camera.json").read_text())
    depth = np.load(input_dir / "depth_m.npy", allow_pickle=False)
    metadata = calibration.setdefault("depth", {})
    if "preview" not in metadata:
        values = depth[np.isfinite(depth)]
        near = float(np.floor(values.min() * 10) / 10) if values.size else 0.0
        far = float(np.ceil(values.max() * 10) / 10) if values.size else 1.0
        metadata["preview"] = {"near_m": near, "far_m": max(far, near + 0.1),
                               "near_value": 255, "far_value": 1, "invalid_value": 0,
                               "encoding": "linear in optical-axis metres, clipped to range"}
    preview = metadata["preview"]
    preview_path = output_dir / "depth_preview.png"
    Image.fromarray(depth_preview(depth, preview["near_m"], preview["far_m"])).save(preview_path)
    prompt = build_prompt(calibration, depth)
    (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    content = [{"type": "text", "text": prompt}]
    image_paths = [input_dir / "rgb.png", preview_path]
    for path in image_paths:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + data, "detail": "original"}})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "thinking": {"type": "disabled" if reasoning_effort == "none" else "enabled"},
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens, "stream": False,
    }
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": API_BASE + "/chat/completions", "requested_model": model,
        "thinking": payload["thinking"], "reasoning_effort": payload["reasoning_effort"],
        "max_tokens": max_tokens,
        "inputs": [{"file": str(path.resolve()), "sha256": sha256(path)} for path in
                   image_paths + [input_dir / "camera.json", input_dir / "depth_m.npy"]],
        "prompt_sha256": sha256(output_dir / "prompt.txt"),
        "model_input": "RGB + depth visualization + camera calibration + 24x16 sampled metric depth",
        "reference_xml_sent": False,
        "object_annotations_sent": False,
    }
    save_json(output_dir / "request_manifest.json", manifest)
    started = time.monotonic()
    print(json.dumps({"status": "requesting", "model": model, "images": len(image_paths),
                      "output_dir": str(output_dir)}), flush=True)
    try:
        result = api_request("/chat/completions", key, payload)
    except Exception as exc:
        save_json(output_dir / "api_error.json", {"error": str(exc).replace(key, "[REDACTED]"),
                  "elapsed_seconds": time.monotonic() - started})
        raise
    save_json(output_dir / "response.json", result)
    choice = result["choices"][0]
    message = choice["message"]
    text = message.get("content") or ""
    (output_dir / "response.txt").write_text(text, encoding="utf-8")
    if message.get("reasoning_content"):
        (output_dir / "model_reasoning.txt").write_text(message["reasoning_content"], encoding="utf-8")
    match = re.search(r"<mujoco\b[^>]*>.*?</mujoco\s*>", text, re.DOTALL)
    xml_path = output_dir / "predicted.xml"
    complete = bool(match) and choice.get("finish_reason") == "stop"
    if complete:
        xml_path.write_text(match.group(0) + "\n", encoding="utf-8")
    summary = {
        "response_id": result.get("id"), "returned_model": result.get("model"),
        "finish_reason": choice.get("finish_reason"), "usage": result.get("usage"),
        "elapsed_seconds": time.monotonic() - started,
        "xml_extracted": complete, "xml_file": str(xml_path) if complete else None,
        "extraction": "Only strip surrounding prose/code fences; no XML content repair",
    }
    save_json(output_dir / "api_summary.json", summary)
    print(json.dumps(summary, indent=2))
    if not complete:
        raise ValueError("Incomplete XML response; inspect preserved API artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Query available DeepSeek models")
    parser.add_argument("--list-models", action="store_true", required=True)
    parser.parse_args()
    result = api_request("/models", api_key(), timeout=30)
    print(json.dumps({"model_ids": [m["id"] for m in result["data"]]}, indent=2))
