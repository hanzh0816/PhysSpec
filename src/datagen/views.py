"""Stratified oblique cameras with checks on the actual rendered observation."""

import mujoco
import numpy as np

from .export import scene_bounds
from .render import orbit_camera


VIEW_DEFAULTS = {
    "elevation_degrees": [-40.0, -15.0],
    "distance_scale": [1.05, 1.2],
    "min_camera_height_m": 0.15,
    "min_content_fraction": 0.03,
    "max_border_fraction": 0.005,
    "max_attempts": 32,
}


def sampling_settings(options=None):
    options = {} if options is None else options
    if not isinstance(options, dict):
        raise ValueError("view_sampling must be a JSON object")
    if set(options) - VIEW_DEFAULTS.keys():
        unknown = sorted(set(options) - VIEW_DEFAULTS.keys())
        raise ValueError(f"Unknown view_sampling settings: {unknown}")
    settings = VIEW_DEFAULTS | options
    for name in ("elevation_degrees", "distance_scale"):
        values = np.asarray(settings[name], dtype=float)
        if (
            values.shape != (2,)
            or not np.isfinite(values).all()
            or values[0] > values[1]
        ):
            raise ValueError(f"view_sampling.{name} must be an ordered finite pair")
        settings[name] = values.tolist()
    low, high = settings["elevation_degrees"]
    if not -50 <= low < high <= -10:
        raise ValueError(
            "Camera elevation must stay between -50 and -10 degrees, "
            "away from BEV and upward views"
        )
    if not 1 <= settings["distance_scale"][0] <= settings["distance_scale"][1] <= 2:
        raise ValueError("Camera distance_scale must stay between 1 and 2")
    for name, lower, upper in (
        ("min_camera_height_m", 0.15, 10),
        ("min_content_fraction", 0.001, 0.8),
        ("max_border_fraction", 0, 0.05),
    ):
        value = settings[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or not lower <= value <= upper
        ):
            raise ValueError(f"Invalid view_sampling.{name}")
    attempts = settings["max_attempts"]
    if type(attempts) is not int or not 1 <= attempts <= 256:
        raise ValueError("view_sampling.max_attempts must be an integer between 1 and 256")
    return settings


class ViewSampler:
    def __init__(self, model, data, count, fovy, seed, options=None):
        if type(count) is not int or count < 1:
            raise ValueError("views_per_scene must be a positive integer")
        self.settings = sampling_settings(options)
        self.data = data
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.center, self.radius = scene_bounds(model, data)
        self.distance = self.radius / np.sin(np.deg2rad(fovy / 2))
        self.floor_z = 0.0
        self.foreground_ids = []
        self.content_ids = []
        self.walls = []
        for geom_id in range(model.ngeom):
            if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE:
                self.floor_z = max(self.floor_z, float(data.geom_xpos[geom_id, 2]))
                continue
            self.foreground_ids.append(geom_id)
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
            is_wall = name.endswith("_wall") or name.startswith("wall_")
            if is_wall and model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX:
                axis = int(np.argmin(model.geom_size[geom_id, :2]))
                normal = data.geom_xmat[geom_id].reshape(3, 3)[:, axis].copy()
                position = data.geom_xpos[geom_id].copy()
                if np.dot(self.center - position, normal) < 0:
                    normal *= -1
                clearance = float(model.geom_size[geom_id, axis]) + 0.05
                self.walls.append((position, normal, clearance))
            else:
                self.content_ids.append(geom_id)
        if not self.content_ids:
            raise ValueError("Scene has no non-plane, non-wall content for camera sampling")
        self.azimuth_start, self.azimuth_span = self._azimuth_window()

    def _inside_walls(self, position):
        return all(
            np.dot(position - center, normal) >= clearance
            for center, normal, clearance in self.walls
        )

    def _azimuth_window(self):
        if not self.walls:
            return float(self.rng.uniform(0, 360)), 360.0
        # Use the largest horizontal camera radius so every elevation band has
        # a conservative common opening. The rendered pose is checked again.
        high = self.settings["elevation_degrees"][1]
        distance = self.distance * self.settings["distance_scale"][1]
        angles = np.arange(720) * 0.5
        horizontal = distance * np.cos(np.deg2rad(high))
        radians = np.deg2rad(angles)
        positions = self.center + np.column_stack(
            (
                -horizontal * np.cos(radians),
                -horizontal * np.sin(radians),
                np.full(720, -distance * np.sin(np.deg2rad(high))),
            )
        )
        valid = np.array([self._inside_walls(position) for position in positions])
        if valid.all():
            return float(self.rng.uniform(0, 360)), 360.0
        starts = np.flatnonzero(valid & ~np.roll(valid, 1))
        runs = []
        for start in starts:
            length = 0
            while length < len(valid) and valid[(start + length) % len(valid)]:
                length += 1
            runs.append((length, int(start)))
        if not runs:
            raise ValueError("Scene walls leave no admissible camera opening")
        length, start = max(runs)
        if length < 4:
            raise ValueError("Scene walls leave too narrow a camera opening")
        return start * 0.5, (length - 1) * 0.5

    def candidate(self, view):
        if not 0 <= view < self.count:
            raise ValueError("View index is outside views_per_scene")
        slot = self.azimuth_span / self.count
        azimuth = self.azimuth_start + (
            view + 0.5 + self.rng.uniform(-0.4, 0.4)
        ) * slot
        bands = min(3, self.count)
        band = view % bands
        edges = np.linspace(*self.settings["elevation_degrees"], bands + 1)
        elevation = float(self.rng.uniform(edges[band], edges[band + 1]))
        distance = float(
            self.distance * self.rng.uniform(*self.settings["distance_scale"])
        )
        camera = orbit_camera(self.center, distance, azimuth, elevation)
        return camera, {
            "azimuth_degrees": float(azimuth % 360),
            "elevation_degrees": elevation,
            "distance_m": distance,
            "azimuth_slot": view,
            "elevation_band": band,
            "azimuth_window_degrees": {
                "start": self.azimuth_start, "span": self.azimuth_span,
            },
        }

    def quality(self, observation):
        metadata = observation["camera"]
        position = np.asarray(metadata["position_world_m"], dtype=float)
        forward = np.asarray(metadata["T_world_camera_cv"], dtype=float)[:3, 2]
        downward = float(np.degrees(np.arcsin(np.clip(-forward[2], -1, 1))))
        ids = observation["geom_ids"]
        foreground = np.isin(ids, self.foreground_ids)
        content = np.isin(ids, self.content_ids)
        border = np.zeros(ids.shape, dtype=bool)
        margin = max(1, round(min(ids.shape) * 0.01))
        border[:margin, :] = border[-margin:, :] = True
        border[:, :margin] = border[:, -margin:] = True
        height = float(position[2] - self.floor_z)
        metrics = {
            "camera_height_m": height,
            "downward_angle_degrees": downward,
            "foreground_fraction": float(foreground.mean()),
            "content_fraction": float(content.mean()),
            "border_fraction": float((foreground & border).mean()),
            "visible_content_geoms": int(len(np.unique(ids[content]))),
            "inside_wall_boundary": bool(self._inside_walls(position)),
            "outside_scene_bounds": bool(
                np.linalg.norm(position - self.center) > self.radius
            ),
        }
        metrics["passed"] = bool(
            np.isfinite(position).all()
            and np.isfinite(forward).all()
            and height >= self.settings["min_camera_height_m"]
            and 10 - 1e-4 <= downward <= 50 + 1e-4
            and metrics["content_fraction"] >= self.settings["min_content_fraction"]
            and metrics["foreground_fraction"] <= 0.9
            and metrics["border_fraction"] <= self.settings["max_border_fraction"]
            and metrics["visible_content_geoms"] >= min(2, len(self.content_ids))
            and metrics["inside_wall_boundary"]
            and metrics["outside_scene_bounds"]
        )
        return metrics

    def sample(self, renderer, view):
        for attempt in range(1, self.settings["max_attempts"] + 1):
            camera, proposal = self.candidate(view)
            observation = renderer.render(self.data, camera)
            quality = self.quality(observation)
            if quality["passed"]:
                observation["camera"]["view_sampling"] = proposal | {
                    "attempts": attempt,
                    "quality": quality,
                }
                return observation
        raise RuntimeError(
            f"No acceptable camera for view {view} after {self.settings['max_attempts']} attempts: {quality}"
        )
