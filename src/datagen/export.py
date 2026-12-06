"""Canonical MJCF snapshots of static primitives, without assets or appearance."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .hierarchy import geom_pose, object_tree, primitive_bounds


_TYPES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): ("plane", 3),
    int(mujoco.mjtGeom.mjGEOM_SPHERE): ("sphere", 1),
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): ("capsule", 2),
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): ("ellipsoid", 3),
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): ("cylinder", 2),
    int(mujoco.mjtGeom.mjGEOM_BOX): ("box", 3),
}


def _quaternion(rotation, precision=None):
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation).ravel())
    if precision is not None:
        # A rounded quaternion is normalized by MuJoCo on load. Choose a fixed
        # point of normalize/round so serializing it again keeps the same text.
        seen = []
        while tuple(quaternion) not in seen:
            seen.append(tuple(quaternion))
            mujoco.mju_normalize4(quaternion)
            quaternion = np.round(quaternion, precision)
        quaternion = np.asarray(min(seen[seen.index(tuple(quaternion)):]))
    # q and -q describe the same orientation. Choose one representation.
    nonzero = np.flatnonzero(np.abs(quaternion) > 1e-12)
    if nonzero.size and quaternion[nonzero[0]] < 0:
        quaternion *= -1
    return quaternion


def _geometry_orientation(geom_type, rotation, precision):
    """Remove unobservable rotations for spheres and axial primitives."""
    rotation = np.asarray(rotation).reshape(3, 3)
    if geom_type == "sphere":
        return np.array([1, 0, 0, 0])
    if geom_type in ("capsule", "cylinder"):
        axis = np.round(rotation[:, 2], precision + 2)
        axis /= np.linalg.norm(axis)
        if axis[np.flatnonzero(np.abs(axis) > 1e-12)[0]] < 0:
            axis = -axis
        reference = np.eye(3)[np.argmin(np.round(np.abs(axis), precision))]
        x_axis = reference - np.dot(reference, axis) * axis
        x_axis /= np.linalg.norm(x_axis)
        rotation = np.column_stack((x_axis, np.cross(axis, x_axis), axis))
    return _quaternion(rotation, precision)


def _geometry_quaternion(geom_type, rotation, precision):
    quaternion = _geometry_orientation(geom_type, rotation, precision)
    if geom_type not in ("capsule", "cylinder"):
        return quaternion
    # Axial gauge fixing and decimal rounding must agree after MuJoCo reloads
    # the quaternion. Select a stable representative, including rounding cycles.
    seen = []
    while tuple(quaternion) not in seen:
        seen.append(tuple(quaternion))
        matrix = np.empty(9)
        unit = quaternion.copy()
        mujoco.mju_normalize4(unit)
        mujoco.mju_quat2Mat(matrix, unit)
        quaternion = _geometry_orientation(geom_type, matrix, precision)
    return np.asarray(min(seen[seen.index(tuple(quaternion)):]))


def geom_records(model, data):
    """World-space geometry metadata in source ID order; call mj_forward first."""
    records = []
    for geom_id in range(model.ngeom):
        type_id = int(model.geom_type[geom_id])
        if type_id not in _TYPES:
            geom_type = mujoco.mjtGeom(type_id).name.removeprefix("mjGEOM_").lower()
            raise ValueError(
                f"Unsupported geom type '{geom_type}' at geom {geom_id}: "
                "training XML only supports plane, sphere, capsule, cylinder, "
                "ellipsoid and box; mesh/heightfield assets are not exported"
            )
        geom_type, dimensions = _TYPES[type_id]
        position, rotation = geom_pose(model, data, geom_id)
        records.append({
            "id": geom_id,
            "name": f"g{geom_id:04d}",
            "source_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id),
            "type": geom_type,
            "size": model.geom_size[geom_id, :dimensions].tolist(),
            "pos": position.tolist(),
            "quat": _quaternion(rotation).tolist(),
        })
    return records


def export_snapshot(model, data, geom_ids=None, precision=6):
    """Return canonical nested MJCF and its source-to-object correspondence.

    Each object's frame has world-aligned axes and its own AABB bottom center
    as origin. Parents express source ancestry or current contact support.
    Only selected geometry enters labels; empty ancestors are folded away.
    Unsupported geometry is rejected even if excluded by geom_ids.
    """
    if model.nflex or model.nskin or model.nplugin:
        raise ValueError("Static export does not support flex, skin or plugins")

    def numbers(values):
        result = []
        for value in np.asarray(values).ravel():
            value = np.round(np.round(float(value), precision + 6), precision)
            text = f"{float(value):.{precision}f}"
            text = text.rstrip("0").rstrip(".") if "." in text else text
            result.append("0" if text == "-0" else text)
        return " ".join(result)

    selected = set(range(model.ngeom) if geom_ids is None else geom_ids)
    geometry = {}
    for record in geom_records(model, data):
        geom_id = record["id"]
        geom_type = record["type"]
        attrs = {
            "type": geom_type,
            "pos": numbers(record["pos"]),
            "quat": numbers(_geometry_quaternion(geom_type, geom_pose(model, data, geom_id)[1], precision)),
            "size": numbers(record["size"]),
        }
        geometry[geom_id] = attrs

    def geometry_key(attrs):
        pose = tuple(tuple(map(float, attrs[key].split())) for key in ("pos", "size", "quat"))
        return (attrs["type"] != "plane", attrs["type"], *pose)

    tree = object_tree(model, data, {g: geometry_key(attrs) for g, attrs in geometry.items()})
    bounds = {}
    for geom_id, attrs in geometry.items():
        if attrs["type"] == "plane":
            continue
        quaternion = np.fromstring(attrs["quat"], sep=" ")
        mujoco.mju_normalize4(quaternion)
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, quaternion)
        bounds[geom_id] = primitive_bounds(model.geom_type[geom_id], np.fromstring(attrs["size"], sep=" "),
                                           np.fromstring(attrs["pos"], sep=" "), rotation.reshape(3, 3))
    nodes = {}
    for key, source in tree.items():
        ids = [g for g in source["geoms"] if g in selected]
        if not ids:
            continue
        lower = np.min([bounds[g][0] for g in ids], axis=0)
        upper = np.max([bounds[g][1] for g in ids], axis=0)
        # Quantize WORLD coordinates before subtraction: arbitrarily deep
        # relative translations then telescope, without per-level rounding drift.
        anchor = np.fromstring(numbers([(lower[0] + upper[0]) / 2, (lower[1] + upper[1]) / 2, lower[2]]), sep=" ")
        nodes[key] = source | {"geoms": ids, "anchor": anchor}
    for node in nodes.values():
        parent = node["parent"]
        while parent is not None and parent not in nodes:
            parent = tree[parent]["parent"]
        if parent != node["parent"]:
            node["relation"] = "ancestor" if parent is not None else "world"
        node["parent"] = parent
        node["geometry"] = []
        for geom_id in node["geoms"]:
            attrs = geometry[geom_id].copy()
            attrs["pos"] = numbers(np.fromstring(attrs["pos"], sep=" ") - node["anchor"])
            node["geometry"].append((geom_id, attrs))
        node["geometry"].sort(key=lambda pair: geometry_key(pair[1]))

    children = {key: [] for key in [None, *nodes]}
    for key, node in nodes.items():
        children[node["parent"]].append(key)
    signatures = {}
    def signature(key):
        if key not in signatures:
            node = nodes[key]
            signatures[key] = (tuple(node["anchor"]),
                               tuple(geometry_key(attrs) for _, attrs in node["geometry"]),
                               tuple(sorted(signature(child) for child in children[key])))
        return signatures[key]

    root = ET.Element("mujoco", model="static_scene")
    world = ET.SubElement(root, "worldbody")
    geom_index, objects = 0, []
    def write_geom(parent, attrs):
        nonlocal geom_index
        ET.SubElement(parent, "geom", {"name": f"g{geom_index:04d}", **attrs})
        geom_index += 1

    def write_body(parent, key, parent_anchor, parent_name):
        node = nodes[key]
        name = f"b{len(objects):04d}"
        body = ET.SubElement(parent, "body", name=name, pos=numbers(node["anchor"] - parent_anchor))
        objects.append({"name": name, "parent": parent_name, "relation": node["relation"],
                        "origin_world_m": node["anchor"].tolist(),
                        "source_body_id": node["source_body_id"],
                        "geom_ids": [g for g, _ in node["geometry"]]})
        for _, attrs in node["geometry"]:
            write_geom(body, attrs)
        for child in sorted(children[key], key=signature):
            write_body(body, child, node["anchor"], name)

    planes = [attrs for g, attrs in geometry.items() if g in selected and attrs["type"] == "plane"]
    for attrs in sorted(planes, key=geometry_key):
        write_geom(world, attrs)
    for key in sorted(children[None], key=signature):
        write_body(world, key, np.zeros(3), "world")
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n", objects


def export_xml(model, data, geom_ids=None, precision=6):
    """Bake a state into asset-free, static, hierarchically normalized MJCF."""
    return export_snapshot(model, data, geom_ids, precision)[0]


def scene_bounds(model, data):
    """Return object AABB center and radius; all floor planes are excluded."""
    lower, upper = [], []
    for geom_id in range(model.ngeom):
        rotation = data.geom_xmat[geom_id].reshape(3, 3)
        if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        local_center, half_size = np.split(model.geom_aabb[geom_id], 2)
        center = data.geom_xpos[geom_id] + rotation @ local_center
        extent = np.abs(rotation) @ half_size
        lower.append(center - extent)
        upper.append(center + extent)
    if not lower:
        return np.zeros(3), 1.0
    minimum, maximum = np.min(lower, axis=0), np.max(upper, axis=0)
    return (minimum + maximum) / 2, float(np.linalg.norm(maximum - minimum) / 2)
