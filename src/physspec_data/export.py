"""Canonical, appearance-free MJCF snapshots of rigid MuJoCo geometry."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np


_TYPES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): ("plane", 3),
    int(mujoco.mjtGeom.mjGEOM_SPHERE): ("sphere", 1),
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): ("capsule", 2),
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): ("ellipsoid", 3),
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): ("cylinder", 2),
    int(mujoco.mjtGeom.mjGEOM_BOX): ("box", 3),
    int(mujoco.mjtGeom.mjGEOM_MESH): ("mesh", 0),
    int(mujoco.mjtGeom.mjGEOM_HFIELD): ("hfield", 0),
}


def _quaternion(rotation, precision=None):
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation).ravel())
    if precision is not None:
        quaternion = np.round(quaternion, precision)
    # q and -q describe the same orientation. Choose one representation.
    nonzero = np.flatnonzero(np.abs(quaternion) > 1e-12)
    if nonzero.size and quaternion[nonzero[0]] < 0:
        quaternion *= -1
    return quaternion


def _geometry_quaternion(geom_type, rotation, precision):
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


def geom_records(model, data):
    """World-space geometry metadata in source ID order; call mj_forward first."""
    records = []
    for geom_id in range(model.ngeom):
        geom_type, dimensions = _TYPES[int(model.geom_type[geom_id])]
        records.append({
            "id": geom_id,
            "name": f"g{geom_id:04d}",
            "source_name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id),
            "type": geom_type,
            "size": model.geom_size[geom_id, :dimensions].tolist(),
            "pos": data.geom_xpos[geom_id].tolist(),
            "quat": _quaternion(data.geom_xmat[geom_id]).tolist(),
        })
    return records


def export_xml(model, data, geom_ids=None, precision=6):
    """Bake a state into standalone MJCF with only static geometry and assets.

    Mesh vertices already contain source asset scaling and recentering. Their
    runtime geom frame therefore supplies the remaining world transform.
    No source body, appearance, camera, contact parameters or joints are copied.
    Geometry is sorted by rounded type/pose/size and named consecutively, so
    hidden source IDs and source declaration order do not enter training labels.
    Sphere and axial primitive symmetries are canonicalized. Box/ellipsoid axis
    permutations and plane orientations retain their source representation.
    """
    if model.nflex or model.nskin or model.nplugin:
        raise ValueError("Static export does not support flex, skin or plugins")

    def numbers(values):
        result = []
        for value in np.asarray(values).ravel():
            text = f"{float(value):.{precision}f}"
            text = text.rstrip("0").rstrip(".") if "." in text else text
            result.append("0" if text == "-0" else text)
        return " ".join(result)

    selected = set(range(model.ngeom) if geom_ids is None else geom_ids)
    records = [record for record in geom_records(model, data) if record["id"] in selected]
    geometry, asset_definitions = [], {}
    for record in records:
        geom_id = record["id"]
        geom_type = record["type"]
        attrs = {
            "type": geom_type,
            "pos": numbers(record["pos"]),
            "quat": numbers(_geometry_quaternion(geom_type, data.geom_xmat[geom_id], precision)),
        }
        if record["size"]:
            attrs["size"] = numbers(record["size"])
        asset_key = None
        if geom_type in ("mesh", "hfield"):
            asset_id = int(model.geom_dataid[geom_id])
            asset_key = (geom_type, asset_id)
            if geom_type == "mesh":
                if asset_key not in asset_definitions:
                    start = model.mesh_vertadr[asset_id]
                    vertices = model.mesh_vert[start:start + model.mesh_vertnum[asset_id]]
                    start = model.mesh_faceadr[asset_id]
                    faces = model.mesh_face[start:start + model.mesh_facenum[asset_id]]
                    asset_definitions[asset_key] = {
                        "vertex": numbers(vertices), "face": " ".join(map(str, faces.ravel())),
                    }
            else:
                rows, cols = int(model.hfield_nrow[asset_id]), int(model.hfield_ncol[asset_id])
                start = model.hfield_adr[asset_id]
                heights = model.hfield_data[start:start + rows * cols].reshape(rows, cols)
                size = model.hfield_size[asset_id].copy()
                # XML normalizes elevation to [0, 1]. Preserve runtime height
                # offsets and ranges as well as the bottom of the solid base.
                low, high = float(heights.min()), float(heights.max())
                offset = low * size[2]
                position = data.geom_xpos[geom_id] + data.geom_xmat[geom_id].reshape(3, 3)[:, 2] * offset
                attrs["pos"] = numbers(position)
                size[3] += offset
                if high > low:
                    size[2] *= high - low
                    heights = (heights - low) / (high - low)
                else:
                    heights = np.zeros_like(heights)
                if asset_key not in asset_definitions:
                    # MJCF elevation rows run top-to-bottom, opposite mjModel.
                    # https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-hfield
                    asset_definitions[asset_key] = {
                        "nrow": str(rows), "ncol": str(cols),
                        "size": numbers(size), "elevation": numbers(heights[::-1]),
                    }
        geometry.append((attrs, asset_key))

    def geometry_key(item):
        attrs, asset_key = item
        pose = tuple(tuple(map(float, attrs.get(key, "").split())) for key in ("pos", "size", "quat"))
        shape = tuple(asset_definitions[asset_key].items()) if asset_key else ()
        return (attrs["type"] != "plane", attrs["type"], *pose, shape)

    root = ET.Element("mujoco", model="static_scene")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    asset_names, asset_counts = {}, {"mesh": 0, "hfield": 0}
    for index, (attrs, asset_key) in enumerate(sorted(geometry, key=geometry_key)):
        if asset_key:
            geom_type = attrs["type"]
            if asset_key not in asset_names:
                name = f"{geom_type}{asset_counts[geom_type]:04d}"
                asset_names[asset_key] = name
                asset_counts[geom_type] += 1
                ET.SubElement(assets, geom_type, name=name, **asset_definitions[asset_key])
            attrs[geom_type] = asset_names[asset_key]
        ET.SubElement(world, "geom", {"name": f"g{index:04d}", **attrs})
    if not len(assets):
        root.remove(assets)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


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
