"""Object grouping and conservative support relations for a static snapshot."""

import mujoco
import numpy as np


def geom_pose(model, data, geom_id):
    """Compose the exact body/geom transform without sameframe approximations.

    MuJoCo may reuse a nearly equal inertial rotation in data.geom_xmat. That
    optimization is sufficient for simulation but can change decimal labels
    after reload, so serialization uses the original local geometry transform.
    """
    body_id = model.geom_bodyid[geom_id]
    body_rotation = data.xmat[body_id].reshape(3, 3)
    local_rotation = np.empty(9)
    mujoco.mju_quat2Mat(local_rotation, model.geom_quat[geom_id])
    position = data.xpos[body_id] + body_rotation @ model.geom_pos[geom_id]
    return position, body_rotation @ local_rotation.reshape(3, 3)


def primitive_bounds(kind, size, center, rotation):
    """Analytic world AABB, independent of render tessellation or axial spin."""
    kind = int(kind)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        extent = np.full(3, size[0])
    elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        extent = np.sqrt(np.sum((rotation * size) ** 2, axis=1))
    elif kind in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        axis = np.abs(rotation[:, 2])
        radial = 1 if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else np.sqrt(np.maximum(0, 1 - axis ** 2))
        extent = size[0] * radial + size[1] * axis
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        extent = np.abs(rotation) @ size
    else:
        raise ValueError("Object bounds require a finite primitive")
    return center - extent, center + extent


def geom_bounds(model, data, geom_id):
    position, rotation = geom_pose(model, data, geom_id)
    return primitive_bounds(model.geom_type[geom_id], model.geom_size[geom_id],
                            position, rotation)


def object_bounds(model, data, geom_ids):
    bounds = [geom_bounds(model, data, geom_id) for geom_id in geom_ids]
    return np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)


def object_tree(model, data, geometry_keys):
    """Group direct body geoms, retain source ancestry, then add contact parents.

    IDs are internal source keys, never serialization tie-breakers. A world geom
    gets its own negative key; a non-world body's positive ID groups its geoms.
    Planes stay directly in worldbody. Empty source bodies are folded away.
    """
    nodes, owner = {}, {}
    for geom_id in range(model.ngeom):
        if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        body_id = int(model.geom_bodyid[geom_id])
        key = body_id if body_id else -geom_id - 1
        node = nodes.setdefault(key, {"source_body_id": body_id, "geoms": [],
                                      "parent": None, "relation": "world"})
        node["geoms"].append(geom_id)
        owner[geom_id] = key
    for node in nodes.values():
        body_id = node["source_body_id"]
        ancestor = int(model.body_parentid[body_id]) if body_id else 0
        while ancestor and ancestor not in nodes:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor:
            node.update(parent=ancestor, relation="source")

    # Include descendant geometry when otherwise-identical parent objects tie.
    signatures = {}
    def signature(key):
        if key not in signatures:
            own = tuple(sorted(geometry_keys[g] for g in nodes[key]["geoms"]))
            children = tuple(sorted(signature(k) for k, n in nodes.items() if n["parent"] == key))
            signatures[key] = (own, children)
        return signatures[key]
    for key in nodes:
        signature(key)
    centers = {key: sum(object_bounds(model, data, node["geoms"])) / 2 for key, node in nodes.items()}

    candidates = {}
    for contact in data.contact[:data.ncon]:
        first, second = (owner.get(int(g)) for g in contact.geom)
        normal_z = float(contact.frame[2])  # normal points from geom[0] to geom[1]
        if first is None or second is None or first == second:
            continue
        if abs(normal_z) < 0.5 or abs(float(contact.dist)) > 0.005:
            continue
        parent, child = (first, second) if normal_z > 0 else (second, first)
        if nodes[child]["parent"] is not None or centers[parent][2] >= centers[child][2] - 1e-6:
            continue
        # Quantize evidence so tiny solver/order roundoff does not break ties.
        rank = (round(abs(float(contact.dist)), 6), -round(abs(normal_z), 6), signatures[parent])
        candidates.setdefault(child, []).append((rank, parent))
    for child in sorted(candidates, key=signature):
        for _, parent in sorted(candidates[child], key=lambda item: item[0]):
            ancestor = parent
            while ancestor is not None and ancestor != child:
                ancestor = nodes[ancestor]["parent"]
            if ancestor == child:
                continue
            nodes[child].update(parent=parent, relation="contact")
            break
    return nodes
