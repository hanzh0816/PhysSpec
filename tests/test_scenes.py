"""Compile generated families and exercise their static/dynamic geometry."""

import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from datagen.scenes import FAMILIES, generate_scene


ADDED_FAMILIES = (
    "dining", "living_room", "bedroom", "office", "kitchen", "workbench",
    "storage", "display", "containers", "ramps", "railings", "columns",
)


def vertical_half_extent(model, data, geom_id):
    """Analytic vertical extent, including tilted ramps and tool handles."""
    kind = model.geom_type[geom_id]
    size = model.geom_size[geom_id]
    row = data.geom_xmat[geom_id].reshape(3, 3)[2]
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return size[0]
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return np.linalg.norm(row * size)
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return size[0] + size[1] * abs(row[2])
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return size[0] * np.sqrt(max(0, 1 - row[2] ** 2)) + size[1] * abs(row[2])
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return np.dot(np.abs(row), size)
    raise AssertionError(f"Unexpected finite primitive: {kind}")


class SceneTests(unittest.TestCase):
    def test_family_registry_contains_twenty_distinct_families(self):
        self.assertEqual(len(FAMILIES), 20)
        self.assertEqual(len(set(FAMILIES)), 20)
        self.assertEqual(FAMILIES[-12:], ADDED_FAMILIES)
        with self.assertRaisesRegex(ValueError, "Unknown scene family.*choose from"):
            generate_scene("missing_family", 0)

    def test_all_families_compile_and_step(self):
        for family in FAMILIES:
            for seed in range(3):
                with self.subTest(family=family, seed=seed):
                    model = mujoco.MjModel.from_xml_string(generate_scene(family, seed))
                    data = mujoco.MjData(model)
                    mujoco.mj_forward(model, data)
                    mujoco.mj_step(model, data, nstep=100)
                    self.assertTrue(np.isfinite(data.qpos).all())
                    self.assertTrue(np.isfinite(data.geom_xpos).all())
                    self.assertGreater(model.ngeom, 5)
                    self.assertGreaterEqual(
                        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor"), 0
                    )
                    self.assertEqual(model.ncam, 0)

    def test_seeds_control_geometry(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                self.assertEqual(generate_scene(family, 11), generate_scene(family, 11))
                first = mujoco.MjModel.from_xml_string(generate_scene(family, 11))
                second = mujoco.MjModel.from_xml_string(generate_scene(family, 12))
                self.assertNotEqual(
                    first.geom_size.tobytes(), second.geom_size.tobytes()
                )

    def test_primitive_and_joint_coverage(self):
        model = mujoco.MjModel.from_xml_string(generate_scene("primitives", 0))
        expected = {
            mujoco.mjtGeom.mjGEOM_PLANE,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            mujoco.mjtGeom.mjGEOM_BOX,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        }
        self.assertEqual(set(model.geom_type), {int(kind) for kind in expected})
        articulated = mujoco.MjModel.from_xml_string(generate_scene("articulated", 0))
        self.assertEqual(
            set(articulated.jnt_type),
            {int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)},
        )
        stack = mujoco.MjModel.from_xml_string(generate_scene("stack", 0))
        self.assertEqual(set(stack.jnt_type), {int(mujoco.mjtJoint.mjJNT_FREE)})
        # Blocks must retain independent motion in the source simulation.
        for body_id in stack.jnt_bodyid:
            self.assertEqual(stack.body_parentid[body_id], 0)

    def test_supported_items_have_separate_object_frames(self):
        for family, parent_name in (("tabletop", "table"), ("shelves", "shelf")):
            with self.subTest(family=family):
                xml = generate_scene(family, 0)
                parent = ET.fromstring(xml).find(
                    f"worldbody/body[@name='{parent_name}']"
                )
                items = parent.findall("body")
                self.assertGreaterEqual(len(items), 3)
                model = mujoco.MjModel.from_xml_string(xml)
                parent_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_BODY, parent_name
                )
                for item in items:
                    item_id = mujoco.mj_name2id(
                        model, mujoco.mjtObj.mjOBJ_BODY, item.get("name")
                    )
                    self.assertEqual(model.body_parentid[item_id], parent_id)
                    self.assertGreaterEqual(model.body_geomnum[item_id], 1)
                    self.assertEqual(model.body_jntnum[item_id], 0)
                    if family == "tabletop":
                        board = parent.find("geom[@name='table_top']")
                    else:
                        level = item.get("name").split("_")[2]
                        board = parent.find(f"geom[@name='shelf_board_{level}']")
                    board_top = float(board.get("pos").split()[2]) + float(
                        board.get("size").split()[2]
                    )
                    self.assertAlmostEqual(
                        float(item.get("pos").split()[2]), board_top, places=5
                    )

    def test_bottle_parts_share_one_object_frame(self):
        root = ET.fromstring(generate_scene("tabletop", 0))
        bottle = root.find("worldbody/body[@name='table']/body[@name='table_bottle']")
        self.assertIsNotNone(bottle)
        parts = bottle.findall("geom")
        self.assertEqual(len(parts), 2)
        self.assertEqual([part.get("type") for part in parts], ["cylinder", "cylinder"])
        sizes = [np.fromstring(part.get("size"), sep=" ") for part in parts]
        positions = [np.fromstring(part.get("pos"), sep=" ") for part in parts]
        self.assertLess(sizes[1][0], sizes[0][0])
        self.assertAlmostEqual(positions[0][2] - sizes[0][1], 0, places=5)
        self.assertAlmostEqual(
            positions[0][2] + sizes[0][1], positions[1][2] - sizes[1][1], places=5
        )
        self.assertIsNone(root.find("asset"))

    def test_added_families_are_static_self_contained_and_above_ground(self):
        kinds = {
            int(mujoco.mjtGeom.mjGEOM_PLANE),
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
            int(mujoco.mjtGeom.mjGEOM_BOX),
        }
        for family in ADDED_FAMILIES:
            for seed in (0, 11, 41):
                with self.subTest(family=family, seed=seed):
                    xml = generate_scene(family, seed)
                    root = ET.fromstring(xml)
                    self.assertIsNone(root.find("asset"))
                    self.assertEqual(root.findall(".//include"), [])
                    model = mujoco.MjModel.from_xml_string(xml)
                    data = mujoco.MjData(model)
                    mujoco.mj_forward(model, data)
                    self.assertEqual((model.nq, model.nv, model.njnt), (0, 0, 0))
                    self.assertTrue(set(model.geom_type).issubset(kinds))
                    self.assertEqual(np.count_nonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE), 1)
                    for geom_id in range(model.ngeom):
                        if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE:
                            continue
                        bottom = data.geom_xpos[geom_id, 2] - vertical_half_extent(model, data, geom_id)
                        self.assertGreaterEqual(bottom, -4e-6)

    def test_added_families_contain_their_distinct_components(self):
        expected_bodies = {
            "dining": {"dining_table", "dining_chair_-1_0", "dining_chair_1_1", "dining_bottle"},
            "living_room": {"sofa", "coffee_table", "living_chair", "living_console"},
            "bedroom": {"bed", "nightstand_-1", "nightstand_1", "bed_blanket"},
            "office": {"office_desk", "office_monitor", "office_keyboard", "office_files"},
            "kitchen": {"kitchen_counter", "kitchen_side_counter", "kitchen_pot", "refrigerator"},
            "workbench": {"workbench", "bench_tool_0", "bench_tool_2", "tool_rack"},
            "storage": {"storage_rack_-1", "storage_rack_1", "storage_pallet", "pallet_crate"},
            "display": {"display_stand_0", "display_piece_0", "display_center"},
            "containers": {"open_bin_0", "open_bin_1", "open_bin_2", "sorting_tray"},
            "ramps": {"ramp_lane_0", "ramp_lane_2", "ramp_landing_0", "ramp_landing_2"},
            "railings": {"railing"},
            "columns": {"column_0_0", "column_1_2"},
        }
        signatures = set()
        for family, required in expected_bodies.items():
            with self.subTest(family=family):
                root = ET.fromstring(generate_scene(family, 7))
                names = {body.get("name") for body in root.iter("body")}
                self.assertTrue(required.issubset(names), names)
                signature = tuple(
                    (geom.get("type"), geom.get("size"), geom.get("pos"))
                    for geom in root.iter("geom")
                )
                self.assertNotIn(signature, signatures)
                signatures.add(signature)
        railing = ET.fromstring(generate_scene("railings", 7))
        self.assertEqual(len([g for g in railing.iter("geom") if g.get("name", "").startswith("railing_post_")]), 6)
        columns = ET.fromstring(generate_scene("columns", 7))
        self.assertIn(len(columns.findall("worldbody/body")), (6, 8))

    def test_added_objects_rest_on_their_declared_support_surfaces(self):
        supports = {
            "dining": [("dining_table", "dining_table_top", "")],
            "living_room": [("coffee_table", "coffee_table_top", "")],
            "bedroom": [("bed", "bed_mattress", ""), ("nightstand_-1", "nightstand_-1_case", ""), ("nightstand_1", "nightstand_1_case", "")],
            "office": [("office_desk", "office_desk_top", ""), ("office_files", "office_files_case", "")],
            "kitchen": [("kitchen_counter", "kitchen_counter_case", ""), ("kitchen_side_counter", "kitchen_side_counter_case", ""), ("kitchen_board", "kitchen_board_geom", ""), ("kitchen_burner_0_0", "burner_geom_0_0", "")],
            "workbench": [("workbench", "workbench_top", "")],
            "storage": [
                (f"storage_rack_{side}", f"storage_rack_{side}_board_{level}", f"storage_rack_{side}_load_{level}_")
                for side in (-1, 1) for level in range(3)
            ] + [("storage_pallet", "pallet_plank_1", "")],
            "display": [("display_center", "display_center_plinth", "")],
            "containers": [(f"open_bin_{index}", f"open_bin_{index}_bottom", "") for index in range(3)] + [("sorting_tray", "sorting_tray_bottom", "")],
        }
        for family, surfaces in supports.items():
            for seed in (0, 11, 41):
                root = ET.fromstring(generate_scene(family, seed))
                model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                if family == "display":
                    surfaces = [("display_center", "display_center_plinth", "")] + [
                        (body.get("name"), body.get("name").replace("stand", "plinth"), "")
                        for body in root.findall("worldbody/body")
                        if body.get("name", "").startswith("display_stand_")
                    ]
                for parent_name, geom_name, prefix in surfaces:
                    parent = root.find(f".//body[@name='{parent_name}']")
                    children = [body for body in parent.findall("body") if body.get("name", "").startswith(prefix)]
                    self.assertTrue(children, (family, parent_name, prefix))
                    support_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
                    surface_z = data.geom_xpos[support_id, 2] + vertical_half_extent(model, data, support_id)
                    for child in children:
                        with self.subTest(family=family, seed=seed, child=child.get("name")):
                            child_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, child.get("name"))
                            ids = np.flatnonzero(model.geom_bodyid == child_id)
                            self.assertGreater(len(ids), 0)
                            bottom = min(data.geom_xpos[g, 2] - vertical_half_extent(model, data, g) for g in ids)
                            self.assertAlmostEqual(bottom, surface_z, delta=4e-6)

    def test_joined_furniture_and_ramp_surfaces_meet(self):
        for seed in (0, 11, 41):
            for family in ("kitchen", "ramps", "dining"):
                with self.subTest(family=family, seed=seed):
                    model = mujoco.MjModel.from_xml_string(generate_scene(family, seed))
                    data = mujoco.MjData(model)
                    mujoco.mj_forward(model, data)
                    if family == "kitchen":
                        main = model.geom("kitchen_counter_case").id
                        side = model.geom("kitchen_side_counter_case").id
                        self.assertAlmostEqual(
                            data.geom_xpos[main, 1] - model.geom_size[main, 1],
                            data.geom_xpos[side, 1] + model.geom_size[side, 1],
                            places=6,
                        )
                    elif family == "ramps":
                        for index in range(3):
                            ramp = model.geom(f"ramp_lane_surface_{index}").id
                            landing = model.geom(f"ramp_landing_{index}_case").id
                            corner = np.array([model.geom_size[ramp, 0], 0, model.geom_size[ramp, 2]])
                            upper_end = data.geom_xpos[ramp] + data.geom_xmat[ramp].reshape(3, 3) @ corner
                            self.assertAlmostEqual(
                                upper_end[0],
                                data.geom_xpos[landing, 0] - model.geom_size[landing, 0],
                                delta=4e-6,
                            )
                            self.assertAlmostEqual(
                                upper_end[2],
                                data.geom_xpos[landing, 2] + model.geom_size[landing, 2],
                                delta=4e-6,
                            )
                    else:
                        seat = model.geom("dining_chair_1_0_top").id
                        back = model.geom("dining_chair_1_0_back").id
                        seat_bottom = data.geom_xpos[seat, 2] - model.geom_size[seat, 2]
                        seat_top = data.geom_xpos[seat, 2] + model.geom_size[seat, 2]
                        back_bottom = data.geom_xpos[back, 2] - model.geom_size[back, 2]
                        back_top = data.geom_xpos[back, 2] + model.geom_size[back, 2]
                        self.assertGreater(min(seat_top, back_top) - max(seat_bottom, back_bottom), 0.08)

    def test_bin_contents_fit_inside_open_walls(self):
        for seed in (0, 11, 41):
            root = ET.fromstring(generate_scene("containers", seed))
            for index in range(3):
                container = root.find(f"worldbody/body[@name='open_bin_{index}']")
                half_size = np.fromstring(container.find(f"geom[@name='open_bin_{index}_bottom']").get("size"), sep=" ")[:2]
                for item in container.findall("body"):
                    position = np.fromstring(item.get("pos"), sep=" ")
                    radius = float(item.find("geom").get("size").split()[0])
                    self.assertTrue(np.all(np.abs(position[:2]) + radius < half_size - 0.05))


if __name__ == "__main__":
    unittest.main()
