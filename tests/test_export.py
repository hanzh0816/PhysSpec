import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from datagen.export import export_xml, geom_records, scene_bounds
from datagen.scenes import generate_scene


def load(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class ExportTest(unittest.TestCase):
    def test_dynamic_nested_primitives_are_baked(self):
        model, data = load("""<mujoco>
          <asset><material name="red" rgba="1 0 0 1"/></asset>
          <worldbody>
            <geom type="plane" size="0 0 .1"/>
            <body pos="1 2 3" euler="10 20 30">
              <freejoint/>
              <geom name="box" type="box" size=".2 .3 .4" material="red"/>
              <body pos=".5 .1 .2" euler="30 50 10">
                <joint type="hinge" axis="1 1 0"/>
                <geom type="sphere" size=".15" pos=".3 .2 .1"/>
                <geom type="capsule" size=".08 .25" pos=".6 .3 .1"/>
                <geom type="ellipsoid" size=".1 .2 .3" pos=".9 .4 .1"/>
                <geom type="cylinder" size=".1 .3" pos="1.2 .5 .1"/>
              </body>
            </body>
          </worldbody>
        </mujoco>""")
        data.qpos[:3] = [2.5, -1, 2]
        data.qpos[7] = 0.73
        data.qvel[:3] = [0.2, 0.1, 0.4]
        for _ in range(20):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        xml = export_xml(model, data)
        rebuilt, state = load(xml)
        self.assertEqual(
            (rebuilt.nq, rebuilt.nv, rebuilt.njnt, rebuilt.nbody), (0, 0, 0, 1)
        )
        for geom_id, geom_type in enumerate(rebuilt.geom_type):
            source_id = np.flatnonzero(model.geom_type == geom_type)[0]
            np.testing.assert_allclose(
                state.geom_xpos[geom_id], data.geom_xpos[source_id], atol=1e-6
            )
            if int(geom_type) in (
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                mujoco.mjtGeom.mjGEOM_CYLINDER,
            ):
                source_axis = data.geom_xmat[source_id].reshape(3, 3)[:, 2]
                rebuilt_axis = state.geom_xmat[geom_id].reshape(3, 3)[:, 2]
                self.assertAlmostEqual(
                    abs(np.dot(source_axis, rebuilt_axis)), 1, places=6
                )
            elif geom_type != mujoco.mjtGeom.mjGEOM_SPHERE:
                np.testing.assert_allclose(
                    state.geom_xmat[geom_id], data.geom_xmat[source_id], atol=2e-6
                )
            np.testing.assert_allclose(
                rebuilt.geom_size[geom_id], model.geom_size[source_id], atol=1e-6
            )
        self.assertNotIn("material", xml)
        self.assertNotIn("mass", xml)
        self.assertNotIn("friction", xml)
        root = ET.fromstring(xml)
        self.assertEqual(
            set(element.tag for element in root.iter()), {"mujoco", "worldbody", "geom"}
        )
        self.assertEqual(len(root.findall("worldbody/geom")), model.ngeom)
        self.assertEqual(len(root.findall(".//geom")), model.ngeom)
        self.assertEqual(
            [geom.get("name") for geom in root.iter("geom")],
            [f"g{i:04d}" for i in range(model.ngeom)],
        )
        dimensions = {
            "plane": 3,
            "box": 3,
            "capsule": 2,
            "cylinder": 2,
            "ellipsoid": 3,
            "sphere": 1,
        }
        for geom in root.iter("geom"):
            self.assertEqual(
                len(geom.get("size").split()), dimensions[geom.get("type")]
            )
        for record in geom_records(model, data):
            quaternion = np.array(record["quat"])
            self.assertGreater(
                quaternion[np.flatnonzero(np.abs(quaternion) > 1e-12)[0]], 0
            )

    def test_subset_has_contiguous_names_and_geometry_order(self):
        model, data = load("""<mujoco><worldbody>
          <geom type="sphere" size=".1"/>
          <geom type="box" size=".1 .2 .3"/>
          <geom type="cylinder" size=".1 .2"/>
        </worldbody></mujoco>""")
        xml = export_xml(model, data, geom_ids=[2, 0])
        root = ET.fromstring(xml)
        self.assertEqual([g.get("name") for g in root.iter("geom")], ["g0000", "g0001"])
        self.assertEqual(
            [g.get("type") for g in root.iter("geom")], ["cylinder", "sphere"]
        )
        self.assertEqual(len(root.findall("worldbody/geom")), 2)
        self.assertEqual(root.findall(".//body"), [])
        self.assertEqual(
            [record["id"] for record in geom_records(model, data)], [0, 1, 2]
        )
        self.assertEqual(load(xml)[0].ngeom, 2)
        self.assertEqual(load(export_xml(model, data, geom_ids=[]))[0].ngeom, 0)

    def test_asset_geometry_is_rejected_even_when_excluded_from_target(self):
        assets = {
            "mesh": '<mesh name="shape" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>',
            "hfield": '<hfield name="shape" nrow="2" ncol="2" size="1 1 .5 .1" '
            'elevation="0 .2 .7 1"/>',
        }
        for geom_type, asset in assets.items():
            model, data = load(
                f"<mujoco><asset>{asset}</asset><worldbody>"
                '<geom type="plane" size="4 4 .1"/>'
                f'<geom type="{geom_type}" {geom_type}="shape"/>'
                "</worldbody></mujoco>"
            )
            message = f"Unsupported geom type '{geom_type}'"
            with self.subTest(geom_type=geom_type, action="records"):
                with self.assertRaisesRegex(ValueError, message):
                    geom_records(model, data)
            for geom_ids in (None, [0], []):
                with self.subTest(geom_type=geom_type, geom_ids=geom_ids):
                    with self.assertRaisesRegex(ValueError, message):
                        export_xml(model, data, geom_ids=geom_ids)

    def test_source_declaration_order_does_not_change_labels(self):
        plane = '<geom type="plane" size="4 4 .1"/>'
        boxes = [
            '<body><geom type="box" size=".2 .3 .4" pos="10 0 1"/></body>',
            '<body><geom type="box" size=".1 .2 .3" pos="2 0 1"/></body>',
        ]
        geoms = [
            '<body><geom type="sphere" size=".2" pos="1 2 1"/></body>',
            '<body><geom type="ellipsoid" size=".1 .2 .3" pos="1 3 1"/></body>',
        ]
        xml_a = (
            f'<mujoco><worldbody>{plane}{"".join(boxes + geoms)}</worldbody></mujoco>'
        )
        xml_b = f'<mujoco><worldbody>{"".join(reversed(boxes + geoms))}{plane}</worldbody></mujoco>'
        self.assertEqual(export_xml(*load(xml_a)), export_xml(*load(xml_b)))
        result = ET.fromstring(export_xml(*load(xml_a)))
        self.assertEqual(
            [geom.get("type") for geom in result.iter("geom")],
            ["plane", "box", "box", "ellipsoid", "sphere"],
        )
        rebuilt, state = load(ET.tostring(result, encoding="unicode"))
        np.testing.assert_allclose(state.geom_xpos[1:3], [[2, 0, 1], [10, 0, 1]])
        self.assertEqual(rebuilt.ngeom, 5)

    def test_sort_compares_numeric_position_size_and_quaternion(self):
        model, data = load("""<mujoco><worldbody>
          <geom type="box" pos="10 0 1" size=".1 .2 .3"/>
          <geom type="box" pos="2 0 1" size="10 .2 .3"/>
          <geom type="box" pos="2 0 1" size="2 .2 .3"/>
          <geom type="box" pos="2 0 1" size=".1 .2 .3"/>
          <geom type="box" pos="2 0 1" size=".1 .2 .3" quat="0 1 0 0"/>
          <geom type="plane" pos="2 0 0" size="4 4 .1"/>
          <geom type="plane" pos="-2 0 0" size="4 4 .1"/>
        </worldbody></mujoco>""")
        geoms = ET.fromstring(export_xml(model, data)).findall("worldbody/geom")
        self.assertEqual(
            [g.get("name") for g in geoms], [f"g{i:04d}" for i in range(7)]
        )
        self.assertEqual([g.get("type") for g in geoms], ["plane"] * 2 + ["box"] * 5)
        self.assertEqual(
            [g.get("pos") for g in geoms],
            ["-2 0 0", "2 0 0"] + ["2 0 1"] * 4 + ["10 0 1"],
        )
        self.assertEqual(
            [g.get("size") for g in geoms[2:]],
            ["0.1 0.2 0.3", "0.1 0.2 0.3", "2 0.2 0.3", "10 0.2 0.3", "0.1 0.2 0.3"],
        )
        self.assertEqual([g.get("quat") for g in geoms[2:4]], ["0 1 0 0", "1 0 0 0"])

    def test_source_frames_names_and_grouping_do_not_change_labels(self):
        original = """<mujoco><worldbody>
          <body name="table" pos="1 2 0">
            <geom type="box" size=".6 .4 .04" pos="0 0 .8"/>
            <body name="object" pos=".2 -.1 .84">
              <geom type="cylinder" size=".04 .1" pos="0 0 .1"/>
              <geom type="sphere" size=".03" pos=".1 0 .25"/>
            </body>
          </body>
        </worldbody></mujoco>"""
        reparameterized = """<mujoco><worldbody>
          <body name="renamed_parent" pos="2 3 1" euler="0 0 90">
            <body name="renamed_child" pos="-.9 .7 .14" euler="0 0 90">
              <geom type="sphere" size=".03" pos="0 .2 -.05"/>
              <geom type="cylinder" size=".04 .1" pos=".1 .2 -.2" euler="0 0 180"/>
            </body>
            <geom type="box" size=".6 .4 .04" pos="-1 1 -.2" euler="0 0 -90"/>
          </body>
        </worldbody></mujoco>"""
        regrouped = """<mujoco><worldbody>
          <geom type="sphere" size=".03" pos="1.3 1.9 1.09"/>
          <body name="unrelated_group" pos="1 1 0">
            <geom type="cylinder" size=".04 .1" pos=".2 .9 .94"/>
            <geom type="box" size=".6 .4 .04" pos="0 1 .8"/>
          </body>
        </worldbody></mujoco>"""
        expected = export_xml(*load(original))
        self.assertEqual(export_xml(*load(reparameterized)), expected)
        self.assertEqual(export_xml(*load(regrouped)), expected)

    def test_visible_subset_keeps_world_positions_without_hidden_ancestors(self):
        model, data = load("""<mujoco><worldbody>
          <body name="table" pos="1 2 0">
            <geom type="box" pos="0 0 1" size="1 1 .1"/>
            <body name="holder" pos=".3 .2 1.1">
              <geom type="cylinder" pos="0 0 .1" size=".1 .1"/>
              <body name="bead" pos=".05 0 .2">
                <geom type="sphere" pos="0 0 .05" size=".05"/>
              </body>
            </body>
          </body>
        </worldbody></mujoco>""")
        visible = ET.fromstring(export_xml(model, data, geom_ids=[0, 2]))
        self.assertEqual(visible.findall(".//body"), [])
        self.assertEqual(
            [geom.get("type") for geom in visible.findall("worldbody/geom")],
            ["box", "sphere"],
        )
        rebuilt, state = load(ET.tostring(visible, encoding="unicode"))
        self.assertEqual(rebuilt.ngeom, 2)
        np.testing.assert_allclose(state.geom_xpos, data.geom_xpos[[0, 2]], atol=1e-6)

        isolated = ET.fromstring(export_xml(model, data, geom_ids=[2]))
        self.assertEqual(isolated.findall(".//body"), [])
        self.assertEqual(len(isolated.findall("worldbody/geom")), 1)
        geom = isolated.find("worldbody/geom")
        self.assertEqual(geom.get("name"), "g0000")
        self.assertEqual(geom.get("type"), "sphere")
        np.testing.assert_allclose(
            np.fromstring(geom.get("pos"), sep=" "), [1.35, 2.2, 1.35]
        )

    def test_deep_source_translations_are_rounded_once_in_world_coordinates(self):
        root = ET.Element("mujoco")
        parent = ET.SubElement(root, "worldbody")
        depth = 12
        for _ in range(depth):
            parent = ET.SubElement(parent, "body", pos=".12345649 .23456749 .34567849")
            ET.SubElement(
                parent,
                "geom",
                type="box",
                size=".01 .02 .03",
                pos=".01234549 .02345649 .03456749",
            )
        model, data = load(ET.tostring(root, encoding="unicode"))
        xml = export_xml(model, data)
        self.assertEqual(len(ET.fromstring(xml).findall("worldbody/geom")), depth)
        rebuilt, state = load(xml)
        self.assertEqual(rebuilt.ngeom, depth)
        np.testing.assert_allclose(
            state.geom_xpos, data.geom_xpos, atol=5.01e-7, rtol=0
        )

    def test_normalized_labels_are_idempotent_and_metadata_stays_outside_xml(self):
        cases = [("articulated", seed) for seed in (4, 5, 6, 8, 9)]
        cases += [(family, seed) for family in ("room", "obstacles") for seed in (1, 7)]
        allowed_attributes = {
            "mujoco": {"model"},
            "worldbody": set(),
            "geom": {"name", "type", "pos", "quat", "size"},
        }
        for family, seed in cases:
            with self.subTest(family=family, seed=seed):
                model, data = load(generate_scene(family, seed))
                xml = export_xml(model, data)
                root = ET.fromstring(xml)
                for node in root.iter():
                    self.assertEqual(set(node.attrib), allowed_attributes[node.tag])
                self.assertEqual(len(root.findall("worldbody/geom")), model.ngeom)
                self.assertEqual(export_xml(*load(xml)), xml)

    def test_symmetric_primitive_rotations_have_identical_labels(self):
        for geom_type in ("sphere", "cylinder", "capsule"):
            size = ".4" if geom_type == "sphere" else ".4 .8"
            orientations = ["0 0 0", "0 0 73", "180 0 27"]
            if geom_type == "sphere":
                orientations += ["43 29 17", "167 95 34"]
            labels = [
                export_xml(
                    *load(
                        f'<mujoco><worldbody><geom type="{geom_type}" size="{size}" '
                        f'pos=".2 -.1 .5" euler="{angles}"/></worldbody></mujoco>'
                    )
                )
                for angles in orientations
            ]
            self.assertTrue(all(label == labels[0] for label in labels))
            self.assertEqual(
                ET.fromstring(labels[0]).find("worldbody/geom").get("quat"), "1 0 0 0"
            )

    def test_symmetric_primitive_canonicalization_preserves_ray_depth(self):
        for geom_type in ("sphere", "cylinder", "capsule"):
            size = ".4" if geom_type == "sphere" else ".4 .8"
            model, data = load(
                f'<mujoco><worldbody><geom type="{geom_type}" size="{size}" '
                'pos=".2 -.1 .5" euler="37 53 78"/></worldbody></mujoco>'
            )
            rebuilt, state = load(export_xml(model, data))
            rotation = data.geom_xmat[0].reshape(3, 3)
            for local_point, local_direction in (
                ([0.1, 0.1, 3], [0, 0, -1]),
                ([3, 0.1, 0.1], [-1, 0, 0]),
                ([0.1, -3, -0.1], [0, 1, 0]),
            ):
                origin = data.geom_xpos[0] + rotation @ np.array(local_point)
                direction = rotation @ np.array(local_direction)
                before = mujoco.mj_ray(
                    model, data, origin, direction, None, True, -1, None
                )
                after = mujoco.mj_ray(
                    rebuilt, state, origin, direction, None, True, -1, None
                )
                self.assertGreater(before, 0)
                self.assertAlmostEqual(before, after, places=5)

    def test_bounds_ignore_all_planes(self):
        model, data = load("""<mujoco><worldbody>
          <geom type="plane" size="0 0 .1"/>
          <geom type="plane" size="100 100 .1" pos="-50 0 0"/>
          <geom type="box" size="1 2 3" pos="4 5 6"/>
        </worldbody></mujoco>""")
        center, radius = scene_bounds(model, data)
        np.testing.assert_allclose(center, [4, 5, 6])
        self.assertAlmostEqual(radius, np.linalg.norm([1, 2, 3]))
        center, radius = scene_bounds(
            *load(
                '<mujoco><worldbody><geom type="plane" size="4 4 .1"/></worldbody></mujoco>'
            )
        )
        np.testing.assert_array_equal(center, [0, 0, 0])
        self.assertEqual(radius, 1)


if __name__ == "__main__":
    unittest.main()
