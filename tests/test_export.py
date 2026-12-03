import unittest
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from physspec_data.export import export_xml, geom_records, scene_bounds


def load(xml):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def mesh_world_vertices(model, data, geom_id):
    asset_id = model.geom_dataid[geom_id]
    start = model.mesh_vertadr[asset_id]
    vertices = model.mesh_vert[start:start + model.mesh_vertnum[asset_id]]
    return vertices @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]


def hfield_world_vertices(model, data, geom_id):
    asset_id = model.geom_dataid[geom_id]
    rows, cols = model.hfield_nrow[asset_id], model.hfield_ncol[asset_id]
    sx, sy, sz, base = model.hfield_size[asset_id]
    start = model.hfield_adr[asset_id]
    heights = model.hfield_data[start:start + rows * cols].reshape(rows, cols)
    x, y = np.meshgrid(np.linspace(-sx, sx, cols), np.linspace(-sy, sy, rows))
    top = np.column_stack((x.ravel(), y.ravel(), heights.ravel() * sz))
    bottom = np.array([[-sx, -sy, -base], [-sx, sy, -base], [sx, -sy, -base], [sx, sy, -base]])
    return np.concatenate((top, bottom)) @ data.geom_xmat[geom_id].reshape(3, 3).T + data.geom_xpos[geom_id]


class ExportTest(unittest.TestCase):
    def test_dynamic_nested_primitives_are_baked(self):
        model, data = load('''<mujoco>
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
        </mujoco>''')
        data.qpos[:3] = [2.5, -1, 2]
        data.qpos[7] = .73
        data.qvel[:3] = [.2, .1, .4]
        for _ in range(20):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        xml = export_xml(model, data)
        rebuilt, state = load(xml)
        self.assertEqual((rebuilt.nq, rebuilt.nv, rebuilt.njnt), (0, 0, 0))
        for geom_id, geom_type in enumerate(rebuilt.geom_type):
            source_id = np.flatnonzero(model.geom_type == geom_type)[0]
            np.testing.assert_allclose(state.geom_xpos[geom_id], data.geom_xpos[source_id], atol=1e-6)
            if int(geom_type) in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                source_axis = data.geom_xmat[source_id].reshape(3, 3)[:, 2]
                rebuilt_axis = state.geom_xmat[geom_id].reshape(3, 3)[:, 2]
                self.assertAlmostEqual(abs(np.dot(source_axis, rebuilt_axis)), 1, places=6)
            elif geom_type != mujoco.mjtGeom.mjGEOM_SPHERE:
                np.testing.assert_allclose(state.geom_xmat[geom_id], data.geom_xmat[source_id], atol=2e-6)
            np.testing.assert_allclose(rebuilt.geom_size[geom_id], model.geom_size[source_id], atol=1e-6)
        self.assertNotIn("material", xml)
        self.assertNotIn("mass", xml)
        self.assertNotIn("friction", xml)
        root = ET.fromstring(xml)
        self.assertEqual([len(geom.get("size").split()) for geom in root.findall("worldbody/geom")],
                         [3, 3, 2, 2, 3, 1])
        for record in geom_records(model, data):
            quaternion = np.array(record["quat"])
            self.assertGreater(quaternion[np.flatnonzero(np.abs(quaternion) > 1e-12)[0]], 0)

    def test_subset_has_contiguous_names_and_geometry_order(self):
        model, data = load('''<mujoco><worldbody>
          <geom type="sphere" size=".1"/>
          <geom type="box" size=".1 .2 .3"/>
          <geom type="cylinder" size=".1 .2"/>
        </worldbody></mujoco>''')
        xml = export_xml(model, data, geom_ids=[2, 0])
        root = ET.fromstring(xml)
        self.assertEqual([g.get("name") for g in root.findall("worldbody/geom")], ["g0000", "g0001"])
        self.assertEqual([g.get("type") for g in root.findall("worldbody/geom")], ["cylinder", "sphere"])
        self.assertEqual([record["id"] for record in geom_records(model, data)], [0, 1, 2])
        self.assertEqual(load(xml)[0].ngeom, 2)
        self.assertEqual(load(export_xml(model, data, geom_ids=[]))[0].ngeom, 0)

    def test_mesh_preserves_scaled_asymmetric_world_vertices(self):
        model, data = load('''<mujoco><asset>
          <mesh name="unused" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>
          <mesh name="tetra" scale=".7 1.2 2.3" refpos=".3 -.1 .2"
            refquat=".9 .1 .3 .2" vertex="2 1 3  4 1 3  2 4 3  2.3 1.1 5"
            face="0 2 1 0 1 3 0 3 2 1 2 3"/>
        </asset><worldbody>
          <geom type="mesh" mesh="tetra" pos=".3 1 2" euler="40 20 30"/>
          <body pos="1 3 2" euler="10 70 20"><geom type="mesh" mesh="tetra" pos=".2 -.4 .6"/></body>
        </worldbody></mujoco>''')
        xml = export_xml(model, data)
        rebuilt, state = load(xml)
        self.assertEqual(rebuilt.nmesh, 1)
        self.assertEqual(ET.fromstring(xml).find("asset/mesh").get("name"), "mesh0000")
        self.assertNotIn("file=", xml)
        for geom_id in range(2):
            vertices = mesh_world_vertices(rebuilt, state, geom_id)
            self.assertTrue(any(np.allclose(vertices, mesh_world_vertices(model, data, source_id), atol=4e-6)
                                for source_id in range(2)))
        start = model.mesh_faceadr[model.mesh("tetra").id]
        np.testing.assert_array_equal(rebuilt.mesh_face, model.mesh_face[start:start + 4])

    def test_source_declaration_order_does_not_change_labels(self):
        plane = '<geom type="plane" size="4 4 .1"/>'
        boxes = ['<body><geom type="box" size=".2 .3 .4" pos="10 0 1"/></body>',
                 '<body><geom type="box" size=".1 .2 .3" pos="2 0 1"/></body>']
        mesh_a = '<mesh name="a" vertex="0 0 0 1 0 0 0 1 0 0 0 1"/>'
        mesh_b = '<mesh name="b" vertex="0 0 0 2 0 0 0 1 0 0 0 1"/>'
        geoms = ['<body><geom type="mesh" mesh="a" pos="1 2 1"/></body>',
                 '<body><geom type="mesh" mesh="b" pos="1 3 1"/></body>']
        xml_a = f'<mujoco><asset>{mesh_a}{mesh_b}</asset><worldbody>{plane}{"".join(boxes + geoms)}</worldbody></mujoco>'
        xml_b = f'<mujoco><asset>{mesh_b}{mesh_a}</asset><worldbody>{"".join(reversed(boxes + geoms))}{plane}</worldbody></mujoco>'
        self.assertEqual(export_xml(*load(xml_a)), export_xml(*load(xml_b)))
        result = ET.fromstring(export_xml(*load(xml_a)))
        self.assertEqual([geom.get("type") for geom in result.findall("worldbody/geom")],
                         ["plane", "box", "box", "mesh", "mesh"])
        self.assertEqual([geom.get("pos") for geom in result.findall("worldbody/geom")[1:3]],
                         ["2 0 1", "10 0 1"])

    def test_symmetric_primitive_rotations_have_identical_labels(self):
        for geom_type in ("sphere", "cylinder", "capsule"):
            size = ".4" if geom_type == "sphere" else ".4 .8"
            orientations = ["0 0 0", "0 0 73", "180 0 27"]
            if geom_type == "sphere":
                orientations += ["43 29 17", "167 95 34"]
            labels = [export_xml(*load(f'<mujoco><worldbody><geom type="{geom_type}" size="{size}" '
                                      f'pos=".2 -.1 .5" euler="{angles}"/></worldbody></mujoco>'))
                      for angles in orientations]
            self.assertTrue(all(label == labels[0] for label in labels))
            self.assertEqual(ET.fromstring(labels[0]).find("worldbody/geom").get("quat"), "1 0 0 0")

    def test_symmetric_primitive_canonicalization_preserves_ray_depth(self):
        for geom_type in ("sphere", "cylinder", "capsule"):
            size = ".4" if geom_type == "sphere" else ".4 .8"
            model, data = load(f'<mujoco><worldbody><geom type="{geom_type}" size="{size}" '
                               'pos=".2 -.1 .5" euler="37 53 78"/></worldbody></mujoco>')
            rebuilt, state = load(export_xml(model, data))
            rotation = data.geom_xmat[0].reshape(3, 3)
            for local_point, local_direction in (([.1, .1, 3], [0, 0, -1]),
                                                 ([3, .1, .1], [-1, 0, 0]),
                                                 ([.1, -3, -.1], [0, 1, 0])):
                origin = data.geom_xpos[0] + rotation @ np.array(local_point)
                direction = rotation @ np.array(local_direction)
                before = mujoco.mj_ray(model, data, origin, direction, None, True, -1, None)
                after = mujoco.mj_ray(rebuilt, state, origin, direction, None, True, -1, None)
                self.assertGreater(before, 0)
                self.assertAlmostEqual(before, after, places=5)

    def test_heightfield_orientation_and_depth(self):
        model, data = load('''<mujoco><asset>
          <hfield name="terrain" nrow="3" ncol="4" size="2 1.5 .8 .12"
            elevation="0 .5 .2 1 .1 .4 .8 .3 .6 .9 .15 .7"/>
        </asset><worldbody><geom type="hfield" hfield="terrain"
          pos=".2 -.7 .4" euler="12 20 33"/></worldbody></mujoco>''')
        for runtime_range in ((0, 1), (.2, .7), (.4, .4)):
            original = model.hfield_data.copy()
            low, high = runtime_range
            model.hfield_data[:] = original * (high - low) + low
            rebuilt, state = load(export_xml(model, data))
            np.testing.assert_allclose(hfield_world_vertices(rebuilt, state, 0),
                                       hfield_world_vertices(model, data, 0), atol=3e-6)
            rotation = data.geom_xmat[0].reshape(3, 3)
            for x, y in ((-.8, -.5), (.4, .7), (1.2, -.4)):
                origin = data.geom_xpos[0] + rotation @ np.array([x, y, 3])
                direction = -rotation[:, 2].copy()
                before = mujoco.mj_ray(model, data, origin, direction, None, True, -1, None)
                after = mujoco.mj_ray(rebuilt, state, origin, direction, None, True, -1, None)
                self.assertGreater(before, 0)
                self.assertAlmostEqual(before, after, places=5)
            model.hfield_data[:] = original

    def test_bounds_ignore_all_planes(self):
        model, data = load('''<mujoco><worldbody>
          <geom type="plane" size="0 0 .1"/>
          <geom type="plane" size="100 100 .1" pos="-50 0 0"/>
          <geom type="box" size="1 2 3" pos="4 5 6"/>
        </worldbody></mujoco>''')
        center, radius = scene_bounds(model, data)
        np.testing.assert_allclose(center, [4, 5, 6])
        self.assertAlmostEqual(radius, np.linalg.norm([1, 2, 3]))
        center, radius = scene_bounds(*load('<mujoco><worldbody><geom type="plane" size="4 4 .1"/></worldbody></mujoco>'))
        np.testing.assert_array_equal(center, [0, 0, 0])
        self.assertEqual(radius, 1)


if __name__ == "__main__":
    unittest.main()
