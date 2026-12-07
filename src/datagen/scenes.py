"""Small, self-contained MuJoCo scene families for RGB-D supervision."""

import xml.etree.ElementTree as ET

import numpy as np

FAMILIES = (
    "primitives",
    "stairs",
    "tabletop",
    "shelves",
    "room",
    "obstacles",
    "articulated",
    "stack",
)

_PALETTE = np.array(
    [
        [0.80, 0.25, 0.20, 1],
        [0.22, 0.48, 0.80, 1],
        [0.25, 0.66, 0.40, 1],
        [0.90, 0.67, 0.18, 1],
        [0.61, 0.37, 0.73, 1],
        [0.70, 0.52, 0.34, 1],
    ]
)


def _numbers(values):
    return " ".join(f"{float(value):.6f}" for value in values)


def _color(rng):
    return _PALETTE[rng.integers(len(_PALETTE))]


def _geom(parent, name, kind, size, pos, rgba, **attrs):
    return ET.SubElement(
        parent,
        "geom",
        name=name,
        type=kind,
        size=_numbers(size),
        pos=_numbers(pos),
        rgba=_numbers(rgba),
        **{
            key: value if isinstance(value, str) else _numbers(value)
            for key, value in attrs.items()
        },
    )


def _box(parent, name, half_size, pos, rgba, **attrs):
    return _geom(parent, name, "box", half_size, pos, rgba, **attrs)


def _body(parent, name, pos, yaw=0):
    return ET.SubElement(
        parent, "body", name=name, pos=_numbers(pos), euler=_numbers([0, 0, yaw])
    )


def _object(parent, name, kind, xy, base_z, scale, rng):
    """Give one primitive an object frame at its bottom center."""
    if kind == "sphere":
        size, height = [scale], scale
    elif kind == "capsule":
        size, height = [scale * 0.55, scale], scale * 1.55
    elif kind == "cylinder":
        size, height = [scale, scale * 1.2], scale * 1.2
    else:
        size = scale * rng.uniform([0.7, 0.7, 0.8], [1.3, 1.3, 1.7])
        height = size[2]
    color = _color(rng)
    body = _body(parent, name, [*xy, base_z], rng.uniform(-180, 180))
    _geom(body, name, kind, size, [0, 0, height], color)
    return body


def _bottle(parent, name, xy, base_z, scale, rng):
    """A single object made from a cylindrical body and a narrower neck."""
    color = _color(rng)
    body = _body(parent, name, [*xy, base_z], rng.uniform(-180, 180))
    _geom(body, f"{name}_body", "cylinder", [scale * 0.7, scale], [0, 0, scale], color)
    _geom(
        body,
        f"{name}_neck",
        "cylinder",
        [scale * 0.32, scale * 0.3],
        [0, 0, scale * 2.3],
        color,
    )
    return body


def _table(parent, name, center, half_size, height, rgba, yaw=0):
    body = _body(parent, name, center, yaw)
    x, y = half_size
    _box(body, f"{name}_top", [x, y, 0.045], [0, 0, height], rgba)
    leg_height = (height - 0.045) / 2
    for i, (sx, sy) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        _box(
            body,
            f"{name}_leg_{i}",
            [0.04, 0.04, leg_height],
            [sx * (x - 0.07), sy * (y - 0.07), leg_height],
            rgba,
        )
    return body


def _primitives(world, rng):
    kinds = ["box", "sphere", "capsule", "cylinder", "ellipsoid"]
    kinds += list(rng.choice(kinds, size=int(rng.integers(1, 4))))
    rng.shuffle(kinds)
    for i, kind in enumerate(kinds):
        xy = [(i % 4 - 1.5) * 0.75, (i // 4 - 0.5) * 0.95]
        xy = np.asarray(xy) + rng.uniform(-0.10, 0.10, 2)
        _object(world, f"primitive_{i}", kind, xy, 0, rng.uniform(0.12, 0.22), rng)


def _stairs(world, rng):
    count = int(rng.integers(4, 8))
    tread, rise, width = (
        rng.uniform(0.30, 0.43),
        rng.uniform(0.10, 0.20),
        rng.uniform(0.45, 0.8),
    )
    body = _body(
        world, "stairs", rng.uniform(-0.15, 0.15, 3) * [1, 1, 0], rng.uniform(-25, 25)
    )
    color = _color(rng)
    for i in range(count):
        height = (i + 1) * rise
        _box(
            body,
            f"step_{i}",
            [tread / 2, width, height / 2],
            [(i - (count - 1) / 2) * tread, 0, height / 2],
            color,
        )
    _object(
        world,
        "landing_marker",
        "cylinder",
        [-1.3, -1.1],
        0,
        rng.uniform(0.12, 0.20),
        rng,
    )


def _tabletop(world, rng):
    half_size = rng.uniform([0.65, 0.48], [0.85, 0.65])
    height = rng.uniform(0.65, 0.95)
    table = _table(
        world, "table", [0, 0, 0], half_size, height, _color(rng), rng.uniform(-30, 30)
    )
    kinds = rng.choice(
        ["box", "sphere", "capsule", "cylinder", "ellipsoid"],
        size=int(rng.integers(3, 7)),
    )
    for i, kind in enumerate(kinds):
        xy = [(i % 3 - 1) * half_size[0] * 0.65, (i // 3 - 0.5) * half_size[1]]
        scale = rng.uniform(0.07, 0.12)
        if i == 0:
            _bottle(table, "table_bottle", xy, height + 0.045, scale, rng)
        else:
            _object(table, f"table_object_{i}", kind, xy, height + 0.045, scale, rng)


def _shelves(world, rng):
    width, depth, height = (
        rng.uniform(0.65, 0.95),
        rng.uniform(0.24, 0.37),
        rng.uniform(1.4, 2.0),
    )
    levels = int(rng.integers(3, 5))
    shelf = _body(world, "shelf", [0, 0, 0], rng.uniform(-25, 25))
    frame_color = _color(rng)
    for i, (x, y) in enumerate(
        ((-width, -depth), (-width, depth), (width, -depth), (width, depth))
    ):
        _box(
            shelf,
            f"shelf_post_{i}",
            [0.035, 0.035, height / 2],
            [x, y, height / 2],
            frame_color,
        )
    for level, z in enumerate(np.linspace(0.12, height - 0.12, levels)):
        _box(
            shelf, f"shelf_board_{level}", [width, depth, 0.025], [0, 0, z], frame_color
        )
        for j, x in enumerate(
            np.linspace(-width * 0.65, width * 0.65, int(rng.integers(2, 4)))
        ):
            _object(
                shelf,
                f"shelf_item_{level}_{j}",
                rng.choice(["box", "cylinder", "sphere"]),
                [x, rng.uniform(-0.07, 0.07)],
                z + 0.025,
                rng.uniform(0.08, 0.13),
                rng,
            )


def _room(world, rng):
    span, wall_height = rng.uniform(1.5, 1.85), rng.uniform(1.6, 2.1)
    wall_color = [0.78, 0.79, 0.76, 1]
    _box(
        world,
        "back_wall",
        [span, 0.045, wall_height / 2],
        [0, span, wall_height / 2],
        wall_color,
    )
    _box(
        world,
        "left_wall",
        [0.045, span, wall_height / 2],
        [-span, 0, wall_height / 2],
        wall_color,
    )
    _table(
        world,
        "desk",
        [0.65, 0.6, 0],
        rng.uniform([0.48, 0.3], [0.62, 0.43]),
        rng.uniform(0.65, 0.82),
        _color(rng),
        rng.uniform(-12, 12),
    )
    seat_height = rng.uniform(0.35, 0.48)
    chair = _table(
        world,
        "chair",
        [0.7, -0.25, 0],
        [0.25, 0.25],
        seat_height,
        _color(rng),
        rng.uniform(-25, 25),
    )
    _box(
        chair,
        "chair_back",
        [0.25, 0.04, 0.25],
        [0, -0.23, seat_height + 0.25],
        _color(rng),
    )
    cabinet_height = rng.uniform(0.8, 1.35)
    _box(
        world,
        "cabinet",
        [0.28, rng.uniform(0.35, 0.5), cabinet_height / 2],
        [-span + 0.32, 0.55, cabinet_height / 2],
        _color(rng),
    )
    _box(
        world,
        "low_bench",
        [rng.uniform(0.45, 0.7), 0.3, 0.18],
        [-0.55, -0.85, 0.18],
        _color(rng),
        euler=[0, 0, rng.uniform(-15, 15)],
    )


def _obstacles(world, rng):
    for i in range(int(rng.integers(4, 7))):
        height = rng.uniform(0.07, 0.35)
        xy = [(i % 3 - 1) * 0.75, (i // 3) * 0.65]
        _box(
            world,
            f"stepping_stone_{i}",
            [rng.uniform(0.18, 0.28), rng.uniform(0.17, 0.25), height / 2],
            [*xy, height / 2],
            _color(rng),
            euler=[0, 0, rng.uniform(-25, 25)],
        )
    angle = rng.uniform(10, 30)
    length = rng.uniform(0.45, 0.7)
    ramp_z = length * np.sin(np.deg2rad(angle)) + 0.055 * np.cos(np.deg2rad(angle))
    _box(
        world,
        "ramp",
        [length, 0.3, 0.055],
        [0.5, -0.95, ramp_z],
        _color(rng),
        euler=[0, -angle, 0],
    )
    beam_height = rng.uniform(0.20, 0.48)
    _box(
        world,
        "balance_beam",
        [0.12, 0.65, 0.07],
        [-1.2, -0.4, beam_height],
        _color(rng),
    )
    for i, y in enumerate((-0.9, 0.1)):
        _box(
            world,
            f"beam_support_{i}",
            [0.18, 0.12, (beam_height - 0.07) / 2],
            [-1.2, y, (beam_height - 0.07) / 2],
            _color(rng),
        )


def _articulated(world, rng):
    door_width, door_height = rng.uniform(0.65, 0.9), rng.uniform(1.2, 1.7)
    _box(
        world,
        "door_post",
        [0.06, 0.08, (door_height + 0.1) / 2],
        [-1.15, 0.25, (door_height + 0.1) / 2],
        _color(rng),
    )
    door = _body(world, "door", [-1.08, 0.25, 0.06], rng.uniform(-40, 35))
    ET.SubElement(
        door,
        "joint",
        name="door_hinge",
        type="hinge",
        axis="0 0 1",
        range="-90 90",
        damping="1",
    )
    _box(
        door,
        "door_leaf",
        [door_width / 2, 0.025, door_height / 2],
        [door_width / 2, 0, door_height / 2],
        _color(rng),
    )
    _geom(
        door,
        "door_handle",
        "sphere",
        [0.045],
        [door_width * 0.85, -0.07, door_height * 0.5],
        _color(rng),
    )

    pivot_height = rng.uniform(1.4, 1.9)
    _box(
        world,
        "pendulum_post",
        [0.055, 0.055, pivot_height / 2],
        [1.1, 0.85, pivot_height / 2],
        _color(rng),
    )
    _box(
        world,
        "pendulum_arm",
        [0.055, 0.28, 0.055],
        [1.1, 0.6, pivot_height],
        _color(rng),
    )
    pendulum = ET.SubElement(
        world,
        "body",
        name="pendulum",
        pos=_numbers([1.1, 0.33, pivot_height]),
        euler=_numbers([rng.uniform(-30, 30), 0, 0]),
    )
    ET.SubElement(
        pendulum,
        "joint",
        name="pendulum_hinge",
        type="hinge",
        axis="1 0 0",
        range="-70 70",
        damping="0.2",
    )
    length = rng.uniform(0.45, 0.75)
    _geom(
        pendulum,
        "pendulum_rod",
        "capsule",
        [0.025, length / 2],
        [0, 0, -length / 2],
        _color(rng),
    )
    _geom(
        pendulum,
        "pendulum_bob",
        "sphere",
        [rng.uniform(0.09, 0.14)],
        [0, 0, -length],
        _color(rng),
    )

    cabinet = _body(world, "drawer_cabinet", [0, -0.9, 0])
    color = _color(rng)
    for i, x in enumerate((-0.38, 0.38)):
        _box(cabinet, f"drawer_side_{i}", [0.035, 0.35, 0.35], [x, 0, 0.35], color)
    _box(cabinet, "drawer_top", [0.415, 0.35, 0.035], [0, 0, 0.735], color)
    drawer = _body(cabinet, "drawer", [0, -rng.uniform(0.05, 0.25), 0.4])
    ET.SubElement(
        drawer,
        "joint",
        name="drawer_slide",
        type="slide",
        axis="0 -1 0",
        range="0 0.35",
        damping="2",
    )
    _box(drawer, "drawer_bottom", [0.32, 0.30, 0.025], [0, 0, 0], _color(rng))
    _box(drawer, "drawer_front", [0.35, 0.035, 0.13], [0, -0.3, 0.105], color)


def _stack(world, rng):
    for tower in range(int(rng.integers(2, 4))):
        x, y = (tower - 1) * 0.9, rng.uniform(-0.2, 0.3)
        z = 0.005
        footprint = rng.uniform(0.22, 0.32)
        for level in range(int(rng.integers(3, 6))):
            half_size = [
                footprint,
                footprint * rng.uniform(0.8, 1.1),
                rng.uniform(0.09, 0.17),
            ]
            z += half_size[2]
            block = _body(
                world, f"stack_{tower}_{level}", [x, y, z], rng.uniform(-8, 8)
            )
            ET.SubElement(block, "freejoint", name=f"stack_joint_{tower}_{level}")
            _box(
                block, f"stack_block_{tower}_{level}", half_size, [0, 0, 0], _color(rng)
            )
            z += half_size[2] + 0.002
            footprint *= rng.uniform(0.85, 0.96)


_GENERATORS = dict(
    zip(
        FAMILIES,
        (
            _primitives,
            _stairs,
            _tabletop,
            _shelves,
            _room,
            _obstacles,
            _articulated,
            _stack,
        ),
    )
)


def generate_scene(family: str, seed: int) -> str:
    """Return deterministic MJCF; cameras are added by the rendering pipeline."""
    rng = np.random.default_rng(seed)
    root = ET.Element("mujoco", model=f"{family}_{seed}")
    ET.SubElement(root, "compiler", angle="degree")
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 -9.81")
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", friction="0.8 0.01 0.001", density="500", condim="3")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", ambient="0.3 0.3 0.3", diffuse="0.55 0.55 0.55")
    ET.SubElement(visual, "rgba", haze="0.9 0.92 0.95 1")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "light",
        pos="-3 -4 6",
        dir="0.4 0.5 -1",
        directional="true",
        diffuse="0.7 0.7 0.7",
    )
    ET.SubElement(
        world,
        "light",
        pos="3 2 4",
        dir="-0.5 -0.3 -1",
        diffuse="0.3 0.3 0.3",
        castshadow="false",
    )
    _geom(world, "floor", "plane", [4, 4, 0.1], [0, 0, 0], [0.68, 0.70, 0.72, 1])
    _GENERATORS[family](world, rng)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"
