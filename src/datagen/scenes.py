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
    "dining",
    "living_room",
    "bedroom",
    "office",
    "kitchen",
    "workbench",
    "storage",
    "display",
    "containers",
    "ramps",
    "railings",
    "columns",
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


def _chair(parent, name, center, height, rgba, yaw=0):
    chair = _table(parent, name, center, [0.24, 0.24], height, rgba, yaw)
    _box(chair, f"{name}_back", [0.24, 0.035, 0.27], [0, 0.275, height + 0.225], rgba)
    return chair


def _cabinet(parent, name, center, half_size, height, rgba):
    cabinet = _body(parent, name, center)
    _box(cabinet, f"{name}_case", [*half_size, height / 2], [0, 0, height / 2], rgba)
    return cabinet


def _lamp(parent, name, xy, base_z, height, rng):
    lamp = _body(parent, name, [*xy, base_z])
    color = _color(rng)
    _geom(lamp, f"{name}_foot", "cylinder", [0.085, 0.015], [0, 0, 0.015], color)
    stem_height = height - 0.15
    _geom(
        lamp, f"{name}_stem", "cylinder", [0.018, stem_height / 2],
        [0, 0, 0.03 + stem_height / 2], color,
    )
    _geom(lamp, f"{name}_shade", "ellipsoid", [0.13, 0.13, 0.06], [0, 0, height - 0.06], color)
    return lamp


def _dining(world, rng):
    half_size = rng.uniform([0.78, 0.40], [0.95, 0.50])
    height = rng.uniform(0.72, 0.80)
    table = _table(world, "dining_table", [0, 0, 0], half_size, height, _color(rng))
    for side in (-1, 1):
        for index, x in enumerate((-half_size[0] * 0.55, half_size[0] * 0.55)):
            _chair(
                world, f"dining_chair_{side}_{index}", [x, side * (half_size[1] + 0.50), 0],
                rng.uniform(0.40, 0.46), _color(rng), 0 if side > 0 else 180,
            )
            plate = _body(table, f"dining_plate_{side}_{index}", [x, side * half_size[1] * 0.48, height + 0.045])
            _geom(plate, f"dining_plate_geom_{side}_{index}", "cylinder", [0.14, 0.012], [0, 0, 0.012], _color(rng))
    _bottle(table, "dining_bottle", [0, 0], height + 0.045, rng.uniform(0.07, 0.10), rng)


def _living_room(world, rng):
    sofa = _body(world, "sofa", [0, 0.95, 0])
    half_width = rng.uniform(0.90, 1.08)
    color = _color(rng)
    _box(sofa, "sofa_seat", [half_width, 0.36, 0.17], [0, 0, 0.17], color)
    _box(sofa, "sofa_back", [half_width, 0.07, 0.32], [0, 0.43, 0.32], color)
    for side in (-1, 1):
        _box(sofa, f"sofa_arm_{side}", [0.07, 0.36, 0.23], [side * (half_width + 0.07), 0, 0.23], color)
    height = rng.uniform(0.34, 0.43)
    table = _table(world, "coffee_table", [0, -0.35, 0], [0.65, 0.36], height, _color(rng))
    _bottle(table, "coffee_bottle", [-0.28, 0], height + 0.045, 0.075, rng)
    _object(table, "coffee_book", "box", [0.28, 0], height + 0.045, 0.10, rng)
    _chair(world, "living_chair", [1.60, -0.20, 0], rng.uniform(0.38, 0.46), _color(rng), 90)
    _cabinet(world, "living_console", [-1.65, -0.1, 0], [0.25, 0.55], rng.uniform(0.45, 0.60), _color(rng))


def _bedroom(world, rng):
    half_width, half_depth = rng.uniform(0.65, 0.80), rng.uniform(0.95, 1.10)
    bed = _body(world, "bed", [0, 0.20, 0])
    color = _color(rng)
    base_height, mattress_half = 0.13, rng.uniform(0.12, 0.16)
    _box(bed, "bed_base", [half_width, half_depth, base_height / 2], [0, 0, base_height / 2], color)
    _box(bed, "bed_mattress", [half_width, half_depth, mattress_half], [0, 0, base_height + mattress_half], _color(rng))
    head_height = rng.uniform(0.75, 0.95)
    _box(bed, "bed_headboard", [half_width, 0.045, head_height / 2], [0, half_depth + 0.045, head_height / 2], color)
    surface = base_height + 2 * mattress_half
    for side in (-1, 1):
        pillow = _body(bed, f"bed_pillow_{side}", [side * half_width * 0.5, half_depth * 0.55, surface])
        _geom(pillow, f"bed_pillow_geom_{side}", "ellipsoid", [0.24, 0.16, 0.07], [0, 0, 0.07], _color(rng))
        stand_height = rng.uniform(0.43, 0.50)
        stand = _cabinet(world, f"nightstand_{side}", [side * (half_width + 0.38), 0.65, 0], [0.25, 0.28], stand_height, _color(rng))
        _lamp(stand, f"bedside_lamp_{side}", [0, 0], stand_height, rng.uniform(0.32, 0.40), rng)
    blanket = _body(bed, "bed_blanket", [0, -half_depth * 0.35, surface])
    _box(blanket, "bed_blanket_geom", [half_width * 0.95, half_depth * 0.32, 0.025], [0, 0, 0.025], _color(rng))


def _office(world, rng):
    height = rng.uniform(0.72, 0.80)
    desk = _table(world, "office_desk", [0, 0.40, 0], rng.uniform([0.80, 0.35], [0.95, 0.42]), height, _color(rng))
    monitor = _body(desk, "office_monitor", [0, 0.12, height + 0.045])
    color = _color(rng)
    _box(monitor, "monitor_foot", [0.16, 0.10, 0.015], [0, 0, 0.015], color)
    _box(monitor, "monitor_stand", [0.025, 0.025, 0.12], [0, 0, 0.15], color)
    _box(monitor, "monitor_panel", [0.30, 0.035, 0.20], [0, 0, 0.47], color)
    keyboard = _body(desk, "office_keyboard", [0, -0.18, height + 0.045])
    _box(keyboard, "keyboard_geom", [0.25, 0.09, 0.012], [0, 0, 0.012], _color(rng))
    _bottle(desk, "office_bottle", [0.58, 0.05], height + 0.045, 0.075, rng)
    _chair(world, "office_chair", [0, -0.72, 0], rng.uniform(0.40, 0.46), _color(rng), 180)
    cabinet_height = rng.uniform(0.72, 0.90)
    cabinet = _cabinet(world, "office_files", [-1.40, 0.40, 0], [0.27, 0.38], cabinet_height, _color(rng))
    _object(cabinet, "office_file_box", "box", [0, 0], cabinet_height, 0.11, rng)


def _kitchen(world, rng):
    height = rng.uniform(0.85, 0.95)
    counter = _cabinet(world, "kitchen_counter", [0, 0.85, 0], [1.10, 0.30], height, _color(rng))
    for ix, x in enumerate((-0.27, 0.27)):
        for iy, y in enumerate((-0.13, 0.13)):
            burner = _body(counter, f"kitchen_burner_{ix}_{iy}", [x, y, height])
            _geom(burner, f"burner_geom_{ix}_{iy}", "cylinder", [0.105, 0.012], [0, 0, 0.012], _color(rng))
            if ix == iy == 0:
                pot = _body(burner, "kitchen_pot", [0, 0, 0.024])
                _geom(pot, "kitchen_pot_body", "cylinder", [0.09, 0.075], [0, 0, 0.075], _color(rng))
                _geom(pot, "kitchen_pot_knob", "sphere", [0.02], [0, 0, 0.17], _color(rng))
    side = _cabinet(world, "kitchen_side_counter", [-0.80, 0, 0], [0.30, 0.55], height, _color(rng))
    board = _body(side, "kitchen_board", [0, 0, height])
    _box(board, "kitchen_board_geom", [0.24, 0.18, 0.018], [0, 0, 0.018], _color(rng))
    loaf = _body(board, "kitchen_loaf", [0, 0, 0.036])
    _geom(loaf, "kitchen_loaf_geom", "ellipsoid", [0.12, 0.07, 0.06], [0, 0, 0.06], _color(rng))
    _bottle(counter, "kitchen_bottle", [0.78, 0], height, rng.uniform(0.08, 0.11), rng)
    _cabinet(world, "refrigerator", [1.65, 0.45, 0], [0.30, 0.40], rng.uniform(1.55, 1.85), _color(rng))


def _workbench(world, rng):
    height = rng.uniform(0.76, 0.88)
    bench = _table(world, "workbench", [0, 0, 0], [1.08, rng.uniform(0.45, 0.55)], height, _color(rng))
    for index, x in enumerate((-0.65, 0, 0.65)):
        tool = _body(bench, f"bench_tool_{index}", [x, 0, height + 0.045], rng.uniform(-10, 10))
        color = _color(rng)
        _box(tool, f"tool_head_{index}", [0.10, 0.09, 0.04], [0, 0.07, 0.04], color)
        _geom(tool, f"tool_handle_{index}", "capsule", [0.025, 0.15], [0, -0.19, 0.04], color, euler=[90, 0, 0])
    rack = _body(world, "tool_rack", [0, 0.70, 0])
    rack_height = rng.uniform(1.35, 1.55)
    for side in (-1, 1):
        _box(rack, f"tool_rack_post_{side}", [0.035, 0.035, rack_height / 2], [side * 0.95, 0, rack_height / 2], _color(rng))
    _box(rack, "tool_rack_beam", [0.985, 0.035, 0.035], [0, 0, rack_height + 0.035], _color(rng))
    for index, x in enumerate((-0.55, 0, 0.55)):
        hanger = _body(rack, f"rack_hanging_tool_{index}", [x, 0, rack_height - 0.24])
        _box(hanger, f"hanging_tool_geom_{index}", [0.045, 0.06, 0.12], [0, 0, 0.12], _color(rng))


def _rack_unit(parent, name, center, height, rng):
    rack = _body(parent, name, center)
    color = _color(rng)
    for ix, x in enumerate((-0.45, 0.45)):
        for iy, y in enumerate((-0.40, 0.40)):
            _box(rack, f"{name}_post_{ix}_{iy}", [0.03, 0.03, height / 2], [x, y, height / 2], color)
    for level, z in enumerate(np.linspace(0.10, height - 0.10, 3)):
        _box(rack, f"{name}_board_{level}", [0.48, 0.43, 0.025], [0, 0, z], color)
        for index, (x, kind) in enumerate(((-0.22, "box"), (0.22, "cylinder"))):
            _object(rack, f"{name}_load_{level}_{index}", kind, [x, 0], z + 0.025, rng.uniform(0.10, 0.13), rng)
    return rack


def _storage(world, rng):
    for side in (-1, 1):
        _rack_unit(world, f"storage_rack_{side}", [side * 1.15, 0, 0], rng.uniform(1.60, 1.90), rng)
    pallet = _body(world, "storage_pallet", [0, -0.85, 0])
    color = _color(rng)
    for index, y in enumerate((-0.22, 0, 0.22)):
        _box(pallet, f"pallet_plank_{index}", [0.40, 0.09, 0.06], [0, y, 0.06], color)
    crate = _body(pallet, "pallet_crate", [0, 0, 0.12])
    crate_half_height = rng.uniform(0.16, 0.23)
    _box(crate, "pallet_crate_geom", [0.24, 0.25, crate_half_height], [0, 0, crate_half_height], _color(rng))


def _display(world, rng):
    count, radius = int(rng.integers(4, 7)), rng.uniform(1.15, 1.30)
    phase = rng.uniform(-15, 15)
    for index in range(count):
        angle = np.deg2rad(phase + index * 360 / count)
        width, height = rng.uniform(0.19, 0.25), rng.uniform(0.28, 0.70)
        stand = _body(world, f"display_stand_{index}", [radius * np.cos(angle), radius * np.sin(angle), 0])
        _geom(stand, f"display_plinth_{index}", "cylinder", [width, height / 2], [0, 0, height / 2], _color(rng))
        _object(stand, f"display_piece_{index}", rng.choice(["sphere", "capsule", "ellipsoid"]), [0, 0], height, rng.uniform(0.09, min(0.14, width / 1.4)), rng)
    center = _body(world, "display_center", [0, 0, 0])
    _geom(center, "display_center_plinth", "cylinder", [0.36, 0.18], [0, 0, 0.18], _color(rng))
    _bottle(center, "display_center_piece", [0, 0], 0.36, 0.16, rng)


def _open_bin(parent, name, center, half_size, height, rng):
    container = _body(parent, name, center)
    x, y = half_size
    color, thickness, bottom = _color(rng), 0.025, 0.04
    _box(container, f"{name}_bottom", [x, y, bottom / 2], [0, 0, bottom / 2], color)
    wall_half = (height - bottom) / 2
    for side in (-1, 1):
        _box(container, f"{name}_wall_y_{side}", [x, thickness, wall_half], [0, side * (y - thickness), bottom + wall_half], color)
        _box(container, f"{name}_wall_x_{side}", [thickness, y - 2 * thickness, wall_half], [side * (x - thickness), 0, bottom + wall_half], color)
    return container


def _containers(world, rng):
    for index, x in enumerate((-0.95, 0, 0.95)):
        box = _open_bin(world, f"open_bin_{index}", [x, 0.25, 0], rng.uniform([0.33, 0.32], [0.38, 0.38]), rng.uniform(0.35, 0.50), rng)
        for item, (offset, kind) in enumerate(((-0.14, "sphere"), (0.14, "cylinder"))):
            _object(box, f"bin_item_{index}_{item}", kind, [offset, 0], 0.04, rng.uniform(0.07, 0.10), rng)
    tray = _open_bin(world, "sorting_tray", [0, -0.70, 0], [0.65, 0.22], 0.08, rng)
    for index, x in enumerate((-0.45, -0.15, 0.15, 0.45)):
        _object(tray, f"tray_item_{index}", "cylinder", [x, 0], 0.04, 0.07, rng)


def _ramps(world, rng):
    for index, y in enumerate((-0.85, 0, 0.85)):
        angle, length = rng.uniform(10, 24), rng.uniform(0.65, 0.90)
        radians, thickness = np.deg2rad(angle), 0.045
        width = rng.uniform(0.25, 0.30)
        ramp = _body(world, f"ramp_lane_{index}", [0, y, 0])
        center_z = length * np.sin(radians) + thickness * np.cos(radians)
        _box(ramp, f"ramp_lane_surface_{index}", [length, width, thickness], [0, 0, center_z], _color(rng), euler=[0, -angle, 0])
        landing_height = 2 * center_z
        landing_x = length * np.cos(radians) - thickness * np.sin(radians) + 0.34
        _cabinet(world, f"ramp_landing_{index}", [landing_x, y, 0], [0.34, width + 0.02], landing_height, _color(rng))


def _railings(world, rng):
    length, half_width, height = rng.uniform(2.10, 2.80), rng.uniform(0.70, 0.90), rng.uniform(0.85, 1.10)
    fence = _body(world, "railing", [0, 0, 0])
    color = _color(rng)
    for ix, x in enumerate((-length / 2, 0, length / 2)):
        for iy, y in enumerate((-half_width, half_width)):
            _box(fence, f"railing_foot_{ix}_{iy}", [0.09, 0.09, 0.025], [x, y, 0.025], color)
            _geom(fence, f"railing_post_{ix}_{iy}", "cylinder", [0.035, (height - 0.05) / 2], [x, y, (height + 0.05) / 2], color)
    for level, z in enumerate((height * 0.55, height + 0.035)):
        for side in (-1, 1):
            _box(fence, f"railing_long_bar_{level}_{side}", [length / 2, 0.035, 0.035], [0, side * half_width, z], color)
        _box(fence, f"railing_end_bar_{level}", [0.035, half_width, 0.035], [length / 2, 0, z], color)


def _columns(world, rng):
    count = int(rng.integers(3, 5))
    for row, y in enumerate((-0.60, 0.60)):
        for index in range(count):
            height, radius = rng.uniform(0.80, 1.55), rng.uniform(0.075, 0.12)
            column = _body(world, f"column_{row}_{index}", [(index - (count - 1) / 2) * 0.85, y, 0])
            color = _color(rng)
            _box(column, f"column_base_{row}_{index}", [0.21, 0.21, 0.05], [0, 0, 0.05], color)
            _geom(column, f"column_shaft_{row}_{index}", "cylinder", [radius, (height - 0.20) / 2], [0, 0, height / 2], color)
            _box(column, f"column_cap_{row}_{index}", [0.18, 0.18, 0.05], [0, 0, height - 0.05], color)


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
            _dining,
            _living_room,
            _bedroom,
            _office,
            _kitchen,
            _workbench,
            _storage,
            _display,
            _containers,
            _ramps,
            _railings,
            _columns,
        ),
    )
)


def generate_scene(family: str, seed: int) -> str:
    """Return deterministic MJCF; cameras are added by the rendering pipeline."""
    if family not in _GENERATORS:
        raise ValueError(f"Unknown scene family {family!r}; choose from {', '.join(FAMILIES)}")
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
