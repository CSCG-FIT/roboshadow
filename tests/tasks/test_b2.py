"""B2 screw furniture: thread geometry, part fit, level ladder and scoring."""

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from sim_exam.core.assets import geometry_mesh
from sim_exam.core.reward import RewardEvaluator
from sim_exam.core.state import initial_state
from sim_exam.paths import asset_path
from sim_exam.tasks import config
from sim_exam.tasks.b2 import CONFIG, parts
from sim_exam.tasks.b2.scoring import bracket_error, engagement
from tests.scene_cache import generate_scene

LAYOUT = config.level_layout(CONFIG, 3)
THREAD = LAYOUT["thread"]


def body(scene, name):
    return next(b for b in scene.bodies if b["id"] == name)


def furniture(scene):
    return {b["id"] for b in scene.bodies if "furniture" in b["tags"]}


@pytest.mark.parametrize("level", [1, 2])
def test_rack_translation_preserves_geometry_and_published_appearance(level):
    baseline = generate_scene("B2", level, 0)
    rails = {
        key: asset
        for key, asset in baseline.assets.items()
        if key.startswith("b2_rail_")
    }
    assert rails
    for seed in range(16):
        scene = generate_scene("B2", level, seed)
        for key, original in rails.items():
            asset = scene.assets[key]
            assert asset["collision"] == original["collision"]
            assert asset["visual"] == original["visual"]
            assert asset["appearance_sha256"]
            assert asset_path(asset["visual"][0]["path"]).is_file()


def thread_part(kind, **extra):
    return {
        "shape": "thread",
        "kind": kind,
        "pitch": THREAD["pitch_m"],
        "starts": THREAD["starts"],
        "depth": THREAD["depth_m"],
        "lead_in": THREAD["lead_in_m"],
        **extra,
    }


def radii(mesh, z):
    """Radius of the helix surface at the mesh row nearest height ``z``."""
    v = mesh.vertices
    r = np.hypot(v[:, 0], v[:, 1])
    row = np.abs(v[:, 2] - v[np.argmin(np.abs(v[:, 2] - z)), 2]) < 1e-9
    return r[row & (r > 1e-6)]


# -- thread geometry -----------------------------------------------------------


@pytest.mark.parametrize("kind", ["external", "internal"])
def test_thread_is_a_closed_solid(kind):
    extra = {"outer_radius": 0.013} if kind == "internal" else {}
    mesh = geometry_mesh(thread_part(kind, major_radius=0.006, length=0.012, **extra))
    assert mesh.is_watertight and mesh.is_winding_consistent
    assert mesh.volume > 0


def test_thread_is_right_handed_and_advances_one_lead_per_turn():
    mesh = geometry_mesh(
        thread_part("external", major_radius=0.006, length=0.03, lead_in=1e-6)
    )
    v = mesh.vertices
    r = np.hypot(v[:, 0], v[:, 1])
    crest = v[(r > 0.006 - 1e-6) & (np.abs(v[:, 2]) < 0.008)]
    # Every crest point lies on a helix whose height rises with the angle
    # about +z (right-handed) by starts * pitch per turn.
    angle = np.arctan2(crest[:, 1], crest[:, 0])
    phase = crest[:, 2] / THREAD["pitch_m"] - THREAD["starts"] * angle / (2 * np.pi)
    assert np.abs(phase % 1 - 0.5).max() <= 0.25 / 2 + 1e-6


def test_stud_cannot_be_pushed_in_without_turning():
    clearance = LAYOUT["thread_clearance_m"]
    stud = geometry_mesh(
        thread_part(
            "external",
            major_radius=THREAD["major_radius_m"],
            length=THREAD["stud_length_m"],
            pilot=THREAD["pilot_m"],
        )
    )
    socket = geometry_mesh(
        thread_part(
            "internal",
            major_radius=THREAD["major_radius_m"] + clearance,
            length=THREAD["socket_depth_m"],
            outer_radius=THREAD["socket_outer_radius_m"],
        )
    )
    # The pilot is the stud's bare core; it passes the socket's crests.
    pilot = radii(stud, -THREAD["stud_length_m"] / 2 + THREAD["pilot_m"] / 2)
    crest_bore = radii(socket, 0.0).min()
    assert pilot.max() < crest_bore
    # The stud's crests are wider than that bore, and narrower than its roots.
    assert radii(stud, THREAD["stud_length_m"] / 2 - 0.001).max() > crest_bore + 0.0005
    assert THREAD["major_radius_m"] < radii(socket, 0.0).max()
    # The stud is shorter than the socket: the shoulder seats, not the tip.
    assert THREAD["stud_length_m"] < THREAD["socket_depth_m"]


def test_thread_holds_by_friction():
    """The lead angle is below the friction angle, so a tight screw stays tight."""
    lead = THREAD["pitch_m"] * THREAD["starts"]
    mean_radius = THREAD["major_radius_m"] - THREAD["depth_m"] / 2
    assert lead / (2 * np.pi * mean_radius) < THREAD["friction"]


# -- parts ---------------------------------------------------------------------


def test_plate_boxes_tile_the_plate_around_the_cutouts():
    cutouts = [(0.01, 0.02, 0.02), (-0.03, -0.01, 0.02), (0.01, -0.03, 0.01)]
    boxes = parts.plate_boxes([0.12, 0.1, 0.01], cutouts)
    area = sum(b["size"][0] * b["size"][1] for b in boxes)
    assert area == pytest.approx(0.12 * 0.1 - sum(s * s for _, _, s in cutouts))
    for box in boxes:
        low = np.subtract(box["position"][:2], np.divide(box["size"][:2], 2))
        high = np.add(box["position"][:2], np.divide(box["size"][:2], 2))
        for x, y, side in cutouts:
            overlap = np.minimum(high, [x + side / 2, y + side / 2]) - np.maximum(
                low, [x - side / 2, y - side / 2]
            )
            assert np.any(overlap <= 1e-9)


def test_seat_sockets_leave_room_to_turn_a_screw():
    """Jaws closed on a 22 mm screw sweep a 23.4 mm circle around its axis."""
    positions = np.array(list(parts.sockets(LAYOUT).values()))
    sweep = np.hypot(0.0235 / 2 + 0.007, 0.014)
    corner = np.hypot(0.011, 0.011)
    for i, a in enumerate(positions):
        for b in positions[i + 1 :]:
            assert np.linalg.norm(a - b) - corner > sweep


@pytest.mark.parametrize("name", ["backrest", "armrest_left", "armrest_right"])
def test_installed_bracket_touches_the_seat_only_from_outside(name):
    scene = generate_scene("B2", 3, 0)
    seat = body(scene, "seat")
    size = np.array(LAYOUT["seat"]["size_m"])
    pose = scene.metadata["bracket_poses"][name]
    asset = scene.assets[body(scene, name)["asset_id"]]
    rotation = Rotation.from_quat(pose["quaternion"])
    for part in asset["collision"]:
        v = rotation.apply(geometry_mesh(part).vertices) + pose["position"]
        low, high = v.min(axis=0), v.max(axis=0)
        # Only the new locating pins enter the seat; they must fit their
        # paired bores. Every other part remains outside the seat envelope.
        inside = np.minimum(high, size / 2) - np.maximum(low, -size / 2)
        if np.all(inside > 1e-9):
            pins = asset.get("locating_pins")
            assert pins is not None, part
            local = geometry_mesh(part).vertices
            assert local[:, 2].min() >= -1e-9
            assert local[:, 2].max() <= pins["length_m"] + 1e-9
            assert any(
                np.linalg.norm(
                    local[:, :2] - [0, sign * pins["spacing_m"] / 2], axis=1
                ).max()
                <= pins["radius_m"] + 1e-9
                for sign in (-1, 1)
            ), part
    # The bolt hole is over the bracket's socket.
    socket = scene.assets[seat["asset_id"]]["sockets"][name]
    assert pose["position"] == pytest.approx(socket)


def test_brackets_hang_no_lower_than_the_platform():
    support = LAYOUT["support"]["height_m"]
    for kind in ("backrest", "armrest"):
        asset = parts.bracket_asset(LAYOUT, kind, "test")
        assert asset["hang_m"] - LAYOUT["seat"]["size_m"][2] < support


# -- scenes --------------------------------------------------------------------


def test_each_level_adds_parts_to_the_one_before():
    stool, chair, armchair = (furniture(generate_scene("B2", n, 0)) for n in (1, 2, 3))
    assert stool < chair < armchair
    assert chair - stool == {"backrest", "bolt_backrest"}
    assert len(armchair - chair) == 4
    joints = [len(generate_scene("B2", n, 0).goal["joints"]) for n in (1, 2, 3)]
    assert joints == [4, 5, 7]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_waiting_parts_do_not_overlap(level):
    scene = generate_scene("B2", level, 0)
    boxes = {}
    for b in scene.bodies:
        if "furniture" not in b["tags"] and "fixture" not in b["tags"]:
            continue
        rotation = Rotation.from_quat(b["quaternion"])
        boxes[b["id"]] = []
        for part in scene.assets[b["asset_id"]]["collision"]:
            v = rotation.apply(geometry_mesh(part).vertices) + b["position"]
            boxes[b["id"]].append((v.min(axis=0), v.max(axis=0), ConvexHull(v)))
    static = {b["id"] for b in scene.bodies if b["static"]}
    names = list(boxes)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if a in static and b in static:
                continue
            for low_a, high_a, hull_a in boxes[a]:
                for low_b, high_b, hull_b in boxes[b]:
                    overlap = np.minimum(high_a, high_b) - np.maximum(low_a, low_b)
                    # Parts rest on fixtures and hang beside them. Diagonal
                    # parts have loose boxes; their hulls decide.
                    assert np.any(overlap <= 1e-6) or not hulls_intersect(
                        hull_a, hull_b
                    ), (a, b, overlap)


def hulls_intersect(a, b, margin=0.0005):
    """Two convex hulls share a point at least ``margin`` inside both."""
    from scipy.optimize import linprog

    planes = np.vstack([a.equations, b.equations])
    result = linprog(
        np.zeros(3),
        A_ub=planes[:, :3],
        b_ub=-planes[:, 3] - margin,
        bounds=[(None, None)] * 3,
        method="highs",
    )
    return result.status == 0


# -- scoring -------------------------------------------------------------------


def seated_state(scene, socket, screw, gap):
    state = initial_state(scene)
    seat = state["bodies"]["seat"]
    asset = scene.assets[seat["asset_id"]]
    rotation = Rotation.from_quat(seat["quaternion"])
    standoff = scene.assets[state["bodies"][screw]["asset_id"]]["standoff_m"]
    mouth = rotation.apply(asset["sockets"][socket]) + seat["position"]
    state["bodies"][screw]["position"] = (mouth + [0, 0, standoff + gap]).tolist()
    state["bodies"][screw]["quaternion"] = [0, 0, 0, 1]
    state["grippers"] = {}
    return state


def settle(ev, state, seconds=1.0):
    for t in np.arange(0, seconds + 0.05, 0.1):
        state["time"] = float(t)
        ev.observe(state)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_finished_assembly_is_released_on_a_static_support(level):
    scene = generate_scene("B2", level, 0, variant=0)
    assert all(b["static"] for b in scene.bodies if "fixture" in b["tags"])
    assert {c["predicate"] for c in scene.goal["success_conditions"]} == {"assembled"}
    state = initial_state(scene)
    for target in scene.goal["targets"]:
        state["bodies"][target["body"]].update(
            position=target["position"], quaternion=target["quaternion"]
        )
    # This is a scoring fixture, not an executed assembly. The seat remains
    # upside down; completing and releasing every connection is sufficient.
    seat_axis = Rotation.from_quat(state["bodies"]["seat"]["quaternion"]).apply(
        [0, 0, 1]
    )
    assert seat_axis[2] < -0.99
    ev = RewardEvaluator(scene)
    settle(ev, state)
    assert ev.report()["SR"] == 1


def test_a_screw_resting_in_the_bore_is_not_threaded():
    scene = generate_scene("B2", 1, 0, variant=0)
    ev = RewardEvaluator(scene)
    socket, tag = scene.goal["joints"][0]
    screw = next(b["id"] for b in scene.bodies if tag in b["tags"])
    resting = THREAD["stud_length_m"] - THREAD["pilot_m"] - THREAD["lead_in_m"]
    check = next(c for c in scene.goal["checkpoints"] if c["id"] == f"thread_{socket}")
    state = seated_state(scene, socket, screw, resting)
    assert engagement(scene, state, screw, socket)["gap_m"] == pytest.approx(resting)
    assert not ev.predicate(check, state)
    lead = THREAD["pitch_m"] * THREAD["starts"]
    assert ev.predicate(check, seated_state(scene, socket, screw, resting - lead))


def test_tight_needs_the_right_colour_seated_and_released():
    scene = generate_scene("B2", 1, 0, variant=0)
    socket, tag = scene.goal["joints"][0]
    check = next(c for c in scene.goal["checkpoints"] if c["id"] == f"tight_{socket}")
    right = next(b["id"] for b in scene.bodies if tag in b["tags"])
    wrong = next(
        b["id"] for b in scene.bodies if "leg" in b["tags"] and tag not in b["tags"]
    )
    for screw, gap, expected in (
        (right, 0.0002, True),
        (right, 0.002, False),
        (wrong, 0.0002, False),
    ):
        ev = RewardEvaluator(scene)
        state = seated_state(scene, socket, screw, gap)
        settle(ev, state)
        assert bool(ev.predicate(check, state)) is expected, (screw, gap)


def test_bracket_is_placed_only_at_its_edge():
    scene = generate_scene("B2", 2, 0, variant=0)
    ev = RewardEvaluator(scene)
    state = initial_state(scene)
    check = next(c for c in scene.goal["checkpoints"] if c["id"] == "place_backrest")
    assert not ev.predicate(check, state)
    target = next(t for t in scene.goal["targets"] if t["body"] == "backrest")
    state["bodies"]["backrest"]["position"] = target["position"]
    state["bodies"]["backrest"]["quaternion"] = target["quaternion"]
    assert bracket_error(scene, state, "backrest") == pytest.approx((0, 0), abs=1e-6)
    assert ev.predicate(check, state)
    state["bodies"]["backrest"]["position"] = np.add(
        target["position"], [0.004, 0, 0]
    ).tolist()
    assert not ev.predicate(check, state)


# -- physics -------------------------------------------------------------------


@pytest.mark.gpu
def test_stud_rests_on_the_thread_instead_of_dropping_in():
    """No robot: a leg stood in a socket stays up on the thread's first turn."""
    from sim_exam.core.physics import PhysicsEnvironment

    scene = generate_scene("B2", 1, 0, variant=0)
    socket = scene.goal["joints"][0][0]
    leg = next(b for b in scene.bodies if "leg" in b["tags"])
    seat = body(scene, "seat")
    mouth = (
        Rotation.from_quat(seat["quaternion"]).apply(
            scene.assets[seat["asset_id"]]["sockets"][socket]
        )
        + seat["position"]
    )
    leg["position"] = (mouth + [0, 0, THREAD["stud_length_m"] - 0.003]).tolist()
    leg["quaternion"] = [0, 0, 0, 1]
    with PhysicsEnvironment(scene, device="cuda:0", robots=False) as env:
        state = env.step(1.5)
    resting = engagement(scene, state, leg["id"], socket)
    free = THREAD["stud_length_m"] - THREAD["pilot_m"]
    assert free - 0.0015 < resting["gap_m"] < free + 0.0005
    assert resting["radial_m"] < 0.0005
    assert resting["tilt_rad"] < 0.05


def test_installed_brackets_do_not_overlap_each_other():
    scene = generate_scene("B2", 3, 0)
    boxes = {}
    for name, pose in scene.metadata["bracket_poses"].items():
        rotation = Rotation.from_quat(pose["quaternion"])
        boxes[name] = []
        for part in scene.assets[body(scene, name)["asset_id"]]["collision"]:
            v = rotation.apply(geometry_mesh(part).vertices) + pose["position"]
            boxes[name].append((v.min(axis=0), v.max(axis=0)))
    names = list(boxes)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for low_a, high_a in boxes[a]:
                for low_b, high_b in boxes[b]:
                    overlap = np.minimum(high_a, high_b) - np.maximum(low_a, low_b)
                    assert np.any(overlap <= -0.0005), (a, b, overlap)


def test_furniture_proportions_and_material_match_the_stated_scale():
    design = LAYOUT["design"]
    expected = np.asarray(design["source_dimensions_m"]) * design["scale"]
    assert LAYOUT["seat"]["size_m"][:2] == pytest.approx(expected[:2])
    assert LAYOUT["leg"]["length_m"] + LAYOUT["seat"]["size_m"][2] == pytest.approx(
        expected[2]
    )
    scene = generate_scene("B2", 3, 0)
    for b in scene.bodies:
        if "furniture" not in b["tags"]:
            continue
        asset = scene.assets[b["asset_id"]]
        assert "texture" not in asset  # No wooden texture on moulded polymer.
        for part in asset["collision"]:
            mesh = geometry_mesh(part)
            assert mesh.is_watertight and mesh.volume > 0, b["id"]
    seat = scene.assets[body(scene, "seat")["asset_id"]]
    full_mass = np.prod(LAYOUT["seat"]["size_m"]) * design["density_kg_m3"]
    assert (
        seat["mass"] < full_mass * 0.65
    )  # The underside is a shell, not a filled block.


def test_armrest_needs_both_pins_seated_before_it_counts_as_placed():
    scene = generate_scene("B2", 3, 0, variant=0)
    state = initial_state(scene)
    ev = RewardEvaluator(scene)
    target = next(t for t in scene.goal["targets"] if t["body"] == "armrest_left")
    actual = state["bodies"]["armrest_left"]
    actual["position"] = target["position"]
    actual["quaternion"] = target["quaternion"]
    check = next(
        c for c in scene.goal["checkpoints"] if c["id"] == "place_armrest_left"
    )
    assert ev.predicate(check, state)
    actual["position"] = np.add(target["position"], [0.0008, 0, 0]).tolist()
    assert not ev.predicate(check, state)  # Would pass the old 2 mm bracket tolerance.
    actual["position"] = target["position"]
    actual["quaternion"] = (
        (Rotation.from_rotvec([0, 0, 0.025]) * Rotation.from_quat(target["quaternion"]))
        .as_quat()
        .tolist()
    )
    assert not ev.predicate(check, state)
    actual["quaternion"] = target["quaternion"]
    actual["position"] = np.add(target["position"], [0, 0, 0.001]).tolist()
    assert not ev.predicate(
        check, state
    )  # Aligned but resting above the bore is not seated.


@pytest.mark.gpu
@pytest.mark.parametrize("offset", [0.0, 0.0018])
def test_armrest_locating_pins_physically_enter_only_aligned_bores(offset):
    """1.8 mm off is more than the pins' 1.5 mm lead-in can self-centre."""
    from sim_exam.core.physics import PhysicsEnvironment
    from sim_exam.tasks.b2.scoring import PIN_PLAY_M, pin_errors

    scene = generate_scene("B2", 3, 0, variant=0)
    target = next(t for t in scene.goal["targets"] if t["body"] == "armrest_left")
    armrest = body(scene, "armrest_left")
    armrest["position"] = np.add(target["position"], [offset, 0, 0.0008]).tolist()
    armrest["quaternion"] = target["quaternion"]
    with PhysicsEnvironment(scene, device="cuda:0", robots=False) as env:
        state = env.step(1.0)
    radial, axial = pin_errors(scene, state, "armrest_left")
    pins = scene.assets[armrest["asset_id"]]["locating_pins"]
    if offset == 0:
        assert radial < pins["radial_clearance_m"] + PIN_PLAY_M
        assert axial < pins["seating_tolerance_m"]
    else:
        # A misaligned flange cannot pass through the seat. It may self-centre
        # on its chamfers; if it seats, both actual pins must be in their bores.
        assert (
            axial > pins["seating_tolerance_m"]
            or radial < pins["radial_clearance_m"] + PIN_PLAY_M
        )


def test_socket_axis_has_the_declared_depth_before_any_solid_floor():
    """A thicker seat skin must not silently turn a shoulder fit into bottoming out."""
    from scipy.spatial import ConvexHull

    scene = generate_scene("B2", 3, 0, variant=0)
    seat = scene.assets[body(scene, "seat")["asset_id"]]
    for mouth in seat["sockets"].values():
        hits = []
        for part in seat["collision"]:
            if part["shape"] in {"thread", "annulus"}:
                continue  # Their authored circular bores leave the centre axis empty.
            mesh = geometry_mesh(part)
            planes = ConvexHull(mesh.vertices).equations
            low, high = 0.0, float("inf")
            possible = True
            for normal_x, normal_y, normal_z, offset in planes:
                signed = np.dot([normal_x, normal_y, normal_z], mouth) + offset
                if abs(normal_z) < 1e-10:
                    if signed > 1e-10:
                        possible = False
                        break
                elif normal_z > 0:
                    high = min(high, -signed / normal_z)
                else:
                    low = max(low, -signed / normal_z)
            if possible and low <= high:
                hits.append(low)
        assert min(hits) >= THREAD["socket_depth_m"] - 1e-9
