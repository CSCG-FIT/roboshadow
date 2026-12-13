"""M1 anodised trays and chevron rubber conveyor, built from authored manifests."""

import json
from functools import lru_cache

import numpy as np

from sim_exam.core.scene import add_body, primitive_asset
from sim_exam.core.station import TABLE_TOP_Z
from sim_exam.paths import asset_root

TRAYS = "tasks/d3/tray-anodized-v1"
CONVEYOR = "tasks/d3/conveyor-rubber-v2"


@lru_cache(maxsize=None)
def _manifest(directory):
    return json.loads((asset_root() / directory / "manifest.json").read_text())


def _mesh_visual(asset, directory, info):
    path = f"{directory}/{info['file']}"
    asset["visual"] = [
        {
            "shape": "mesh",
            "path": path,
            "sha256": info["sha256"],
            "preserve_material": True,
            "preserve_vertex_normals": True,
        }
    ]
    asset["preserve_material"] = True
    return asset


def add_tray(scene, name, xy):
    """Open anodised tray whose compound contact shell shares the visual profile.

    ``name`` is both the scored region and the authored tray in the manifest.
    """
    info = _manifest(TRAYS)["trays"][name]
    for part, spec in info["parts"].items():
        asset = primitive_asset(
            part,
            spec["size_m"],
            "#a8241e" if name == "reject" else "#268048",
            collision=spec["collision"],
            bounds=spec["bounds"],
            provenance={"kind": "profile_matched_contact_shell", "catalog": TRAYS},
        )
        _mesh_visual(asset, TRAYS, spec)
        position = [
            xy[0] + spec["center"][0],
            xy[1] + spec["center"][1],
            TABLE_TOP_Z + spec["center"][2],
        ]
        add_body(scene, part, asset, position, static=True, tags=["fixture"])
    floor = TABLE_TOP_Z + info["floor_top_m"]
    scene.regions[name] = {
        "center": [*xy, floor + 0.075],
        "half_size": [*info["inner_floor_half_size_m"], 0.075],
        "floor_z": floor,
    }
    scene.metadata["tray_appearance_revision"] = _manifest(TRAYS)["revision"]


def conveyor_lift():
    """How far the table has risen since the conveyor was authored on it.

    The manifest places the belt 34 mm above the tabletop it was authored
    on; every body of the conveyor moves up with the table.
    """
    return TABLE_TOP_Z + 0.034 - _manifest(CONVEYOR)["layout"]["top_z"]


def conveyor_layout():
    layout = dict(_manifest(CONVEYOR)["layout"])
    for key in ("top_z", "slat_center_z"):
        layout[key] += conveyor_lift()
    return layout


def add_conveyor(scene, speed):
    """Kinematic slats with belt-segment visuals plus visual-only frame parts."""
    manifest = _manifest(CONVEYOR)
    layout = conveyor_layout()
    phases = manifest["segment_phases"]
    for k in range(layout["slats"]):
        asset = primitive_asset(f"belt_{k}", layout["slat_size_m"], "#6c6d65")
        _mesh_visual(asset, CONVEYOR, manifest["assets"][f"belt_segment_{k % phases}"])
        add_body(
            scene,
            f"belt_{k}",
            asset,
            [layout["start_x"] + k * layout["pitch_m"], 0, layout["slat_center_z"]],
            kinematic=True,
            tags=["belt"],
        )
    for name in [
        "conveyor_rubber",
        "conveyor_steel",
        "conveyor_frame",
        "conveyor_marks",
    ]:
        info = manifest["assets"][name]
        asset = primitive_asset(
            name, info["size_m"], "#555555", collision=[], bounds=info["bounds"]
        )
        _mesh_visual(asset, CONVEYOR, info)
        add_body(
            scene,
            name,
            asset,
            [*info["center"][:2], info["center"][2] + conveyor_lift()],
            static=True,
            tags=["fixture", "visual_only"],
        )
    scene.mechanisms.append(
        {
            "type": "conveyor",
            "speed_m_s": float(speed),
            "inspection_x": list(layout["inspection_x"]),
            "start_x": layout["start_x"],
            "pitch_m": layout["pitch_m"],
            "slats": layout["slats"],
            "length_m": layout["slats"] * layout["pitch_m"],
        }
    )
    scene.metadata["conveyor_appearance_revision"] = manifest["revision"]


STEEL = "#6f7378"


def _plates(identity, plates):
    """One static compound body of box plates, each ``(low, high)`` in station
    x/y and heights above the tabletop. Its origin is the centre of all."""
    low = np.min([a for a, _ in plates], axis=0)
    high = np.max([b for _, b in plates], axis=0)
    origin = (low + high) / 2
    parts = [
        {
            "shape": "box",
            "size": np.round(np.subtract(b, a), 6).tolist(),
            "position": np.round(np.add(a, b) / 2 - origin, 6).tolist(),
        }
        for a, b in plates
    ]
    asset = primitive_asset(identity, (high - low).round(6), STEEL)
    asset.update(
        visual=parts,
        collision=[dict(part) for part in parts],
        surface_material={"roughness": 0.35, "metallic": 0.9},
    )
    return asset, origin + [0, 0, TABLE_TOP_Z]


def add_discharge_slot(scene, spec):
    """Cut the belt's discharge slot through the table and hang a catch bin
    under it (task.yaml ``catch_bin``).

    A piece carried past the near roller falls through the slot, below the
    tabletop and out of the fingers' reach. The slot's outline comes from the
    conveyor manifest, whose ``table.glb`` draws it; the table's collision
    becomes four boxes around it. Both are plain static geometry: no code
    moves or removes what falls in.
    """
    manifest = _manifest(CONVEYOR)
    slot, info = manifest["table_slot"], manifest["assets"]["table"]
    table = next(b for b in scene.bodies if b["id"] == "table")
    asset = scene.assets[table["asset_id"]]
    centre = np.asarray(table["position"])
    if not np.allclose(centre, info["center"], atol=1e-6) or not np.allclose(
        asset["size"], info["size_m"], atol=1e-6
    ):
        raise ValueError("The slotted table mesh was cut for another table")
    (x0, x1), w = slot["x_m"], slot["half_width_m"]
    low = centre - np.divide(asset["size"], 2)
    high = centre + np.divide(asset["size"], 2)
    pieces = [
        ([low[0], low[1]], [x0, high[1]]),
        ([x1, low[1]], [high[0], high[1]]),
        ([x0, w], [x1, high[1]]),
        ([x0, low[1]], [x1, -w]),
    ]
    asset["collision"] = [
        {
            "shape": "box",
            "size": np.round([b[0] - a[0], b[1] - a[1], asset["size"][2]], 6).tolist(),
            "position": np.round(
                [(a[0] + b[0]) / 2 - centre[0], (a[1] + b[1]) / 2 - centre[1], 0], 6
            ).tolist(),
        }
        for a, b in pieces
    ]
    asset["visual"] = [
        {
            "shape": "mesh",
            "path": f"{CONVEYOR}/{info['file']}",
            "preserve_material": True,
            "mesh_sha256": info["sha256"],
        }
    ]
    under, floor, t = -asset["size"][2], -spec["depth_m"], spec["wall_m"]
    plates = [([x0 - t, -w - t, floor - t], [x1 + t, w + t, floor])]
    for s in (1, -1):
        plates.append(([x0 - t, s * w, floor], [x1 + t, s * (w + t), under]))
    plates += [
        ([x0 - t, -w, floor], [x0, w, under]),
        ([x1, -w, floor], [x1 + t, w, under]),
    ]
    plates = [(np.minimum(a, b).tolist(), np.maximum(a, b).tolist()) for a, b in plates]
    bin_, origin = _plates("catch_bin", plates)
    add_body(scene, "catch_bin", bin_, origin, static=True, tags=["fixture"])
    # Below the drop height, but caught: a discharged piece is not a drop.
    scene.regions["catch_bin"] = {
        "center": [(x0 + x1) / 2, 0, TABLE_TOP_Z + floor / 2],
        "half_size": [(x1 - x0) / 2, w, -floor / 2],
        "floor_z": TABLE_TOP_Z + floor,
        "drop_exempt": True,
    }
