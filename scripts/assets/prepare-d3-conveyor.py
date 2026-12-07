"""Build D3's chevron rubber belt conveyor visuals and the L3 slotted table.

Physics is unchanged in kind: kinematic box slats carry items by native friction.
Each slat's visual becomes one belt segment with raised chevron cleats (period
40 mm over 20 mm slats: two segment phases alternate, so segments tile
seamlessly). Static visual-only parts add the belt wraps around polished steel
rollers, the return run, dark side frames and yellow inspection-zone marks. The
end covers hide the slat wrap-around jump; at one 20 mm slat each, they barely
reach past the roller noses, so all of the flat belt run moves.

``table.glb`` is the station's real-replay table with a discharge slot cut
under the belt's near end: items carried off the belt drop through it into a
catch bin below the tabletop (sim_exam/tasks/m1, L3 only).

uv run --no-project --with manifold3d --with trimesh --with scipy --with pillow \
  --with opencv-python-headless --with networkx python scripts/assets/prepare-d3-conveyor.py
"""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
from sim_exam.paths import asset_root  # noqa: E402

ASSETS = asset_root()
OUTPUT = ASSETS / "tasks/d3/conveyor-rubber-v2"
TABLE = "station/appearance/real-replay/table.glb"
TABLE_TOP_Z = -0.008
# Must match sim_exam/tasks/m1 (checked there against this manifest).
LAYOUT = {
    "start_x": 0.06,
    "pitch_m": 0.02,
    "slats": 44,
    "width_m": 0.15,
    "slat_size_m": [0.0195, 0.15, 0.018],
    "slat_center_z": TABLE_TOP_Z + 0.025,
    "top_z": TABLE_TOP_Z + 0.034,
    "inspection_x": [0.20, 0.40],
}
BELT_T = 0.005
RIB_H = 0.0026
ROLLER_R = 0.011
CHEVRON_PERIOD = 0.04
CHEVRON_ANGLE = math.radians(34)
TILE_M = 0.05
# Station frame: x along the conveyor, y = 0 on its axis. The slot runs from the
# mount plate's front edge (x -0.029) plus a 4 mm lip to under the third
# slat past the near roller, between the conveyor frame's end feet.
SLOT = {"x_m": [-0.025, 0.13], "half_width_m": 0.08}


def _vessel_tools():
    spec = importlib.util.spec_from_file_location(
        "d3_vessels", Path(__file__).with_name("generate-d3-vessels.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TOOLS = _vessel_tools()


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return mf.Manifold.cube((hi - lo).tolist()).translate(lo.tolist())


def y_cylinder(radius, length, x, z, segments=96):
    c = mf.Manifold.cylinder(length, radius, radius, segments).translate(
        [0, 0, -length / 2]
    )
    return c.rotate([90, 0, 0]).translate([x, 0, z])


def chevrons(x_lo, x_hi, z_base, width, phase=0.0):
    """Raised trapezoidal chevron cleats, periodic in x and clipped to [x_lo, x_hi]."""
    reach = width / 2 - 0.007
    arms = []
    for k in range(
        math.floor(x_lo / CHEVRON_PERIOD) - 3, math.ceil(x_hi / CHEVRON_PERIOD) + 2
    ):
        apex = phase + k * CHEVRON_PERIOD
        for sign in (-1, 1):
            end = np.array([apex + reach * math.tan(CHEVRON_ANGLE), sign * reach])
            start = np.array([apex, 0.0])
            d = (end - start) / np.linalg.norm(end - start)
            n = np.array([-d[1], d[0]])
            pts = []
            for half, z in ((0.0042, z_base - 0.0002), (0.0022, z_base + RIB_H)):
                for p in (start - d * 0.0015, end):
                    for s in (-1, 1):
                        q = p + s * half * n
                        pts.append([q[0], q[1], z])
            arms.append(mf.Manifold.hull_points(np.asarray(pts, np.float32)))
    ribs = mf.Manifold.batch_boolean(arms, mf.OpType.Add)
    return ribs ^ box(
        [x_lo, -width / 2, z_base - 0.001], [x_hi, width / 2, z_base + RIB_H + 0.001]
    )


def belt_strip(x_lo, x_hi, top, width, ribs=True, phase=0.0):
    strip = box([x_lo, -width / 2, top - BELT_T], [x_hi, width / 2, top - RIB_H])
    if ribs:
        strip = strip + chevrons(x_lo, x_hi, top - RIB_H, width, phase)
    return strip


def wrap(x_c, z_c, width, side, lift):
    """Belt half-annulus around a roller; side=-1 near end, +1 far end."""
    ring = y_cylinder(ROLLER_R + BELT_T + lift, width, x_c, z_c, 128) - y_cylinder(
        ROLLER_R, width + 0.01, x_c, z_c, 128
    )
    lo = [x_c if side > 0 else x_c - 0.1, -width, z_c - 0.1]
    hi = [x_c + 0.1 if side > 0 else x_c, width, z_c + 0.1]
    return ring ^ box(lo, hi)


def rubber_maps(size=512, seed=7):
    rng = np.random.default_rng(seed)
    fine = ndimage.gaussian_filter(rng.standard_normal((size, size)), 1.2, mode="wrap")
    coarse = ndimage.gaussian_filter(rng.standard_normal((size, size)), 18, mode="wrap")
    fine /= fine.std()
    coarse /= coarse.std()
    base = (
        np.array([108, 109, 101]) / 255 * (1 + 0.025 * coarse + 0.012 * fine)[..., None]
    )
    rough = 0.74 + 0.05 * fine + 0.03 * coarse
    height = fine * 2e-6
    texel = TILE_M / size
    gy, gx = np.gradient(height, texel)
    n = np.stack([-gx, gy, np.ones_like(height)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    to8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))  # noqa: E731
    mr = np.stack([np.ones_like(rough), rough, np.zeros_like(rough)], -1)
    return to8(base), to8(mr), to8(n * 0.5 + 0.5)


def flat_maps(color, roughness, metallic):
    return (
        Image.new("RGB", (8, 8), color),
        Image.new(
            "RGB", (8, 8), (255, int(roughness * 255 + 0.5), int(metallic * 255 + 0.5))
        ),
        None,
    )


def export(manifold, maps, path, origin):
    mesh = manifold.to_mesh()
    V = np.asarray(mesh.vert_properties, float)[:, :3] - origin
    F = np.asarray(mesh.tri_verts, np.int64)
    corners = V[F].reshape(-1, 3)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    axis = np.argmax(np.abs(fn), axis=1).repeat(3)
    world = corners + origin
    uv = (
        np.where(
            (axis == 2)[:, None],
            world[:, [0, 1]],
            np.where((axis == 1)[:, None], world[:, [0, 2]], world[:, [1, 2]]),
        )
        / TILE_M
    )
    Vo, No, UVo, Fo = TOOLS.export_arrays(
        corners, uv, np.arange(len(corners)).reshape(-1, 3)
    )
    base, mr, normal = maps
    material = trimesh.visual.material.PBRMaterial(
        name=path.stem,
        baseColorTexture=base,
        metallicRoughnessTexture=mr,
        normalTexture=normal,
        metallicFactor=1.0,
        roughnessFactor=1.0,
        baseColorFactor=[255] * 4,
    )
    out = trimesh.Trimesh(Vo, Fo, vertex_normals=No, process=False)
    out.visual = trimesh.visual.TextureVisuals(uv=UVo, material=material)
    path.write_bytes(out.export(file_type="glb", include_normals=True))
    lo, hi = V.min(0), V.max(0)
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "center": np.round(origin, 6).tolist(),
        "size_m": np.round(hi - lo, 6).tolist(),
        "bounds": [np.round(lo, 6).tolist(), np.round(hi, 6).tolist()],
        "faces": len(Fo),
        "preserve_vertex_normals": True,
    }


def sha(relative):
    return hashlib.sha256((ASSETS / relative).read_bytes()).hexdigest()


def slotted_table(path):
    """The station table mesh with SLOT cut through it.

    Boolean on the source mesh carries its UVs and normals as vertex
    properties. The slot walls take the top face's planar UV map and flat
    normals. The table body sits at the station's table position.
    """
    from sim_exam.core.scene import Scene
    from sim_exam.core.station import add_station

    scene = Scene("M1", 3, 0, "test", "slot", {"params": {}})
    add_station(scene, appearance=False)
    centre = np.asarray(next(b for b in scene.bodies if b["id"] == "table")["position"])
    source = trimesh.load(ASSETS / TABLE, force="mesh", process=False)
    V = np.asarray(source.vertices, float)
    UV = np.asarray(source.visual.uv, float)
    N = np.asarray(source.vertex_normals, float)
    F = np.asarray(source.faces, np.int64)
    top = V[:, 2] > V[:, 2].max() - 1e-6
    A = np.c_[V[top, :2], np.ones(top.sum())]
    uv_map, *_ = np.linalg.lstsq(A, UV[top], rcond=None)
    mesh = mf.Mesh(
        vert_properties=np.c_[V, UV, N].astype(np.float32),
        tri_verts=F.astype(np.uint32),
    )
    mesh.merge()
    table = mf.Manifold(mesh)
    (x0, x1), w = SLOT["x_m"], SLOT["half_width_m"]
    cut = box(
        [x0 - centre[0], -w - centre[1], V[:, 2].min() - 0.01],
        [x1 - centre[0], w - centre[1], V[:, 2].max() + 0.01],
    )
    out = (table - cut).to_mesh()
    P = np.asarray(out.vert_properties, float)
    T = np.asarray(out.tri_verts, np.int64)
    original = np.zeros(len(T), bool)
    ids = np.asarray(out.run_original_id)
    runs = np.asarray(out.run_index)
    for k, identity in enumerate(ids):
        original[runs[k] // 3 : runs[k + 1] // 3] = identity == table.original_id()
    corners = P[T].reshape(-1, P.shape[1])
    xyz = corners[:, :3]
    uv = corners[:, 3:5].copy()
    normals = corners[:, 5:8].copy()
    a, b, c = (P[T[:, i], :3] for i in range(3))
    flat = np.cross(b - a, c - a)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    wall = ~original.repeat(3)
    uv[wall] = np.c_[xyz[wall, :2], np.ones(wall.sum())] @ uv_map
    normals[wall] = flat.repeat(3, axis=0)[wall]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    result = trimesh.Trimesh(
        xyz,
        np.arange(len(xyz)).reshape(-1, 3),
        vertex_normals=normals,
        process=False,
    )
    result.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=source.visual.material
    )
    path.write_bytes(result.export(file_type="glb", include_normals=True))
    lo, hi = xyz.min(0), xyz.max(0)
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "center": np.round(centre, 6).tolist(),
        "size_m": np.round(hi - lo, 6).tolist(),
        "faces": len(T),
    }


def main():
    L = LAYOUT
    W, top, pitch = L["width_m"], L["top_z"], L["pitch_m"]
    x_near = L["start_x"] - pitch / 2
    x_far = L["start_x"] + L["slats"] * pitch - pitch / 2
    z_c = top - BELT_T - ROLLER_R
    OUTPUT.mkdir(parents=True, exist_ok=False)
    rubber = rubber_maps()
    parts = {}

    # Moving segments, local to their slat body centres. Slat k starts at
    # start_x + k * pitch, so its cleats lag the covers' by k * pitch.
    local_top = top - L["slat_center_z"]
    phases = round(CHEVRON_PERIOD / pitch)
    for k in range(phases):
        segment = belt_strip(-pitch / 2, pitch / 2, local_top, W, phase=-k * pitch)
        parts[f"belt_segment_{k}"] = export(
            segment, rubber, OUTPUT / f"belt_segment_{k}.glb", np.zeros(3)
        )

    # Static rubber: raised end covers over the wrap-around slats, wraps, return run.
    # Covers sit above the moving cleats so the wrapping slat is never seen.
    lift = RIB_H + 0.0003
    rubber_static = mf.Manifold.batch_boolean(
        [
            # Cleat phase matches the slats' initial positions.
            belt_strip(
                x_near, x_near + pitch, top + lift, W + 0.0008, phase=L["start_x"]
            ),
            belt_strip(
                x_far - pitch, x_far, top + lift, W + 0.0008, phase=L["start_x"]
            ),
            wrap(x_near, z_c, W + 0.0008, -1, lift),
            wrap(x_far, z_c, W + 0.0008, 1, lift),
            belt_strip(x_near, x_far, z_c - ROLLER_R, W, ribs=False),
        ],
        mf.OpType.Add,
    )
    centre = np.array([(x_near + x_far) / 2, 0, z_c])
    parts["conveyor_rubber"] = export(
        rubber_static, rubber, OUTPUT / "conveyor_rubber.glb", centre
    )

    # Polished rollers with chamfered end caps protruding past the belt.
    steel = []
    for x in (x_near, x_far):
        steel.append(y_cylinder(ROLLER_R - 0.0002, W + 0.016, x, z_c))
        for s in (-1, 1):
            y0 = s * (W / 2 + 0.008)
            cap = mf.Manifold.batch_hull(
                [
                    y_cylinder(ROLLER_R - 0.0004, 0.0005, x, z_c).translate([0, y0, 0]),
                    y_cylinder(ROLLER_R - 0.0025, 0.0005, x, z_c).translate(
                        [0, y0 + s * 0.004, 0]
                    ),
                ]
            )
            steel.append(cap)
            steel.append(
                y_cylinder(0.004, 0.012, x, z_c).translate([0, y0 + s * 0.008, 0])
            )
    parts["conveyor_steel"] = export(
        mf.Manifold.batch_boolean(steel, mf.OpType.Add),
        flat_maps((208, 210, 213), 0.14, 1.0),
        OUTPUT / "conveyor_steel.glb",
        centre,
    )

    # Dark side frames between the runs, and end brackets carrying the axles.
    frame = []
    panel_lo, panel_hi = z_c - ROLLER_R + 0.0005, top - BELT_T - 0.0005
    for s in (-1, 1):
        y = s * (W / 2 - 0.003)
        frame.append(box([x_near, y - 0.0015, panel_lo], [x_far, y + 0.0015, panel_hi]))
        yb = s * (W / 2 + 0.018)
        for x in (x_near, x_far):
            plate = mf.Manifold.batch_hull(
                [
                    y_cylinder(0.0095, 0.006, x, z_c).translate([0, yb, 0]),
                    box(
                        [x - 0.014, yb - 0.003, TABLE_TOP_Z],
                        [x + 0.014, yb + 0.003, TABLE_TOP_Z + 0.002],
                    ),
                ]
            )
            foot = box(
                [x - 0.018, yb - 0.012, TABLE_TOP_Z],
                [x + 0.018, yb + 0.012, TABLE_TOP_Z + 0.003],
            )
            frame += [plate, foot]
    parts["conveyor_frame"] = export(
        mf.Manifold.batch_boolean(frame, mf.OpType.Add),
        flat_maps((30, 31, 34), 0.48, 0.25),
        OUTPUT / "conveyor_frame.glb",
        centre,
    )

    # Inspection zone: yellow bands on both side frames.
    marks = []
    for x in L["inspection_x"]:
        for s in (-1, 1):
            y = s * (W / 2 - 0.0012)
            marks.append(
                box(
                    [x - 0.002, y - 0.0005, panel_lo + 0.001],
                    [x + 0.002, y + 0.0005, panel_hi - 0.001],
                )
            )
    parts["conveyor_marks"] = export(
        mf.Manifold.batch_boolean(marks, mf.OpType.Add),
        flat_maps((236, 184, 28), 0.5, 0.0),
        OUTPUT / "conveyor_marks.glb",
        centre,
    )
    parts["table"] = slotted_table(OUTPUT / "table.glb")
    (OUTPUT / "manifest.json").write_text(
        json.dumps(
            {
                "revision": "d3-conveyor-rubber-v2",
                "source": "Project-authored chevron rubber belt conveyor after a Sketchfab reference image; no third-party geometry",
                "layout": LAYOUT,
                "rollers_x": [x_near, x_far],
                "roller_axis_z": z_c,
                "belt_thickness_m": BELT_T,
                "rib_height_m": RIB_H,
                "chevron_period_m": CHEVRON_PERIOD,
                "segment_phases": phases,
                "table_slot": {**SLOT, "source": TABLE, "source_sha256": sha(TABLE)},
                "physics": "Visual only. Kinematic box slats carry items; the rib tops coincide with the slat top. table.glb draws the slot that D3 cuts into the table's collision boxes.",
                "assets": parts,
            },
            indent=2,
        )
        + "\n"
    )
    print({k: v["faces"] for k, v in parts.items()})


if __name__ == "__main__":
    main()
