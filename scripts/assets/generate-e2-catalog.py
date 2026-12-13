"""Build disjoint ring-maze assets from the same data used for collision/scoring."""

import hashlib
import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_exam.io import atomic_json  # noqa: E402
from sim_exam.paths import asset_root  # noqa: E402
from sim_exam.tasks.d3 import geometry  # noqa: E402
from sim_exam.tasks.d3.catalog import (  # noqa: E402
    ROOT,
    blind_spurs,
    channel_report,
    generate,
    identity,
    route_clearance,
)


def main():
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev")
    module_path = Path(__file__).with_name("prepare-e2-appearance.py")
    spec = importlib.util.spec_from_file_location("maze_appearance", module_path)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    dest = root / ROOT
    dest.mkdir(parents=True, exist_ok=True)
    source, maps = renderer.wood_maps(256)
    materials = {
        "Oiled birch floor": renderer.wood_material(
            "Oiled birch floor",
            maps,
            tone=[0.78, 0.63, 0.42],
            spread=[0.55, 0.48, 0.38],
            roughness=0.38,
            normal_scale=0.22,
        ),
        "Walnut walls": renderer.wood_material(
            "Walnut walls",
            maps,
            tone=[0.33, 0.20, 0.12],
            spread=[0.42, 0.30, 0.20],
            roughness=0.46,
            normal_scale=0.18,
        ),
        "Acrylic cover edge": trimesh.visual.material.PBRMaterial(
            baseColorFactor=[0.88, 0.92, 0.95, 1], roughnessFactor=0.08
        ),
    }
    entries = []
    old_manifest = dest / "manifest.json"
    previous = json.loads(old_manifest.read_text()) if old_manifest.is_file() else {}
    old_entries = {e["id"]: e for e in previous.get("entries", [])}
    recipe = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__), module_path, Path(geometry.__file__))
    }
    seen = set()
    settings = geometry.CONFIG["layout"]["generation"]
    for level in (1, 2, 3):
        for split in ("train", "test"):
            rng = np.random.default_rng([29471, level, 0 if split == "train" else 1])
            for index in range(settings[f"{split}_count"]):
                for _ in range(256):
                    plan = generate(level, rng)
                    key = identity(plan)
                    if key not in seen:
                        break
                else:
                    raise ValueError("Maze catalog exhausted its unique layouts")
                seen.add(key)
                name = f"l{level}-{split}-{index:03d}"
                path = dest / f"{name}.glb"
                if (
                    not path.exists()
                    or old_entries.get(name, {}).get("canonical") != key
                    or previous.get("recipe") != recipe
                ):
                    renderer.export_tray(plan, path, materials)
                entries.append(
                    {
                        "id": name,
                        "level": level,
                        "split": split,
                        "layout": asdict(plan),
                        "canonical": key,
                        "file": path.name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "route_length_m": float(
                            np.linalg.norm(
                                np.diff(geometry.route_xy(plan), axis=0), axis=1
                            ).sum()
                        ),
                        "clearance_m": route_clearance(plan),
                        "blind_spurs": blind_spurs(plan),
                        "proof": geometry.unique_route_report(plan),
                        "channel_proof": channel_report(plan),
                    }
                )
                if index % 16 == 0:
                    print(name, flush=True)
    atomic_json(
        dest / "manifest.json", {"source": source, "recipe": recipe, "entries": entries}
    )
    print(f"Generated {len(entries)} unique mazes", flush=True)


if __name__ == "__main__":
    main()
