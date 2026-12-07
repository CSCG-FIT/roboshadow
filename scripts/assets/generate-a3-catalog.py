"""Build twelve independent capture mates and verify every rule objective."""

import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_exam.io import atomic_json  # noqa: E402
from sim_exam.paths import asset_root  # noqa: E402
from sim_exam.tasks import config, level_config  # noqa: E402
from sim_exam.tasks.s1.geometry import point  # noqa: E402
from sim_exam.tasks.s1.layouts import (  # noqa: E402
    CATALOG,
    CONFIG,
    analyze,
    authored_pieces,
)


def main():
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev")
    records = []
    geometry = level_config("S1", 3)
    for family in config.level_layout(CONFIG, 3)["families"]:
        for index, origin in enumerate(family["origins"]):
            pieces = copy.deepcopy(family["pieces"])
            for p in pieces:
                if p["id"] == family["mover"]:
                    p["square"] = origin
            mates, checks = analyze(authored_pieces(pieces))
            for mirror in (False, True):
                positions = [
                    np.asarray(
                        point(
                            geometry,
                            (
                                8 - p["square"][0] if mirror else p["square"][0],
                                p["square"][1],
                            ),
                        )
                    )
                    for p in pieces
                ]
                for i, position in enumerate(positions):
                    if any(
                        np.linalg.norm(position - other)
                        < geometry["params"]["diameter_m"]
                        for other in positions[i + 1 :]
                    ):
                        raise ValueError(
                            f"Overlapping physical chess pieces: {family['id']} {index}"
                        )
            test = index == 3 or (family["id"] == "horse_rook" and index == 2)
            records.append(
                {
                    "id": f"{family['id']}-{index}",
                    "family": family["id"],
                    "split": "test" if test else "train",
                    "pieces": pieces,
                    "mate": mates[0],
                    "checking_moves": checks,
                }
            )
    atomic_json(root / CATALOG, {"positions": records})
    print(f"Verified {len(records)} capture mates")


if __name__ == "__main__":
    main()
