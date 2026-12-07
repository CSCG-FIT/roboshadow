"""Regenerate the checked-in B4 L3 burr catalog (deterministic, ~2 min)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sim_exam.tasks.p4 import burr  # noqa: E402

if __name__ == "__main__":
    designs = burr.write_catalog()
    for design in designs:
        print(len(design.stages), design.sequence)
    print(f"wrote {len(designs)} designs to {burr.CATALOG_PATH}")
