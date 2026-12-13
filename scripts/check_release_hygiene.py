#!/usr/bin/env python3
"""Release-snapshot hygiene gate for sim-exam and its physics and renderer submodules.

Verifies that:
1. Dependency manifests and lockfiles contain zero ``mujoco`` / ``mujoco-warp``
   entries.
2. Runtime code (``sim_exam/``, ``third_party/simphysica/simphysica/runtime/``,
   ``third_party/simphysica/simphysica/solvers/``) has zero AST imports of ``mujoco`` or
   ``mujoco_warp``.
3. No legacy ``mujoco_*`` or ``newton_*`` solver/collision filenames remain.
4. No legacy ``mujoco_*`` config keys or solver names remain in ``sim_exam/``
   YAML/JSON/Python files outside the explicit read-only asset normalizer.
5. All Apache-2.0 license files and ``THIRD_PARTY_NOTICES.md`` are present.

Usage:
    python scripts/check_release_hygiene.py
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOLVER_ROOT = ROOT / "third_party" / "simphysica"

FORBIDDEN_IMPORTS = {"mujoco", "mujoco_warp", "genesis", "vibot_renderer"}

# Read-only published asset normalizer (translates legacy JSON keys on disk)
READONLY_ASSET_NORMALIZER_ALLOWLIST = {
    "sim_exam/tasks/common/real_replay.py",
    "sim_exam/tasks/common/real-replay-cameras.json",
    "scripts/assets/apply_finger_pads.py",
    "tests/assets/test_finger_pad_contacts.py",
}

FORBIDDEN_FILENAMES = re.compile(
    r"^(mujoco_|newton_(collision|aabb|sap|narrow|mesh|contact_data|mpr|multicontact|simplex|support|world|demo_checkpoint))"
)

FORBIDDEN_CONFIG_TOKENS = re.compile(
    r"\b("
    r"mujoco_native_contacts|mujoco_enable_multiccd|mujoco_solver|"
    r"mujoco_impratio|mujoco_njmax|mujoco_nconmax|mujoco_ls_iterations|"
    r"mujoco_noslip_iterations|mujoco_noslip_tolerance|mujoco_cone|"
    r"mujoco_integrator|mujoco_block_solve|mujoco_solref|mujoco_solimp|"
    r"mujoco_priority|mujoco_xpbd_sph|mujoco_xpbd|mujoco_sph|"
    r"SolverMuJoCo|NewtonPhysicsConfig|NewtonWorld|NewtonCollision|"
    r"add_mujoco_contact_pairs|mjw_model|mjw_data"
    r")\b"
)

REQUIRED_NOTICE_FILES = [
    "THIRD_PARTY_NOTICES.md",
    "third_party/simphysica/THIRD_PARTY_NOTICES.md",
    "third_party/simphysica/simphysica/solvers/LICENSE.MuJoCo-Warp",
    "third_party/simphysica/simphysica/runtime/snap_fit/LICENSE.BrickSim",
    "third_party/simphysica/simphysica/solvers/GENESIS_LICENSE",
    "third_party/simoptica/LICENSE",
    "third_party/simoptica/NOTICE",
]


def check_manifests() -> list[str]:
    errors = []
    for rel in (
        "pyproject.toml",
        "uv.lock",
        "third_party/simphysica/pyproject.toml",
        "third_party/simphysica/uv.lock",
    ):
        path = ROOT / rel
        if not path.is_file():
            errors.append(f"missing manifest: {rel}")
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"\bmujoco(?:-warp|_warp)?\b", text, re.I):
            errors.append(f"forbidden mujoco dependency reference in {rel}")
    return errors


def check_ast_imports() -> list[str]:
    errors = []
    roots = [
        ROOT / "sim_exam",
        ROOT / "scripts",
        ROOT / "tests",
        SOLVER_ROOT / "simphysica",
        SOLVER_ROOT / "tests",
    ]
    for base in roots:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel == "scripts/check_release_hygiene.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        if top in FORBIDDEN_IMPORTS:
                            errors.append(
                                f"{rel}:{node.lineno}: forbidden import {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".", 1)[0]
                    if top in FORBIDDEN_IMPORTS:
                        errors.append(
                            f"{rel}:{node.lineno}: forbidden from-import {node.module}"
                        )
    return errors


def check_filenames() -> list[str]:
    errors = []
    for base in (ROOT / "sim_exam", SOLVER_ROOT / "simphysica"):
        for path in sorted(base.rglob("*.py")):
            if FORBIDDEN_FILENAMES.match(path.name):
                errors.append(
                    f"forbidden legacy filename: {path.relative_to(ROOT).as_posix()}"
                )
    return errors


def check_tokens() -> list[str]:
    errors = []
    roots = [
        ROOT / "sim_exam",
        SOLVER_ROOT / "simphysica" / "runtime",
        SOLVER_ROOT / "simphysica" / "solvers",
    ]
    for base in roots:
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in {
                ".py",
                ".yaml",
                ".yml",
                ".json",
            }:
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel in READONLY_ASSET_NORMALIZER_ALLOWLIST:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), 1):
                if "SPDX-" in line or "Copyright" in line:
                    continue
                match = FORBIDDEN_CONFIG_TOKENS.search(line)
                if match:
                    errors.append(f"{rel}:{lineno}: legacy token {match.group(0)!r}")
    return errors


def check_notices() -> list[str]:
    return [
        f"missing required notice/license file: {rel}"
        for rel in REQUIRED_NOTICE_FILES
        if not (ROOT / rel).is_file()
    ]


def main() -> int:
    errors = [
        *check_manifests(),
        *check_ast_imports(),
        *check_filenames(),
        *check_tokens(),
        *check_notices(),
    ]
    if errors:
        print(
            f"Release hygiene check FAILED ({len(errors)} issue(s)):", file=sys.stderr
        )
        for err in errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more", file=sys.stderr)
        return 1
    print("Release hygiene check PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
