"""Architecture rules from AGENTS.md and docs/architecture.md, checked on the source.

- Layers import only downwards: paths/io -> core -> tasks -> episodes;
  review sits on core and tasks. The top-level command modules may import
  anything.
- Scene generation loads no simulator, so scenes can be made without a GPU.
- No module is named after a legacy or versioned design.
- Core code never names a task.
"""

import ast
import os
import re
import subprocess
import sys

import pytest

from sim_exam import paths
from sim_exam.tasks import registry

ROOT = paths.REPO_ROOT
PACKAGE = ROOT / "sim_exam"
ALLOWED = {
    "base": {"base"},
    "core": {"base", "core"},
    "tasks": {"base", "core", "tasks"},
    "episodes": {"base", "core", "tasks", "episodes"},
    "review": {"base", "core", "tasks", "review"},
}
# Imports that cross layers on purpose, each inside a function (docs/architecture.md):
# core looks up task hooks through sim_exam.tasks, and the station's default
# offline lighting lives with the renderer.
EXCEPTIONS = {
    ("sim_exam.core.physics", "sim_exam.tasks"),
    ("sim_exam.core.reward", "sim_exam.tasks"),
}
SIMULATORS = {
    "warp",
    "newton",
    "mujoco",
    "mujoco_warp",
    "solver",
    "torch",
    "vibot_renderer",
}
LEGACY_NAME = re.compile(r"legacy|probe|code_policy|_v\d", re.IGNORECASE)


def _module(path):
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _layer(module):
    parts = module.split(".")
    if len(parts) > 1 and parts[1] in ("paths", "io"):
        return "base"
    if len(parts) > 1 and parts[1] in ALLOWED:
        return parts[1]
    return None  # the package facade and the command modules


def _is_module(name):
    base = ROOT.joinpath(*name.split("."))
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _imports(path):
    """(target module, line, inside a function) for every sim_exam import."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lazy = {
        id(node)
        for function in ast.walk(tree)
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(function)
    }
    package = _module(path).split(".")
    if path.name != "__init__.py":
        package = package[:-1]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join(
                    package[: len(package) - node.level + 1] + [base]
                ).strip(".")
            targets = [
                f"{base}.{alias.name}" if _is_module(f"{base}.{alias.name}") else base
                for alias in node.names
            ]
        else:
            continue
        for target in targets:
            if target.split(".")[0] == "sim_exam":
                yield target, node.lineno, id(node) in lazy


def test_layers_import_only_downwards():
    broken, used = [], set()
    for path in sorted(PACKAGE.rglob("*.py")):
        source = _module(path)
        layer = _layer(source)
        if layer is None:
            continue
        for target, line, lazy in _imports(path):
            target_layer = _layer(target)
            if target_layer in ALLOWED[layer]:
                continue
            exception = next(
                (e for e in EXCEPTIONS if e[0] == source and target.startswith(e[1])),
                None,
            )
            if exception is not None and lazy:
                used.add(exception)
                continue
            where = f"{path.relative_to(ROOT)}:{line}"
            broken.append(
                f"{where} ({layer}) imports {target} ({target_layer or 'facade'})"
            )
    assert not broken, broken
    assert used == EXCEPTIONS, f"stale exceptions: {sorted(EXCEPTIONS - used)}"


@pytest.mark.parametrize("task", sorted(registry()))
def test_scene_snapshots_are_current_and_generation_loads_no_simulator(task):
    """``scene export --check TASK`` in a fresh process, which generates seed 0
    of every level, split and goal variant: no snapshot is out of date
    (``scene export`` rewrites them after a task change) and no simulator was
    imported on the way. One case per task, so parallel workers share them."""
    code = (
        "import sys\n"
        "from sim_exam.scene_cli import main\n"
        "try:\n"
        f"    main(['export', '--check', {task!r}])\n"
        "finally:\n"
        "    print(sorted({m.split('.')[0] for m in sys.modules} & set(sys.argv[1:])))\n"
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
    )
    result = subprocess.run(
        [sys.executable, "-c", code, *SIMULATORS],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        timeout=1800,
    )
    *stale, loaded = result.stdout.strip().splitlines() or [""]
    assert loaded == "[]"
    assert result.returncode == 0, "\n".join(stale) or result.stderr[-2000:]


def test_no_legacy_or_versioned_module_names():
    offenders = [
        str(path.relative_to(ROOT))
        for folder in ("sim_exam", "tests", "scripts")
        for path in (ROOT / folder).rglob("*.py")
        if LEGACY_NAME.search(path.stem)
    ]
    assert not offenders, offenders


def test_core_never_names_a_task():
    tasks = sorted(task for task in registry() if task != "example")
    pattern = re.compile(r"\b(" + "|".join(tasks) + r")\b")
    offenders = []
    for path in sorted((PACKAGE / "core").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        offenders += [
            f"{path.relative_to(ROOT)}:{node.lineno} {node.value!r}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and pattern.search(node.value)
        ]
    assert not offenders, offenders
