"""Every import of a sim_exam module resolves, including lazy ones in functions.

Moving code between modules can leave an import inside a rarely run branch
pointing at the old location; nothing fails until that branch runs. This
checks the source statically, so it needs no GPU and imports nothing.
"""

import ast

from sim_exam import paths

ROOT = paths.REPO_ROOT
SOURCES = sorted(
    path
    for folder in ("sim_exam", "tests", "scripts")
    for path in (ROOT / folder).rglob("*.py")
)


def _module_file(name):
    base = ROOT.joinpath(*name.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _top_level_names(module_file):
    """Names bound at module level, including inside top-level if/try blocks."""
    names = set()
    pending = list(ast.parse(module_file.read_text(encoding="utf-8")).body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(
                alias.asname or alias.name.split(".")[0] for alias in node.names
            )
        elif isinstance(node, (ast.If, ast.Try, ast.With, ast.For)):
            for field in ("body", "orelse", "finalbody", "handlers"):
                pending.extend(getattr(node, field, []))
        elif isinstance(node, ast.ExceptHandler):
            pending.extend(node.body)
    return names


def _package(source):
    """The package a module belongs to (for ``__init__.py``, the package itself)."""
    return source.relative_to(ROOT).with_suffix("").parts[:-1]


def _absolute(node, source):
    if node.level == 0:
        return node.module
    package = _package(source)
    base = package[: len(package) - node.level + 1]
    return ".".join([*base, *([node.module] if node.module else [])])


def test_every_sim_exam_import_resolves():
    broken = []
    for source in SOURCES:
        tree = ast.parse(source.read_text(encoding="utf-8"))
        where = source.relative_to(ROOT)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                broken += [
                    f"{where}:{node.lineno} import {alias.name}"
                    for alias in node.names
                    if alias.name.split(".")[0] == "sim_exam"
                    and _module_file(alias.name) is None
                ]
            elif isinstance(node, ast.ImportFrom):
                module = _absolute(node, source)
                if not module or module.split(".")[0] != "sim_exam":
                    continue
                module_file = _module_file(module)
                if module_file is None:
                    broken.append(f"{where}:{node.lineno} from {module}")
                    continue
                names = _top_level_names(module_file)
                broken += [
                    f"{where}:{node.lineno} from {module} import {alias.name}"
                    for alias in node.names
                    if alias.name != "*"
                    and alias.name not in names
                    and _module_file(f"{module}.{alias.name}") is None
                ]
    assert not broken, broken
