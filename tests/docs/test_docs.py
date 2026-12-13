"""Documentation: generated blocks, task READMEs, links and legacy references."""

import re

from sim_exam import docgen, paths
from sim_exam.tasks import registry

ROOT = paths.REPO_ROOT
SECTIONS = [
    "## Overview",
    "## Scene and objects",
    "## Levels",
    "## Goals and scoring",
    "## Randomisation and splits",
    "## Design notes",
    "## Assets and regeneration",
]
LEGACY = re.compile(
    r"server\.sim|public/models|\.venv-sim|code_policy|docs/v3-|sim-task-spec|a1-b1-design"
    r"|sim_exam[./]experts|docs/skills\.md|solver-migration"
)
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def markdown_files():
    files = [ROOT / "README.md", ROOT / "AGENTS.md"]
    files += sorted((ROOT / "docs").glob("*.md"))
    files += sorted((ROOT / "sim_exam" / "tasks").glob("*/README.md"))
    return files


def test_generated_blocks_are_current(monkeypatch):
    from tests import scene_cache

    # The blocks describe seed 0 of every level, which other tests build too.
    monkeypatch.setattr("sim_exam.tasks.generate_scene", scene_cache.generate_scene)
    stale = [
        str(path)
        for path, task in docgen.documents()
        if not path.is_file()
        or docgen.refresh(path, task) != path.read_text(encoding="utf-8")
    ]
    assert not stale, f"run python -m sim_exam docs: {stale}"


def test_every_task_has_a_readme_with_the_standard_sections():
    for task, definition in sorted(registry().items()):
        text = (docgen._task_folder(task) / "README.md").read_text(encoding="utf-8")
        single = definition.single_setting
        sections = [
            "## Setting" if single and section == "## Levels" else section
            for section in SECTIONS
        ]
        positions = [text.find(section) for section in sections]
        assert all(p >= 0 for p in positions), f"{task}: missing sections"
        assert positions == sorted(positions), f"{task}: sections out of order"
        for block in ("setting" if single else "levels", "goals"):
            assert f"<!-- generated:{block} begin -->" in text, task


def test_relative_links_resolve():
    broken = [
        f"{path.relative_to(ROOT)}: {target}"
        for path in markdown_files()
        for target in LINK.findall(path.read_text(encoding="utf-8"))
        if not target.startswith(("http://", "https://", "mailto:", "#"))
        and not (path.parent / target.split("#", 1)[0]).exists()
    ]
    assert not broken, broken


def test_no_legacy_references():
    sources = markdown_files() + sorted((ROOT / "sim_exam").rglob("*.py"))
    sources += sorted((ROOT / "sim_exam" / "tasks").glob("*/task.yaml"))
    offenders = [
        f"{path.relative_to(ROOT)}: {match.group(0)}"
        for path in sources
        for match in LEGACY.finditer(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, offenders


def test_agents_md_stays_short():
    assert len((ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines()) <= 250
