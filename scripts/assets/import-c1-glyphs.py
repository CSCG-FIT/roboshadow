"""Import the configured handwriting vocabulary from the pinned upstream data."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sim_exam.io import atomic_bytes, atomic_json  # noqa: E402
from sim_exam.paths import asset_root  # noqa: E402


def main():
    root = asset_root()
    if (root / "RELEASE").exists():
        raise SystemExit("Use assets dev; published assets are read-only")
    folder = root / "tasks/c1/handwriting"
    manifest = json.loads((folder / "manifest.json").read_text())
    config = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / "sim_exam/tasks/s2/task.yaml"
        ).read_text()
    )
    vocabulary = set()
    for level in config["levels"].values():
        for key, texts in level["layout"].items():
            if key.startswith("texts"):
                vocabulary.update("".join(texts))
    for char in sorted(vocabulary):
        name = f"{ord(char):04x}.json"
        path = folder / name
        if path.is_file():
            blob = path.read_bytes()
            expected = manifest["characters"].get(char, {}).get("sha256")
            if expected is not None and hashlib.sha256(blob).hexdigest() != expected:
                raise ValueError(
                    f"Existing glyph checksum differs from its fixed source: {char}"
                )
        else:
            url = f"https://raw.githubusercontent.com/chanind/hanzi-writer-data/{manifest['revision']}/data/{quote(char)}.json"
            with urlopen(url, timeout=30) as response:
                blob = response.read()
            atomic_bytes(path, blob)
        data = json.loads(blob)
        if not data.get("medians") or len(data["medians"]) != len(data["strokes"]):
            raise ValueError(f"Invalid stroke data for {char}")
        manifest["characters"][char] = {
            "file": name,
            "sha256": hashlib.sha256(blob).hexdigest(),
            "strokes": len(data["medians"]),
        }
    atomic_json(folder / "manifest.json", manifest)
    print(f"Verified {len(vocabulary)} configured glyphs at {manifest['revision']}")


if __name__ == "__main__":
    main()
