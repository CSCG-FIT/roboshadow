"""Fetch pinned CC0 source textures for the optional offline appearance pack."""

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MAPS = [
    ("diff", "jpg", "63ae5cd186197b40f18bc020fe2b652bb08df4d9fc6240c6cbf8a7e3bc32c096"),
    (
        "nor_gl",
        "png",
        "989b53757e5555c5c06f12622efc2d1ac2fc8a2ffa40088f44bc130495281879",
    ),
    (
        "rough",
        "png",
        "56e67514689acae42cbf3c0e7d168614f79713ba8c8e05d1f8bcc884d87bfaf0",
    ),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "render/offline-materials",
    )
    args = parser.parse_args()
    directory = args.output / "source" / "wood_table_001"
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "asset_id": "wood_table_001",
        "asset_page": "https://polyhaven.com/a/wood_table_001",
        "license": "CC0-1.0",
        "license_page": "https://polyhaven.com/license",
        "license_text": "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
        "authors": {"photography": "Dimitrios Savva", "processing": "Rico Cilliers"},
        "physical_tile_height_m": 1.5,
        "maps": [],
    }
    for role, extension, digest in MAPS:
        name = f"wood_table_001_{role}_2k.{extension}"
        url = f"https://dl.polyhaven.org/file/ph-assets/Textures/{extension}/2k/wood_table_001/{name}"
        destination = directory / name
        candidate = destination
        if not destination.exists():
            candidate = directory / (name + ".part")
            request = urllib.request.Request(
                url, headers={"User-Agent": "RoboBench offline material preparation"}
            )
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                candidate.open("wb") as output,
            ):
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"Source texture checksum mismatch: {candidate}")
        if candidate != destination:
            candidate.replace(destination)
        record["maps"].append(
            {
                "role": role,
                "file": name,
                "url": url,
                "bytes": destination.stat().st_size,
                "sha256": actual,
            }
        )
    record["verified_at_utc"] = datetime.now(timezone.utc).isoformat()
    (directory / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(directory)


if __name__ == "__main__":
    main()
