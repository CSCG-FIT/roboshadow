# Assets: versioned releases, the lock file and the development tree

Assets (models, textures, URDFs, collision meshes, task cards, fonts) are not kept in the Git repository. They live in **read-only, versioned releases** in an asset store. Code reads assets through `sim_exam.paths`; `assets.lock.json` in the repository records which release the current code uses. For how to obtain a release and point the code at it, see [environment.md](environment.md#asset-store).

## Store layout

```text
<store>/                                    SIM_EXAM_STORE
  assets/releases/<release>/                read-only release: files 0444, directories 2555
    MANIFEST.json                           path, sha256 and size of every file, plus provenance and rewrite records
    RELEASE                                 the release id
    robot/  station/  tasks/<id>/  common/  cards/  render/  fonts/
  sources/                                  generator inputs (raw models, downloaded generated meshes, reference
                                            images, material sources), laid out like a release
  toolchain/                                renderer build dependencies (see environment.md)
```

- Asset paths inside scenes are relative to the release root, for example `tasks/b3/b3-abs-v1/manifest.json` or `robot/piper/piper.urdf`.
- Code resolves asset paths only with `paths.asset_path("…")` and generator inputs with `paths.source_path("…")`; it never concatenates absolute paths or depends on the working directory.

| Variable | Default | Purpose |
|---|---|---|
| `SIM_EXAM_ASSETS` | `<repo>/assets` (a symlink to the locked release) | asset root; point it at a development tree to use local changes |
| `SIM_EXAM_STORE` | the maintainers' store path (set it) | the store holding releases and sources |
| `SIM_EXAM_SOURCES` | `$SIM_EXAM_STORE/sources` | generator inputs |
| `SIM_EXAM_DATA` | `<repo>/data` | run outputs; caches in its `cache/` |

## Commands

```bash
python -m sim_exam assets link
python -m sim_exam assets verify
```

- `link`: point `<repo>/assets` at the release in `assets.lock.json` and check that release's `MANIFEST.json` against the locked SHA-256. Run it after cloning and after switching branches.
- `verify`: check every release file's SHA-256 (`--quick` checks sizes only).
- `pull HOST`: on a machine without the store, copy the locked release from `HOST` over ssh into the local store (`SIM_EXAM_STORE`); see [environment.md](environment.md#asset-store).
- `dev`, `status` and `publish` modify assets; see the next section.

## Changing assets

A published release is never modified. Changing an asset means publishing a new release:

1. Create a development tree and list the directories you want to change as writable:

   ```bash
   python -m sim_exam assets dev --writable tasks/d2/products-material-v5
   ```

   `.assets-dev/` mirrors the current release and `sources/` with symlinks; prefixes passed to `--writable` are copied as real files (this includes any `sources` files under that prefix, which `publish` then ships if left in place, so list only what you mean to change). The command ends by printing an `export SIM_EXAM_ASSETS=…` line; after running it the code reads assets from the development tree.
2. Edit files, or run the generators in `scripts/assets/` (they write into the asset root). The generators need extra dependencies: `uv sync --locked --group assets`.
3. Run tests and experiments against the development tree. **Runs based on a development tree cannot be reported as results**: `paths.asset_release()` returns `None` there and `provenance.json` has no asset release.
4. `python -m sim_exam assets status` lists the files that were added or changed.
5. Publish a new release:

   ```bash
   python -m sim_exam assets publish 2026.10.08 --note "S4: new milk label"
   ```

   The new release is based on the locked one: unchanged files are hard-linked (no extra space) and changed files are copied. The command then writes the new MANIFEST, makes the release read-only and updates `assets.lock.json`. Generator inputs never enter a release.
6. Commit `assets.lock.json` together with the code changes that need the new assets. After that, checking out any commit and running `assets link` gives that commit's assets.

Release ids are the publication date, with a suffix when several are published the same day (`2026.10.08.1`). Publishing writes into `<store>/assets/releases/`, so the user needs write permission there. After publishing, drop the development override (`unset SIM_EXAM_ASSETS`) and run `assets link` and `assets verify` so the default entry point reads the locked release. Never publish different content under an existing release id and never overwrite an existing release.

The digests of appearance files also enter the current `scene_hash`. After changing the material of a shared prop such as the curtain, regenerate every task's scene snapshots; even when collision and object layout are unchanged, earlier episodes can no longer be `replay`ed. Original runs keep using the asset release recorded for them.

## Randomised catalogues and card source assets

Online generation only samples positions, arrangements, lists and dynamic plans; it does not modify a release. The heavier content below is generated in the development tree and then published together:

| Content | Generator | Use at run time |
|---|---|---|
| S1 full board and piece-card source photographs | `render-a3-card.py` | CPU composition of the full position, projected on the real grid lines |
| S1 mate-in-one base positions | `generate-a3-catalog.py` | train/test split by base position; mirror images follow the original problem |
| S2 glyphs and source digests | `import-c1-glyphs.py` | imported from a pinned source version; shared by the copybook, stroke order and scoring |
| M1 152 cups and bowls with defect models | `generate-d3-vessels.py` | per split: 12 sound samples and 8 samples for each of eight defect combinations |
| D3 192 corridor mazes per level | `generate-e2-catalog.py` | 128 train, 64 test; layout and matching collision/appearance chosen by seed |
| S4 product close-ups | `generate-d2-product-photos.py` | CPU composition of a large image with English quantity/state from the current list |
| D4 food and bowl close-ups | `generate-e3-menu-photos.py` | CPU composition of front/back cards from the current order |
| P4 step-by-step mechanism pictures | `prepare-b4-instruction-cards.py` | operation pictures matching the real structure and motion direction |

All scripts live in `scripts/assets/`. Generators emit a manifest and file digests; fonts, source photographs and glyphs ship with the release. CPU-composed images are rebuildable caches, are not part of a release and do not depend on temporary paths on a machine. Card storage, hashing and caching rules are in [rendering.md](rendering.md#dynamic-image-cards).

## Provenance and licences

The D435i model comes from Google DeepMind's MuJoCo Menagerie (based on the official RealSense URDF, Apache-2.0). `station/appearance/D435i-ATTRIBUTION.md`, `D435i-LICENSE` and `rig-manifest.json` keep the licence, the pinned revision and the input digests. The raw inputs are in `sensors/realsense-d435i/` under `sources`; rebuild the cameras, brackets and mounts in a development tree with `scripts/assets/prepare-workcell-appearance.py --rig-only`.

The same generator writes `robot/piper/rig-gripper/`, a 145 mm gripper appearance that matches the original workstation CAD: the housing and flange use the original STLs of the matching URDF; the fingers keep their DAE materials and undo the mounting extension of the newer hardware. Its `manifest.json` records the input digests, the CAD dimension cross-check and the MIT licence. Only the appearance is updated here; the two collision URDFs are unchanged.

`prepare-piper-foam-pads.py` reads `piper-foam-pads-v100.json` from the repository and generates, in `robot/piper/foam-pads-v100/` of the development tree, the full-face visual foam of the V100 fingers for all tasks (no collision), checking that all recorded fingers match the source meshes. Geometry and textures are constructed procedurally; there are no measured material parameters. For the mounting position see [robot.md](robot.md). Create the development tree with `assets dev --writable robot/piper/foam-pads-v100`, run the generator, and after publishing and updating the lock file regenerate all task scenes.

`scripts/assets/export-real-rig.py` writes no assets. It reads the real robot, base, cameras and table height from the R4 recording import, checks that R2–R9 agree, and writes the repository file `sim_exam/core/real-rig.json` (`--check` only compares). Re-run it when the recording import changes. All scenes need regenerating only if the exported rig changed; if only the R4 recording digest in `source` changed, scenes stay the same (provenance records do not enter `scene_hash`, see [architecture.md](architecture.md#the-three-hashes)).

`python -m scripts.assets.rebuild_finger_pads --source-scene <scene.json> --robot-id <robot> --output-dir <new dir>` rebuilds independent soft pads from the visible inner plane of the source URDF. Its assumption A keeps the visible outer surface and puts the default 1 mm thickness inside the finger; it first removes the part of the original hard convex body that lies outside the full visual convex hull, then splits by the soft-pad outline and keeps the hardware outside the pad outline within the envelope. The output has the original visual meshes, joint and inertia data, the new URDF, the collision-index mapping and the contact-patch metadata; `material-provenance.json` records only the source contact law, so the caller must rebuild `source_contact` and the explicit contact pairs from the index mapping. The generator does not write the source assets, does not overwrite an existing output directory, and does not apply extra thickness or uncalibrated friction parameters to the physics scene.

`python -m scripts.assets.apply_finger_pads --source-scene <original scene.json> --asset-root <development tree> --rebuild left=<new left-arm dir> --rebuild right=<new right-arm dir> --output-scene <new scene.json>` rebuilds the scene's collision materials and all explicit contact pairs from the mapping while keeping joints, inertias, objects and cameras. The hard shell keeps its original normals and sliding parameters and uses point contact; only the independent inner soft pad keeps the source torque coefficients. So that the `condim`/priority of an object does not restore hard-shell torque in implicit mixing, the generator adds explicit hard-shell point-contact pairs for props and table parts that are mask-compatible with the original robot; it adds no robot-robot contacts. `contact_law.py` resolves the original normals, sliding and solver parameters with the offline native contact computation, caches pure numeric results and rejects non-zero source `gap` values that cannot be recovered uniquely; it does not integrate an actual task. The original explicit contact law takes priority, and contact pairs that map to the same pad face must agree or the command fails. The new scene also stores the finite pad faces, the resolved provenance of the original mixed contact law and the generator digest. Before publishing, check the compiled full candidate set, the actual contact dimensions and the initialisation performance. The soft-pad thickness comes from the operator's description; friction, torsion and rolling torque are still not measured, so geometry reconstruction and material calibration must be validated separately. The command refuses to overwrite the original scene or an existing output.

The output is written as `scene-finite-pads.json` in the import directory; the original `scene.json` keeps the delivered fingers. The R1–R9 tasks read the former (`real_replay.RECORDING`); the benchmark tasks' workstation `core/real-rig.json` is copied from the latter by `scripts/assets/export-real-rig.py`, so the two sets of fingers do not affect each other.

The R1–R9 workstation comes from the real-rig calibration ([real-replay.md](real-replay.md#real-rig-calibration)), in two steps. `scripts/assets/import-rig-calibration.py` writes no assets: it reads the calibration bundle in `sources/station/real-rig-calibration/<version>`, measures the base plate and table edges, and writes the repository file `sim_exam/tasks/common/real-rig-calibration.json` (`--check` only compares). `scripts/assets/calibrate-real-replay-robots.py` writes `robot/finite-pads/<side>/<side>-calibrated.urdf` for each R task in the development tree: the finite-pad URDF gets the standard joint chain and finger joint positions from the calibration JSON, while the other links, meshes and collision parts stay the same, so the explicit contact pairs and indices still apply (`--check` only compares). After the calibration JSON changes, re-run the second step, publish a new asset release, and regenerate the R1–R9 scenes.

The entry point for the black curtain is `prepare-workcell-appearance.py --curtain-only`. Create a development tree with `assets dev --writable station/appearance/curtain.glb station/appearance/curtain-material.json station/appearance/manifest.json` and set `SIM_EXAM_ASSETS` as the command prints. The generator checks the three input digests in `sources/tasks/e3/linen-source/provenance.json`, recolours the photographic texture of Poly Haven `rough_linen` (CC0) to charcoal while keeping the subtle normal and roughness variation, and tiles it continuously along the cloth with a 0.27 m period. Outputs are `curtain.glb` and `curtain-material.json`, and the appearance manifest is updated. Fold vertices and collision are unchanged, and the material is a qualitative visual approximation, not a measured cloth BRDF. The default scenes only use the new material after a new release is published and the lock file and asset link are updated.

**The curtain looks like a flat dry colour board** → the original material had only an 8×8 solid colour texture and a uniform 0.92 roughness, so fabric detail was missing → use fabric colour, normal and roughness textures with provenance digests; check the far and close views with the same measured state, lighting and camera; keep non-metallic reflection and do not raise metalness to fake a bright edge (workstation background).

The source and licence of each asset group are recorded in the `ATTRIBUTION.md` of its directory or in the manifest's `source`, `license` and `attribution` fields. Assets produced by generators (task cards, procedural blocks, collision bodies, materials) record the generator and inputs in the manifest. By licence the assets fall into these classes:

| Class | Assets |
|---|---|
| **No licence; internal use only** (attachments supplied by the user) | S2 brush (`tasks/c1/`); D1 glassware (`tasks/c2/glassware-v2/`); M2 paper cups, red ball and glass bowl (`tasks/e4/`); T3 RJ45 plug, GS105 switch, glass bowl and red ball (`plug-flat-v4`, `switch-v1`, `glass-bowl-v1`, `red-ball-v1` under `tasks/f2/`); objects rebuilt from the real-robot recording packages for R1–R9 (`tasks/r1`–`r9/real-replay-v1/`, see [real-replay.md](real-replay.md)) |
| **Neither source nor licence recorded**, treated like the previous class | P1 blocks (imported from STL files, `tasks/a1/bricks/`; the import script is not in the repository) |
| **Output of a generation service (Tripo)**, bound by the provider's terms, no CC licence | D4 bowl collision source, turntable and snacks (`common/generated/`; the bowl's appearance is the procedural porcelain bowl `tasks/e3/porcelain-bowl/`); S3 reference items (`tasks/d1/p2-reference-v1/`) and object pool (`tasks/d1/object-pool-v1/`; reference images generated with an image model, source recorded in the manifest's `provenance`); S4 products (`tasks/d2/products-material-v3/`, `products-material-v5/`; the record for v3 is in the manifest under `sources/`) |
| **CC BY-NC 4.0**, no commercial use | T1 chips (`tasks/c3/v2/`) |
| **CC BY 4.0**, attribution required | S1 board and pieces; T1 dustpan, broom, coffee beans, peanuts, wastebasket and bin; D2 goblet; T2 kettle and tea set; T3 water bottle and coasters |
| Other open licences | Piper URDF and meshes (MIT, `robot/piper/LICENSE`); S2 glyph data (Arphic Public License, `tasks/c1/handwriting/`); Poly Haven wood textures (CC0) |

Asset releases are distributed separately from the code. The first four classes must be replaced or have their terms cleared before the asset release is redistributed publicly; the repository's code does not carry them. When adding an asset, write its source and licence into the manifest; when the licence is unknown, treat it as the first class.
