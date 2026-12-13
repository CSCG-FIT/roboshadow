# Third-Party Notices

This repository incorporates or builds upon open-source components governed by
their respective licenses. All original copyright and license headers on derived
files are retained in place.

## Physics Runtime & Solvers (`third_party/solver`)

- **Newton** (Apache-2.0) — used as the scene modeling, geometry container, and
  state/control I/O layer (`newton.ModelBuilder`, `newton.Model`, `newton.State`,
  `newton.Control`, `newton.Mesh`). Several local Warp collision and kinematics
  kernels in `third_party/solver/simphysica/solvers/` retain Apache-2.0 copyright
  notices from The Newton Developers.
- **MuJoCo-Warp** (Apache-2.0) — portions of the Warp GPU rigid-body dynamics,
  constraint assembly/solve, and convex/primitive collision kernels in
  `third_party/solver/simphysica/solvers/` are derived from MuJoCo-Warp under the
  Apache-2.0 license. The upstream license text is preserved in
  [third_party/solver/simphysica/solvers/LICENSE.MuJoCo-Warp](third_party/solver/simphysica/solvers/LICENSE.MuJoCo-Warp).
  MuJoCo and MuJoCo-Warp are **not** runtime or build-time dependencies of this
  repository.
- **BrickSim** (MIT) — the snap-fit brick assembly, topology, and QP breakage
  module in `third_party/solver/simphysica/runtime/snap_fit/` is adapted from
  BrickSim. License preserved in
  [third_party/solver/simphysica/runtime/snap_fit/LICENSE.BrickSim](third_party/solver/simphysica/runtime/snap_fit/LICENSE.BrickSim).
- **Genesis** (Apache-2.0) — WCSPH fluid kernels in
  `third_party/solver/simphysica/solvers/` retain attribution and license text in
  [third_party/solver/simphysica/solvers/GENESIS_LICENSE](third_party/solver/simphysica/solvers/GENESIS_LICENSE).

## Renderer (`third_party/solver/STARR`)

- **STARR** (Apache-2.0) — Vulkan compute ray-traced PBR renderer provided via
  the nested `third_party/solver/STARR` submodule (`CSCG-FIT/STARR`). Upstream
  third-party library and shader attributions are preserved in
  `third_party/solver/STARR/NOTICE`.

## Robot & Sensor Assets

- **Intel RealSense D435i visual mesh** (Apache-2.0) — sourced from
  [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/realsense_d435i)
  with nominal optical-center offsets from RealSense ROS URDF.
