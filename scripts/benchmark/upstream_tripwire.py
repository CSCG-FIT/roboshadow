"""Fail-closed tripwire for upstream (Newton / MuJoCo-Warp) numerics.

  python upstream_tripwire.py run TASK --level L --output DIR [--mode raise|record]
      [--seed 0] [--variant 0] [--split test] [--steps 4] [--device cuda:0]
  python upstream_tripwire.py summarize DIR [DIR ...] [--markdown]

``run`` executes, in this (fresh) process, the production paths of one scene
with every numerical entry of the two upstream packages disarmed:

* every Python function whose code lives in the installed ``newton`` or
  ``mujoco_warp`` package raises before its first bytecode, unless an explicit
  allowlist rule (``PY_RULES``) admits it in the current context;
* every ``wp.launch`` / ``Launch.launch`` of a kernel whose function source lies
  in those packages raises before the launch, unless ``KERNEL_RULES`` admits it.

Interception is per code object, through CPython 3.12 ``sys.monitoring``
(PY_START). That is equivalent to wrapping every upstream function object and
all of its aliases (``from x import f`` copies, bound methods, closures,
factory-made functions, functions captured before arming), without changing
any module attribute, so the code under test runs unmodified. Raised
violations derive from ``BaseException``: production ``except Exception``
handlers cannot swallow them. Every violation is also recorded with its stack
owner, so even a swallowed one is reported.

Allowlist scopes (first matching rule wins; anything upstream that no rule
admits is denied):

``always``        containers, dataclasses, enums, attribute plumbing, imports;
``construction``  only while a model-construction frame is on the stack
                  (``ModelBuilder``, ``Mesh``/``SDF`` construction, URDF import);
``init``          only inside the environment constructor (``--init-anchor``,
                  default ``PhysicsEnvironment.__init__``) and never while a CUDA
                  graph is being captured, so nothing admitted here can become
                  part of a replayed step;
``io``            ``init`` and below ``mujoco_warp`` ``io.py`` (``put_model``).

Module bodies and class bodies executing under ``importlib`` are definitions,
not numerics, and are admitted (counted). Stages: ``build`` (environment
construction incl. graph capture), ``step`` (policy steps through
``PolicyEpisode``, i.e. graph replay where the task captures one), ``export``
(contact forces, coupling wrenches, measured snapshot), ``checkpoint``,
``replay`` (``sim_exam.episodes.replay.replay`` of the episode just recorded,
in a fresh environment), ``restore`` (fresh rebuild, checkpoint restore, one
more policy step and export). A positive control at the end calls denied
entries on purpose and must trip, proving the wire was armed.

``--mode raise`` is the acceptance mode (fail closed). ``--mode record`` lets
calls through and lists every violation of a stage chain.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

TOOL_ID = 4
TOOL_NAME = "upstream-tripwire"
UPSTREAM = ("newton", "mujoco_warp")

# Each rule: (file regex on the package-relative path, qualname regex, scope,
# reason id). First match wins. No match: denied ("numerical").
PY_RULES = [
    # Newton's MuJoCo solver: the step-path driver methods are numerics.
    (
        r"newton/_src/solvers/mujoco/solver_mujoco\.py",
        r"SolverMuJoCo\.(step|_mujoco_warp_step|_scoped_mujoco_warp_execution|"
        r"reset|_enable_rne_postconstraint|coupling_eval_\w+|"
        r"_convert_contacts_to_mjwarp|_apply_mjc_control|_update_mjc_data|"
        r"_update_newton_state|update_contacts|render_mujoco_viewer|"
        r"_set_const_0_with_physical_meaninertia)$",
        "deny",
        "driver",
    ),
    (
        r"newton/_src/solvers/mujoco/solver_mujoco\.py",
        r"SolverMuJoCo\.(__del__|_release|close_mujoco_viewer|_data_is_mjwarp|"
        r"get_max_contact_count|import_mujoco|register_custom_attributes)(\.|$)",
        "always",
        "solver_lifecycle",
    ),
    (
        r"newton/_src/solvers/mujoco/solver_mujoco\.py",
        r".*",
        "init|construction",
        "mjc_conversion",
    ),
    (r"newton/_src/solvers/mujoco/kernels\.py", r".*", "init", "mjc_conversion"),
    (r"newton/_src/solvers/flags\.py", r".*", "always", "containers"),
    (r"newton/_src/solvers/mujoco/equality\.py", r".*", "always", "custom_attributes"),
    (
        r"newton/_src/solvers/solver\.py",
        r"(SolverBase\.(device|_apply_module_options|_set_module_options)|"
        r"_set_module_options_if_changed)$",
        "always",
        "module_options",
    ),
    (
        r"newton/_src/solvers/solver\.py",
        r"SolverBase\.(__init__|_init_kinematic_state|_refresh_kinematic_state|"
        r"notify_model_changed|register_custom_attributes)$",
        "init",
        "solver_base_init",
    ),
    (r"newton/_src/sim/builder\.py", r".*", "always", "model_builder"),
    (
        r"newton/_src/sim/model\.py",
        r"Model\.(collide|contacts|_init_collision_pipeline)$",
        "deny",
        "collision_driver",
    ),
    (r"newton/_src/sim/model\.py", r"Model\.bvh_", "construction", "render_bvh"),
    (r"newton/_src/sim/model\.py", r".*", "always", "containers"),
    (r"newton/_src/sim/(state|control|enums)\.py", r".*", "always", "containers"),
    (r"newton/_src/sim/contacts\.py", r"Contacts\.(?!clear$)", "always", "containers"),
    (
        r"newton/_src/sim/graph_coloring\.py",
        r".*",
        "init|construction",
        "mjc_conversion",
    ),
    (r"newton/_src/core/types\.py", r".*", "always", "containers"),
    (r"newton/_src/geometry/(types|flags)\.py", r".*", "always", "containers"),
    (
        r"newton/_src/geometry/sdf_hydroelastic\.py",
        r"HydroelasticSDF\.Config\.",
        "always",
        "config_validation",
    ),
    (
        r"newton/_src/geometry/(inertia|utils|remesh|sdf_utils|sdf_texture|_sdf_cache)\.py",
        r".*",
        "construction",
        "construction_geometry",
    ),
    (r"newton/_src/geometry/bvh\.py", r".*", "construction", "render_bvh"),
    (r"newton/_src/math/spatial\.py", r".*", "construction", "construction_geometry"),
    (
        r"newton/_src/utils/(deprecation|benchmark|import_urdf|import_mjcf|import_usd|"
        r"import_utils|topology|heightfield|mesh|texture)\.py",
        r".*",
        "always",
        "import_and_containers",
    ),
    (r"newton/[a-z_]+\.py", r"(__getattr__|__dir__)$", "always", "reexport"),
    (
        r"mujoco_warp/_src/(types|warp_util|util_pkg)\.py",
        r".*",
        "always",
        "mjw_containers",
    ),
    (r"mujoco_warp/_src/io\.py", r".*", "init", "mjw_io"),
    (r"mujoco_warp/_src/math\.py", r"upper_trid_index$", "io", "mjw_io_index"),
    (r"mujoco_warp/__init__\.py", r".*", "always", "reexport"),
]

# Kernels: (file regex, kernel function __name__ regex, scope, reason id).
KERNEL_RULES = [
    (
        r"newton/_src/solvers/mujoco/kernels\.py",
        r"(update_\w+_kernel|sync_\w+_kernel|convert_warp_coords_to_mj_kernel)$",
        "init",
        "mjc_property_io",
    ),
    (
        r"newton/_src/geometry/(inertia|sdf_utils|sdf_texture|utils|remesh)\.py",
        r".*",
        "construction",
        "construction_geometry",
    ),
    (r"newton/_src/geometry/bvh\.py", r".*", "construction", "render_bvh"),
    (r"newton/_src/utils/mesh\.py", r".*", "construction", "mesh_topology"),
    (r"mujoco_warp/_src/io\.py", r".*", "init", "mjw_io"),
]

REASONS = {
    "config_validation": "Collision-pipeline Config dataclass: field defaults and range checks on its own options; no state, no kernels.",
    "model_builder": "newton ModelBuilder: authoring, add_*, finalize (model construction, no stepping).",
    "containers": "Model/State/Control/Contacts allocation, attribute specs, enums, flags, Mesh/SDF/"
    "Heightfield containers; State.clear_forces/assign are memset/copy. Contacts.clear is NOT admitted "
    "(it launches _clear_counters_and_bump_generation every substep).",
    "custom_attributes": "SolverMuJoCo custom-attribute declarations used by ModelBuilder.",
    "solver_lifecycle": "SolverMuJoCo destructor, viewer close, import and static queries (no numerics).",
    "mjc_conversion": "Newton -> MuJoCo model conversion inside the env constructor only (_convert_to_mjc, "
    "notify_model_changed, _update_*_properties, shape collision-group colouring, kernel factories). "
    "Their numerical callees are still checked individually; never during graph capture.",
    "module_options": "Warp module option bookkeeping of SolverBase (config, no numerics).",
    "solver_base_init": "SolverBase construction and notify_model_changed, env constructor only.",
    "render_bvh": "Model.bvh_build_* (raycast/render BVH) called by ModelBuilder.finalize; physics never "
    "reads the bvh_* arrays. Construction frames only.",
    "construction_geometry": "Mass/inertia, convex-hull remeshing, SDF build/cache and axis frames computed "
    "while ModelBuilder/Mesh/URDF construction is on the stack (model data, computed once).",
    "mesh_topology": "Mesh adjacency counting/filling for particle/cloth model construction.",
    "import_and_containers": "URDF/MJCF import, topology sort, mesh/heightfield/texture containers, "
    "deprecation and event_scope decorators.",
    "reexport": "Package-level lazy re-export (__getattr__).",
    "mjw_containers": "mujoco_warp dataclasses/enums/properties, kernel-cache and event_scope decorators, "
    "version checks.",
    "mjw_io": "mujoco_warp put_model/put_data/make_data and their kernels, env constructor only.",
    "mjw_io_index": "mujoco_warp math.upper_trid_index (integer geom-pair table index) called by put_model.",
    "mjc_property_io": "Newton update_*_kernel / sync_*_kernel / convert_warp_coords_to_mj_kernel model "
    "property and coordinate I/O into mjw_model/mjw_data, env constructor only and never captured.",
    "driver": "Newton SolverMuJoCo step-path driver (denied).",
    "collision_driver": "Newton Model collision driver (denied).",
    "numerical": "No allowlist rule: upstream numerics (denied).",
}

CONSTRUCTION_ANCHORS = (
    "newton/_src/sim/builder.py",
    "newton/_src/geometry/types.py",
    "newton/_src/utils/import_urdf.py",
    "newton/_src/utils/import_mjcf.py",
    "newton/_src/utils/import_usd.py",
)
PASS_THROUGH = (
    "/warp/",
    "/contextlib.py",
    "/functools.py",
    "<frozen importlib",
    "<string>",
)


class UpstreamNumericsTripped(BaseException):
    """An upstream numerical entry was reached while the tripwire was armed."""


class Tripwire:
    def __init__(self, mode="raise", init_anchors=()):
        if mode not in ("raise", "record"):
            raise ValueError("mode must be raise or record")
        self.mode = mode
        self.init_anchor_names = list(init_anchors)
        self.init_codes = set()
        self.stage = "setup"
        self.force_raise = False
        self.armed = False
        self.roots = []
        self._py_cache = {}
        self._kernel_cache = {}
        self.violations = collections.OrderedDict()
        self.admitted = collections.Counter()
        self.launches = collections.defaultdict(collections.Counter)
        self.graph_replays = collections.Counter()
        self.local_kernels = {}
        self.this_file = os.path.realpath(__file__)

    # -- classification -------------------------------------------------------

    def _upstream_rel(self, filename):
        for name, root in self.roots:
            if filename.startswith(root):
                return name + "/" + filename[len(root) :]
        return None

    @staticmethod
    def _match(rules, rel, name):
        # Closures, comprehensions and lambdas follow their defining function.
        name = name.split(".<locals>")[0]
        for file_re, name_re, scope, reason in rules:
            if re.fullmatch(file_re, rel) and re.match(name_re, name):
                return scope, reason
        return "deny", "numerical"

    def _classify_code(self, code):
        hit = self._py_cache.get(code)
        if hit is None:
            rel = self._upstream_rel(code.co_filename)
            if rel is None:
                hit = (None, None, None)
            else:
                qual = code.co_qualname
                if qual == "<module>":
                    hit = ("import", "module", rel)
                else:
                    scope, reason = self._match(PY_RULES, rel, qual)
                    hit = (scope, reason, f"{rel}:{qual}")
            self._py_cache[code] = hit
        return hit

    def _classify_kernel(self, kernel):
        key = id(kernel)
        hit = self._kernel_cache.get(key)
        if hit is None:
            func = getattr(kernel, "func", None)
            code = getattr(func, "__code__", None)
            rel = self._upstream_rel(code.co_filename) if code is not None else None
            name = getattr(func, "__name__", getattr(kernel, "key", "?"))
            qual = getattr(func, "__qualname__", name)
            if rel is None:
                where = short(code.co_filename) if code is not None else "?"
                hit = (None, None, f"{where}:{qual}", kernel)
            else:
                scope, reason = self._match(KERNEL_RULES, rel, name)
                hit = (scope, reason, f"{rel}:{qual}", kernel)
            self._kernel_cache[key] = hit
        return hit

    # -- context --------------------------------------------------------------

    def _context(self, frame):
        ctx = {"import": False, "init": False, "construction": False, "io": False}
        f = frame
        while f is not None:
            code = f.f_code
            fn = code.co_filename
            if fn.startswith("<frozen importlib"):
                ctx["import"] = True
            elif code in self.init_codes:
                ctx["init"] = True
            else:
                rel = self._upstream_rel(fn)
                if rel is not None:
                    if rel in CONSTRUCTION_ANCHORS:
                        ctx["construction"] = True
                    elif rel == "mujoco_warp/_src/io.py":
                        ctx["io"] = True
            f = f.f_back
        ctx["capturing"] = self._capturing()
        return ctx

    @staticmethod
    def _capturing():
        try:
            import warp._src.context as wctx

            return bool(wctx.runtime.captures)
        except Exception:
            return False

    @classmethod
    def _admits(cls, scope, ctx):
        if "|" in scope:
            results = [cls._admits(s, ctx) for s in scope.split("|")]
            ok = any(r[0] for r in results)
            return ok, None if ok else "; ".join(r[1] for r in results)
        if scope == "always":
            return True, None
        if scope == "construction":
            return ctx[
                "construction"
            ], "construction-only entry outside model construction"
        if scope in ("init", "io"):
            if not ctx["init"]:
                return False, "init-only entry outside the environment constructor"
            if ctx["capturing"]:
                return False, "init-only entry during CUDA graph capture"
            if scope == "io" and not ctx["io"]:
                return False, "io-only entry outside mujoco_warp io"
            return True, None
        return False, None

    # -- stack owners -----------------------------------------------------------

    def _owner(self, frame):
        """Nearest frame outside upstream/warp/stdlib plumbing, and the upstream entry below it."""
        entry, f = None, frame
        while f is not None:
            fn = f.f_code.co_filename
            if self._upstream_rel(fn) is not None:
                entry = f
            elif (
                not any(p in fn for p in PASS_THROUGH)
                and os.path.realpath(fn) != self.this_file
            ):
                break
            f = f.f_back
        owner = (
            f"{short(f.f_code.co_filename)}:{f.f_code.co_qualname}:{f.f_lineno}"
            if f
            else "?"
        )
        entry_s = (
            f"{self._upstream_rel(entry.f_code.co_filename)}:{entry.f_code.co_qualname}"
            if entry is not None
            else None
        )
        return owner, entry_s

    @staticmethod
    def _stack(frame, limit=14):
        out, f = [], frame
        while f is not None and len(out) < limit:
            out.append(
                f"{short(f.f_code.co_filename)}:{f.f_code.co_qualname}:{f.f_lineno}"
            )
            f = f.f_back
        return out

    def _violate(self, kind, target, reason, frame, ctx, why=None):
        owner, entry = self._owner(frame if kind == "python" else frame.f_back)
        key = (self.stage, kind, target, owner)
        v = self.violations.get(key)
        if v is None:
            v = self.violations[key] = {
                "stage": self.stage,
                "kind": kind,
                "target": target,
                "rule": reason,
                "why": why or REASONS.get(reason, reason),
                "owner": owner,
                "entry": entry,
                "capturing": ctx["capturing"],
                "count": 0,
                "stack": self._stack(frame),
                "selftest": self.force_raise,
            }
        v["count"] += 1
        if self.mode == "raise" or self.force_raise:
            raise UpstreamNumericsTripped(
                f"[{self.stage}] {kind} {target} ({v['why']}); owner {owner}; entry {entry}"
            )

    # -- monitoring callbacks -----------------------------------------------------

    def _on_start(self, code, offset):
        mon = sys.monitoring
        if code in self._launch_codes:
            self._on_launch(code, sys._getframe(1))
            return None
        if code is self._capture_launch_code:
            self.graph_replays[self.stage] += 1
            return None
        scope, reason, target = self._classify_code(code)
        if scope is None:
            return mon.DISABLE
        if scope == "always":
            self.admitted[("python", reason, "always")] += 1
            return mon.DISABLE
        frame = sys._getframe(1)
        ctx = self._context(frame)
        if ctx["import"]:
            self.admitted[("python", "import", "import")] += 1
            return None
        if scope == "import":
            # A module body outside importlib (exec/runpy): definitions only.
            self.admitted[("python", "import", "exec")] += 1
            return None
        ok, why = self._admits(scope, ctx)
        if ok:
            self.admitted[("python", reason, scope)] += 1
            return None
        self._violate("python", target, reason, frame, ctx, why)
        return None

    def _on_launch(self, code, frame):
        if code is self._launch_obj_code:
            kernel = getattr(frame.f_locals.get("self"), "kernel", None)
        else:
            kernel = frame.f_locals.get("kernel")
        if kernel is None:
            return
        scope, reason, target, _ = self._classify_kernel(kernel)
        if scope is None:
            self.launches[self.stage]["local"] += 1
            self.local_kernels.setdefault(target, kernel)
            return
        ctx = self._context(frame)
        ok, why = self._admits(scope, ctx)
        if ok:
            self.launches[self.stage]["upstream_admitted"] += 1
            self.admitted[("kernel", reason, scope)] += 1
            return
        self.launches[self.stage]["upstream_denied"] += 1
        self._violate("kernel", target, reason, frame, ctx, why)

    # -- arming ------------------------------------------------------------------

    def arm(self):
        import importlib

        import warp as wp
        import warp._src.context as wctx

        for name in UPSTREAM:
            module = importlib.import_module(name)
            root = os.path.dirname(module.__file__)
            for path in dict.fromkeys((root, os.path.realpath(root))):
                self.roots.append((name, path.rstrip("/") + "/"))
        self._launch_codes = {wctx.launch.__code__, wctx.Launch.launch.__code__}
        self._launch_obj_code = wctx.Launch.launch.__code__
        self._capture_launch_code = wctx.capture_launch.__code__
        assert wp.launch is wctx.launch, "wp.launch is not warp._src.context.launch"
        for anchor in self.init_anchor_names:
            module_name, qual = anchor.split(":")
            obj = importlib.import_module(module_name)
            for part in qual.split("."):
                obj = getattr(obj, part)
            self.init_codes.add(obj.__code__)
        mon = sys.monitoring
        if mon.get_tool(TOOL_ID) is not None:
            raise RuntimeError(f"sys.monitoring tool id {TOOL_ID} is taken")
        mon.use_tool_id(TOOL_ID, TOOL_NAME)
        mon.register_callback(TOOL_ID, mon.events.PY_START, self._on_start)
        mon.set_events(TOOL_ID, mon.events.PY_START)
        self.armed = True

    def is_armed(self):
        mon = sys.monitoring
        return (
            self.armed
            and mon.get_tool(TOOL_ID) == TOOL_NAME
            and mon.get_events(TOOL_ID) & mon.events.PY_START != 0
        )

    def disarm(self):
        mon = sys.monitoring
        if mon.get_tool(TOOL_ID) == TOOL_NAME:
            mon.set_events(TOOL_ID, 0)
            mon.register_callback(TOOL_ID, mon.events.PY_START, None)
            mon.free_tool_id(TOOL_ID)
        self.armed = False

    @contextlib.contextmanager
    def in_stage(self, name):
        previous, self.stage = self.stage, name
        try:
            yield
        finally:
            self.stage = previous

    # -- reporting -----------------------------------------------------------------

    def inventory(self):
        """Classify every function/method/kernel defined in loaded upstream modules."""
        import warp._src.context as wctx

        counts = collections.Counter()
        denied_modules = collections.Counter()
        for name, module in list(sys.modules.items()):
            path = getattr(module, "__file__", None) or ""
            rel = self._upstream_rel(path)
            if rel is None:
                continue
            counts["modules"] += 1
            for obj in list(vars(module).values()):
                if isinstance(obj, wctx.Kernel):
                    func = getattr(obj, "func", None)
                    if func is not None and func.__code__.co_filename == path:
                        scope, _ = self._match(KERNEL_RULES, rel, func.__name__)
                        counts[f"kernel:{scope}"] += 1
                    continue
                for code in _codes_of(obj, path):
                    scope, _, _ = self._classify_code(code)
                    counts[f"python:{scope}"] += 1
                    if scope == "deny":
                        denied_modules[rel] += 1
        return {
            "counts": dict(counts),
            "denied_functions_by_module": dict(denied_modules),
        }

    def inline_upstream_funcs(self):
        """Upstream @wp.func reachable from the local kernels that ran (compiled in, not launched)."""
        result = {}
        for target, kernel in self.local_kernels.items():
            found, seen = set(), set()
            _walk_refs(getattr(kernel, "adj", None), found, seen, self)
            if found:
                result[target] = sorted(found)
        return result

    def report(self):
        return {
            "violations": [
                {k: v for k, v in item.items()} for item in self.violations.values()
            ],
            "admitted": [
                {"kind": k[0], "reason": k[1], "scope": k[2], "count": n}
                for k, n in sorted(self.admitted.items())
            ],
            "launches": {k: dict(v) for k, v in self.launches.items()},
            "graph_replays": dict(self.graph_replays),
            "local_kernel_count": len(self.local_kernels),
        }


def _codes_of(obj, path):
    import types

    if isinstance(obj, types.FunctionType):
        if obj.__code__.co_filename == path:
            yield obj.__code__
        return
    if isinstance(obj, type) and getattr(obj, "__module__", None):
        for attr in list(vars(obj).values()):
            if isinstance(attr, (staticmethod, classmethod)):
                attr = attr.__func__
            if isinstance(attr, property):
                for f in (attr.fget, attr.fset, attr.fdel):
                    if (
                        isinstance(f, types.FunctionType)
                        and f.__code__.co_filename == path
                    ):
                        yield f.__code__
                continue
            if (
                isinstance(attr, types.FunctionType)
                and attr.__code__.co_filename == path
            ):
                yield attr.__code__


def _walk_refs(adj, found, seen, wire, depth=0):
    if adj is None or depth > 12:
        return
    try:
        _, _, functions = adj.get_references()
    except Exception:
        return
    for func in functions:
        if id(func) in seen:
            continue
        seen.add(id(func))
        py = getattr(func, "func", None)
        code = getattr(py, "__code__", None)
        rel = wire._upstream_rel(code.co_filename) if code is not None else None
        if rel is not None:
            found.add(f"{rel}:{py.__qualname__}")
            continue
        _walk_refs(getattr(func, "adj", None), found, seen, wire, depth + 1)
        for overload in (getattr(func, "user_overloads", None) or {}).values():
            _walk_refs(getattr(overload, "adj", None), found, seen, wire, depth + 1)


def short(filename):
    for marker in (
        "/newton/",
        "/mujoco_warp/",
        "/solver/solver/",
        "/sim_exam/",
        "/warp/",
        "/scripts/",
    ):
        i = filename.rfind(marker)
        if i >= 0:
            return filename[i + 1 :]
    return filename


# -- the production paths -------------------------------------------------------


def _contacts_summary(env):
    import numpy as np

    contacts = env.runtime.get_contacts()
    force = getattr(contacts, "force", None)
    out = {"count": int(contacts.count)}
    if force is not None and contacts.count:
        f = np.asarray(force)
        out["finite"] = bool(np.isfinite(f).all())
        out["max_force_N"] = float(np.linalg.norm(f[:, :3], axis=1).max())
    wrenches = env.runtime.get_coupling_wrenches()
    out["coupling_wrenches"] = None if wrenches is None else int(len(wrenches))
    snap = env.snapshot()
    out["snapshot_contact_pairs"] = len(snap["contacts"])
    out["snapshot_time_s"] = snap["time"]
    out["peak_contact_force_N"] = float(snap["peak_contact_force"])
    out["parent_wrench"] = any("parent_wrench" in b for b in snap["bodies"].values())
    return out


def run(args):
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} must be new or empty")
    out.mkdir(parents=True, exist_ok=True)
    repo = Path.cwd()
    result = {
        "tool": "upstream_tripwire",
        "mode": args.mode,
        "task": args.task,
        "level": args.level,
        "seed": args.seed,
        "variant": args.variant,
        "split": args.split,
        "steps": args.steps,
        "code_dir": str(repo),
        "frozen": json.loads((repo / "FROZEN.json").read_text())
        if (repo / "FROZEN.json").is_file()
        else None,
        "python": sys.version,
        "stages": {},
    }
    wire = Tripwire(args.mode, init_anchors=args.init_anchor)
    t0 = time.time()

    # App and solver imports happen before arming (module bodies only), like
    # any import; the physics starts after arming.
    import mujoco_warp
    import newton
    import numpy as np  # noqa: F401
    import warp as wp

    import solver
    from sim_exam.core.physics import PhysicsEnvironment
    from sim_exam.episodes.hold import hold_command
    from sim_exam.episodes.policy_episode import PolicyEpisode
    from sim_exam.episodes.replay import replay
    from sim_exam.tasks import generate_scene

    result["solver_file"] = solver.__file__
    result["versions"] = {
        "newton": getattr(newton, "__version__", None),
        "mujoco_warp": getattr(mujoco_warp, "__version__", None),
        "warp": wp.config.version,
    }
    wire.arm()
    result["armed"] = wire.is_armed()
    result["inventory_at_arm"] = wire.inventory()

    state = {}

    def stage(name, fn):
        record = {"ok": False}
        result["stages"][name] = record
        s0 = time.time()
        with wire.in_stage(name):
            try:
                value = fn()
                record["ok"] = True
                if value is not None:
                    record["result"] = value
            except UpstreamNumericsTripped as exc:
                record["tripped"] = str(exc)
                record["traceback"] = traceback.format_exc()[-6000:]
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["traceback"] = traceback.format_exc()[-6000:]
        record["wall_s"] = round(time.time() - s0, 1)
        print(
            f"{args.task} L{args.level} {name}: "
            f"{'ok' if record['ok'] else record.get('tripped') or record.get('error')}",
            flush=True,
        )
        return record["ok"]

    def scene_stage():
        scene = generate_scene(
            args.task, args.level, args.seed, split=args.split, variant=args.variant
        )
        state["scene"] = scene
        result["scene_hash"] = scene.scene_hash
        return {"scene_hash": scene.scene_hash}

    def build():
        env = PhysicsEnvironment(state["scene"], device=args.device)
        state["env"] = env
        solver_obj = getattr(getattr(env.runtime, "_world", None), "solver", None)
        return {
            "solver": env.solver,
            "solver_class": None
            if solver_obj is None
            else f"{type(solver_obj).__module__}.{type(solver_obj).__name__}",
            "cuda_graph": bool(env.runtime.cuda_graph_enabled),
            "contact_generation": env.metadata.get("contact_generation"),
            "mujoco_solver": env.metadata.get("mujoco_solver"),
        }

    def step():
        env = state["env"]
        episode = PolicyEpisode(
            env,
            out / "source",
            frequency=10,
            policy_id="tripwire-hold",
            action_mode="joint",
            preview_period_s=0,
        )
        state["episode"] = episode
        command = hold_command(state["scene"])
        state["command"] = command
        done = 0
        for _ in range(args.steps):
            if episode.finished:
                break
            episode.act(command)
            done += 1
        if done < 3:
            raise RuntimeError(f"only {done} policy steps executed")
        return {"policy_steps": done, "sim_time_s": env.runtime.time}

    def export():
        return _contacts_summary(state["env"])

    def checkpoint():
        env = state["env"]
        try:
            state["checkpoint"] = env.runtime.capture_checkpoint()
        except Exception as exc:
            if type(exc).__name__ != "CheckpointUnsupportedError":
                raise
            return {"supported": False, "why": str(exc)}
        return {"supported": True, "time_s": env.runtime.time}

    def close_source():
        episode = state.pop("episode")
        summary = episode.save_result(
            status="interrupted", error="tripwire: stopped after the probe steps"
        )
        state.pop("env").close()
        return {
            "action_count": summary.get("action_count"),
            "status": summary.get("status"),
        }

    def replay_stage():
        summary = replay(out / "source", out / "replay", device=args.device, hold_s=0.2)
        if summary.get("error"):
            raise RuntimeError(f"replay error: {summary['error']}")
        return {
            "status": summary.get("status"),
            "replayed_source_action_count": summary.get("replayed_source_action_count"),
            "settling_action_count": summary.get("settling_action_count"),
            "action_count": summary.get("action_count"),
        }

    def restore():
        env = PhysicsEnvironment(state["scene"], device=args.device)
        try:
            info = {"cuda_graph": bool(env.runtime.cuda_graph_enabled)}
            ckpt = state.get("checkpoint")
            if ckpt is not None:
                env.runtime.restore_checkpoint(ckpt)
                info["restored_time_s"] = env.runtime.time
            else:
                info["restored_time_s"] = None
            env.step(action=state["command"], action_mode="joint")
            info["sim_time_s"] = env.runtime.time
            info["export"] = _contacts_summary(env)
            return info
        finally:
            env.close()

    if stage("scene", scene_stage):
        built = stage("build", build)
        if built:
            if stage("step", step):
                stage("export", export)
                stage("checkpoint", checkpoint)
            if "episode" in state:
                stage("close_source", close_source)
            elif "env" in state:
                state.pop("env").close()
        if (out / "source" / "summary.json").is_file():
            stage("replay", replay_stage)
        else:
            result["stages"]["replay"] = {
                "ok": False,
                "skipped": "no recorded source episode",
            }
        stage("restore", restore)

    result["armed_at_end"] = wire.is_armed()
    result["selftest"] = selftest(wire)
    result["inventory_at_end"] = wire.inventory()
    wire.disarm()
    result.update(wire.report())
    try:
        result["inline_upstream_wp_funcs"] = wire.inline_upstream_funcs()
    except Exception as exc:
        result["inline_upstream_wp_funcs_error"] = repr(exc)
    result["wall_s"] = round(time.time() - t0, 1)
    stages_ok = all(s.get("ok") for s in result["stages"].values())
    real = [v for v in result["violations"] if not v["selftest"]]
    result["violation_count"] = len(real)
    if not result["selftest"]["passed"] or not result["armed_at_end"]:
        verdict = "tripwire-not-armed"
    elif real:
        verdict = "tripped"
    elif not stages_ok:
        verdict = "error"
    else:
        verdict = "clean"
    result["verdict"] = verdict
    (out / "tripwire.json").write_text(json.dumps(result, indent=1, default=str))
    print(
        f"{args.task} L{args.level} verdict={verdict} violations={len(real)}",
        flush=True,
    )
    return 0 if verdict == "clean" else 1


def selftest(wire):
    """Positive control: denied entries must trip now (forced raise, nothing executes)."""
    import mujoco_warp._src.forward as mjw_forward
    import newton._src.sim.collide as collide
    import newton._src.sim.contacts as contacts
    import newton._src.solvers.mujoco.kernels as mjc_kernels
    import warp as wp

    probes = {
        "python mujoco_warp forward.step": lambda: mjw_forward.step(None, None),
        "python newton CollisionPipeline.collide": lambda: (
            collide.CollisionPipeline.collide(None, None, None)
        ),
        "python newton Contacts.clear": lambda: contacts.Contacts.clear(None),
        "kernel newton _clear_counters_and_bump_generation": lambda: wp.launch(
            contacts._clear_counters_and_bump_generation, dim=1, inputs=[]
        ),
        "kernel init-only update_body_properties_kernel outside init": lambda: (
            wp.launch(mjc_kernels.update_body_properties_kernel, dim=1, inputs=[])
        ),
    }
    out = {}
    with wire.in_stage("selftest"):
        wire.force_raise = True
        try:
            for name, probe in probes.items():
                try:
                    probe()
                    out[name] = "NOT TRIPPED (returned)"
                except UpstreamNumericsTripped:
                    out[name] = "tripped"
                except Exception as exc:
                    out[name] = f"NOT TRIPPED ({type(exc).__name__}: {exc})"
        finally:
            wire.force_raise = False
    # The compile-time reference walker must see upstream @wp.func calls where
    # they exist (an upstream kernel calling upstream functions).
    import newton._src.geometry.inertia as inertia

    found = set()
    _walk_refs(inertia.compute_solid_mesh_inertia.adj, found, set(), wire)
    out["walker finds triangle_inertia in compute_solid_mesh_inertia"] = (
        "tripped"
        if any(f.endswith(":triangle_inertia") for f in found)
        else f"NOT FOUND {sorted(found)}"
    )
    return {"passed": all(v == "tripped" for v in out.values()), "probes": out}


# -- summary (stdlib only; runs on the host python) ----------------------------------


def summarize(args):
    rows, distinct = [], collections.OrderedDict()
    for root in args.dirs:
        for path in sorted(Path(root).glob("**/tripwire.json")):
            r = json.loads(path.read_text())
            build = r["stages"].get("build", {}).get("result", {})
            first = next(
                (
                    f"{name}: {s['tripped'][:160]}"
                    for name, s in r["stages"].items()
                    if s.get("tripped")
                ),
                "",
            )
            rows.append(
                {
                    "path": str(path.parent),
                    "task": r["task"],
                    "level": r["level"],
                    "mode": r["mode"],
                    "solver": (r.get("frozen") or {}).get("solver", "?")[:8],
                    "scene_hash": (r.get("scene_hash") or "")[:12],
                    "verdict": r["verdict"],
                    "violations": r.get("violation_count"),
                    "stages": " ".join(
                        f"{n}={'ok' if s.get('ok') else ('TRIP' if s.get('tripped') else 'ERR')}"
                        for n, s in r["stages"].items()
                        if n != "scene"
                    ),
                    "solver_class": build.get("solver_class"),
                    "cuda_graph": build.get("cuda_graph"),
                    "graph_replays": r.get("graph_replays", {}),
                    "selftest": r["selftest"]["passed"],
                    "first_trip": first,
                    "inline": sum(
                        len(v) for v in r.get("inline_upstream_wp_funcs", {}).values()
                    ),
                }
            )
            for v in r.get("violations", []):
                if v["selftest"]:
                    continue
                key = (v["kind"], v["target"], v["owner"].rsplit(":", 1)[0], v["why"])
                d = distinct.setdefault(
                    key,
                    {"tasks": set(), "stages": set(), "count": 0, "entry": v["entry"]},
                )
                d["tasks"].add(f"{r['task']}-L{r['level']}/{r['mode']}")
                d["stages"].add(v["stage"])
                d["count"] += v["count"]
    if args.markdown:
        print(
            "| task | mode | solver | scene | verdict | viol. | stages | graph replays | selftest |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for x in rows:
            print(
                f"| {x['task']} L{x['level']} | {x['mode']} | {x['solver']} | {x['scene_hash']} | "
                f"{x['verdict']} | {x['violations']} | {x['stages']} | {x['graph_replays']} | "
                f"{x['selftest']} |"
            )
        print()
        print("| kind | target | owner | why | stages | n | tasks |")
        print("|---|---|---|---|---|---|---|")
        for (kind, target, owner, why), d in distinct.items():
            print(
                f"| {kind} | {target} | {owner} | {why[:60]} | {','.join(sorted(d['stages']))} | "
                f"{d['count']} | {len(d['tasks'])}: {' '.join(sorted(d['tasks']))} |"
            )
    else:
        print(
            json.dumps(
                {
                    "runs": rows,
                    "distinct": [
                        {
                            "kind": k[0],
                            "target": k[1],
                            "owner": k[2],
                            "why": k[3],
                            "stages": sorted(d["stages"]),
                            "count": d["count"],
                            "entry": d["entry"],
                            "tasks": sorted(d["tasks"]),
                        }
                        for k, d in distinct.items()
                    ],
                },
                indent=1,
            )
        )
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--level", type=int, default=1)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--variant", type=int, default=0)
    r.add_argument("--split", default="test")
    r.add_argument("--steps", type=int, default=4)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--mode", choices=["raise", "record"], default="raise")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument(
        "--init-anchor",
        action="append",
        default=None,
        help="module:qualname of the environment constructor (repeatable)",
    )
    s = sub.add_parser("summarize")
    s.add_argument("dirs", nargs="+", type=Path)
    s.add_argument("--markdown", action="store_true")
    args = p.parse_args(argv)
    if args.command == "run":
        if args.init_anchor is None:
            args.init_anchor = ["sim_exam.core.physics:PhysicsEnvironment.__init__"]
        return run(args)
    return summarize(args)


if __name__ == "__main__":
    sys.exit(main())
