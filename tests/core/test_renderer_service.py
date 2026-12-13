"""Service selection must not import a local native renderer or alter poses."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from sim_exam.core import vulkan


@pytest.fixture(autouse=True)
def isolated_native_pool(monkeypatch):
    monkeypatch.setattr(vulkan, "_NATIVE", None)
    monkeypatch.setattr(vulkan, "_NATIVE_DEVICE", None)
    monkeypatch.setattr(vulkan, "_NATIVE_LEASED", False)


class _FakeStruct:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def set_pose_row_major(self, mat):
        self.pose_row_major = np.asarray(mat, dtype=np.float32).copy()

    def set_response_lut(self, lut):
        self.response_lut = np.asarray(lut, dtype=np.uint8).copy()


class FakeSimOpticaRenderer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.calls = [("init", cfg.width, cfg.height)]
        self.is_closed = False
        self.samples = 0
        self.frames = 0
        self._next_mesh = 100
        self._next_inst = 200

    def clear_scene(self):
        self.calls.append(("clear",))

    def set_lights(self, lights):
        self.calls.append(("lights", len(lights)))

    def set_environment(self, env):
        self.calls.append(("env", env.enabled))

    def set_tonemap(self, tm):
        self.calls.append(("tonemap", tm.exposure))

    def load_glb(self, path):
        self.calls.append(("load_glb", path))
        mid = self._next_mesh
        self._next_mesh += 1
        return [mid]

    def add_instance(self, mesh_id, matrix, visible=True):
        iid = self._next_inst
        self._next_inst += 1
        self.calls.append(("add_instance", iid, mesh_id, visible))
        return iid

    def set_instance_transforms(self, handles, matrices):
        for h, m in zip(handles, matrices, strict=True):
            self.calls.append(
                ("transform", int(h), np.asarray(m, dtype=np.float32).copy())
            )

    def render_views(self, views, budget, aovs=()):
        del aovs
        for v in views:
            self.samples += int(budget.indirect_samples)
            self.frames += 1
            self.calls.append(
                ("render", int(budget.indirect_samples), int(budget.max_surface_index))
            )
        return {
            "rgb": [np.zeros((v.height, v.width, 3), dtype=np.uint8) for v in views],
            "aovs": [{} for _ in views],
        }

    def reset_stats(self):
        self.samples = 0
        self.frames = 0

    def stats(self):
        return SimpleNamespace(
            output_frames=self.frames,
            path_samples=self.samples,
            dlss_evaluations=self.frames,
            history_commits=self.frames,
            dynamic_blas_refits=0,
            dynamic_blas_builds=0,
        )

    def reset_history(self, camera_id=""):
        self.calls.append(("reset_history", camera_id))

    def close(self):
        self.is_closed = True
        self.calls.append(("close",))


def make_fake_simoptica_module():
    return SimpleNamespace(
        RendererConfig=_FakeStruct,
        DenoiserMode=SimpleNamespace(OFF=0, DLSS_RR=1),
        LightSpec=_FakeStruct,
        LightType=lambda x: int(x),
        EnvironmentSpec=_FakeStruct,
        TonemapSpec=_FakeStruct,
        TonemapMethod=lambda x: int(x),
        MaterialSpec=_FakeStruct,
        AlphaMode=SimpleNamespace(OPAQUE=0, MASK=1, BLEND=2),
        CameraSpec=_FakeStruct,
        RenderBudget=_FakeStruct,
        Renderer=FakeSimOpticaRenderer,
    )


class FakeServiceClient:
    def __init__(self, backend="simoptica", renderer_config=None, **_kwargs):
        self.backend = backend
        self.renderer_config = dict(renderer_config or {})
        self.worker_pid = 4321
        self.session_lease = "lease-1"
        self.calls = []
        self.samples = 0
        self.frames = 0
        self._next_mesh = 100
        self._next_inst = 200

    def clear_scene(self):
        self.calls.append(("clear",))

    def set_lights(self, lights):
        self.calls.append(("lights", len(lights)))

    def set_environment(self, env):
        self.calls.append(("env", env["enabled"]))

    def set_tonemap(self, tm):
        self.calls.append(("tonemap", tm["exposure"], tm["method"]))

    def load_glb(self, path):
        self.calls.append(("load_glb", path))
        mid = self._next_mesh
        self._next_mesh += 1
        return [mid]

    def add_instance(self, mesh_id, matrix, visible=True):
        iid = self._next_inst
        self._next_inst += 1
        self.calls.append(("add_instance", iid, mesh_id, visible))
        return iid

    def set_instance_transforms(self, handles, matrices):
        for h, m in zip(handles, matrices, strict=True):
            self.calls.append(
                ("transform", int(h), np.asarray(m, dtype=np.float32).copy())
            )

    def create_material(self, spec):
        self.calls.append(("create_material", spec))
        return 301

    def add_mesh(self, pos, idx, nrm, uvs, mat_id, dynamic=False):
        del pos, idx, nrm, uvs, mat_id
        mid = self._next_mesh
        self._next_mesh += 1
        self.calls.append(("add_mesh", mid, dynamic))
        return mid

    def update_mesh_vertices(self, mesh_id, pos, nrm=None):
        del nrm
        self.calls.append(("update_mesh_vertices", int(mesh_id), tuple(pos.shape)))

    def set_instance_visible(self, inst_id, visible):
        self.calls.append(("visible", int(inst_id), bool(visible)))

    def render_views(self, views, budget, aovs=()):
        del aovs
        for v in views:
            assert (
                isinstance(v["pose_row_major"], list) and len(v["pose_row_major"]) == 4
            )
            self.samples += int(budget["indirect_samples"])
            self.frames += 1
            self.calls.append(
                (
                    "render",
                    int(budget["indirect_samples"]),
                    int(budget["max_surface_index"]),
                )
            )
        return {
            "rgb": [
                np.zeros((v["height"], v["width"], 3), dtype=np.uint8) for v in views
            ],
            "aovs": [{} for _ in views],
        }

    def reset_stats(self):
        self.samples = 0
        self.frames = 0

    def stats(self):
        return {
            "output_frames": self.frames,
            "path_samples": self.samples,
            "dlss_evaluations": self.frames,
            "history_commits": self.frames,
            "dynamic_blas_refits": 0,
            "dynamic_blas_builds": 0,
        }

    def reset_history(self, camera_id=""):
        self.calls.append(("reset_history", camera_id))

    def close(self):
        self.calls.append(("close",))


def test_static_world_glbs_keep_bytes_and_separate_native_texture_namespaces(
    monkeypatch, tmp_path
):
    assets = tmp_path / "assets"
    assets.mkdir()
    names = ["light-a.glb", "light-b.glb"]
    for index, name in enumerate(names, 1):
        (assets / name).write_bytes(
            trimesh.creation.box(extents=[index, 1, 1]).export(file_type="glb")
        )
    monkeypatch.setenv("SIM_EXAM_ASSETS", str(assets))
    monkeypatch.setattr(
        vulkan, "import_renderer", lambda _: make_fake_simoptica_module()
    )
    scene = SimpleNamespace(
        metadata={"offline_world_meshes": names}, bodies=[], assets={}, robots=[]
    )
    with vulkan.OfflineSceneRenderer(
        scene, (), tmp_path / "render", width=32, height=24
    ) as renderer:
        paths = [Path(entry["path"]) for entry in renderer.mesh_files]
        assert len({path.parent for path in paths}) == 2
        for path, name in zip(paths, names, strict=True):
            assert path.read_bytes() == (assets / name).read_bytes()
        renderer.capture({}, eye=[1, -1, 1], center=[0, 0, 0])
        transforms = [c[2] for c in renderer.renderer.raw.calls if c[0] == "transform"]
        assert transforms
        for matrix in transforms:
            np.testing.assert_array_equal(matrix, vulkan.Z_TO_Y)
    assert scene.bodies == []


def scene_without_native_assets(monkeypatch):
    monkeypatch.setattr(
        vulkan,
        "VisualMotion",
        lambda _: SimpleNamespace(parts={}, update=lambda _: {}),
    )
    monkeypatch.setattr(vulkan, "robot_visuals", lambda *_: [])
    monkeypatch.setattr(vulkan, "render_asset", lambda _: {})
    monkeypatch.setattr(vulkan, "cache_glb", lambda *_: None)
    return SimpleNamespace(
        metadata={},
        bodies=[{"id": "box", "asset_id": "box_asset"}],
        assets={"box_asset": {}},
    )


def _write_service_endpoint(path: Path) -> Path:
    path.write_text(
        json.dumps({"mode": "supervised", "backend": "simoptica"}), encoding="utf-8"
    )
    return path


def test_service_batches_scene_and_preserves_measured_transform(monkeypatch, tmp_path):
    scene = scene_without_native_assets(monkeypatch)
    monkeypatch.setattr(
        vulkan,
        "import_renderer",
        lambda *_: (_ for _ in ()).throw(AssertionError("native import")),
    )
    monkeypatch.setitem(
        sys.modules,
        "simoptica_service",
        SimpleNamespace(SimOpticaServiceClient=FakeServiceClient),
    )
    with pytest.raises(FileNotFoundError):
        vulkan.OfflineSceneRenderer(
            scene,
            (),
            tmp_path,
            width=32,
            height=24,
            renderer_root=tmp_path,
            renderer_service=tmp_path / "missing.json",
        )
    endpoint = _write_service_endpoint(tmp_path / "endpoint.json")
    with vulkan.OfflineSceneRenderer(
        scene,
        (),
        tmp_path,
        width=32,
        height=24,
        renderer_root=tmp_path,
        renderer_service=endpoint,
    ) as renderer:
        assert renderer.bindings == [(1, "box")]
        # Verify deformable parity on service session (MeasuredSoftMeshes contract)
        mh = renderer.renderer.add_mesh(
            np.zeros((3, 3), np.float32),
            np.array([[0, 1, 2]], np.uint32),
            dynamic=True,
        )
        ih = renderer.renderer.add_instance(mh, vulkan.Z_TO_Y)
        assert renderer.renderer.update_mesh_vertices(mh, np.ones((3, 3), np.float32))
        # The service gets what the in-process session sets: the scene's own
        # tonemap method value, and blending for a see-through material.
        calls = renderer.renderer._client.calls
        method = renderer.project["tonemapping"]["method"]
        assert next(c for c in calls if c[0] == "tonemap")[2] == method == 2
        renderer.renderer.add_mesh(
            np.zeros((3, 3), np.float32),
            np.array([[0, 1, 2]], np.uint32),
            material={"base_color": [1.0, 1.0, 1.0, 0.5]},
        )
        assert calls[-2][1]["alpha_mode"] == "BLEND"
        renderer.renderer.set_instance_visible(ih, True)
        pose = [1, 2, 3, 0, 0, 0, 1]
        pixels = renderer.capture(
            {"box": pose},
            eye=[1, -1, 1],
            center=[0, 0, 0],
            spp=2,
            response={"white_balance": [1.1, 1.0, 0.9], "exposure": 1.2},
        )
        assert pixels.shape == (24, 32, 4)
        transform = next(
            c for c in renderer.renderer._client.calls if c[0] == "transform"
        )
        np.testing.assert_array_equal(transform[2], vulkan.renderer_matrix(pose))
        client = renderer.renderer._client
    assert client.calls[-1] == ("close",)


def test_default_reuses_context_and_releases_scene(monkeypatch, tmp_path):
    scene = scene_without_native_assets(monkeypatch)
    monkeypatch.setattr(
        vulkan, "import_renderer", lambda _: make_fake_simoptica_module()
    )
    with vulkan.OfflineSceneRenderer(
        scene, (), tmp_path, width=32, height=24
    ) as renderer:
        assert renderer.bindings == [(1, "box")]
        assert renderer.renderer.raw.calls[0] == ("init", 32, 24)
        native = renderer.renderer
    assert native.raw.calls[-1] == ("clear",)
    assert ("close",) not in native.raw.calls
    with pytest.raises(RuntimeError, match="new process"):
        vulkan.acquire_renderer(32, 24, cuda_device=1)
    with vulkan.OfflineSceneRenderer(scene, (), tmp_path, width=32, height=24) as again:
        assert again.renderer is native
        with pytest.raises(RuntimeError, match="Close the active"):
            vulkan.acquire_renderer(32, 24)
    assert sum(c[0] == "init" for c in native.raw.calls) == 1


@pytest.mark.parametrize("spp", [1, 4, 64])
@pytest.mark.parametrize("service", [False, True])
def test_four_warmup_frames_once_at_first_measured_pose(
    monkeypatch, tmp_path, spp, service
):
    scene = scene_without_native_assets(monkeypatch)
    monkeypatch.setattr(
        vulkan, "import_renderer", lambda _: make_fake_simoptica_module()
    )
    monkeypatch.setitem(
        sys.modules,
        "simoptica_service",
        SimpleNamespace(SimOpticaServiceClient=FakeServiceClient),
    )
    endpoint = _write_service_endpoint(tmp_path / "endpoint.json") if service else None
    with vulkan.OfflineSceneRenderer(
        scene,
        (),
        tmp_path,
        width=32,
        height=24,
        renderer_root=tmp_path,
        renderer_service=endpoint,
    ) as renderer:
        pose = [1, 2, 3, 0, 0, 0, 1]
        for _ in range(2):
            renderer.capture({"box": pose}, eye=[1, -1, 1], center=[0, 0, 0], spp=spp)
        calls = (
            renderer.renderer._client.calls if service else renderer.renderer.raw.calls
        )
        assert [c[:2] for c in calls if c[0] == "render"] == [("render", spp)] * 6
        assert len([c for c in calls if c[0] == "transform"]) == 1
        assert next(i for i, c in enumerate(calls) if c[0] == "transform") < next(
            i for i, c in enumerate(calls) if c[0] == "render"
        )
        assert renderer.warmup["render_stats"]["path_samples"] == 4 * spp
        assert renderer.warmup["render_stats"]["dlss_evaluations"] == 4
        assert renderer.renderer.render_stats()["path_samples"] == 2 * spp
        assert renderer.renderer.render_stats()["dlss_evaluations"] == 2


@pytest.mark.parametrize("service", [False, True])
def test_default_lighting_overrides_scene_settings_without_mutating_scene(
    monkeypatch, tmp_path, service
):
    scene = scene_without_native_assets(monkeypatch)
    original = {"renderer": {"rtxMaxBounces": 8, "ddgi": {"enabled": True}}}
    scene.metadata["offline_project"] = original
    monkeypatch.setattr(
        vulkan, "import_renderer", lambda _: make_fake_simoptica_module()
    )
    monkeypatch.setitem(
        sys.modules,
        "simoptica_service",
        SimpleNamespace(SimOpticaServiceClient=FakeServiceClient),
    )
    endpoint = _write_service_endpoint(tmp_path / "endpoint.json") if service else None
    with vulkan.OfflineSceneRenderer(
        scene,
        (),
        tmp_path,
        width=32,
        height=24,
        renderer_root=tmp_path,
        renderer_service=endpoint,
    ) as renderer:
        renderer.capture(
            {"box": [0, 0, 0, 0, 0, 0, 1]}, eye=[1, -1, 1], center=[0, 0, 0]
        )
        assert renderer.renderer.render_stats()["path_samples"] == 4
        assert renderer.project["renderer"]["rtxMaxBounces"] == 8
        assert not renderer.project["renderer"]["ddgi"]["enabled"]
        assert not (tmp_path / "studio.vkgs").exists()
    assert original == {"renderer": {"rtxMaxBounces": 8, "ddgi": {"enabled": True}}}


@pytest.mark.parametrize("project_bounces", [None, 8, 32])
def test_offline_bounces_cover_the_drawn_water_material(
    monkeypatch, tmp_path, project_bounces
):
    # Review stills of T2 drew clear water black at the project's one bounce.
    scene = scene_without_native_assets(monkeypatch)
    scene.assets["box_asset"]["dynamic_material"] = {"ior": 1.333, "max_bounces": 16}
    if project_bounces:
        scene.metadata["offline_project"] = {
            "renderer": {"rtxMaxBounces": project_bounces}
        }
    monkeypatch.setattr(
        vulkan, "import_renderer", lambda _: make_fake_simoptica_module()
    )
    with vulkan.OfflineSceneRenderer(
        scene, (), tmp_path, width=32, height=24, renderer_root=tmp_path
    ) as renderer:
        assert renderer.max_bounce_index == max(16, project_bounces or 1)
        assert (
            renderer.project["renderer"]["rtxMaxBounces"] == renderer.max_bounce_index
        )
        assert not (tmp_path / "studio.vkgs").exists()


def test_policy_renderer_render_views_into_reuses_buffers_and_returns_owned_rgb():
    from sim_exam.core.policy_renderer import PolicyRenderer

    source_frames = {
        "cam_0": np.full((6, 8, 3), [10, 20, 30], dtype=np.uint8),
        "cam_1": np.full((6, 8, 3), [40, 50, 60], dtype=np.uint8),
        "cam_2": np.full((6, 8, 3), [70, 80, 90], dtype=np.uint8),
    }

    class FakeSession:
        def __init__(self):
            self.frames = 0
            self.buffer_ptrs = []

        def set_instance_visible(self, *_):
            pass

        def set_instance_transforms(self, *_):
            return True

        def make_camera_spec(self, camera_id, width, height, *_args, **_kwargs):
            return SimpleNamespace(camera_id=camera_id, width=width, height=height)

        def make_budget(self, spp=4, **_kwargs):
            return SimpleNamespace(indirect_samples=spp)

        def render_views_into(self, views, budget, out_buffers, aovs=()):
            del budget, aovs
            ptrs = []
            for v, buf in zip(views, out_buffers, strict=True):
                assert buf.flags.c_contiguous and buf.flags.writeable
                ptrs.append(buf.__array_interface__["data"][0])
                buf[...] = source_frames[v.camera_id]
                self.frames += 1
            self.buffer_ptrs.append(tuple(ptrs))
            return {"aovs": [{} for _ in views]}

        def reset_render_stats(self):
            self.frames = 0

        def render_stats(self):
            return {
                "output_frames": self.frames,
                "path_samples": self.frames * 4,
                "dlss_evaluations": self.frames,
                "history_commits": self.frames,
            }

        def reset_history(self, *_):
            pass

    pr = PolicyRenderer.__new__(PolicyRenderer)
    pr.renderer = FakeSession()
    pr.max_bounce_index = 1
    pr.size = (8, 6)
    pr.handles = []
    pr.parents = np.array([], dtype=int)
    pr.previous_poses = {}
    pr.visible = np.array([], dtype=np.int32)
    pr.warmup = []
    pr.warmed_up = True
    pr.revision = 0
    pr.previous_key = None
    pr.previous_rgb = None
    pr.gbuffers = {}
    pr.timings = []
    pr._rgb_buffers = {}
    pr.stats = dict.fromkeys(
        ["output_frames", "path_samples", "dlss_evaluations", "history_commits"], 0
    )
    intr = {"fx": 10.0, "fy": 10.0, "cx": 4.0, "cy": 3.0}
    pr.cameras = [
        {"id": f"cam_{i}", "width": 8, "height": 6, "intrinsics": intr}
        for i in range(3)
    ]
    matrices = {c["id"]: np.eye(4) for c in pr.cameras}
    first = pr.capture(matrices, np.zeros((0, 7)), np.array([], dtype=np.int32), 1)
    second = pr.capture(matrices, np.zeros((0, 7)), np.array([], dtype=np.int32), 2)
    assert pr.renderer.buffer_ptrs[0] == pr.renderer.buffer_ptrs[1]
    for cam_id, expected in source_frames.items():
        np.testing.assert_array_equal(first[cam_id], expected)
        np.testing.assert_array_equal(second[cam_id], expected)
    # Returned arrays are owned copies independent of internal staging buffers.
    pr._rgb_buffers["cam_2"].fill(0)
    assert first["cam_2"][0, 0].tolist() == [70, 80, 90]


def test_policy_renderer_repeated_texture_update_with_same_uv_is_in_place():
    from sim_exam.core.policy_renderer import PolicyRenderer

    class TextureSpySession:
        def __init__(self):
            self.created = 0
            self.updated = 0
            self.meshes_added = 0

        def create_texture(self, pixels, *, srgb=True):
            del pixels, srgb
            self.created += 1
            return self.created

        def update_texture(self, tex_id, pixels):
            del tex_id, pixels
            self.updated += 1

        def add_mesh(self, *_args, **_kwargs):
            self.meshes_added += 1
            return self.meshes_added

        def add_instance(self, mesh_handle, *_args, **_kwargs):
            return mesh_handle

        def remove_instance(self, *_):
            pass

        def remove_mesh(self, *_):
            pass

        def destroy_texture(self, *_):
            pass

    mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.01])
    pr = PolicyRenderer.__new__(PolicyRenderer)
    pr.renderer = TextureSpySession()
    pr.labels = ("paper",)
    pr.meshes = [mesh]
    pr.handles = [1]
    pr.dynamic = {}
    pr.dynamic_textures = {}
    pr.dynamic_texture_uvs = {}
    pr.texture_keys = {}
    pr.visible = None
    pr.revision = 0

    uv = np.zeros((len(mesh.faces) * 3, 2), dtype=np.float32)
    for step in range(5):
        img = np.full((4, 4, 3), step * 0.1, dtype=np.float32)
        pr.set_texture("paper", img, uv)
    # First call builds dynamic textured mesh; next 4 updates reuse the exact texture in-place.
    assert pr.renderer.created == 1
    assert pr.renderer.meshes_added == 1
    assert pr.renderer.updated == 4


def test_simoptica_service_session_real_worker_protocol_roundtrip(tmp_path):
    """Exercise SimOpticaServiceSession against the real simoptica_service worker subprocess."""
    from sim_exam import paths

    renderer_dir = paths.renderer_root()
    if not (renderer_dir / "python" / "simoptica_service" / "worker.py").is_file():
        pytest.skip(
            "SimOptica python/simoptica_service checkout not present at renderer_root()"
        )

    endpoint = tmp_path / "supervised.json"
    endpoint.write_text(
        json.dumps({"mode": "supervised", "backend": "mock"}), encoding="utf-8"
    )
    glb_path = tmp_path / "box.glb"
    glb_path.write_bytes(
        trimesh.creation.box(extents=[0.2, 0.2, 0.2]).export(file_type="glb")
    )

    session = vulkan.SimOpticaServiceSession(
        endpoint, 32, 24, renderer_root=renderer_dir
    )
    try:
        handles = session.prepare(
            vulkan.studio_project(),
            [{"path": str(glb_path), "label": "box"}],
            32,
            24,
            vulkan.EXPORTER_VERSION,
        )
        assert len(handles) == 1
        assert session.set_instance_transform(handles[0], vulkan.Z_TO_Y)
        mh = session.add_mesh(
            np.zeros((3, 3), np.float32),
            np.array([[0, 1, 2]], np.uint32),
            dynamic=True,
        )
        ih = session.add_instance(mh, vulkan.Z_TO_Y)
        assert session.update_mesh_vertices(mh, np.ones((3, 3), np.float32))
        assert session.set_instance_visible(ih, True)
        assert not session.set_instance_visible(999999, True)
        assert session.add_point_light([0.0, 1.0, 0.5], [1.0, 1.0, 1.0], 25.0) >= 0
        cam = session.make_camera_spec(
            "top",
            32,
            24,
            np.eye(4, dtype=np.float32),
            {"fx": 20.0, "fy": 20.0, "cx": 16.0, "cy": 12.0},
            response={"white_balance": [1.1, 1.0, 0.9], "exposure": 1.2},
        )
        assert "response_lut_b64" in cam
        assert len(cam["pose_row_major"]) == 4
        res = session.render_views([cam], session.make_budget(spp=2, dlss=False))
        assert res["rgb"][0].shape == (24, 32, 3)
        assert session.render_stats()["output_frames"] == 1
    finally:
        session.close()
