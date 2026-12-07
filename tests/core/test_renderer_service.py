"""Service selection must not import a local native renderer or alter poses."""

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


class FakeRenderer:
    def __init__(self, *args):
        self.calls = []
        self.timings = {}
        self.metadata = {}
        self.samples = 0
        self.frames = 0
        self.pending = False

    def init(self, width, height, *, cuda_device=None):
        self.calls.append(("init", width, height))
        return True

    def clear_scene(self):
        self.calls.append(("clear",))

    def resize(self, width, height):
        pass

    def load_scene(self, path):
        self.calls.append(("load_scene", path))
        return True

    def load_mesh_file(self, path):
        self.calls.append(("load_mesh_file", path))
        return 7

    def prepare(self, project, meshes, width, height, version):
        self.calls.append(("prepare", project, meshes, width, height, version))
        return [17] * len(meshes)

    def set_instance_transform(self, *args):
        self.calls.append(("transform", *args))
        return True

    def set_camera_lookat(self, *args):
        self.calls.append(("camera", *args))

    def set_camera_intrinsics(self, **kwargs):
        self.calls.append(("intrinsics", kwargs))

    def set_pipeline(self, *_):
        pass

    def set_lighting(self, *_):
        pass

    def set_shadows(self, *_):
        pass

    def set_dlss(self, *_):
        pass

    def configure_ddgi(self, **config):
        self.calls.append(("ddgi", config))

    def configure_smrt(self, enabled):
        self.calls.append(("smrt", enabled))

    def render_lighting(self, direct, spp, *, update_ddgi, adaptive_indirect):
        assert direct == 1 and not update_ddgi and not adaptive_indirect
        assert not self.pending, "previous service buffer must be acknowledged"
        self.pending = True
        self.samples += spp
        self.frames += 1
        self.calls.append(("render", spp))

    def readback_rgba(self):
        self.pending = False
        return np.zeros((24, 32, 4), dtype=np.uint8)

    def reset_render_stats(self):
        self.samples = self.frames = 0

    def render_stats(self):
        return {"path_samples": self.samples, "dlss_evaluations": self.frames}

    def shutdown(self):
        self.calls.append(("release",))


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
        vulkan,
        "import_renderer",
        lambda _: SimpleNamespace(OfflineRenderer=FakeRenderer),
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
        transforms = [c[2] for c in renderer.renderer.calls if c[0] == "transform"]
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


def test_service_batches_scene_and_preserves_measured_transform(monkeypatch, tmp_path):
    scene = scene_without_native_assets(monkeypatch)
    monkeypatch.setattr(
        vulkan,
        "import_renderer",
        lambda *_: (_ for _ in ()).throw(AssertionError("native import")),
    )
    monkeypatch.setitem(
        sys.modules, "renderer_service", SimpleNamespace(RemoteRenderer=FakeRenderer)
    )
    with vulkan.OfflineSceneRenderer(
        scene,
        (),
        tmp_path,
        width=32,
        height=24,
        renderer_root=tmp_path,
        renderer_service=tmp_path / "endpoint.json",
    ) as renderer:
        assert renderer.bindings == [(17, "box")]
        assert renderer.renderer.calls[0][0] == "prepare"
        pose = [1, 2, 3, 0, 0, 0, 1]
        pixels = renderer.capture(
            {"box": pose}, eye=[1, -1, 1], center=[0, 0, 0], spp=2
        )
        assert pixels.shape == (24, 32, 4)
        transform = next(c for c in renderer.renderer.calls if c[0] == "transform")
        np.testing.assert_array_equal(transform[2], vulkan.renderer_matrix(pose))
        assert transform[1] == 17
        native = renderer.renderer
    assert native.calls[-1] == ("release",)


def test_default_reuses_context_and_releases_scene(monkeypatch, tmp_path):
    scene = scene_without_native_assets(monkeypatch)
    monkeypatch.setattr(
        vulkan,
        "import_renderer",
        lambda _: SimpleNamespace(OfflineRenderer=FakeRenderer),
    )
    with vulkan.OfflineSceneRenderer(
        scene, (), tmp_path, width=32, height=24
    ) as renderer:
        assert renderer.bindings == [(7, "box")]
        assert renderer.renderer.calls[0] == ("init", 32, 24)
        assert not any(c[0] == "prepare" for c in renderer.renderer.calls)
        native = renderer.renderer
    assert native.calls[-1] == ("clear",)
    assert ("release",) not in native.calls
    with pytest.raises(RuntimeError, match="new process"):
        vulkan.acquire_renderer(32, 24, cuda_device=1)
    with vulkan.OfflineSceneRenderer(scene, (), tmp_path, width=32, height=24) as again:
        assert again.renderer is native
        with pytest.raises(RuntimeError, match="Close the active"):
            vulkan.acquire_renderer(32, 24)
    assert sum(c[0] == "init" for c in native.calls) == 1


@pytest.mark.parametrize("spp", [1, 4, 64])
@pytest.mark.parametrize("service", [False, True])
def test_four_warmup_frames_once_at_first_measured_pose(
    monkeypatch, tmp_path, spp, service
):
    scene = scene_without_native_assets(monkeypatch)
    monkeypatch.setattr(
        vulkan,
        "import_renderer",
        lambda _: SimpleNamespace(OfflineRenderer=FakeRenderer),
    )
    monkeypatch.setitem(
        sys.modules, "renderer_service", SimpleNamespace(RemoteRenderer=FakeRenderer)
    )
    with vulkan.OfflineSceneRenderer(
        scene,
        (),
        tmp_path,
        width=32,
        height=24,
        renderer_root=tmp_path,
        renderer_service=tmp_path / "endpoint.json" if service else None,
    ) as renderer:
        pose = [1, 2, 3, 0, 0, 0, 1]
        for _ in range(2):
            renderer.capture({"box": pose}, eye=[1, -1, 1], center=[0, 0, 0], spp=spp)
        calls = renderer.renderer.calls
        assert [c for c in calls if c[0] == "render"] == [("render", spp)] * 6
        assert len([c for c in calls if c[0] == "transform"]) == 1
        assert next(i for i, c in enumerate(calls) if c[0] == "transform") < next(
            i for i, c in enumerate(calls) if c[0] == "render"
        )
        assert renderer.warmup["render_stats"] == {
            "path_samples": 4 * spp,
            "dlss_evaluations": 4,
        }
        assert renderer.renderer.render_stats() == {
            "path_samples": 2 * spp,
            "dlss_evaluations": 2,
        }


@pytest.mark.parametrize("service", [False, True])
def test_default_lighting_overrides_scene_settings_without_mutating_scene(
    monkeypatch, tmp_path, service
):
    scene = scene_without_native_assets(monkeypatch)
    original = {"renderer": {"rtxMaxBounces": 8, "ddgi": {"enabled": True}}}
    scene.metadata["offline_project"] = original
    monkeypatch.setattr(
        vulkan,
        "import_renderer",
        lambda _: SimpleNamespace(OfflineRenderer=FakeRenderer),
    )
    monkeypatch.setitem(
        sys.modules, "renderer_service", SimpleNamespace(RemoteRenderer=FakeRenderer)
    )
    with vulkan.OfflineSceneRenderer(
        scene,
        (),
        tmp_path,
        width=32,
        height=24,
        renderer_root=tmp_path,
        renderer_service=tmp_path / "endpoint.json" if service else None,
    ) as renderer:
        renderer.capture(
            {"box": [0, 0, 0, 0, 0, 0, 1]}, eye=[1, -1, 1], center=[0, 0, 0]
        )
        assert renderer.renderer.render_stats()["path_samples"] == 4
        assert ("ddgi", {"enabled": False}) in renderer.renderer.calls
        assert ("smrt", False) in renderer.renderer.calls
        if service:
            project = renderer.renderer.calls[0][1]
        else:
            import json

            project = json.loads((tmp_path / "studio.vkgs").read_text())
        assert project["renderer"]["rtxMaxBounces"] == 8
        assert not project["renderer"]["ddgi"]["enabled"]
    assert original == {"renderer": {"rtxMaxBounces": 8, "ddgi": {"enabled": True}}}


@pytest.mark.parametrize("project_bounces", [None, 8, 32])
def test_offline_bounces_cover_the_drawn_water_material(
    monkeypatch, tmp_path, project_bounces
):
    # Review stills of T2 drew clear water black at the project's one bounce.
    import json

    scene = scene_without_native_assets(monkeypatch)
    scene.assets["box_asset"]["dynamic_material"] = {"ior": 1.333, "max_bounces": 16}
    if project_bounces:
        scene.metadata["offline_project"] = {
            "renderer": {"rtxMaxBounces": project_bounces}
        }
    monkeypatch.setattr(
        vulkan,
        "import_renderer",
        lambda _: SimpleNamespace(OfflineRenderer=FakeRenderer),
    )
    with vulkan.OfflineSceneRenderer(
        scene, (), tmp_path, width=32, height=24, renderer_root=tmp_path
    ) as renderer:
        project = json.loads((tmp_path / "studio.vkgs").read_text())
        assert renderer.max_bounce_index == max(16, project_bounces or 1)
        assert project["renderer"]["rtxMaxBounces"] == renderer.max_bounce_index
