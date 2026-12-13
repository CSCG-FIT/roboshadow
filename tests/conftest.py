"""Markers for tests that need optional hardware or data (see pyproject.toml).

    gpu(count=1)  that many visible CUDA devices (physics, cameras); write
                  the count as a keyword so ``-m "gpu(count=2)"`` selects it
    render        the built offline renderer and a GPU
    sources       the asset generators' inputs ($SIM_EXAM_STORE/sources)
    xpolicylab    h5py (the xpolicylab dependency group) and the XPolicyLab checkout

A test whose requirement is missing is skipped with the reason, never failed,
so ``pytest`` runs on any machine and its summary shows what did not run.
``scripts/check.sh`` chooses which groups to run.

Under pytest-xdist with ``SIM_EXAM_TEST_DEVICES`` set (a comma-separated
``CUDA_VISIBLE_DEVICES`` list, as ``scripts/check.sh`` does for the GPU tests),
worker ``gwN`` sees only the N-th of those devices, so the tests' ``cuda:0``
is a different GPU in every worker.
"""

import ctypes
import functools
import importlib.util
import os

import pytest

from sim_exam import paths


@functools.cache
def cuda_devices():
    """Visible CUDA devices, counted with the driver API so Warp is not imported."""
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return 0
    count = ctypes.c_int(0)
    if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


@functools.cache
def renderer_built():
    out = paths.renderer_root() / "_bin" / "Release"
    return any(out.glob("simoptica*.so")) or any(out.glob("simoptica*.pyd"))


def pytest_configure(config):
    # Before anything initialises CUDA, which reads CUDA_VISIBLE_DEVICES once.
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    devices = os.environ.get("SIM_EXAM_TEST_DEVICES")
    if worker and devices:
        devices = devices.split(",")
        index = int(worker.removeprefix("gw"))
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[index % len(devices)]


def pytest_collection_modifyitems(items):
    for item in items:
        marker = item.get_closest_marker("gpu")
        if marker is not None and marker.args:
            raise pytest.UsageError(
                f"{item.nodeid}: write the device count as gpu(count=N)"
            )


def pytest_runtest_setup(item):
    marker = item.get_closest_marker("gpu")
    if marker is not None:
        needed = marker.kwargs.get("count", 1)
        if cuda_devices() < needed:
            pytest.skip(
                f"needs {needed} visible CUDA device(s), found {cuda_devices()}"
            )
    if item.get_closest_marker("render") is not None:
        if cuda_devices() < 1:
            pytest.skip("the offline renderer needs a CUDA device")
        if not renderer_built():
            pytest.skip("the offline renderer is not built (scripts/build-renderer.sh)")
    if (
        item.get_closest_marker("sources") is not None
        and not paths.sources_root().is_dir()
    ):
        pytest.skip(f"asset generator inputs not found at {paths.sources_root()}")
    if item.get_closest_marker("xpolicylab") is not None:
        checkout = paths.xpolicylab_root()
        if importlib.util.find_spec("h5py") is None:
            pytest.skip("h5py is missing: install the xpolicylab dependency group")
        if not (checkout / "utils" / "process_data.py").is_file():
            pytest.skip(f"no XPolicyLab checkout at {checkout}")
