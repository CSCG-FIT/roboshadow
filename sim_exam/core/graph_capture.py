"""Keep automatic Python cycle finalizers outside native graph capture."""

import gc


def capture_runtime_graph(runtime, **kwargs):
    """Capture the runtime graph after collecting pending Python cycles.

    GPU resource destructors can perform operations forbidden during capture.
    Drain already unreachable cycles first, then suspend automatic cyclic GC
    only for the native capture call. Reference counting is unchanged. Restore
    the caller's original GC state even if native capture raises an exception.
    Arguments, return value and runtime state belong to the runtime itself.
    """
    enabled = gc.isenabled()
    try:
        gc.collect()
        gc.disable()
        return runtime.capture_cuda_graph(**kwargs)
    finally:
        if enabled:
            gc.enable()
        else:
            gc.disable()
