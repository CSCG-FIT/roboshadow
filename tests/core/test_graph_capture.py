"""Public graph capture keeps cyclic resource finalizers outside capture."""

import gc
import weakref

import pytest

from sim_exam.core.graph_capture import capture_runtime_graph


@pytest.mark.parametrize("original_enabled", [True, False])
@pytest.mark.parametrize("raises", [False, True])
def test_capture_drains_cycles_and_restores_gc_state_and_exception(
    original_enabled, raises
):
    saved_enabled, saved_threshold = gc.isenabled(), gc.get_threshold()
    events = []
    token, callback, failure = object(), object(), RuntimeError("capture failed")

    class Resource:
        def __init__(self, label):
            self.label = label
            self.cycle = self

        def __del__(self):
            events.append((self.label, runtime.active))

    def allocate(label):
        return weakref.ref(Resource(label))

    class Runtime:
        active = False
        state = ("unchanged", token)

        def capture_cuda_graph(self, **kwargs):
            assert kwargs == {"before_substep": callback, "substeps": 7}
            assert pending() is None
            assert not gc.isenabled()
            self.active = True
            try:
                # With automatic GC enabled these unreachable resource cycles
                # would finalize during the allocation-heavy native call.
                gc.set_threshold(1, 1, 1)
                references = [allocate("inside") for _ in range(128)]
                assert all(reference() is not None for reference in references)
                assert all(not active for _, active in events)
                if raises:
                    raise failure
                return token
            finally:
                self.active = False

    runtime = Runtime()
    try:
        gc.disable()
        pending = allocate("before")
        if original_enabled:
            gc.enable()
        if raises:
            with pytest.raises(RuntimeError) as caught:
                capture_runtime_graph(runtime, before_substep=callback, substeps=7)
            assert caught.value is failure
        else:
            assert (
                capture_runtime_graph(runtime, before_substep=callback, substeps=7)
                is token
            )
        assert gc.isenabled() is original_enabled
        assert runtime.state == ("unchanged", token)
        gc.collect()
        assert sum(label == "before" for label, _ in events) == 1
        assert sum(label == "inside" for label, _ in events) == 128
        assert all(not active for _, active in events)
    finally:
        gc.disable()
        gc.collect()
        gc.set_threshold(*saved_threshold)
        if saved_enabled:
            gc.enable()
