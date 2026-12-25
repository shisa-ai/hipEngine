"""The suite restores the kernel registry after each test, and must not lose a kernel by it."""
import pytest

from hipengine.kernels.registry import resolve


@pytest.mark.parametrize("test", ["the first to import the module", "a later one"])
def test_a_kernel_registered_by_a_late_import_stays(test):
    """Recorded target graphs register when a server first imports their module, and only then."""
    import hipengine.speculative.native_cycle_graph as graphs

    for backend in ("hip_gfx1100", "hip_gfx1151"):
        assert resolve(
            backend=backend, layer="speculative_cycle", quant="w4_gguf", variant="native_v1_b2_target_graph",
        ) is graphs.create_native_spec_target_graph_launcher
