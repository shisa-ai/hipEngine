"""Which products with raw Q8_0 weights go to the shared kernels, and what is launched for them, without a device."""
from types import SimpleNamespace as NS

import pytest

from hipengine.loading.qwen35_gguf_materialize import LAYOUT_RAW_GGUF
from hipengine.runtime import gguf_linear, gguf_q8_raw
from hipengine.runtime.gguf_launch_policy import ActivationRows, LaunchDecisionOwner, launch_decision_session

ANY = object()


def _weight(ptr, features, *, quant="gguf_q8_0", layout=LAYOUT_RAW_GGUF):
    return NS(backend="hip_gfx1151", allocation=lambda name="raw": NS(tensor=NS(ptr=ptr)),
              spec=NS(quant_key=quant, layout=layout, source=NS(shape=(features, 2048))))


@pytest.fixture
def launched(monkeypatch):
    """What each registered kernel was called with, by its variant."""

    calls = []
    monkeypatch.setattr(gguf_q8_raw, "is_registered", lambda key: key.backend == "hip_gfx1151")
    monkeypatch.setattr(gguf_q8_raw, "resolve", lambda *, variant, **key: (
        lambda *args, **how: calls.append((variant, args, {k: v for k, v in how.items() if k != "runtime"}))))
    monkeypatch.setattr(ActivationRows, "room", lambda self, rows, stride, **how: (0x900, 0x800))
    return calls


def _launch(products, rows, *, production=True, **how):
    how = {"width": 2048, "activation": "bf16", "output": "bf16", "runtime": ANY, **how}
    with launch_decision_session(LaunchDecisionOwner(production=production)):
        return gguf_q8_raw.launch_raw_q8_0(products, 0x10, rows=rows, **how)


def test_a_few_rows_of_several_matrices_are_one_launch(launched):
    heard = []
    products = [(_weight(1, 4096), 0x100, 4096), (_weight(2, 512), 0x200, 512)]
    assert _launch(products, 3, stream=7, record=lambda **key: heard.append((key["layer"], key["variant"], key["out_features"])))
    assert heard == [("linear_set", "wave_set_bf16_bf16_out", 4608)]
    assert launched == [("wave_set_bf16_bf16_out", (0x10, [(1, 0x100, 4096, False), (2, 0x200, 512, False)]),
                         {"rows": 3, "in_features": 2048, "stream": 7})]
    launched.clear()
    assert _launch(products[:1], 1, activation="f32")
    assert launched == [("wave_rows_f32_bf16", (0x10, 1, 0x100, 1, 2048, 4096), {"stream": 0})]


def test_many_rows_are_copied_once_and_padded(launched):
    heard = []
    products = [(_weight(1, 4096), 0x100, 4096), (_weight(2, 512), 0x200, 512)]
    assert _launch(products, 700, record=lambda **key: heard.append((key["layer"], key["variant"], key["rows"], key["out_features"])))
    how = {"x_stride": 2112, "bf16_out": True, "scales_ptr": 0x800, "stream": 0}
    assert launched == [
        ("padded_f16_rows", (0x10, 0x900, 0x800, 700, 2048, 2112), {"stream": 0}),
        ("f16_register_tiles_f32_out", (0x900, 1, 0x100, 700, 2048, 4096), how),
        ("f16_register_tiles_f32_out", (0x900, 2, 0x200, 700, 2048, 512), how)]
    assert heard == [("linear", "f16_register_tiles_f32_out", 700, 4096), ("linear", "f16_register_tiles_f32_out", 700, 512)]


@pytest.mark.parametrize("change,rows,how", [
    ({}, 3, {"production": False}),  # Strict plans keep their own kernels.
    ({"layout": "gguf_q8_0_t16_v1"}, 3, {}), ({"quant": "gguf_q6_k"}, 3, {}),
    ({}, 20, {}),  # Between the waves and the tiles.
    ({}, 700, {"output": "f32"}), ({}, 3, {"activation": "fp16"}), ({}, 3, {"width": 100}),
    ({}, 3, {"backend": "hip_gfx1100"}), ({}, 700, {"backend": "hip_gfx1100"}),
])
def test_what_is_not_for_these_kernels_is_left_alone(launched, change, rows, how):
    assert not _launch([(_weight(1, 4096, **change), 0x100, 4096)], rows, **how) and not launched
    assert not gguf_q8_raw.launch_raw_q8_0(  # Nobody has said that this is production.
        [(_weight(1, 4096), 0x100, 4096)], 0x10, rows=3, width=2048, activation="bf16", output="bf16", runtime=ANY)


def test_one_product_that_does_not_fit_keeps_all_of_them_back(launched):
    # 100 output features are too few for a tile.
    assert not _launch([(_weight(1, 4096), 0x100, 4096), (_weight(2, 100), 0x200, 100)], 700) and not launched


def test_the_ordinary_launchers_ask_here_first(launched):
    weights = [_weight(1, 4096), _weight(2, 512), _weight(3, 512)]
    with launch_decision_session(LaunchDecisionOwner(production=True)):
        gguf_linear.launch_gguf_linear(weights[0], 0x10, 0x100, 1, 2048, 4096, runtime=ANY)
        assert gguf_linear.launch_gguf_linear_pair(
            weights[0], weights[1], 0x10, 0x100, 0x200, 2, 2048, 4096, out_features_b=512, runtime=ANY)
        assert gguf_linear.launch_gguf_linear_triple(
            *weights, 0x10, 0x100, 0x200, 0x300, 1, 2048, 4096, out_features_b=512, out_features_c=512, runtime=ANY)
        # Both outputs of one row follow each other. With more rows the caller gets them apart.
        assert gguf_linear.launch_gguf_linear_pair_concat(weights[1], weights[2], 0x10, 0x100, 1, 2048, 512, runtime=ANY)
        assert not gguf_linear.launch_gguf_linear_pair_concat(weights[1], weights[2], 0x10, 0x100, 700, 2048, 512, runtime=ANY)
    assert [(variant, [part[:3] for part in args[1]] if "set" in variant else args[1:3]) for variant, args, _ in launched] == [
        ("wave_rows_bf16_bf16", (1, 0x100)), ("wave_set_bf16_bf16_out", [(1, 0x100, 4096), (2, 0x200, 512)]),
        ("wave_set_bf16_bf16_out", [(1, 0x100, 4096), (2, 0x200, 512), (3, 0x300, 512)]),
        ("wave_set_bf16_bf16_out", [(2, 0x100, 512), (3, 0x100 + 1024, 512)])]


def test_the_room_for_rows_grows_and_every_stream_has_its_own(monkeypatch):
    from hipengine.core import memory

    made, freed = [], []
    monkeypatch.setattr(memory, "malloc", lambda nbytes, runtime: made.append(nbytes) or NS(ptr=len(made) << 20, nbytes=nbytes))
    monkeypatch.setattr(memory, "free", lambda buffer, runtime: freed.append(buffer.ptr))
    owner = LaunchDecisionOwner(production=True)
    capturing, waited = set(), []
    runtime = NS(stream_is_capturing=capturing.__contains__, stream_synchronize=waited.append,
                 device_synchronize=lambda: waited.append(0))
    room = lambda rows, stream: owner.activation_rows.room(rows, 2112, stream=stream, runtime=runtime)
    rows, scales = room(100, 0)
    assert scales == 1 << 20 and rows == scales + 512 and made == [512 + 100 * 2112 * 2]
    assert room(64, 0) == (scales + 256, scales) and len(made) == 1, "a smaller one fits"
    assert room(100, 1)[1] == 2 << 20 and room(200, 0)[1] == 3 << 20
    assert waited == [0] and freed == [1 << 20], "the launches that read the old one have ended"
    for rows in range(201, 400, 20):
        room(rows, 0)
    assert len(made) - len(freed) == 2, "one for each stream, however it grew"
    # A recording names its room, which stays as long as the owner.
    capturing.add(1)
    recorded = room(100, 1)[1]
    capturing.clear()
    larger = room(500, 1)[1]
    assert recorded == 2 << 20 and recorded not in freed
    room(600, 1)
    assert larger in freed and recorded not in freed
    owner.close()
    assert sorted(freed) == [(n + 1) << 20 for n in range(len(made))] and room(10, 0)[1] == (len(made)) << 20


def test_only_a_plan_on_a_gpu_with_the_kernels_loads_raw_weights():
    from hipengine.generation.qwen35_gguf import _gguf_raw_q8_dense_flag_overrides as overrides

    owner = LaunchDecisionOwner(production=True)
    assert overrides("hip_gfx1151", owner) == {"dense_q8_raw": True}
    assert overrides("hip_gfx1151", None) == overrides("hip_gfx1100", owner) == {}
