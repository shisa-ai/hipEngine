import pytest

from hipengine.kernels.registry import KernelKey
from hipengine.runtime import gguf_linear as linear

from tests.qwen4exp_wide_policy_fixture import wide_policy

PARENT = "dense_wide256_f16in_f32_f32_out"
LONG_K = "dense_wide128x128_wgp_f16in_f32_f32_out"


def _key(variant=PARENT):
    return KernelKey("hip_gfx1100", "linear", "gguf_q8_0", variant)


@pytest.mark.parametrize(
    "rows,in_features,out_features,expected",
    [
        (4096, 6144, 2560, LONG_K),
        (1024, 6144, 2560, LONG_K),
        (1023, 6144, 2560, PARENT),
        (1025, 6144, 2560, LONG_K),
        (1536, 6144, 2560, LONG_K),
        (512, 6144, 2560, PARENT),      # measured slower below 1024 rows
        (4096, 2560, 10240, PARENT),    # the builds tie at K=2560
        (4096, 10240, 320, PARENT),     # narrow output: CU mode wins
    ],
)
def test_long_k_rule_selects_by_shape(monkeypatch, rows, in_features, out_features, expected):
    monkeypatch.delenv("HIPENGINE_GGUF_Q8_DENSE_WIDE_LONG_K", raising=False)
    key = linear._dense_wide_f16_long_k_key(
        _key(), rows=rows, in_features=in_features, out_features=out_features)
    assert key.variant == expected
    assert (key.backend, key.layer, key.quant) == ("hip_gfx1100", "linear", "gguf_q8_0")


@pytest.mark.parametrize("value", ["0", "false", "False", "1", "caller-sentinel"])
def test_long_k_rule_ignores_retired_key_and_preserves_other_parents(monkeypatch, value):
    monkeypatch.setenv("HIPENGINE_GGUF_Q8_DENSE_WIDE_LONG_K", value)
    assert linear._dense_wide_f16_long_k_key(
        _key(), rows=4096, in_features=6144, out_features=2560).variant == LONG_K
    padded = "dense_wide256_padded_f16in_f32_f32_out"
    assert linear._dense_wide_f16_long_k_key(
        _key(padded), rows=4096, in_features=6144, out_features=2560).variant == padded


def test_long_k_rule_keeps_parent_when_sibling_is_unavailable(monkeypatch):
    attempted = []
    monkeypatch.setattr(linear, "is_registered", lambda key: False)
    monkeypatch.setattr(linear, "_ensure_linear_kernel_registered", attempted.append)
    parent = _key()
    assert linear._dense_wide_f16_long_k_key(
        parent, rows=1536, in_features=6144, out_features=2560) == parent
    assert attempted == [_key(LONG_K)]


@pytest.mark.parametrize("value", [None, "0", "2048", "invalid"])
@pytest.mark.parametrize("rows,expected", [
    (256, "decode"), (257, "prefill"), (513, "prefill"),
    (1024, "prefill"), (1025, "decode"), (1536, "decode"),
])
def test_short_chunk_build_selection_ignores_retired_override(monkeypatch, value, rows, expected):
    from types import SimpleNamespace
    from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_dense_wide as dw

    name = "HIPENGINE_GGUF_Q8_DENSE_WIDE_WGP_MAX_ROWS"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    profiles = []
    library = SimpleNamespace(launch=lambda *args: 0)
    def build(**kwargs):
        profiles.append(kwargs["profile"])
        return library
    monkeypatch.setattr(dw, "build_gguf_q8_0_dense_wide", build)
    dw._launch("launch", 1, 2, 3, rows, 640, 384, runtime=object())
    assert profiles == [expected]
    profiles.clear()
    dw._launch("launch", 1, 2, 3, rows, 640, 384, runtime=object(), library=library)
    assert profiles == []
    dw._launch("launch", 1, 2, 3, rows, 640, 384, runtime=object(), build_profile="prefill")
    assert profiles == ["prefill"]


@pytest.mark.parametrize(
    "rows,expected",
    [
        (8, "prefill_f32_f32_out"),
        (9, "dense_wide64x128_f32_f32_out"),
        (127, "dense_wide64x128_f32_f32_out"),
        (128, "dense_wide256_f32_f32_out"),
        (4096, "dense_wide256_f32_f32_out"),
    ],
)
def test_a_short_piece_takes_the_smaller_tile(monkeypatch, rows, expected, wide_policy):
    from hipengine.runtime.gguf_linear import GGUFLinearDispatch

    wide_policy(enabled=True, layers=None)
    monkeypatch.setattr(linear, "is_registered", lambda key: True)
    dispatch = GGUFLinearDispatch(_key("prefill_f32_f32_out"), "raw")
    selected = linear._q8_dense_wide_dispatch(
        dispatch, rows=rows, in_features=320, out_features=2560, weight=None
    )
    assert selected.key.variant == expected


def test_the_long_projection_keeps_the_tile_that_can_split_it(monkeypatch, wide_policy):
    from hipengine.runtime.gguf_linear import GGUFLinearDispatch

    wide_policy(enabled=True, layers=None)
    monkeypatch.setattr(linear, "is_registered", lambda key: True)
    dispatch = GGUFLinearDispatch(_key("prefill_f32_f32_out"), "raw")
    selected = linear._q8_dense_wide_dispatch(dispatch, rows=20, in_features=8192, out_features=256, weight=None)
    assert selected.key.variant == "dense_wide256_f32_f32_out"


def test_short_rows_stay_exact_without_the_profile(monkeypatch, wide_policy):
    from hipengine.runtime.gguf_linear import GGUFLinearDispatch

    wide_policy(enabled=False, layers=None)
    monkeypatch.setattr(linear, "is_registered", lambda key: True)
    dispatch = GGUFLinearDispatch(_key("prefill_f32_f32_out"), "raw")
    selected = linear._q8_dense_wide_dispatch(dispatch, rows=100, in_features=320, out_features=2560, weight=None)
    assert selected.key.variant == "prefill_f32_f32_out"


def test_pair_probe_and_staged_launch_resolve_the_same_long_k_sibling(monkeypatch):
    """The cold probe must return the key its own launch will compute.

    ``_wide_f16_consumer_key`` admits a loan by predicting the launch's key;
    the staged launcher then compares that prediction against the key it
    resolved. A probe that stops before the long-K rewrite predicts the parent
    and can never match, so a policy-qualified pair would silently never
    engage.
    """

    from types import SimpleNamespace

    from hipengine.runtime.gguf_linear import GGUFLinearDispatch

    weight = SimpleNamespace(
        spec=SimpleNamespace(slot_path="layers.24.attn_qkv"),
        allocation=lambda _: SimpleNamespace(
            tensor=SimpleNamespace(ptr=5 << 32),
            buffer=SimpleNamespace(nbytes=1 << 20),
        ),
    )
    monkeypatch.setattr(
        linear, "resolve_gguf_linear_dispatch",
        lambda *a, **kw: GGUFLinearDispatch(_key("dense_wide256_f32_f32_out"), "raw"),
    )
    for name in ("_q8_mmq_prefill_dispatch", "_raw_k_prefill_rowbatch_dispatch",
                 "_q8_dense_wide_dispatch", "_raw_k_staged_f32_dispatch"):
        monkeypatch.setattr(linear, name, lambda dispatch, **kw: dispatch)
    monkeypatch.setattr(linear, "is_registered", lambda key: True)
    monkeypatch.setattr(
        "hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide.f32_to_f16",
        lambda *a, **kw: None,
    )
    launched = []
    monkeypatch.setattr(
        linear, "resolve",
        lambda **kw: launched.append(kw) or (lambda *a, **k: None),
    )

    def launch():
        return linear._launch_dense_wide_f16_staged(
            None, weight, 2 << 32, 3 << 32, 4096, 6144, 2560, {"stream": 7},
            backend="hip_gfx1100", quant="gguf_q8_0", layer="linear",
            variant="dense_wide256_f32_f32_out", runtime=object(),
        )

    for env, expected in ((None, LONG_K), ("0", LONG_K)):
        if env is None:
            monkeypatch.delenv("HIPENGINE_GGUF_Q8_DENSE_WIDE_LONG_K", raising=False)
        else:
            monkeypatch.setenv("HIPENGINE_GGUF_Q8_DENSE_WIDE_LONG_K", env)
        launched.clear()
        with linear.wide_f16_activation_session(
            workspace_ptr=1 << 32, workspace_nbytes=4096 * 6144 * 2,
        ):
            assert launch()
        probe = linear._wide_f16_consumer_key(
            weight, rows=4096, in_features=6144, out_features=2560)
        assert probe.variant == expected
        assert launched[-1]["variant"] == probe.variant
