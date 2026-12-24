"""The device runner on a tiny ternary GGUF against the NumPy reference."""
import numpy as np
import pytest

from hipengine.loading.nemochonk_gguf import NemochonkGGUFWeights
from hipengine.runtime.nemochonk_reference import NemochonkReference
from tests._nemochonk_gguf_tiny import write_tiny_nemochonk_gguf
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


TOKENS = [int(t) for t in np.random.default_rng(3).integers(0, 512, 40)]


@pytest.fixture(scope="module", params=["every expert", "routed"])
def case(request, tmp_path_factory):
    """Device runner, reference logits and the largest allowed error of the worst position.

    Random routers have near ties, which int8 activations tip; routing to every
    expert and attending to every key leaves arithmetic error only. That case also
    has a decay limit most heads reach.
    """
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner
    from hipengine.runtime.nemochonk_ternary import NemochonkTernaryDeviceWeights

    free = request.param == "every expert"
    settings = dict(expert_used_count=16, attention__indexer__top_k=2048,
                    ssm__decay_lower_bound=-0.05) if free else {}
    host = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path_factory.mktemp("ternary") / "m", **settings))
    ref = NemochonkReference(host.spec, host, capacity=64).forward(TOKENS)
    weights = NemochonkTernaryDeviceWeights(host)
    device = NemochonkDeviceRunner(host.spec, weights, context_length=1536, state_slots=2)
    yield device, ref, 0.08 if free else None
    device.close()
    weights.free()


@pytest.mark.parametrize("prefill", [1, 5, 24, 40])
def test_logits_follow_the_reference(case, prefill):
    runner, ref, worst = case
    runner.reset()
    rows = [runner.forward(TOKENS[:prefill], all_logits=True)]
    rows += [runner.forward([token]) for token in TOKENS[prefill:]]
    y = np.concatenate(rows)
    assert np.isfinite(y).all()
    error = np.linalg.norm(y - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
    assert np.median(error) < 0.06
    assert worst is None or error.max() < worst


def test_long_prompts_match_across_batch_sizes(case):
    """1200 rows take the BF16 products, 300 the int8 panels and 16 one product per route."""
    runner, _, worst = case
    if worst is None:
        pytest.skip("random routers tip on rounding")
    tokens = [int(t) for t in np.random.default_rng(4).integers(0, 512, 1200)]
    last = {}
    for size in (1200, 300, 16):
        runner.reset()
        for at in range(0, 1200, size):
            logits = runner.forward(tokens[at:at + size])
        last[size] = logits[-1]
    for size in (300, 16):
        assert np.linalg.norm(last[size] - last[1200]) < worst * np.linalg.norm(last[1200])


def test_batched_requests_follow_the_reference(case):
    """Two requests share the weight reads of a prompt batch and of every decode step."""
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.runtime.nemochonk_device import NemochonkBatchSegment

    runner, ref, worst = case
    errors = []
    runner.reset()
    for slot in (0, 1):
        runner.reset_slot(slot)
    cuts = (9, 20)
    steps = [[NemochonkBatchSegment(s, tuple(TOKENS[:cuts[s]]), 0) for s in (0, 1)]]
    steps += [[NemochonkBatchSegment(s, (TOKENS[cuts[s] + i],), cuts[s] + i) for s in (0, 1)] for i in range(20)]
    for segments in steps:
        pointer, _ = runner.forward_batch(segments, all_logits=True)
        expected = np.concatenate([ref[g.start_pos:g.start_pos + len(g.token_ids)] for g in segments])
        y = np.empty_like(expected, dtype="<f4")
        runner.runtime.stream_synchronize(0)
        runner.runtime.memcpy(y.ctypes.data, pointer, y.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        errors.append(np.linalg.norm(y - expected, axis=-1) / np.linalg.norm(expected, axis=-1))
    errors = np.concatenate(errors)
    assert np.median(errors) < 0.06
    assert worst is None or errors.max() < worst


def test_repeated_runs_are_identical(case):
    runner, _, _ = case
    outputs = []
    for _ in range(2):
        runner.reset()
        outputs.append(runner.forward(TOKENS, all_logits=True))
    assert np.array_equal(*outputs)


@pytest.mark.parametrize("rows", [1, 2, 5, 8, 9, 17])
def test_packed_head_matches_the_unpacked_product(case, rows):
    from hipengine.core.hip import HipMemcpyKind

    runner, _, _ = case
    weights, runtime, spec = runner.weights, runner.runtime, runner.spec
    assert weights.packed_head and not runner._lm_head_screen_enabled
    x = np.random.default_rng(rows).standard_normal((rows, spec.hidden_size)).astype("<f4")
    x = (x.view("<u4") >> 16).astype("<u2")
    y = np.empty((rows, spec.vocab_size), "<f4")
    px, py = runtime.malloc(x.nbytes), runtime.malloc(y.nbytes)
    try:
        runtime.memcpy(px, x.ctypes.data, x.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        runner._gemm_f32(px, weights.ptr("lm_head"), py, rows, spec.hidden_size, spec.vocab_size)
        runtime.stream_synchronize(0)
        runtime.memcpy(y.ctypes.data, py, y.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
    finally:
        runtime.free(px)
        runtime.free(py)
    head = np.asarray(weights.host["lm_head.weight"], "f8")
    expected = (x.astype("<u4") << 16).view("<f4").astype("f8") @ head.T
    assert np.linalg.norm(y - expected) <= 1e-6 * np.linalg.norm(expected)


def test_packed_embedding_equals_the_unpacked_rows(case):
    from hipengine.core.hip import HipMemcpyKind

    runner, _, _ = case
    weights, runtime, hidden = runner.weights, runner.runtime, runner.spec.hidden_size
    ids = np.array([0, 511, 7, 7, 300], "<i4")
    runtime.memcpy(runner.ws["ids"], ids.ctypes.data, ids.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
    weights.embed_tokens(runner.glue, runner.ws["ids"], runner.ws["embed"], len(ids))
    runtime.stream_synchronize(0)
    found = np.empty((len(ids), hidden), "<u2")
    runtime.memcpy(found.ctypes.data, runner.ws["embed"], found.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
    expected = weights.host["model.embed_tokens.weight"][ids]
    found = (found.astype("<u4") << 16).view("<f4")
    assert "embed.q6_k" in weights.ptrs
    np.testing.assert_allclose(found, expected, rtol=2**-8)
