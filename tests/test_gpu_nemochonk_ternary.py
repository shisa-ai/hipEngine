"""The device runner on a tiny ternary GGUF against the NumPy reference."""
import numpy as np
import pytest

from hipengine.loading.nemochonk_gguf import NemochonkGGUFWeights
from hipengine.runtime.nemochonk_reference import NemochonkReference
from tests._nemochonk_gguf_tiny import write_tiny_mtp_gguf, write_tiny_nemochonk_gguf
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


def test_verify_rows_match_decode_before_and_after_rewind(tmp_path):
    """A wider check must not switch the target to prompt arithmetic."""
    from hipengine.runtime.nemochonk_device import NemochonkBatchSegment, NemochonkDeviceRunner
    from hipengine.runtime.nemochonk_ternary import NemochonkTernaryDeviceWeights

    host = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path / "model"))
    host.add_mtp_head(write_tiny_mtp_gguf(tmp_path / "head.gguf"))
    weights = NemochonkTernaryDeviceWeights(host, use_lowp_trunk=True)
    runner = NemochonkDeviceRunner(host.spec, weights, context_length=64, state_slots=4)
    tokens = [TOKENS[i:i + 10] for i in range(0, 40, 10)]

    def step(starts, counts, *, verify=False):
        segments = [NemochonkBatchSegment(i, tuple(tokens[i][start:start + count]), start)
                    for i, (start, count) in enumerate(zip(starts, counts, strict=True))]
        ptr, _ = runner.forward_batch(segments, all_logits=True, exact_arithmetic=verify, save_snapshots=verify)
        rows = sum(counts)
        return np.stack([runner.copy_logits_row(ptr, j, rows) for j in range(rows)])

    try:
        assert runner.verification_rows == 32
        reference = np.stack([step([i] * 4, [1] * 4) for i in range(9)])
        assert np.isfinite(reference).all()
        for counts in ((2, 2, 2, 2), (3, 2, 2, 2), (3, 4, 2, 3), (4, 4, 3, 4), (4, 4, 4, 4),
                       (5, 4, 4, 4), (8, 8, 8, 7), (8, 8, 8, 8)):
            runner.reset()
            checked = step([0] * 4, counts, verify=True)
            expected = np.concatenate([reference[:count, i] for i, count in enumerate(counts)])
            np.testing.assert_array_equal(checked, expected, err_msg=f"verify {counts}")
            kept = (1, counts[1], 2, counts[3] - 1)
            for slot, accepted in enumerate(kept):
                runner.restore_gdp_snapshot(accepted, slot=slot)
            np.testing.assert_array_equal(step(kept, [1] * 4), reference[kept, range(4)], err_msg=f"rewind {counts}")
    finally:
        runner.close()
        weights.free()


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


@pytest.mark.parametrize("lowp,shortcut", [(False, False), (False, True), (True, False)])
def test_draft_head_follows_the_reference(tmp_path, lowp, shortcut):
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner
    from hipengine.runtime.nemochonk_reference import round_bf16
    from hipengine.runtime.nemochonk_ternary import NemochonkTernaryDeviceWeights

    class Host(NemochonkGGUFWeights):
        """The device looks embeddings up as BF16."""

        def __getitem__(self, name):
            value = super().__getitem__(name)
            return round_bf16(value) if name == "model.embed_tokens.weight" else value

    settings = dict(expert_used_count=16, attention__indexer__top_k=2048)  # No near ties to tip.
    host = Host(write_tiny_nemochonk_gguf(tmp_path / "m", **settings))
    host.add_mtp_head(write_tiny_mtp_gguf(tmp_path / "head.gguf", shortcut=shortcut, model=settings))
    tokens = TOKENS[:20]
    hidden = round_bf16(np.random.default_rng(1).standard_normal((20, 512)).astype("f4"))
    ref = NemochonkReference(host.spec, host, capacity=64).mtp_forward(tokens, hidden)
    weights = NemochonkTernaryDeviceWeights(host, use_lowp_trunk=lowp)
    runner = NemochonkMTPDeviceRunner(host.spec, weights, context_length=64)
    try:
        assert (weights.lowp_for(weights.ptr("mtp.qkv")) is not None) == lowp
        whole = runner.forward(tokens, hidden, all_logits=True)
        runner.reset()
        steps = np.concatenate([runner.forward([t], h[None]) for t, h in zip(tokens, hidden, strict=True)])
    finally:
        runner.close()
        weights.free()
    # The first token attends to itself only. Later ones have BF16 rounding in their attention.
    # The 4-bit matrices are for a few rows at a time.
    for y, first, others in ((whole, 1e-5, 0.02), (steps, *((0.3, 0.3) if lowp else (1e-5, 0.02)))):
        error = np.linalg.norm(y - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
        assert error[0] < first and error.max() < others


def test_each_request_drafts_with_its_own_scores(tmp_path):
    """The short list of a draft holds the first 65536 tokens and the best of each 32 others by its slot's scores."""
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.runtime.nemochonk_device import NemochonkMTPBatchSegment, NemochonkMTPDeviceRunner
    from hipengine.runtime.nemochonk_ternary import NemochonkTernaryDeviceWeights

    vocab, first, slots = 131072, 65536, (2, 0)
    host = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path / "m", vocab_size=vocab))
    host.add_mtp_head(write_tiny_mtp_gguf(tmp_path / "head.gguf", model=dict(vocab_size=vocab)))
    weights = NemochonkTernaryDeviceWeights(host, use_lowp_trunk=True)
    runner = NemochonkMTPDeviceRunner(host.spec, weights, context_length=64, state_slots=3)
    rng, rt = np.random.default_rng(2), weights.runtime
    hidden = (rng.standard_normal((2, 512)).astype("<f4").view("<u4") >> 16).astype("<u2")
    priors = rng.standard_normal((2, vocab)).astype("<f4")
    held = [rt.malloc(hidden.nbytes), rt.malloc(priors.nbytes)]

    def draft():
        for slot in slots:
            runner.trim(0, slot=slot)
        segments = [NemochonkMTPBatchSegment(slot, (5 + i,), held[0] + i * 1024, 0) for i, slot in enumerate(slots)]
        return runner.argmax_logits(runner.forward_batch_device(segments)[0], 2)

    try:
        runner.enable_lowp_lm_head(*weights.ensure_lowp_lm_head(4))
        rt.memcpy(held[0], hidden.ctypes.data, hidden.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        everything = draft()
        priors[range(2), everything] = -9  # A winner past the first ones is not on the list.
        rt.memcpy(held[1], priors.ctypes.data, priors.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        scores = np.empty_like(priors)
        rt.memcpy(scores.ctypes.data, runner.ws["logits"], scores.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        assert everything == scores.argmax(-1).tolist()
        for i, slot in enumerate(slots):
            runner.set_draft_prior(held[1] + i * vocab * 4, slot=slot)
        best = priors[:, first:].reshape(2, -1, 32).argmax(-1) + np.arange(first, vocab, 32)
        short = [np.concatenate((np.arange(first), ids)) for ids in best]
        expected = [int(ids[scores[i][ids].argmax()]) for i, ids in enumerate(short)]
        assert draft() == expected and expected != everything
        runner.reset_slot(0)
        assert draft() == everything
    finally:
        for ptr in held:
            rt.free(ptr)
        runner.close()
        weights.free()


def test_a_draft_head_reads_image_rows(tmp_path):
    """Token n + 1 goes in with hidden row n, and so does the image row in its place."""
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.generation.prompt_images import ImageRows, ImageSpan, PromptImage, PromptImages
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner
    from hipengine.runtime.nemochonk_ternary import NemochonkTernaryDeviceWeights

    host = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path / "m"))
    host.add_mtp_head(write_tiny_mtp_gguf(tmp_path / "head.gguf"))
    weights = NemochonkTernaryDeviceWeights(host)
    runner = NemochonkMTPDeviceRunner(host.spec, weights, context_length=64)
    tokens = TOKENS[:8]  # Of the prompt, from its second one on. Its tokens 3 and 4 are an image.
    hidden = np.random.default_rng(1).standard_normal((8, 512)).astype("f4")
    rows = np.asarray(host["model.embed_tokens.weight"][[7, 9]], "f4")
    image = PromptImage(np.zeros((2, 2, 3), np.uint8))
    images = ImageRows(PromptImages(9, (ImageSpan(image, 3, 5, np.array([3, 4])),)), lambda image: rows, 512)

    def read(ids, images=None):
        runner.reset()
        _, pointer = runner.forward_device(ids, target_hidden=hidden, return_hidden=True, images=images)
        found = np.empty((8, 512), "<u2")
        weights.runtime.memcpy(found.ctypes.data, pointer, found.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        return found

    try:
        in_place = tokens[:2] + [7, 9] + tokens[4:]
        assert np.array_equal(read(tokens, images), read(in_place))
        assert not np.array_equal(read(tokens), read(in_place))
    finally:
        runner.close()
        weights.free()
