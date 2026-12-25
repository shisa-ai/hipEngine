"""DFly drafting for Hy4.1: the drafter against a NumPy reference, and rollback against plain decoding."""
from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from tests._hy41_checkpoint import checkpoint, config, tokenizer_files
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module", params=[False, True], ids=["dense", "sparse"])
def drafted(request, tmp_path_factory):
    from hipengine import LLM

    path = tmp_path_factory.mktemp("dfly")
    truth = checkpoint(path, config(sparse=request.param, dfly=True))
    tokenizer_files(path)
    with closing(LLM(str(path), backend="hip_gfx1151", max_sequence_length=4096, execution_profile="strict")) as llm:
        llm.prepare()
        yield llm._get_text_generator(), truth, request.param


def session(gen, capacity, prompt, kind=None):
    from hipengine.runtime.hy4_device import Hy4DeviceSession
    from hipengine.runtime.hy4_dfly import Hy4DflySession

    options = {} if kind == "plain" else {"drafter": gen.model.dfly}
    kind = Hy4DeviceSession if kind == "plain" else Hy4DflySession
    return kind(gen.model.config, gen.weights, gen.engram, capacity, prompt_length=prompt, **options)


def fetch(s, ptr, *shape, dtype=np.float32):
    from hipengine.core.hip import MemcpyKind

    out = np.empty(shape, dtype)
    s._synchronize()
    s.runtime.memcpy(out.ctypes.data, ptr, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
    return out


def rms(x, w, eps=1e-5):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -60, 60)))


def swiglu(x, gate, up):
    g = x @ gate.T
    return g * sigmoid(g) * (x @ up.T)


def rotate(x, positions, base):
    """Rotary embedding of [..., rows, width] over adjacent pairs."""
    width = x.shape[-1]
    turn = np.exp(1j * positions[:, None] * base ** (-np.arange(0, width, 2) / width))
    y = (x[..., ::2] + 1j * x[..., 1::2]) * turn
    return np.stack((y.real, y.imag), -1).reshape(x.shape)


def stored(name, x):
    """The value the device holds: the drafter's projections are Q8_0, the rest is exact."""
    from hipengine.loading.hy4_safetensors import quantize_q8_0
    from hipengine.quant.gguf import dequantize_gguf_data

    if x.ndim == 2 and "dfly" in name and "confidence" not in name:
        x = dequantize_gguf_data(quantize_q8_0(np.ascontiguousarray(x, np.float32)).reshape(len(x), -1), 8)
    return x.astype(np.float64)


def reference(truth, cfg, d, token, target, keys, seen, pos0):
    """The published drafter in FP64: keys[i] are the target rows ``seen[i]`` draft layer i attends."""
    w = {k: stored(k, v) for k, v in truth.items() if "dfly" in k or "embed_tokens" in k}
    root, embed = "model.dfly_layers.", w["model.embed_tokens.weight"]
    rows, nope, rank, heads = d.queries, cfg.qk - cfg.rope, cfg.kv_rank, 2
    h = embed[[token] + [d.mask_token] * (rows - 1)].copy()
    f = root + "mtp_fusion."
    fused = w[f + "eh_proj.weight"] @ np.concatenate((rms(h[0], w[f + "enorm.weight"]), rms(target, w[f + "hnorm.weight"])))
    for s, name in enumerate(("gate", "gate1", "gate2")):
        h[s] += w[f + name] * fused
    positions = pos0 + np.arange(rows)
    for i in range(d.layers):
        p, a = f"{root}{i}.", f"{root}{i}.self_attn."
        y = rms(h, w[p + "input_layernorm.weight"])
        q = rms(y @ w[a + "q_a_proj.weight"].T, w[a + "q_a_layernorm.weight"]) @ w[a + "q_b_proj.weight"].T
        q = q.reshape(rows, heads, cfg.qk).swapaxes(0, 1)
        kv = y @ w[a + "kv_a_proj_with_mqa.weight"].T
        latent = rms(kv[:, :rank], w[a + "kv_a_layernorm.weight"])
        own = np.concatenate((latent, rotate(kv[:, rank:], positions, cfg.rope_base)), -1)
        table = np.concatenate((keys[i][seen[i]], own))
        b = truth[a + "kv_b_proj.weight"].reshape(heads, nope + cfg.value, rank)
        # Queries use the transpose of the key half, which is what the device stores.
        to_latent, to_value = (np.stack([stored("dfly", half) for half in part])
                               for part in (b[:, :nope].swapaxes(1, 2), b[:, nope:]))
        query = np.concatenate((q[..., :nope] @ to_latent.swapaxes(1, 2), rotate(q[..., nope:], positions, cfg.rope_base)), -1)
        score = query @ table.T / np.sqrt(cfg.qk)
        score[:, np.arange(len(table))[None] > len(seen[i]) + np.arange(rows)[:, None]] = -np.inf
        sink = np.broadcast_to(w[a + "learnable_sink_param"][:, None, None], (heads, rows, 1))
        score = np.concatenate((score, sink), -1)
        prob = np.exp(score - score.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        value = (prob[..., :-1] @ table[:, :rank]) @ to_value.swapaxes(1, 2)
        value = value.swapaxes(0, 1).reshape(rows, -1) * sigmoid(y @ w[a + "linear_gate.weight"].T)
        h = h + rms(value @ w[a + "o_proj.weight"].T, w[a + "post_proj_norm.weight"])
        m = p + "mlp."
        h = h + swiglu(rms(h, w[p + "post_attention_layernorm.weight"]), w[m + "gate_proj.weight"],
                       w[m + "up_proj.weight"]) @ w[m + "down_proj.weight"].T
    h = rms(h, w[root + "final_norm.weight"])
    logits, c = h @ w[root + "lm_head.weight"].T, root + "logit_correction."
    tokens, confidence, previous = [], [], token
    for s in range(rows):
        x = np.concatenate((rms(h[s], w[c + "hidden_norm.weight"]), rms(embed[previous], w[c + "embed_norm.weight"])))
        low = swiglu(x, w[c + "gate_proj.weight"], w[c + "up_proj.weight"]) @ w[c + "down_proj.weight"].T
        low *= w[c + "slot_scale"][s]
        logits[s] += w[c + "out_proj.weight"] @ low
        previous = int(logits[s].argmax())
        tokens.append(previous)
        head = root + "confidence_head.proj."
        confidence.append((w[head + "weight"] @ np.concatenate((h[s], low)) + w[head + "bias"]).item())
    return tokens, h, np.array(confidence)


def test_drafter_matches_the_reference(drafted):
    gen, truth, sparse = drafted
    cfg, d = gen.model.config, gen.model.dfly
    for prompt in ((2061, 2300) if sparse else (5, 131)):
        ids = np.random.default_rng(prompt).integers(0, 58, prompt).tolist()
        s = session(gen, prompt + 64, prompt)
        try:
            for start in range(0, prompt, s.rows):
                s.prefill_chunk(ids[start:start + s.rows], logits=start + s.rows >= prompt)
            keys, seen = [], []
            for n, layer in enumerate(d.target_layers):
                keys.append(fetch(s, s._keys[layer], prompt, cfg.kv_rank + cfg.rope).astype(np.float64))
                if prompt - 1 < cfg.index_top_k:
                    seen.append(np.arange(prompt))
                    continue
                groups = fetch(s, s._buf["d_history"] + n * s._window * 511 * 4, 511, dtype=np.int32)
                complete = (prompt - 1) // 4
                assert len(set(groups)) == 511 and 0 <= groups.min() and groups.max() < complete
                seen.append(np.concatenate(((groups[:, None] * 4 + np.arange(4)).ravel(), np.arange(complete * 4, prompt))))
            target = fetch(s, s._buf["d_target"], cfg.hidden).astype(np.float64)
            want, hidden, logit = reference(truth, cfg, d, 9, target, keys, seen, prompt)
            tokens, confidence = s._draft(9, 0, d.queries)
            got = fetch(s, s._buf["d_h"], d.queries, cfg.hidden)
            error = np.linalg.norm(got - hidden, axis=-1) / np.linalg.norm(hidden, axis=-1)
            assert error.max() < 2e-3, error
            assert tokens == want
            np.testing.assert_allclose(confidence, sigmoid(logit), atol=.01)
            # A shorter block proposes the same prefix.
            assert s._draft(9, 0, 2)[0] == want[:2]
        finally:
            s.close()


def worst_rollback_error(gen, sparse, monkeypatch, taken):
    """Force proposals that match the caller for ``taken`` rows and compare logits with plain decoding."""
    from hipengine.runtime import hy4_dfly

    prompt, steps = (2045, 40) if sparse else (9, 60)
    ids = np.random.default_rng(taken).integers(0, 58, prompt + steps).tolist()
    plain = session(gen, len(ids), prompt, "plain")
    ahead = session(gen, len(ids), prompt)

    def propose(token, source, rows):
        at = ahead.position + 1
        assert ids[at - 1] == token
        return [ids[at + n] if n < taken and at + n < len(ids) else 59 for n in range(rows)], [1.] * rows

    monkeypatch.setattr(ahead, "_draft", propose)
    monkeypatch.setattr(hy4_dfly, "verify_rows", lambda confidence, limit: limit)
    try:
        for s in (plain, ahead):
            for start in range(0, prompt, s.rows):
                s.prefill_chunk(ids[start:min(start + s.rows, prompt)], logits=start + s.rows >= prompt)
        worst = 0.
        for token in ids[prompt:]:
            want, got = plain.step(token), ahead.step(token)
            worst = max(worst, np.linalg.norm(got - want) / np.linalg.norm(want - want.mean()))
        assert ahead.position == plain.position and ahead.history == plain.history
        assert ahead.stats["accepted"] + ahead.stats["drafts"] in (steps, steps - 1)
        return worst
    finally:
        plain.close()
        ahead.close()


@pytest.mark.parametrize("taken", [0, 1, 3, 7])
def test_rollback_reproduces_plain_decoding(drafted, monkeypatch, taken):
    gen, _, sparse = drafted
    assert worst_rollback_error(gen, sparse, monkeypatch, taken) < 2e-3


@pytest.mark.parametrize("sparse", [False, True])
def test_production_kernels_survive_rollback(tmp_path, monkeypatch, sparse):
    from hipengine import LLM

    checkpoint(tmp_path, config(sparse=sparse, dfly=True))
    tokenizer_files(tmp_path)
    with closing(LLM(str(tmp_path), max_sequence_length=4096)) as llm:
        llm.prepare()
        gen = llm._get_text_generator()
        assert gen.weights._decode_dot4 and len(gen.weights._decode_rows) == 2
        # Several rows score attention in FP16 and one row in FP32. This random network turns that
        # 3e-4 difference into 0.2, so compare the shared-weight projections alone.
        gen.weights._half_scores = None
        for taken in (0, 3, 7):
            assert worst_rollback_error(gen, sparse, monkeypatch, taken) < 5e-2


@pytest.mark.parametrize("rows", range(1, 9))
def test_bf16_rows_match_float64(rows):
    from hipengine.core.hip import MemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_bf16_rows

    rt, rng, n, k = get_hip_runtime(), np.random.default_rng(rows), 40, 768
    x = rng.standard_normal((rows, k)).astype(np.float32)
    w = (rng.standard_normal((n, k)).astype("<f4").view("<u4") >> 16).astype("<u2")
    out = np.full(rows * n + 1, np.nan, np.float32)
    ptr = rt.malloc(x.nbytes + w.nbytes + out.nbytes)
    try:
        at = ptr + x.nbytes + w.nbytes
        for dst, array in ((ptr, x), (ptr + x.nbytes, w), (at, out)):
            rt.memcpy(dst, array.ctypes.data, array.nbytes, MemcpyKind.HOST_TO_DEVICE)
        hy4_bf16_rows(ptr, ptr + x.nbytes, at, rows, k, n)
        rt.stream_synchronize(0)
        rt.memcpy(out.ctypes.data, at, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
    finally:
        rt.free(ptr)
    want = x.astype(np.float64) @ (w.astype("<u4") << 16).view("<f4").astype(np.float64).T
    assert np.isnan(out[-1])
    assert np.linalg.norm(out[:-1].reshape(rows, n) - want) < 1e-6 * np.linalg.norm(want)


def test_width_follows_confidence():
    from hipengine.runtime.hy4_dfly import verify_rows

    assert verify_rows([.99] * 7, 8) == 8
    assert verify_rows([.99] * 7, 3) == 3
    assert verify_rows([.05] * 7, 8) == 1
    assert verify_rows([.95, .9, .02, .99, .99, .99, .99], 8) == 3


def test_public_generation_drafts_unless_turned_off(tmp_path, monkeypatch):
    from hipengine import LLM, SamplingParams
    from hipengine.runtime import hy4_dfly

    checkpoint(tmp_path, config(dfly=True))
    tokenizer_files(tmp_path)
    made = []

    class Spy(hy4_dfly.Hy4DflySession):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(hy4_dfly, "Hy4DflySession", Spy)
    greedy = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True)
    sampled = SamplingParams(max_tokens=24, temperature=1., seed=3, ignore_eos=True)
    for options, sessions in (({}, 4), ({"speculative_mtp_serving": "off"}, 0)):
        made.clear()
        with closing(LLM(str(tmp_path), max_sequence_length=256, **options)) as llm:
            for params in (greedy, sampled):
                first, second = (llm.generate_detailed(["a prompt to draft from"], params)[0] for _ in range(2))
                assert first.generated_token_ids == second.generated_token_ids and len(first.generated_token_ids) == 24
            assert llm._get_text_generator().execution_profile == "production"
        assert len(made) == sessions
        assert all(s.stats["drafts"] for s in made)


def test_argmax_of_a_scaled_sum_takes_the_first_maximum():
    from hipengine.core.hip import MemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_argmax_sum, hy4_muladd

    rt, rng = get_hip_runtime(), np.random.default_rng(0)
    for vocab in (1, 63, 2048, 2049, 120832):
        logits, delta = rng.standard_normal((2, vocab)).astype(np.float32)
        if vocab > 2048:
            logits[[2040, vocab - 1]], delta[[2040, vocab - 1]] = 50, 0  # A tie across two tiles.
        n = vocab * 4
        ptr = rt.malloc(2 * n + (vocab // 32 + 64) * 4 + 4)
        try:
            rt.memcpy(ptr, logits.ctypes.data, n, MemcpyKind.HOST_TO_DEVICE)
            rt.memcpy(ptr + n, delta.ctypes.data, n, MemcpyKind.HOST_TO_DEVICE)
            token, out = np.empty(1, np.int32), np.empty(vocab, np.float32)
            hy4_argmax_sum(ptr, ptr + n, .5, ptr + 2 * n + 4, ptr + 2 * n, vocab)
            hy4_muladd(ptr, ptr + n, ptr + n, vocab)
            rt.stream_synchronize(0)
            rt.memcpy(token.ctypes.data, ptr + 2 * n, 4, MemcpyKind.DEVICE_TO_HOST)
            rt.memcpy(out.ctypes.data, ptr, n, MemcpyKind.DEVICE_TO_HOST)
        finally:
            rt.free(ptr)
        assert token[0] == np.argmax(logits + np.float32(.5) * delta)
        np.testing.assert_allclose(out, logits + delta * delta, rtol=1e-6)
