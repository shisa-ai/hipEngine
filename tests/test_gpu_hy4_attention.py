"""Hy4 MLA GPU attention matches the NumPy reference on gfx1151.

Covers full-context chunks, sliding-window rings that have and have not wrapped,
decode-sized single-token chunks, and causal masking inside a chunk.
"""

import numpy as np
import pytest

from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


def _reference(query, keys, sinks, positions, window, kv_rank, scale):
    from hipengine.kernels.cpu_reference.hy4 import mla_attend

    rows = keys.shape[0]
    pos_last = int(positions[-1])
    out = np.empty((len(positions), query.shape[1], kv_rank), dtype=np.float32)
    for j, pos in enumerate(positions):
        if window:
            if pos_last + 1 <= rows:
                lo = max(0, pos - window + 1)
                active = keys[lo : pos + 1]
            else:
                abspos = pos_last - (pos_last - np.arange(rows)) % rows
                keep = (abspos <= pos) & (abspos > pos - window)
                active = keys[np.nonzero(keep)[0]]
        else:
            active = keys[: pos + 1]
        out[j] = mla_attend(query[j], active, active[:, :kv_rank], sinks, scale)
    return out


def _run(pos0, tokens, window, rows, kv_rank=64, heads=4, head_dim=96, seed=7):
    from hipengine.runtime.hy4_attention import Hy4Attention

    rng = np.random.default_rng(seed)
    query = rng.standard_normal((tokens, heads, head_dim), dtype=np.float32)
    keys = rng.standard_normal((rows, head_dim), dtype=np.float32)
    sinks = rng.standard_normal(heads, dtype=np.float32)
    scale = np.float32(1 / np.sqrt(head_dim))
    positions = np.arange(pos0, pos0 + tokens)
    attn = Hy4Attention()
    out = attn.attend(query, keys, sinks, positions,
                      sliding_window=window, kv_rank=kv_rank, scale=float(scale))
    ref = _reference(query, keys, sinks, positions, window, kv_rank, scale)
    np.testing.assert_allclose(out, ref, rtol=2e-5, atol=2e-5)


def test_full_context_chunk():
    _run(0, 8, 0, 1024)


def test_full_context_mid_chunk():
    _run(100, 32, 0, 1024)


def test_sliding_window_unwrapped():
    _run(100, 32, 64, 64)


def test_sliding_window_wrapped():
    _run(700, 32, 64, 64)


def test_sliding_window_wrap_inside_chunk():
    _run(60, 32, 64, 64)


def test_decode_full():
    _run(37, 1, 0, 128)


def test_decode_sliding_window_wrapped():
    _run(700, 1, 64, 64)


def test_persistent_kv_cache_matches_fresh_upload():
    from hipengine.runtime.hy4_attention import Hy4Attention

    rng = np.random.default_rng(11)
    window, rows, kv_rank, heads, head_dim = 64, 64, 64, 4, 96
    attn = Hy4Attention()
    keys = rng.standard_normal((rows, head_dim), dtype=np.float32)
    sinks = rng.standard_normal(heads, dtype=np.float32)
    scale = np.float32(1 / np.sqrt(head_dim))
    cache_key = ("test-session", 3)
    pos = 0
    while pos < 150:
        chunk = min(7, 150 - pos)
        positions = np.arange(pos, pos + chunk)
        query = rng.standard_normal((chunk, heads, head_dim), dtype=np.float32)
        cached = attn.attend(query, keys, sinks, positions, sliding_window=window,
                             kv_rank=kv_rank, scale=float(scale), cache_key=cache_key)
        fresh = attn.attend(query, keys, sinks, positions, sliding_window=window,
                            kv_rank=kv_rank, scale=float(scale))
        np.testing.assert_allclose(cached, fresh, rtol=1e-6, atol=1e-6)
        pos += chunk


def test_stale_cache_entry_resets_for_new_session():
    """A reused cache key from a dead session must not leak stale rows."""
    from hipengine.runtime.hy4_attention import Hy4Attention

    rng = np.random.default_rng(13)
    window, rows, kv_rank, heads, head_dim = 64, 64, 64, 4, 96
    attn = Hy4Attention()
    keys = rng.standard_normal((rows, head_dim), dtype=np.float32)
    sinks = rng.standard_normal(heads, dtype=np.float32)
    scale = np.float32(1 / np.sqrt(head_dim))
    cache_key = ("stale-session", 99)
    # First session fills exactly one 32-position chunk, then "dies".
    positions = np.arange(0, 32)
    query = rng.standard_normal((32, heads, head_dim), dtype=np.float32)
    attn.attend(query, keys, sinks, positions, sliding_window=window,
                kv_rank=kv_rank, scale=float(scale), cache_key=cache_key)
    # A new session reusing the same key starts from position 0 with the same
    # chunk size; without the staleness reset, rows 0-31 would never upload.
    query = rng.standard_normal((32, heads, head_dim), dtype=np.float32)
    cached = attn.attend(query, keys, sinks, positions, sliding_window=window,
                         kv_rank=kv_rank, scale=float(scale), cache_key=cache_key)
    fresh = attn.attend(query, keys, sinks, positions, sliding_window=window,
                        kv_rank=kv_rank, scale=float(scale))
    np.testing.assert_allclose(cached, fresh, rtol=1e-6, atol=1e-6)
