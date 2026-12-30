"""IQ4_NL token embedding lookup equals the CPU reference, rounded to BF16.

Qwen4-35B-A3B stores ``token_embd.weight`` as IQ4_NL (18 bytes per 32 values).
The lookup is resolved through the registry on the running device's backend,
which is how the runner reaches it. Needs the HIP runtime.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.backends import resolve_backend
from hipengine.kernels.cpu_reference import gguf_iq4_nl_embedding
from hipengine.kernels.registry import resolve
from hipengine.loading.gguf import GGUFReader
from hipengine.loading.qwen35_gguf_materialize import LAYOUT_DENSE_BF16
from hipengine.runtime.qwen4_exp_embedding import resolve_qwen4_embedding_kernel
from hipengine.quant.gguf import GGMLQuantizationType, quant_layout
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")

_IQ4_NL = GGMLQuantizationType.IQ4_NL
_SHARD = Path(
    "/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL/"
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
)


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    """Round F32 to BF16 with round-half-even, as the lookup kernel does."""

    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    return ((bits + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def _lookup(backend: str, weights: np.ndarray, token_ids: list[int], hidden: int) -> np.ndarray:
    runtime = get_hip_runtime()
    vocab = weights.shape[0]
    ids = np.asarray(token_ids, dtype=np.int64)
    out = np.full((len(ids), hidden), 0xDEADBEEF, dtype=np.uint32).astype(np.uint16)
    buffers = {
        "ids": malloc(ids.nbytes, runtime=runtime),
        "weights": malloc(weights.nbytes, runtime=runtime),
        "out": malloc(out.nbytes, runtime=runtime),
    }
    try:
        copy_host_to_device(buffers["ids"], host_array_ptr(ids), runtime=runtime)
        copy_host_to_device(
            buffers["weights"], host_array_ptr(np.ascontiguousarray(weights)), runtime=runtime
        )
        copy_host_to_device(buffers["out"], host_array_ptr(out), runtime=runtime)
        resolve(
            backend=backend,
            layer="embedding",
            quant="gguf_iq4_nl",
            variant="lookup_bf16_out",
        )(
            buffers["ids"].ptr,
            buffers["weights"].ptr,
            buffers["out"].ptr,
            len(ids),
            hidden,
            vocab,
            runtime=runtime,
        )
        copy_device_to_host(host_array_ptr(out), buffers["out"], out.nbytes, runtime=runtime)
    finally:
        for buffer in buffers.values():
            free(buffer, runtime=runtime)
    return out


def _synthetic(vocab: int, hidden: int) -> np.ndarray:
    """IQ4_NL storage with finite, non-zero scales and random 4-bit codes."""

    layout = quant_layout(_IQ4_NL)
    assert (layout.block_size, layout.type_size) == (32, 18)
    rng = np.random.default_rng(20261204)
    storage = np.empty((vocab, hidden // 32, 18), dtype=np.uint8)
    scales = rng.standard_normal((vocab, hidden // 32)).astype(np.float16)
    storage[:, :, :2] = scales.view(np.uint8).reshape(vocab, hidden // 32, 2)
    storage[:, :, 2:] = rng.integers(0, 256, size=(vocab, hidden // 32, 16), dtype=np.uint8)
    return np.ascontiguousarray(storage).reshape(vocab, hidden // 32 * 18)


def test_dense_bf16_qwen4_embedding_uses_batch_lookup_for_prompt_rows() -> None:
    backend = resolve_backend("auto", warn=False)
    runtime = get_hip_runtime()
    vocab, hidden = 37, 256
    rng = np.random.default_rng(20261230)
    weights = _bf16_bits(rng.standard_normal((vocab, hidden)).astype(np.float32))
    weight = SimpleNamespace(spec=SimpleNamespace(layout=LAYOUT_DENSE_BF16, quant_key="bf16"))
    kernel = resolve_qwen4_embedding_kernel(backend, weight)

    for token_ids in ([5], [0, vocab - 1, 5, 5, 17]):
        ids = np.asarray(token_ids, dtype=np.int64)
        out = np.full((len(ids), hidden), 0xDEAD, dtype=np.uint16)
        buffers = {
            "ids": malloc(ids.nbytes, runtime=runtime),
            "weights": malloc(weights.nbytes, runtime=runtime),
            "out": malloc(out.nbytes, runtime=runtime),
        }
        try:
            copy_host_to_device(buffers["ids"], host_array_ptr(ids), runtime=runtime)
            copy_host_to_device(
                buffers["weights"], host_array_ptr(np.ascontiguousarray(weights)), runtime=runtime
            )
            copy_host_to_device(buffers["out"], host_array_ptr(out), runtime=runtime)
            kernel(
                buffers["ids"].ptr,
                buffers["weights"].ptr,
                buffers["out"].ptr,
                len(ids),
                hidden,
                vocab,
                runtime=runtime,
            )
            copy_device_to_host(host_array_ptr(out), buffers["out"], out.nbytes, runtime=runtime)
        finally:
            for buffer in buffers.values():
                free(buffer, runtime=runtime)
        assert np.array_equal(out, weights[ids])


def test_iq4_nl_lookup_matches_cpu_dequant_on_synthetic_rows() -> None:
    backend = resolve_backend("auto", warn=False)
    vocab, hidden = 37, 128
    weights = _synthetic(vocab, hidden)
    token_ids = [0, vocab - 1, 5, 5, 17]

    got = _lookup(backend, weights, token_ids, hidden)

    dense = gguf_iq4_nl_embedding(token_ids, weights)
    assert dense.shape == (len(token_ids), hidden) and np.isfinite(dense).all()
    assert np.array_equal(got, _bf16_bits(dense))
    # Distinct tokens give distinct rows; the repeated token repeats exactly.
    assert not np.array_equal(got[0], got[1]) and np.array_equal(got[2], got[3])


def test_iq4_nl_lookup_rejects_a_width_that_is_not_whole_blocks() -> None:
    from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_embedding import (
        gguf_iq4_nl_embedding_bf16_out,
    )

    with pytest.raises(ValueError, match="divisible by GGUF gguf_iq4_nl block size 32"):
        gguf_iq4_nl_embedding_bf16_out(0, 0, 0, 1, 2048 + 16, 4, runtime=get_hip_runtime())


def test_live_iq4_nl_lookup_matches_real_qwen4_embedding_rows() -> None:
    if not _SHARD.exists():
        pytest.skip(f"local Qwen4-35B-A3B shard missing: {_SHARD}")
    reader = GGUFReader(_SHARD)
    weights = reader.tensor_data("token_embd.weight")
    vocab, hidden = reader.tensor_info("token_embd.weight").shape
    assert (vocab, hidden, weights.shape[1]) == (248_320, 2_048, 2_048 // 32 * 18)

    token_ids = [9707, 9419, 11, 1814, 248_319, 0]
    got = _lookup(resolve_backend("auto", warn=False), weights, token_ids, hidden)

    rows = gguf_iq4_nl_embedding(token_ids, np.asarray(weights))
    assert rows.shape == (len(token_ids), hidden)
    assert np.isfinite(rows).all() and np.abs(rows).max() > 0.01
    assert np.array_equal(got, _bf16_bits(rows))
