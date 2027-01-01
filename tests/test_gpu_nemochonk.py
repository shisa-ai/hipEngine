"""GPU tests for the NemoChonk device runner against the NumPy reference."""

from __future__ import annotations

import ctypes
import json
import time
from pathlib import Path

import numpy as np
import pytest


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


@pytest.fixture(autouse=True)
def _sure_drafts(monkeypatch):
    """A head with random weights is never sure of a token, and would hardly draft: draft as if it gave no chances.

    Returns the real ones.
    """

    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner

    real = NemochonkMTPDeviceRunner.draft_probabilities
    monkeypatch.setattr(NemochonkMTPDeviceRunner, "draft_probabilities", lambda self, rows: None)
    return real


def _build_runner(
    tmp_path: Path,
    pattern: str,
    *,
    use_w8_trunk: bool = False,
    context_length: int = 128,
    state_slots: int = 1,
    kv_page_size: int = 16,
    kv_pool_pages: int | None = None,
    **params_overrides,
):
    from hipengine.loading.nemochonk import NemochonkHostWeights, load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern=pattern, **params_overrides)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend

    device_weights = NemochonkDeviceWeights(
        spec, index, target_arch=hip_target_arch_for_backend(resolve_backend('auto')),
        use_w8_trunk=use_w8_trunk,
    )
    runner = NemochonkDeviceRunner(
        spec,
        device_weights,
        context_length=context_length,
        state_slots=state_slots,
        kv_page_size=kv_page_size,
        kv_pool_pages=kv_pool_pages,
    )
    return spec, host, device_weights, runner


@pytest.mark.parametrize("pattern", ["M", "M-", "ME", "*", "*E", "M-M*E"])
def test_device_forward_matches_reference(tmp_path: Path, pattern: str):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(tmp_path, pattern)
    try:
        ref = NemochonkReference(spec, host)
        tokens = [1, 2, 3, 4]
        runner.reset()
        device_logits = runner.forward(tokens, all_logits=True)
        reference_logits = ref.forward(tokens)
        np.testing.assert_allclose(device_logits, reference_logits, atol=2e-5, rtol=2e-5)
        runner.reset()
        a = runner.forward(tokens[:2], all_logits=True)
        b = runner.forward(tokens[2:], all_logits=True)
        np.testing.assert_allclose(
            np.concatenate((a, b), axis=0), reference_logits, atol=2e-5, rtol=2e-5
        )
    finally:
        runner.close()
        weights.free()


def test_device_grouped_moe_matches_reference_at_64_tokens(tmp_path: Path):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(tmp_path, "ME")
    try:
        ref = NemochonkReference(spec, host, capacity=128)
        tokens = list(range(10, 74))
        runner.reset()
        device_logits = runner.forward(tokens, all_logits=True)
        reference_logits = ref.forward(tokens)
        np.testing.assert_allclose(
            device_logits, reference_logits, atol=3e-5, rtol=3e-5
        )
    finally:
        runner.close()
        weights.free()


@pytest.mark.parametrize("length", [65, 127])
def test_device_sorted_moe_matches_reference_above_64_tokens(
    tmp_path: Path, length: int
):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(tmp_path, "ME")
    try:
        ref = NemochonkReference(spec, host, capacity=128)
        tokens = list(range(10, 10 + length))
        reference_logits = ref.forward(tokens)
        # Exact verification arithmetic keeps the scalar sorted kernels and
        # matches the reference tightly.
        runner.reset()
        exact_logits = runner.forward(
            tokens, all_logits=True, exact_arithmetic=True
        )
        np.testing.assert_allclose(
            exact_logits, reference_logits, atol=3e-5, rtol=3e-5
        )
        # Production prefill uses the BF16 WMMA expert route; accumulation
        # order differs within the BF16 precision class.
        runner.reset()
        wmma_logits = runner.forward(tokens, all_logits=True)
        rel_l2 = float(
            np.linalg.norm(wmma_logits - reference_logits)
            / (np.linalg.norm(reference_logits) + 1e-8)
        )
        assert rel_l2 <= 8e-3, f"WMMA sorted MoE rel_l2={rel_l2}"
        assert float(np.max(np.abs(wmma_logits - reference_logits))) <= 0.02
    finally:
        runner.close()
        weights.free()


def test_device_gdp_prefill_matches_reference_above_threshold(tmp_path: Path):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(
        tmp_path, "ME", gdp_householder=3
    )
    try:
        ref = NemochonkReference(spec, host, capacity=128)
        tokens = list(range(10, 75))
        reference_logits = ref.forward(tokens)
        runner.reset()
        exact_logits = runner.forward(
            tokens, all_logits=True, exact_arithmetic=True
        )
        np.testing.assert_allclose(
            exact_logits, reference_logits, atol=3e-5, rtol=3e-5
        )
        runner.reset()
        wmma_logits = runner.forward(tokens, all_logits=True)
        rel_l2 = float(
            np.linalg.norm(wmma_logits - reference_logits)
            / (np.linalg.norm(reference_logits) + 1e-8)
        )
        assert rel_l2 <= 8e-3, f"GDP+WMMA MoE rel_l2={rel_l2}"
        assert float(np.max(np.abs(wmma_logits - reference_logits))) <= 0.02
    finally:
        runner.close()
        weights.free()


def test_device_wide_fused_read_write_matches_separate(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.loading.nemochonk import (
        float32_to_bf16_bits,
        load_nemochonk_spec,
    )
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        DeviceAllocator,
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="ME")
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    runner = NemochonkDeviceRunner(spec, weights, context_length=32)
    allocator = DeviceAllocator(runner.runtime)
    try:
        rng = np.random.default_rng(5)
        rows, hidden, streams = 4, spec.hidden_size, spec.num_residual_streams
        streams_bits = float32_to_bf16_bits(
            (rng.standard_normal(rows * hidden * streams) * 0.5).astype(np.float32)
        )
        update_bits = float32_to_bf16_bits(
            (rng.standard_normal(rows * hidden) * 0.2).astype(np.float32)
        )
        extra_bits = float32_to_bf16_bits(
            (rng.standard_normal(rows * hidden) * 0.1).astype(np.float32)
        )
        wlogit = rng.standard_normal(streams).astype(np.float32)
        rlogit = rng.standard_normal(streams).astype(np.float32)
        nlogit = rng.standard_normal(streams).astype(np.float32)
        nslogit = rng.standard_normal(streams).astype(np.float32)
        nw = rng.standard_normal(hidden).astype(np.float32)
        nsw = rng.standard_normal(hidden).astype(np.float32)

        def dev(array):
            buf = allocator.alloc(array.nbytes)
            runner.runtime.memcpy(
                buf, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE
            )
            return buf

        streams_p = dev(streams_bits)
        update_p = dev(update_bits)
        extra_p = dev(extra_bits)
        wlogit_p = dev(wlogit)
        rlogit_p = dev(rlogit)
        nlogit_p = dev(nlogit)
        nslogit_p = dev(nslogit)
        nw_p = dev(nw)
        nsw_p = dev(nsw)
        out_fused = allocator.alloc(rows * hidden * streams * 2)
        out_sep = allocator.alloc(rows * hidden * streams * 2)
        norm_fused = allocator.alloc(rows * hidden * 2)
        norm_sep = allocator.alloc(rows * hidden * 2)
        snorm_fused = allocator.alloc(rows * hidden * 2)
        snorm_sep = allocator.alloc(rows * hidden * 2)
        eps = spec.rms_norm_eps
        runner.glue.wide_write(
            streams_p, update_p, extra_p, wlogit_p, rlogit_p,
            spec.wide_residual_max_forget, out_fused, rows, hidden, streams, 1,
            nlogit_p, nw_p, norm_fused, nslogit_p, nsw_p, snorm_fused, eps,
        )
        runner.glue.wide_write(
            streams_p, update_p, extra_p, wlogit_p, rlogit_p,
            spec.wide_residual_max_forget, out_sep, rows, hidden, streams, 1,
        )
        runner.glue.wide_read(
            out_sep, nlogit_p, nw_p, norm_sep, rows, hidden, streams, eps,
            nslogit_p, nsw_p, snorm_sep,
        )
        runner.runtime.stream_synchronize(0)

        def host(buf, count):
            arr = np.zeros(count, dtype=np.uint16)
            runner.runtime.memcpy(
                arr.ctypes.data, buf, arr.nbytes, HipMemcpyKind.DEVICE_TO_HOST
            )
            return arr

        np.testing.assert_array_equal(
            host(out_fused, rows * hidden * streams),
            host(out_sep, rows * hidden * streams),
        )
        np.testing.assert_array_equal(
            host(norm_fused, rows * hidden), host(norm_sep, rows * hidden)
        )
        np.testing.assert_array_equal(
            host(snorm_fused, rows * hidden), host(snorm_sep, rows * hidden)
        )
    finally:
        allocator.free_all()
        runner.close()
        weights.free()


def test_device_flash_dense_mqa_matches_reference(tmp_path: Path):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(
        tmp_path, "*", index_topk=128
    )
    try:
        ref = NemochonkReference(spec, host, capacity=128)
        tokens = list(range(10, 75))
        runner.reset()
        device_logits = runner.forward(tokens, all_logits=True)
        reference_logits = ref.forward(tokens)
        np.testing.assert_allclose(
            device_logits, reference_logits, atol=3e-5, rtol=3e-5
        )
    finally:
        runner.close()
        weights.free()


@pytest.mark.parametrize("heads", [16, 32])
def test_mqa_wmma_attention_fp8_matches_flash_dense_and_sparse(heads):
    from hipengine.core.device import Device
    from hipengine.core.dtype import DType
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.core.tensor import Tensor
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.kvcache.spans import KVLiveSpans
    from hipengine.loading.nemochonk import float32_to_bf16_bits, round_bf16
    from hipengine.quant.mxfp import quantize_e4m3_blocks
    from hipengine.runtime.nemochonk_device import DeviceAllocator

    runtime = get_hip_runtime()
    allocator = DeviceAllocator(runtime)
    glue = NemochonkGlue("gfx1151", runtime=runtime)

    def upload(array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        ptr = allocator.alloc(array.nbytes)
        runtime.memcpy(
            ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE
        )
        return ptr

    def download_bf16(ptr: int, shape: tuple[int, ...]) -> np.ndarray:
        bits = np.zeros(shape, dtype=np.uint16)
        runtime.memcpy(
            bits.ctypes.data, ptr, bits.nbytes, HipMemcpyKind.DEVICE_TO_HOST
        )
        return (bits.astype(np.uint32) << 16).view(np.float32)

    try:
        rng = np.random.default_rng(17)
        dim, page = 256, 16
        max_pages = 8
        live = 58
        tokens, start_pos = 37, 21
        physical_tokens = max_pages * page
        q = round_bf16(
            (rng.standard_normal((tokens, heads, dim)) * 0.5).astype(np.float32)
        )
        k_raw = round_bf16(
            (rng.standard_normal((physical_tokens, dim)) * 0.7).astype(np.float32)
        )
        v_raw = round_bf16(
            (rng.standard_normal((physical_tokens, dim)) * 0.9).astype(np.float32)
        )
        k_codes, k_scales = quantize_e4m3_blocks(k_raw, 128)
        v_codes, v_scales = quantize_e4m3_blocks(v_raw, 128)
        block_table = rng.permutation(max_pages).astype(np.int32)
        block_table_dev = upload(block_table)
        live_dev = upload(np.array([live], dtype=np.int64))
        device = Device("hip", 0)
        spans = KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(
                block_table_dev, (max_pages,), DType.INT32, device
            ),
            live_counts=Tensor.from_handle(
                live_dev, (1,), DType.INT64, device
            ),
            max_live_count=live,
            storage_dtype=DType.INT8,
        )
        q_dev = upload(float32_to_bf16_bits(q))
        k_cache = upload(k_codes)
        v_cache = upload(v_codes)
        k_scale_dev = upload(k_scales.astype(np.float32))
        v_scale_dev = upload(v_scales.astype(np.float32))
        scale = float(dim ** -0.5)
        block_shift = page.bit_length() - 1

        decoded_ptr = allocator.alloc(live * 512 * 2)

        def compare_attention(
            q_ptr: int,
            indices_ptr: int,
            out_tokens: int,
            out_start: int,
            topk: int,
            sparse: int,
        ) -> np.ndarray:
            flash_ptr = allocator.alloc(out_tokens * heads * dim * 2, zero=True)
            wmma_ptr = allocator.alloc(out_tokens * heads * dim * 2, zero=True)
            decoded_out_ptr = allocator.alloc(
                out_tokens * heads * dim * 2, zero=True
            )
            glue.mqa_flash_attention_fp8_paged(
                q_ptr, k_cache, v_cache, k_scale_dev, v_scale_dev,
                indices_ptr, flash_ptr, out_tokens, out_start, heads, dim,
                topk, scale, sparse, spans, block_shift, max_pages,
            )
            glue.mqa_wmma_attention_fp8_paged(
                q_ptr, k_cache, v_cache, k_scale_dev, v_scale_dev,
                indices_ptr, wmma_ptr, out_tokens, out_start, heads, dim,
                topk, scale, sparse, spans, block_shift, max_pages,
            )
            glue.decode_kv_fp8_paged(
                k_cache, v_cache, k_scale_dev, v_scale_dev, decoded_ptr, spans,
                live, block_shift, max_pages,
            )
            glue.mqa_wmma_attention_decoded_paged(
                q_ptr, decoded_ptr, indices_ptr, decoded_out_ptr, out_tokens,
                out_start, heads, dim, topk, scale, sparse, spans,
            )
            runtime.stream_synchronize(0)
            flash = download_bf16(flash_ptr, (out_tokens, heads, dim))
            wmma = download_bf16(wmma_ptr, (out_tokens, heads, dim))
            decoded = download_bf16(decoded_out_ptr, (out_tokens, heads, dim))
            diff = np.abs(flash - wmma)
            assert float(diff.max()) <= 0.02
            assert float(diff.mean()) <= 2e-4
            np.testing.assert_array_equal(decoded, wmma)
            return wmma

        # Dense causal path with a non-zero prefix position and shuffled pages.
        compare_attention(q_dev, 0, tokens, start_pos, 0, 0)
        # Dispatch threshold: single-token dense owner below 32 tokens and the
        # four-token dense owner at 32 with full blocks.
        compare_attention(q_dev, 0, 31, 27, 0, 0)
        compare_attention(q_dev, 0, 32, 26, 0, 0)

        # Sparse path with a non-multiple-of-16 topk, -1 padding, and an
        # all-invalid row that must produce zeros rather than NaN.
        sparse_tokens, topk = 19, 37
        indices = np.full((sparse_tokens, topk), -1, dtype=np.int32)
        for row in range(1, sparse_tokens):
            count = min(live, 5 + row)
            indices[row, :count] = rng.choice(
                live, size=count, replace=False
            ).astype(np.int32)
        indices_dev = upload(indices)
        wmma_sparse = compare_attention(
            q_dev, indices_dev, sparse_tokens, 0, topk, 1
        )
        assert np.all(wmma_sparse[0] == 0.0)
        assert np.isfinite(wmma_sparse).all()
    finally:
        allocator.free_all()


@pytest.mark.parametrize("heads,start,pages", [(4, 40, 5), (8, 40, 5), (8, 2300, 150)])
def test_index_panel_scores_match_the_generic_scorer(heads, start, pages):
    """The last case has more keys than one workgroup of the generic scorer takes."""
    from hipengine.core.device import Device
    from hipengine.core.dtype import DType
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.core.tensor import Tensor
    from hipengine.kernels.hip_gfx1151 import nemochonk_index as index
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.kvcache.spans import KVLiveSpans
    from hipengine.loading.nemochonk import float32_to_bf16_bits
    from hipengine.quant.mxfp import quantize_e4m3_blocks
    from hipengine.runtime.nemochonk_device import DeviceAllocator

    runtime = get_hip_runtime()
    allocator = DeviceAllocator(runtime)
    glue = NemochonkGlue("gfx1151", runtime=runtime)

    def upload(array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        ptr = allocator.alloc(array.nbytes)
        runtime.memcpy(ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    try:
        rng = np.random.default_rng(heads)
        rows, page, dim = 21, 16, 128
        capacity, live = page * pages, start + rows
        codes, scales = quantize_e4m3_blocks(rng.standard_normal((capacity, dim)).astype(np.float32), dim)
        table = upload(rng.permutation(pages).astype(np.int32))
        counts = upload(np.array([live], dtype=np.int64))
        device = Device("hip", 0)
        spans = KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(table, (pages,), DType.INT32, device),
            live_counts=Tensor.from_handle(counts, (1,), DType.INT64, device),
            max_live_count=live,
            storage_dtype=DType.INT8,
        )
        keys, key_scales = upload(codes), upload(scales.astype(np.float32))
        q = upload(float32_to_bf16_bits(rng.standard_normal((rows, heads * dim)).astype(np.float32)))
        weights = upload(float32_to_bf16_bits(rng.uniform(0.1, 2.0, (rows, heads)).astype(np.float32)))
        generic, panels = (upload(np.full((rows, capacity), np.nan, np.float32)) for _ in range(2))
        glue.indexer_score_fp8_paged(
            q, keys, key_scales, weights, generic, rows, start, heads, dim, capacity, 0.03, 1e-6, spans, 4, pages)
        key_panels, panel_scales = allocator.alloc(pages * index.INDEX_PANEL_BYTES), allocator.alloc(capacity * 4)
        query_panels, q_weights = allocator.alloc(6 * index.INDEX_PANEL_BYTES), allocator.alloc(rows * 16)
        index.nemochonk_index_pack_key_panels(keys, key_scales, table, counts, key_panels, panel_scales, 0, live, 4, pages)
        for head in range(0, heads, 4):
            index.nemochonk_index_pack_query_panels(
                q, weights, query_panels, q_weights, rows, heads, head, 0.03, 1e-6)
            index.nemochonk_index_panel_scores(
                q_weights, key_panels, query_panels, panel_scales, panels, rows, start, capacity, 0, live,
                accumulate=head > 0)
        runtime.stream_synchronize(0)
        found = np.zeros((2, rows, capacity), dtype=np.float32)
        for host, ptr in zip(found, (generic, panels)):
            runtime.memcpy(host.ctypes.data, ptr, host.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        for row in range(rows):
            seen = start + row + 1
            assert found[0, row, :seen].max() > 0
            np.testing.assert_allclose(found[1, row, :seen], found[0, row, :seen], rtol=1e-4, atol=1e-6)
            assert np.isneginf(found[1, row, seen:live]).all()
    finally:
        allocator.free_all()


@pytest.mark.parametrize("head_dim,topk,heads", [
    (256, 2048, 4), (128, 100, 3), (44, 33, 2), (256, None, 4), (128, None, 3), (44, None, 2)])
def test_fp8_attention_matches_float64(head_dim, topk, heads):
    """Keys in shuffled pages: selected ones with unused slots, or all of them."""
    from hipengine.core.device import Device
    from hipengine.core.dtype import DType
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.core.tensor import Tensor
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.kvcache.spans import KVLiveSpans
    from hipengine.loading.nemochonk import float32_to_bf16_bits
    from hipengine.quant.mxfp import quantize_e4m3_blocks
    from hipengine.runtime.nemochonk_device import DeviceAllocator

    runtime = get_hip_runtime()
    allocator = DeviceAllocator(runtime)
    glue = NemochonkGlue("gfx1151", runtime=runtime)

    def upload(array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        ptr = allocator.alloc(array.nbytes)
        runtime.memcpy(ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    try:
        rng = np.random.default_rng(head_dim)
        rows, page, pages, blocks = 2, 16, 160 if topk else head_dim // 2, (head_dim + 127) // 128
        live, scale = page * pages, head_dim**-0.5
        table = rng.permutation(pages).astype(np.int32)
        cache, values = [], []
        for _ in range(2):
            x = rng.standard_normal((live, head_dim)).astype(np.float32)
            parts = [quantize_e4m3_blocks(x[:, b * 128:(b + 1) * 128], 128) for b in range(blocks)]
            codes = np.concatenate([part[0].reshape(live, -1) for part in parts], 1).astype(np.uint8)
            scales = np.stack([part[1].reshape(live) for part in parts], 1).astype(np.float32)
            exponent, mantissa = (codes >> 3) & 15, (codes & 7).astype(np.float64)
            exact = np.where(exponent == 0, mantissa * 2.0**-9, (1 + mantissa / 8) * 2.0 ** (exponent.astype(int) - 7))
            exact = np.where(codes & 0x80, -exact, exact) * np.repeat(scales, 128, 1)[:, :head_dim]
            assert np.abs(exact - x).max() < 0.3
            cache.append((upload(codes), upload(scales)))
            values.append(exact)
        if topk:
            index = np.stack([rng.permutation(live)[:topk] for _ in range(rows)]).astype(np.int32)
            index[1, rng.permutation(topk)[: topk // 3]] = -1
        else:
            index = np.stack([np.where(np.arange(live) < live - rows + row + 1, np.arange(live), -1)
                              for row in range(rows)])
        q = float32_to_bf16_bits(rng.standard_normal((rows, heads, head_dim)).astype(np.float32))
        device = Device("hip", 0)
        spans = KVLiveSpans.paged_uniform(
            block_table=Tensor.from_handle(upload(table), (pages,), DType.INT32, device),
            live_counts=Tensor.from_handle(upload(np.array([live], np.int64)), (1,), DType.INT64, device),
            max_live_count=live,
            storage_dtype=DType.INT8,
        )
        out = upload(np.zeros_like(q))
        (keys, key_scales), (vals, val_scales) = cache
        if topk:
            glue.mqa_sparse_attention_fp8_paged(
                upload(q), keys, vals, key_scales, val_scales, upload(index), out, rows, heads, head_dim, topk,
                scale, spans, 4, pages)
        else:
            glue.mqa_dense_attention_fp8_paged(
                upload(q), keys, vals, key_scales, val_scales, out, rows, live - rows, heads, head_dim,
                scale, spans, 4, pages)
        runtime.stream_synchronize(0)
        found = np.empty_like(q)
        runtime.memcpy(found.ctypes.data, out, found.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        found = (found.astype(np.uint32) << 16).view(np.float32)
        q = (q.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        for row in range(rows):
            chosen = index[row][index[row] >= 0]
            physical = table[chosen // page] * page + chosen % page
            logits = q[row] @ values[0][physical].T * scale
            weights = np.exp(logits - logits.max(1, keepdims=True))
            expected = weights / weights.sum(1, keepdims=True) @ values[1][physical]
            assert np.linalg.norm(found[row] - expected) <= 3e-3 * np.linalg.norm(expected)
    finally:
        allocator.free_all()


def test_device_indexer_topk_stable_ties_and_prefix(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.loading.nemochonk import load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        DeviceAllocator,
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="ME")
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    runner = NemochonkDeviceRunner(spec, weights, context_length=32)
    allocator = DeviceAllocator(runner.runtime)
    try:
        rng = np.random.default_rng(9)
        rows, capacity, topk = 3, 32, 8
        scores = rng.integers(-3, 4, size=(rows, capacity)).astype(np.float32)
        scores[:, 20:] = -99.0
        scores_p = allocator.alloc(scores.nbytes)
        runner.runtime.memcpy(
            scores_p, scores.ctypes.data, scores.nbytes, HipMemcpyKind.HOST_TO_DEVICE
        )
        indices_p = allocator.alloc(rows * topk * 4)
        runner.glue.indexer_topk(
            scores_p, indices_p, rows, 15, capacity, topk
        )
        runner.runtime.stream_synchronize(0)
        got = np.zeros((rows, topk), dtype=np.int32)
        runner.runtime.memcpy(
            got.ctypes.data, indices_p, got.nbytes, HipMemcpyKind.DEVICE_TO_HOST
        )
        for r in range(rows):
            selected = np.argsort(-scores[r, :16], kind="stable")[:topk]
            selected.sort()
            np.testing.assert_array_equal(got[r], selected)
        from hipengine.kernels.hip_gfx1151.nemochonk_index import nemochonk_index_topk

        for start_pos in (6, 15):
            nemochonk_index_topk(scores_p, indices_p, rows, start_pos, capacity, topk)
            runner.runtime.stream_synchronize(0)
            runner.runtime.memcpy(
                got.ctypes.data, indices_p, got.nbytes, HipMemcpyKind.DEVICE_TO_HOST
            )
            for r in range(rows):
                pos = start_pos + r
                if pos + 1 <= topk:
                    expected = np.array(
                        [i if i <= pos else -1 for i in range(topk)], dtype=np.int32
                    )
                else:
                    selected = np.argsort(-scores[r, : pos + 1], kind="stable")[:topk]
                    selected.sort()
                    expected = np.full(topk, -1, dtype=np.int32)
                    expected[: len(selected)] = selected
                np.testing.assert_array_equal(got[r], expected)
        # Prefix positions shorter than topk fill 0..pos and pad with -1.
        runner.glue.prefix_indices(indices_p, 1, 2, topk)
        runner.runtime.stream_synchronize(0)
        runner.runtime.memcpy(
            got[:1].ctypes.data, indices_p, topk * 4, HipMemcpyKind.DEVICE_TO_HOST
        )
        np.testing.assert_array_equal(
            got[0], np.array([0, 1, 2, -1, -1, -1, -1, -1], dtype=np.int32)
        )
    finally:
        allocator.free_all()
        runner.close()
        weights.free()


def test_device_sparse_indexer_chunked_and_incremental(tmp_path: Path):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E", index_topk=8)
    try:
        ref = NemochonkReference(spec, host)
        tokens = list(range(10, 30))
        runner.reset()
        device_full = runner.forward(tokens, all_logits=True)
        reference_full = ref.forward(tokens)
        np.testing.assert_allclose(device_full, reference_full, atol=3e-5, rtol=3e-5)

        runner.reset()
        ref.reset()
        chunks = [runner.forward(tokens[:5], all_logits=True), runner.forward(tokens[5:12], all_logits=True)]
        ref_chunks = [ref.forward(tokens[:5]), ref.forward(tokens[5:12])]
        np.testing.assert_allclose(chunks[0], ref_chunks[0], atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(chunks[1], ref_chunks[1], atol=3e-5, rtol=3e-5)

        runner.reset()
        ref.reset()
        for token in tokens:
            device_row = runner.forward([token], all_logits=True)
            reference_row = ref.forward([token])
            np.testing.assert_allclose(device_row, reference_row, atol=3e-5, rtol=3e-5)
    finally:
        runner.close()
        weights.free()


def test_device_sparse_boundary_chunked_and_flash_matches_reference(tmp_path: Path):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E", index_topk=8)
    try:
        ref = NemochonkReference(spec, host, capacity=64)
        tokens = list(range(10, 35))
        runner.reset()
        device = runner.forward(tokens, all_logits=True)
        reference = ref.forward(tokens)
        np.testing.assert_allclose(device, reference, atol=3e-5, rtol=3e-5)

        runner.reset()
        ref.reset()
        first = runner.forward(tokens[:8], all_logits=True)
        second = runner.forward(tokens[8:], all_logits=True)
        ref_first = ref.forward(tokens[:8])
        ref_second = ref.forward(tokens[8:])
        np.testing.assert_allclose(first, ref_first, atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(second, ref_second, atol=3e-5, rtol=3e-5)
    finally:
        runner.close()
        weights.free()


def test_device_fp8_panel_indexer_matches_reference(tmp_path: Path):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(
        tmp_path,
        "M*",
        context_length=128,
        index_heads=4,
        index_head_dim=128,
        fp8_indexer=True,
        index_topk=8,
    )
    try:
        ref = NemochonkReference(spec, host, capacity=128)
        tokens = list(range(10, 30))
        runner.reset()
        device = runner.forward(tokens, all_logits=True)
        ref.reset()
        reference = ref.forward(tokens)
        np.testing.assert_allclose(device, reference, atol=3e-5, rtol=3e-5)

        runner.reset()
        ref.reset()
        first = runner.forward(tokens[:12], all_logits=True)
        second = runner.forward(tokens[12:], all_logits=True)
        ref_first = ref.forward(tokens[:12])
        ref_second = ref.forward(tokens[12:])
        np.testing.assert_allclose(first, ref_first, atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(second, ref_second, atol=3e-5, rtol=3e-5)
    finally:
        runner.close()
        weights.free()


def test_device_context_limit_refuses_next_token(tmp_path: Path):
    spec, host, weights, runner = _build_runner(
        tmp_path, "M-M*E", context_length=16
    )
    try:
        runner.reset()
        runner.forward(list(range(16)), compute_logits=False)
        with pytest.raises(ValueError, match="exceed context 16"):
            runner.forward([1])
    finally:
        runner.close()
        weights.free()


def test_device_mxfp4_kernel_matches_decoded_experts(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.loading.nemochonk import (
        NemochonkHostWeights,
        bf16_bits_to_float32,
        float32_to_bf16_bits,
        load_nemochonk_spec,
        round_bf16,
    )
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.quant.mxfp import decode_mxfp4_expert
    from hipengine.runtime.nemochonk_device import (
        DeviceAllocator,
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="ME")
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    runner = NemochonkDeviceRunner(spec, weights, context_length=32)
    allocator = DeviceAllocator(runner.runtime)
    try:
        rng = np.random.default_rng(3)
        x = round_bf16((rng.standard_normal(spec.expert_latent_dim) * 0.5).astype(np.float32))
        x_bits = float32_to_bf16_bits(x)
        x_dev = allocator.alloc(x_bits.nbytes)
        runner.runtime.memcpy(
            x_dev, x_bits.ctypes.data, x_bits.nbytes, HipMemcpyKind.HOST_TO_DEVICE
        )
        out_dev = allocator.alloc(spec.expert_hidden_dim * 2)
        runner.glue.mxfp4_gemv(
            x_dev,
            weights.ptr("b0.expert_w1"),
            weights.ptr("b0.expert_w1_scale"),
            out_dev,
            spec.expert_latent_dim,
            spec.expert_hidden_dim,
        )
        out_bits = np.zeros(spec.expert_hidden_dim, dtype=np.uint16)
        runner.runtime.memcpy(
            out_bits.ctypes.data, out_dev, out_bits.nbytes, HipMemcpyKind.DEVICE_TO_HOST
        )
        got = bf16_bits_to_float32(out_bits)
        bank_weights, bank_scales = host.expert_bank_arrays(0, "w1")
        expected = round_bf16(
            x.astype(np.float32) @ decode_mxfp4_expert(bank_weights[0], bank_scales[0]).T
        )
        np.testing.assert_allclose(got, expected, atol=1e-6, rtol=1e-6)
    finally:
        allocator.free_all()
        runner.close()
        weights.free()


def test_device_sorted_mxfp4_panel_chunk_rows_match_reference(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.loading.nemochonk import (
        NemochonkHostWeights,
        bf16_bits_to_float32,
        float32_to_bf16_bits,
        load_nemochonk_spec,
        round_bf16,
    )
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.quant.mxfp import decode_mxfp4_expert
    from hipengine.runtime.nemochonk_device import (
        DeviceAllocator,
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(
        pattern="ME",
        num_experts=2,
        experts_per_tok=2,
        expert_hidden_dim=64,
        expert_latent_dim=32,
    )
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    runner = NemochonkDeviceRunner(spec, weights, context_length=128)
    allocator = DeviceAllocator(runner.runtime)
    try:
        tokens, top_k = 41, 2
        pairs = tokens * top_k
        selected = np.zeros(pairs, dtype=np.int32)
        selected[64:] = 1
        pair_weights = np.linspace(0.25, 1.25, pairs, dtype=np.float32)
        rng = np.random.default_rng(11)
        x = round_bf16(
            rng.standard_normal((tokens, spec.expert_latent_dim)).astype(np.float32) * 0.5
        )
        x_bits = float32_to_bf16_bits(x)

        def dev(array):
            buf = allocator.alloc(array.nbytes)
            runner.runtime.memcpy(
                buf, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE
            )
            return buf

        def host_f32(ptr, count):
            out = np.zeros(count, dtype=np.float32)
            runner.runtime.memcpy(
                out.ctypes.data, ptr, out.nbytes, HipMemcpyKind.DEVICE_TO_HOST
            )
            return out

        def host_bf16(ptr, count):
            bits = np.zeros(count, dtype=np.uint16)
            runner.runtime.memcpy(
                bits.ctypes.data, ptr, bits.nbytes, HipMemcpyKind.DEVICE_TO_HOST
            )
            return bf16_bits_to_float32(bits)

        selected_dev = dev(selected)
        weights_dev = dev(pair_weights)
        expert_offsets = allocator.alloc((spec.num_experts + 1) * 4)
        sorted_tokens = allocator.alloc(pairs * 4)
        sorted_weights = allocator.alloc(pairs * 4)
        sorted_orig = allocator.alloc(pairs * 4)
        chunk_expert = allocator.alloc(pairs * 4)
        chunk_start = allocator.alloc(pairs * 4)
        chunk_rows = allocator.alloc(pairs * 4)
        chunk_count = allocator.alloc(4)
        runner.glue.sort_pairs_by_expert(
            selected_dev,
            weights_dev,
            pairs,
            spec.num_experts,
            top_k,
            expert_offsets,
            sorted_tokens,
            sorted_weights,
            sorted_orig,
            chunk_expert,
            chunk_start,
            chunk_rows,
            chunk_count,
            64,
        )
        chunk_count_host = np.zeros(1, dtype=np.int32)
        runner.runtime.memcpy(
            chunk_count_host.ctypes.data,
            chunk_count,
            4,
            HipMemcpyKind.DEVICE_TO_HOST,
        )
        assert int(chunk_count_host[0]) == 2
        rows_host = np.zeros(pairs, dtype=np.int32)
        runner.runtime.memcpy(
            rows_host.ctypes.data, chunk_rows, pairs * 4, HipMemcpyKind.DEVICE_TO_HOST
        )
        assert rows_host[:2].tolist() == [64, 18]

        x_dev = dev(x_bits)
        pair_hidden = allocator.alloc(pairs * spec.expert_hidden_dim * 2)
        pair_accum = allocator.alloc(pairs * spec.expert_latent_dim * 4)
        max_chunks = max(
            1, spec.num_experts + (pairs + 127) // 128
        )
        runner.glue.sorted_mxfp4_panel_relu2(
            x_dev,
            weights.ptr("b0.expert_w1"),
            weights.ptr("b0.expert_w1_scale"),
            sorted_tokens,
            chunk_expert,
            chunk_start,
            chunk_rows,
            chunk_count,
            runner.ws["moe_activation"],
            pair_hidden,
            spec.expert_latent_dim,
            spec.expert_hidden_dim,
            pairs,
            max_chunks,
        )
        runner.glue.sorted_mxfp4_panel_accum(
            pair_hidden,
            weights.ptr("b0.expert_w2"),
            weights.ptr("b0.expert_w2_scale"),
            sorted_orig,
            sorted_weights,
            chunk_expert,
            chunk_start,
            chunk_rows,
            chunk_count,
            pair_accum,
            spec.expert_hidden_dim,
            spec.expert_latent_dim,
            pairs,
            max_chunks,
        )
        got_hidden_sorted = host_bf16(
            pair_hidden, pairs * spec.expert_hidden_dim
        ).reshape(pairs, spec.expert_hidden_dim)
        sorted_orig_host = np.zeros(pairs, dtype=np.int32)
        runner.runtime.memcpy(
            sorted_orig_host.ctypes.data,
            sorted_orig,
            pairs * 4,
            HipMemcpyKind.DEVICE_TO_HOST,
        )
        got_hidden = np.empty_like(got_hidden_sorted)
        got_hidden[sorted_orig_host] = got_hidden_sorted
        got_accum = host_f32(pair_accum, pairs * spec.expert_latent_dim).reshape(
            pairs, spec.expert_latent_dim
        )

        w1_bank, s1_bank = host.expert_bank_arrays(0, "w1")
        w2_bank, s2_bank = host.expert_bank_arrays(0, "w2")
        expected_hidden = np.zeros(
            (pairs, spec.expert_hidden_dim), dtype=np.float32
        )
        expected_accum = np.zeros((pairs, spec.expert_latent_dim), dtype=np.float32)
        for pair in range(pairs):
            token = pair // top_k
            expert = int(selected[pair])
            w1 = round_bf16(
                decode_mxfp4_expert(w1_bank[expert], s1_bank[expert]).astype(np.float32)
            )
            w2 = round_bf16(
                decode_mxfp4_expert(w2_bank[expert], s2_bank[expert]).astype(np.float32)
            )
            total = round_bf16(x[token] @ w1.T)
            clamped = spec.activation_clamp_scale * np.tanh(
                total / spec.activation_clamp_scale
            )
            relu = np.maximum(clamped, 0.0)
            expected_hidden[pair] = round_bf16(relu * relu)
            expected_accum[pair] = pair_weights[pair] * round_bf16(
                expected_hidden[pair] @ w2.T
            )

        hidden_rel = float(
            np.linalg.norm(got_hidden - expected_hidden)
            / (np.linalg.norm(expected_hidden) + 1e-8)
        )
        accum_rel = float(
            np.linalg.norm(got_accum - expected_accum)
            / (np.linalg.norm(expected_accum) + 1e-8)
        )
        assert hidden_rel <= 8e-3, f"hidden rel_l2={hidden_rel}"
        assert accum_rel <= 8e-3, f"accum rel_l2={accum_rel}"
        assert float(np.max(np.abs(got_hidden - expected_hidden))) <= 0.02
        assert float(np.max(np.abs(got_accum - expected_accum))) <= 0.02
        assert np.isfinite(got_hidden).all() and np.isfinite(got_accum).all()
    finally:
        allocator.free_all()
        runner.close()
        weights.free()


def test_device_mtp_forward_matches_reference(tmp_path: Path):
    from hipengine.loading.nemochonk import NemochonkHostWeights, load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceWeights,
        NemochonkMTPDeviceRunner,
    )
    from hipengine.runtime.nemochonk_reference import NemochonkReference, round_bf16
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    mtp_runner = NemochonkMTPDeviceRunner(spec, weights, context_length=128)
    try:
        ref = NemochonkReference(spec, host)
        tokens = list(range(10, 22))
        rng = np.random.default_rng(1)
        hidden = round_bf16(
            rng.standard_normal((len(tokens), spec.hidden_size)).astype(np.float32) * 0.1
        )
        mtp_runner.reset()
        ref.reset()
        device_logits, device_hidden = mtp_runner.forward(
            tokens, hidden, all_logits=True, return_hidden=True
        )
        reference_logits, reference_hidden = ref.mtp_forward(
            tokens, hidden, return_hidden=True
        )
        np.testing.assert_allclose(device_logits, reference_logits, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(device_hidden, reference_hidden, atol=2e-5, rtol=2e-5)

        mtp_runner.reset()
        ref.reset()
        first = mtp_runner.forward(tokens[:5], hidden[:5], all_logits=True)
        second = mtp_runner.forward(tokens[5:], hidden[5:], all_logits=True)
        np.testing.assert_allclose(
            np.concatenate((first, second), axis=0),
            reference_logits,
            atol=2e-5,
            rtol=2e-5,
        )

        mtp_runner.reset()
        ref.reset()
        rows = []
        for token, row_hidden in zip(tokens, hidden):
            rows.append(mtp_runner.forward([token], row_hidden[None, :], all_logits=True))
            np.testing.assert_allclose(
                rows[-1], ref.mtp_forward([token], row_hidden[None, :]),
                atol=2e-5, rtol=2e-5,
            )
        np.testing.assert_allclose(
            np.concatenate(rows, axis=0), reference_logits, atol=2e-5, rtol=2e-5
        )
    finally:
        mtp_runner.close()
        weights.free()


def test_device_mtp_sorted_moe_matches_reference_above_64_tokens(tmp_path: Path):
    from hipengine.loading.nemochonk import NemochonkHostWeights, load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceWeights,
        NemochonkMTPDeviceRunner,
    )
    from hipengine.runtime.nemochonk_reference import NemochonkReference, round_bf16
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    mtp_runner = NemochonkMTPDeviceRunner(spec, weights, context_length=128)
    try:
        ref = NemochonkReference(spec, host, capacity=128)
        tokens = list(range(10, 75))
        rng = np.random.default_rng(2)
        hidden = round_bf16(
            rng.standard_normal((len(tokens), spec.hidden_size)).astype(np.float32) * 0.1
        )
        mtp_runner.reset()
        ref.reset()
        device_logits, device_hidden = mtp_runner.forward(
            tokens, hidden, all_logits=True, return_hidden=True
        )
        reference_logits, reference_hidden = ref.mtp_forward(
            tokens, hidden, return_hidden=True
        )
        logits_rel_l2 = float(
            np.linalg.norm(device_logits - reference_logits)
            / (np.linalg.norm(reference_logits) + 1e-8)
        )
        hidden_rel_l2 = float(
            np.linalg.norm(device_hidden - reference_hidden)
            / (np.linalg.norm(reference_hidden) + 1e-8)
        )
        assert logits_rel_l2 <= 8e-3, f"MTP WMMA MoE logits rel_l2={logits_rel_l2}"
        assert hidden_rel_l2 <= 8e-3, f"MTP WMMA MoE hidden rel_l2={hidden_rel_l2}"
        assert float(np.max(np.abs(device_logits - reference_logits))) <= 0.02
        assert float(np.max(np.abs(device_hidden - reference_hidden))) <= 0.02
    finally:
        mtp_runner.close()
        weights.free()


def test_device_mtp_flash_dense_mqa_matches_reference(tmp_path: Path):
    from hipengine.loading.nemochonk import NemochonkHostWeights, load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceWeights,
        NemochonkMTPDeviceRunner,
    )
    from hipengine.runtime.nemochonk_reference import NemochonkReference, round_bf16
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="*E", with_mtp=True, index_topk=128)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    mtp_runner = NemochonkMTPDeviceRunner(spec, weights, context_length=128)
    try:
        ref = NemochonkReference(spec, host, capacity=128)
        tokens = list(range(10, 26))
        rng = np.random.default_rng(4)
        hidden = round_bf16(
            rng.standard_normal((len(tokens), spec.hidden_size)).astype(np.float32) * 0.1
        )
        mtp_runner.reset()
        ref.reset()
        device_logits, device_hidden = mtp_runner.forward(
            tokens, hidden, all_logits=True, return_hidden=True
        )
        reference_logits, reference_hidden = ref.mtp_forward(
            tokens, hidden, return_hidden=True
        )
        np.testing.assert_allclose(device_logits, reference_logits, atol=3e-5, rtol=3e-5)
        np.testing.assert_allclose(device_hidden, reference_hidden, atol=3e-5, rtol=3e-5)
    finally:
        mtp_runner.close()
        weights.free()


def test_generator_mtp_matches_ar(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        assert generator.supports_speculative_mtp
        for temperature, seed in ((0.0, None), (0.8, 123)):
            for prompt in ([5], [5, 6, 7, 8], list(range(5, 17)), list(range(5, 37))):
                request = GenerationRequest(
                    prompts=[tuple(prompt)],
                    max_tokens=12,
                    temperature=temperature,
                    top_p=1.0,
                    ignore_eos=True,
                    seed=seed,
                )
                ar = generator.generate_detailed(request)[0]
                mtp = generator.generate_speculative_mtp_detailed(request)[0]
                assert mtp.generated_token_ids == ar.generated_token_ids
                assert mtp.text == ar.text
        # A request for one token ends before the first draft.
        first = generator.generate_detailed(
            GenerationRequest(
                prompts=[(5, 6, 7, 8)],
                max_tokens=1,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
        )[0]
        stopped = generator.generate_speculative_mtp_detailed(
            GenerationRequest(
                prompts=[(5, 6, 7, 8)],
                max_tokens=1,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
        )[0]
        assert stopped.generated_token_ids == first.generated_token_ids
    finally:
        generator.close()


@pytest.mark.parametrize("batch", [False, True])
def test_exact_checks_give_the_scores_of_single_steps(tmp_path: Path, batch: bool):
    """Of every row, also in the step after a rejection at any place."""

    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkBatchSegment
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8))
    generator = NemochonkGenerator(
        model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
        backend="hip_gfx1151", context_length=128)
    prompt, text = [5, 6, 7, 8], [130, 253, 24, 9, 77, 41, 12, 60, 18]
    try:
        runner = generator._ensure_runner()
        runner.forward(prompt)
        single = [np.array(runner.forward([token])[-1]) for token in text]
        for rows in range(2, runner.max_snapshot_tokens + 1):
            for kept in range(1, rows + 1):
                runner.reset()
                runner.forward(prompt)
                options = dict(all_logits=True, return_hidden=True, save_snapshots=True, exact_arithmetic=True)
                if batch:
                    segment = NemochonkBatchSegment(slot=0, token_ids=tuple(text[:rows]), start_pos=len(prompt))
                    scores, _ = runner.forward_batch([segment], **options)
                else:
                    scores, _ = runner.forward_device(
                        text[:rows], start_pos=len(prompt), update_position=False, **options)
                for row in range(rows):
                    np.testing.assert_array_equal(runner.copy_logits_row(scores, row, rows), single[row])
                if kept < rows:
                    runner.restore_gdp_snapshot(kept)
                runner.position = len(prompt) + kept
                np.testing.assert_array_equal(runner.forward([text[kept]])[-1], single[kept])
    finally:
        generator.close()


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("explicit", [False, True])
def test_direct_drafting_copies_repeated_text(tmp_path: Path, monkeypatch, temperature: float, explicit: bool):
    """Right copies, and wrong ones at every place, give the text of plain decoding."""

    from hipengine.generation import nemochonk
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8))
    generator = nemochonk.NemochonkGenerator(
        model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
        backend="hip_gfx1151", context_length=128)
    generator.speculative_candidate_budget, generator.speculative_candidate_budget_is_default = 3, not explicit
    request = GenerationRequest(
        prompts=[(5, 6, 7, 8)], max_tokens=64, temperature=temperature, top_p=1.0, ignore_eos=True, seed=7)
    observed = []
    try:
        ordinary = generator.generate_detailed(request)[0].generated_token_ids

        def propose(self, generated, limit, *, first=None):
            assert tuple(generated) == ordinary[:len(generated)]
            if len(observed) % 4 == 3:  # The head drafts again after a copy.
                observed.append(None)
                return ()
            text = list(ordinary[len(generated):][:limit])
            wrong = len(observed) % 9
            if wrong < len(text):
                text[wrong] = (text[wrong] + 1) % 50
            return tuple(text)

        monkeypatch.setattr(nemochonk.CopyDrafts, "propose", propose)
        monkeypatch.setattr(nemochonk.CopyDrafts, "observe",
                            lambda self, accepted, checked: observed.append((accepted, checked)))
        output = generator.generate_speculative_mtp_detailed(request)[0]
        stats = generator.last_mtp_stats
    finally:
        generator.close()
    assert output.generated_token_ids == ordinary
    copied = [pair for pair in observed if pair]
    deepest = 3 if explicit else 7
    assert max(checked for _, checked in copied) == deepest
    assert {accepted for accepted, _ in copied} >= set(range(deepest))
    # The last one may have ended the answer, which is not reported.
    assert stats["copied_drafts"] >= sum(checked for _, checked in copied) > 0
    assert stats["drafts_drafted"] > stats["copied_drafts"]


def _keep_slot(runner, slot: int, tokens):
    """What a stored prompt keeps of a slot that has read ``tokens``."""
    from hipengine.kvcache.prompt_parts import SessionState
    from hipengine.runtime.nemochonk_device import NemochonkSlot

    state = SessionState(NemochonkSlot(runner, slot, step=len(tokens)))
    return state.save(0, len(tokens), len(tokens), lambda stored, size: stored.release())


def _put_back(runner, slot: int, tokens, stored) -> None:
    from hipengine.kvcache.prompt_parts import SessionState
    from hipengine.runtime.nemochonk_device import NemochonkSlot

    session = NemochonkSlot(runner, slot, step=len(tokens))
    session.resume(())
    SessionState(session).restore([stored], 0, len(tokens))
    session.resume(tokens)


class _SlotPrompt:
    """One prompt in one slot, read alone and call by call, so that its logits do not depend on its neighbours."""

    def __init__(self, reuse, runner, slot: int, ids, *, step: int = 16, tags=None):
        from hipengine.runtime.nemochonk_device import NemochonkSlot

        self.runner, self.slot, self.ids = runner, slot, tuple(ids)
        runner.reset_slot(slot)
        self.run = reuse.begin(NemochonkSlot(runner, slot, step=step), self.ids, tags)
        self.at, self.logits = self.run.start, None

    def step(self, most: int) -> None:
        from hipengine.runtime.nemochonk_device import NemochonkBatchSegment

        end = self.at + self.run.take(self.at, most)
        last = end == len(self.ids)
        logits, _ = self.runner.forward_batch(
            [NemochonkBatchSegment(self.slot, self.ids[self.at:end], self.at)], compute_logits=last
        )
        if last:
            self.logits = self.runner.copy_logits_row(logits, 0, 1).copy()
        self.at = end
        self.run.done(end)

    def finish(self, most: int = 16):
        while self.at < len(self.ids):
            self.step(most)
        self.run.close()
        return self

    def end(self) -> None:
        self.run.close()
        self.runner.reset_slot(self.slot)


def test_device_restores_a_stored_prompt_bit_for_bit(tmp_path: Path):
    from hipengine.kvcache.prompt_reuse import PromptReuse

    _spec, _host, weights, runner = _build_runner(tmp_path, "M-M*E", context_length=32)
    reuse = PromptReuse(32)
    try:
        tokens = tuple(range(5, 17))
        tags = lambda value: [0, 0, value] + [0] * 9
        first = _SlotPrompt(reuse, runner, 0, tokens, step=8, tags=tags(42)).finish()
        again = _SlotPrompt(reuse, runner, 0, tokens, step=8, tags=tags(42))
        assert (first.run.start, again.run.start, runner.position) == (0, 8, 8)
        np.testing.assert_array_equal(again.finish().logits, first.logits)
        assert _SlotPrompt(reuse, runner, 0, tokens, step=8, tags=tags(43)).run.start == 0  # Another image.
        assert _SlotPrompt(reuse, runner, 0, tokens[:8], step=8, tags=tags(42)[:8]).run.start == 0  # No token to read.
        reuse.clear()
        assert _SlotPrompt(reuse, runner, 0, tokens, step=8, tags=tags(42)).run.start == 0
    finally:
        reuse.close()
        runner.close()
        weights.free()


@pytest.mark.parametrize("victim", [0, 1])
def test_overlapping_prompts_run_together_while_one_ends_and_pages_run_short(tmp_path: Path, victim: int):
    """Two running prompts share pages. One is cancelled, a third takes its slot, and a stored prompt has to go."""
    from hipengine.kvcache.prompt_reuse import PromptReuse

    # A pool of ten pages: the survivor needs four, the third prompt six, and the stored one that nobody uses two.
    _spec, _host, weights, runner = _build_runner(
        tmp_path, "M-M*E", context_length=128, state_slots=2, kv_page_size=16, kv_pool_pages=10, index_topk=8)
    reuse, off = PromptReuse(128), PromptReuse(128)
    off.mode = "off"
    try:
        common = tuple(range(5, 37))
        tails = [tuple(range(40, 64)), tuple(range(70, 94))]
        third = tuple((n * 7) % 90 + 5 for n in range(96))

        def cold(ids, cuts):
            prompt = _SlotPrompt(off, runner, 0, ids)
            for end in cuts:
                prompt.step(end - prompt.at)
            prompt.end()
            return prompt.logits

        # The calls of the prompts below, which are 32 tokens and then eight at a time.
        expected = [cold(common + tail, (16, 32, 40, 48, 56)) for tail in tails]
        expected_third = cold(third, (16, 32, 48, 64, 80, 96))
        for ids in (tuple(range(150, 183)), common + (99,)):
            _SlotPrompt(reuse, runner, 0, ids).finish().end()  # Stored at 16 and 32.
        stored = {entry.key for entry in reuse._store}
        running = [_SlotPrompt(reuse, runner, slot, common + tail) for slot, tail in enumerate(tails)]
        assert [prompt.at for prompt in running] == [32, 32]
        page = runner.kv_store.block_table(0)[0]
        assert page == runner.kv_store.block_table(1)[0] and runner.kv_store.refcount(page) == 4
        for prompt in running:
            prompt.step(8)
        running[victim].end()
        survivor, other = running[1 - victim], _SlotPrompt(reuse, runner, victim, third)
        while survivor.at < 56 or other.at < 96:
            for prompt, most in ((survivor, 8), (other, 16)):
                if prompt.at < len(prompt.ids):
                    prompt.step(most)
        np.testing.assert_array_equal(survivor.logits, expected[1 - victim])
        np.testing.assert_array_equal(other.logits, expected_third)
        assert len(stored) == 4 and len(stored - {entry.key for entry in reuse._store}) == 2
        assert runner.kv_store.used_pages == 10 and not any(entry.leases for entry in reuse._store)
        survivor.end()
        other.end()
        reuse.close()
        assert not runner.kv_store.used_pages
    finally:
        reuse.close()
        runner.close()
        weights.free()


@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("victim", [0, 1])
def test_engine_ends_one_of_two_overlapping_requests_and_uses_its_slot_again(
    tmp_path: Path, monkeypatch, victim: int, drafts: bool
):
    """The same through the engine loop, for ordinary and drafting requests."""
    from hipengine.generation import nemochonk
    from hipengine.runtime.nemochonk_device import KV_PAGE_SIZE, _kv_bytes, _resolve_fp8_flags
    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    )
    # Both requests can reserve their full limits, but the third prompt and
    # the survivor cannot fit alongside the unused stored prefix.
    pool_pages = 90
    text = lambda step, count: tuple(offset * step % 200 + 1 for offset in range(count))
    common = text(7, 512)
    pair, third, unused = (common + text(11, 88), common + text(13, 88)), text(17, 600), text(19, 520)

    def engine():
        generator = nemochonk.NemochonkGenerator(
            model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
            backend="hip_gfx1151", context_length=1024,
        )
        # The placement planner and the allocator must see the same byte budget.
        spec = generator.spec
        flags = _resolve_fp8_flags(spec.dsa_fp8_indexer, spec.dsa_fp8_kv_cache, None, None)
        monkeypatch.setattr(nemochonk, "_KV_POOL_BYTES", pool_pages * KV_PAGE_SIZE * _kv_bytes(spec, *flags))
        adapter = SubmitPollTextGenerator(
            generator, capacity=2, config=EngineLoopConfig(max_active_requests=2, max_prefill_chunk_tokens=64)
        )
        runner, first_logits = adapter._runner, {}
        select = runner._select_next_single

        def record(row, ptr, *, row_index=0, row_count=1):
            if row.request_id not in first_logits:
                first_logits[row.request_id] = runner._device_runner.copy_logits_row(ptr, row_index, row_count).copy()
            return select(row, ptr, row_index=row_index, row_count=row_count)

        runner._select_next_single = record

        def submit(prompt):
            request = GenerationRequest(
                prompts=(prompt,), max_tokens=8, temperature=0.0, top_p=1.0, ignore_eos=True)
            return (adapter.submit_speculative_detailed if drafts else adapter.submit_detailed)(request)

        def finish(submission):
            for _ in range(2000):
                if adapter.generation_complete(submission):
                    output = adapter.take_result(submission)[0]
                    reused = output.telemetry.diagnostics["prefix_cache"]["reused_tokens"]
                    return first_logits[submission.request_ids[0]], output.generated_token_ids, reused
                adapter.poll(max_ticks=1)
            raise RuntimeError("the request stalled")

        return generator, adapter, submit, finish

    def cold(prompt):
        generator, adapter, submit, finish = engine()
        try:
            return finish(submit(prompt))
        finally:
            adapter.close()
            generator.close()

    generator, adapter, submit, finish = engine()
    try:
        reuse, rows = generator._reuse, adapter._runner._rows
        finish(submit(unused))
        store = adapter._runner._device_runner.kv_store
        assert store.pool_pages == pool_pages
        (nobody_uses,) = (entry.key for entry in reuse._store)
        finish(submit(common + (9,)))
        (both_use,) = {entry.key for entry in reuse._store} - {nobody_uses}
        running = [submit(prompt) for prompt in pair]
        ids = [submission.request_ids[0] for submission in running]
        for _ in range(2000):
            if all(rid in rows and rows[rid].reading is not None for rid in ids):
                break
            adapter.poll(max_ticks=1)
        else:
            pytest.fail(f"requests {ids} did not overlap; remaining rows: {tuple(rows)}")
        assert [rows[rid].reading.start for rid in ids] == [512, 512]
        assert {rows[rid].slot for rid in ids} == {0, 1}
        slot = rows[ids[victim]].slot
        assert adapter.cancel_submission(running[victim]) == (True,)
        last = submit(third)
        for _ in range(2000):
            if last.request_ids[0] in rows and rows[last.request_ids[0]].slot is not None:
                break
            adapter.poll(max_ticks=1)
        else:
            pytest.fail("replacement was not admitted after cancellation")
        assert rows[last.request_ids[0]].slot == slot
        assert ids[victim] not in rows and ids[1 - victim] in rows
        survivor, other = finish(running[1 - victim]), finish(last)
        assert (survivor[2], other[2]) == (512, 0)
        for actual, expected in ((survivor, cold(pair[1 - victim])), (other, cold(third))):
            np.testing.assert_array_equal(actual[0], expected[0])
            assert actual[1] == expected[1]
        # The pool was short of pages, and the stored prompt that nobody used went first.
        stored = {entry.key for entry in reuse._store}
        assert both_use in stored and nobody_uses not in stored
        assert not rows and not any(entry.leases for entry in reuse._store)
        reuse.clear()
        assert store.used_pages == 0
    finally:
        adapter.close()
        generator.close()


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_drafts_go_as_deep_as_the_head_is_sure(tmp_path: Path, monkeypatch, temperature: float, direct: bool):
    """Any mix of depths gives the tokens of the fixed one, and an explicit depth stays."""
    from hipengine.generation import nemochonk
    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    )
    script = []
    monkeypatch.setattr(
        NemochonkMTPDeviceRunner, "draft_probabilities",
        lambda self, rows: [script.pop(0) if script else 0.99] * rows,
    )

    copies = {}
    monkeypatch.setattr(
        nemochonk.CopyDrafts, "propose",
        lambda self, generated, limit, *, first=None: tuple(copies.get(len(generated), ()))[:limit],
    )
    monkeypatch.setattr(nemochonk.CopyDrafts, "observe", lambda self, accepted, checked: seen.append(accepted))
    seen = []

    def run(probabilities, *, default):
        script[:] = probabilities
        generator = nemochonk.NemochonkGenerator(
            model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
            backend="hip_gfx1151", context_length=256,
        )
        generator.speculative_candidate_budget = 3
        generator.speculative_candidate_budget_is_default = default
        request = GenerationRequest(
            prompts=((5, 9, 13, 2, 7),), max_tokens=40, temperature=temperature, top_p=1.0, seed=3, ignore_eos=True)
        if direct:
            try:
                output = generator.generate_speculative_mtp_detailed(request)[0]
                return output.generated_token_ids, generator.last_mtp_stats["depth_histogram"]
            finally:
                generator.close()
        adapter = SubmitPollTextGenerator(generator, capacity=1, config=EngineLoopConfig(max_active_requests=1))
        try:
            submission = adapter.submit_speculative_detailed(request)
            for _ in range(2000):
                if adapter.generation_complete(submission):
                    output = adapter.take_result(submission)[0]
                    stats = output.telemetry.diagnostics["specdec2_mtp2"]
                    return output.generated_token_ids, stats["selected_depth_histogram"]
                adapter.poll(max_ticks=1)
            raise RuntimeError("the request stalled")
        finally:
            adapter.close()
            generator.close()

    expected, fixed = run([], default=False)
    assert max(map(int, fixed)) == 3
    sure, deep = run([], default=True)
    # Unsure at once; unsure at the second and at the third draft; then sure.
    mixed, depths = run([0.4, 0.9, 0.2, 0.9, 0.9, 0.3], default=True)
    assert sure == mixed == expected
    assert max(map(int, deep)) == 5
    assert {"1", "2", "5"} <= set(depths)
    # Copies that are right, wrong from some token on, and wrong at once, wherever a step begins.
    wrong = lambda token: (token + 1) % 200
    for at in range(1, 32):
        right = list(expected[at:at + 7])
        copies[at] = (right, right[:2] + [wrong(right[2])] + right[3:], [wrong(right[0])] + right[1:])[at // 2 % 3]
    copied, widths = run([], default=True)
    assert copied == expected
    assert {0, 2, 7} <= set(seen)
    assert max(map(int, widths)) == 7
    # An explicit depth holds for copies.
    copied, widths = run([], default=False)
    assert copied == expected and max(map(int, widths)) == 3


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("count", [2, 3, 5, 8])
def test_requests_that_draft_side_by_side_share_one_pass(tmp_path: Path, monkeypatch, count: int, temperature: float):
    """Its few rows go to the likeliest drafts of all, and every request gets the text of plain decoding."""

    from hipengine.generation import nemochonk
    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner, NemochonkMTPDeviceRunner
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8))
    rng = np.random.default_rng(count)
    monkeypatch.setattr(NemochonkMTPDeviceRunner, "draft_probabilities",
                        lambda self, rows: rng.choice([0.2, 0.6, 0.9, 0.99], size=rows).tolist())
    monkeypatch.setattr(NemochonkDeviceRunner, "verification_rows", property(lambda self: 8))
    texts, observed = {}, []

    def copy(self, generated, limit, *, first=None):
        """Sometimes the text that will follow, or that with a mistake in it."""
        self.confidence = 0.97
        text = next((t for t in texts.values() if len(t) > len(generated) and t[:len(generated)] == tuple(generated)), ())
        copied = list(text[len(generated):][:limit]) if rng.random() < 0.3 else []
        if copied and rng.random() < 0.5:
            copied[rng.integers(len(copied))] = 1
        return tuple(copied)

    passes = []
    forward = NemochonkDeviceRunner.forward_batch

    def counted(self, segments, **kwargs):
        if kwargs.get("return_hidden") and kwargs.get("all_logits"):
            passes.append([len(segment.token_ids) for segment in segments])
        return forward(self, segments, **kwargs)

    generator = nemochonk.NemochonkGenerator(
        model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK, backend="hip_gfx1151",
        context_length=256)
    generator.speculative_candidate_budget, generator.speculative_candidate_budget_is_default = 3, True
    adapter = SubmitPollTextGenerator(generator, capacity=8, config=EngineLoopConfig(max_active_requests=8))
    try:
        requests = [GenerationRequest(
            prompts=(tuple(range(5 + 3 * i, 17 + 3 * i)),), max_tokens=20 + 7 * i, temperature=temperature, top_p=1.0,
            seed=i, ignore_eos=True) for i in range(count)]
        for index, request in enumerate(requests):
            texts[index] = adapter.generate_detailed(request)[0].generated_token_ids
        monkeypatch.setattr(nemochonk.CopyDrafts, "propose", copy)
        monkeypatch.setattr(nemochonk.CopyDrafts, "observe",
                            lambda self, accepted, checked=None: observed.append((accepted, checked)))
        monkeypatch.setattr(NemochonkDeviceRunner, "forward_batch", counted)
        submissions = [adapter.submit_speculative_detailed(request) for request in requests]
        for _ in range(4000):
            if all(adapter.generation_complete(submission) for submission in submissions):
                break
            adapter.poll(max_ticks=1)
        outputs = [adapter.take_result(submission)[0] for submission in submissions]
    finally:
        adapter.close()
        generator.close()
    assert [output.generated_token_ids for output in outputs] == list(texts.values())
    together = [rows for rows in passes if len(rows) > 1]
    assert together and max(map(sum, together)) == 8 and max(map(len, together)) == count
    if count < 8:  # Not everybody has the same number of rows, and copies were right and wrong.
        assert any(len(set(rows)) > 1 for rows in together)
        assert any(right == checked for right, checked in observed) and any(right < checked for right, checked in observed)
    # Nobody has gone over to plain decoding for good.
    assert all(output.telemetry.diagnostics["specdec2_mtp2"]["first_fallback_position"] is None for output in outputs)


@pytest.mark.parametrize("temperature", [0.0, 0.8])  # The verifier on the device, and on the host.
def test_direct_drafting_calls_reuse_prompts(tmp_path: Path, monkeypatch, temperature: float):
    from types import SimpleNamespace

    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    )
    first_drafts, forward_impl = [], NemochonkMTPDeviceRunner._forward_impl

    def record(self, token_ids, **kwargs):
        """The hidden row from which the head drafts first depends on every row that it has read."""
        result = forward_impl(self, token_ids, **kwargs)
        if kwargs.get("compute_logits") and kwargs.get("return_hidden") and not first_drafts:
            row = np.empty(self.spec.hidden_size, np.uint16)
            self._memcpy_d2h(row, self.ws["final_hidden"] + (len(token_ids) - 1) * row.nbytes)
            first_drafts.append((self.position, row.tobytes()))
        return result

    monkeypatch.setattr(NemochonkMTPDeviceRunner, "_forward_impl", record)

    def make():
        return NemochonkGenerator(
            model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
            backend="hip_gfx1151", context_length=1024,
        )

    def request(prompt):
        return GenerationRequest(
            prompts=(prompt,), max_tokens=8, temperature=temperature, top_p=1.0, ignore_eos=True, seed=5)

    def draft(generator, prompt):
        first_drafts.clear()
        output = generator.generate_speculative_mtp_detailed(request(prompt))[0]
        report = output.telemetry.diagnostics["prefix_cache"]
        return output.generated_token_ids, first_drafts[0], report["reused_tokens"], report["lookup"]

    text = tuple(offset * 7 % 200 + 1 for offset in range(600))
    other = text[:540] + tuple(offset * 11 % 200 + 1 for offset in range(60))
    generator, cold = make(), {}
    try:
        for prompt in (text, other, text[:512], text[:513]):  # With the same calls, and nothing stored.
            fresh = make()
            cold[prompt] = draft(fresh, prompt)
            assert cold[prompt][2:] == (0, True) and cold[prompt][1][0] == len(prompt)
            fresh.configure_engine_loop(SimpleNamespace(prefix_cache="off"))
            for _ in range(2):
                assert draft(fresh, prompt)[2:] == (0, False)
            fresh.close()
        # A drafting call goes on from what an ordinary one has stored. The head knows the rest of the prompt only.
        after_ordinary = make()
        assert after_ordinary.generate_detailed(request(text))[0].generated_token_ids == cold[text][0]
        for prompt in (text, other, text[:513]):
            tokens, _first, start, _lookup = draft(after_ordinary, prompt)
            assert (tokens, start) == (cold[prompt][0], 512)
        after_ordinary.close()
        # After a drafting one the head too goes on where it was.
        for prompt, reused in ((text, 0), (text, 512), (other, 512), (text[:513], 512)):
            tokens, first, start, _lookup = draft(generator, prompt)
            assert start == reused and (tokens, first) == cold[prompt][:2]
        assert generator.generate_detailed(request(text))[0].telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 512
        # The last token has to be read, so this one starts cold. The pool has one context, and the stored prompt gives way.
        assert draft(generator, text[:512])[:3] == (*cold[text[:512]][:2], 0) and not len(generator._reuse)

        # The engine loop's requests use the same draft head.
        adapter = SubmitPollTextGenerator(generator, capacity=1, config=EngineLoopConfig(max_active_requests=1))
        submission = adapter.submit_speculative_detailed(request(other))
        while not any(row.slot is not None for row in adapter._runner._rows.values()):
            adapter.poll(max_ticks=1)
        with pytest.raises(RuntimeError, match="draft head is in use"):
            draft(generator, text)
        while not adapter.generation_complete(submission):
            adapter.poll(max_ticks=1)
        assert adapter.take_result(submission)[0].generated_token_ids == cold[other][0]
        assert draft(generator, text)[0] == cold[text][0]
        adapter.close()
    finally:
        generator.close()


def test_stored_prompts_make_room_for_the_draft_head_and_its_input(tmp_path: Path, monkeypatch):
    from hipengine.core.hip import HipError
    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import DeviceAllocator, NemochonkMTPDeviceRunner
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    )
    generator = NemochonkGenerator(
        model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
        backend="hip_gfx1151", context_length=1024,
    )
    adapter = SubmitPollTextGenerator(generator, capacity=1, config=EngineLoopConfig(max_active_requests=1))
    reuse, allocators = generator._reuse, []
    allocate, alloc = NemochonkMTPDeviceRunner._allocate_state, DeviceAllocator.alloc

    def allocate_state(self):  # The last thing that a draft head allocates.
        allocators.append(self.allocator)
        if len(reuse) > 3:
            raise HipError(2, "out of memory")
        allocate(self)

    def allocate_rows(self, nbytes, **kwargs):
        if nbytes == 600 * generator.spec.hidden_size * 2 and len(reuse) > 1:
            raise HipError(2, "out of memory")
        return alloc(self, nbytes, **kwargs)

    monkeypatch.setattr(NemochonkMTPDeviceRunner, "_allocate_state", allocate_state)
    monkeypatch.setattr(DeviceAllocator, "alloc", allocate_rows)
    try:
        requests = [GenerationRequest(
            prompts=(tuple(offset * step % 200 + 1 for offset in range(600)),),
            max_tokens=4, temperature=0.0, top_p=1.0, ignore_eos=True, resident_session_cache_action="append_none",
        ) for step in (7, 11, 13, 17, 19)]
        expected = [adapter.generate_detailed(request)[0].generated_token_ids for request in requests]
        assert len(reuse) == 5  # A request that leaves nothing to a session still stores its prompt.
        submission = adapter.submit_speculative_detailed(requests[0])
        while not adapter.generation_complete(submission):
            adapter.poll(max_ticks=1)
        output = adapter.take_result(submission)[0]
        assert output.generated_token_ids == expected[0]
        # The first try left nothing behind. Then one stored prompt went, and one more, and for the rows two.
        assert len(allocators) == 3 and [bool(a.total_bytes) for a in allocators] == [False, False, True]
        assert [entry.tokens for entry in reuse._store] == [512, 512]
    finally:
        adapter.close()
        generator.close()


def test_generator_resident_session_reuses_prefill_checkpoint(tmp_path: Path):
    from hipengine.generation.engine_loop import EngineLoopConfig
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        assert generator.supports_resident_session_kv
        runner = generator._ensure_runner()
        runner.max_tokens = 8
        prompt_a = tuple(range(5, 25))
        prompt_b = prompt_a[:16] + (70, 71, 72, 73)
        request_a = GenerationRequest(
            prompts=(prompt_a,),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            resident_session_key="session-a",
            resident_session_cache_action="append_all",
        )
        first = generator.generate_detailed(request_a)[0]
        assert first.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 0
        assert len(generator._reuse) == 2
        request_b = GenerationRequest(
            prompts=(prompt_b,),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            resident_session_key="session-a",
            resident_session_cache_action="append_all",
        )
        reused = generator.generate_detailed(request_b)[0]
        assert reused.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 16
        assert reused.telemetry.diagnostics["prefix_cache"]["prefilled_tokens"] == 4
        fresh_request = GenerationRequest(
            prompts=(prompt_b,),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        # What a prompt can reuse follows from its content, with or without a session key.
        keyless = generator.generate_detailed(fresh_request)[0]
        assert keyless.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 16
        generator.configure_engine_loop(EngineLoopConfig(prefix_cache="off"))
        fresh = generator.generate_detailed(fresh_request)[0]
        generator.configure_engine_loop(EngineLoopConfig(prefix_cache="radix"))
        assert not fresh.telemetry.diagnostics["prefix_cache"]["lookup"] and not len(generator._reuse)
        assert reused.generated_token_ids == keyless.generated_token_ids == fresh.generated_token_ids
        assert reused.text == keyless.text == fresh.text
        mismatched = GenerationRequest(
            prompts=((1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20),),
            max_tokens=2,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            resident_session_key="session-a",
            resident_session_cache_action="append_all",
        )
        no_reuse = generator.generate_detailed(mismatched)[0]
        assert no_reuse.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 0
    finally:
        generator.close()


def test_generator_serializes_concurrent_requests(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        prompts = (tuple(range(5, 17)), tuple(range(20, 32)))
        requests = tuple(
            GenerationRequest(
                prompts=(prompt,),
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
            for prompt in prompts
        )
        expected = [generator.generate_detailed(req)[0].generated_token_ids for req in requests]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda req: generator.generate_detailed(req)[0], requests))
        assert [result.generated_token_ids for result in results] == expected
        assert all(result.finish_details.reason == "length" for result in results)
    finally:
        generator.close()


def test_generator_w8_trunk_default_and_strict_profile(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    default = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    strict = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
        execution_profile="strict",
    )
    try:
        default_weights = default._ensure_runner().weights
        assert default_weights.use_w8_trunk
        assert default_weights._w8_by_bf16_ptr
        strict_weights = strict._ensure_runner().weights
        assert not strict_weights.use_w8_trunk
        assert not strict_weights._w8_by_bf16_ptr
    finally:
        default.close()
        strict.close()


def test_generator_greedy_uses_device_resident_path(tmp_path: Path, monkeypatch):
    from hipengine.generation import nemochonk as nemochonk_module
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        request = GenerationRequest(
            prompts=[(5, 6, 7, 8)],
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        expected = generator.generate_detailed(request)[0]
        stop_request = GenerationRequest(
            prompts=[(5, 6, 7, 8)],
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            stop_token_ids=(expected.generated_token_ids[2],),
        )
        stop_expected = generator.generate_detailed(stop_request)[0]
        runner = generator._ensure_runner()

        def forbidden(*args, **kwargs):
            raise AssertionError("greedy AR path should stay on the device")

        monkeypatch.setattr(runner, "forward", forbidden)
        monkeypatch.setattr(nemochonk_module, "select_token", forbidden)
        actual = generator.generate_detailed(request)[0]
        assert actual.generated_token_ids == expected.generated_token_ids
        assert actual.text == expected.text
        assert actual.finish_details == expected.finish_details
        stopped = generator.generate_detailed(stop_request)[0]
        assert stopped.generated_token_ids == stop_expected.generated_token_ids
        assert stopped.finish_details == stop_expected.finish_details
        assert stopped.finish_details.reason == "stop"
        assert stopped.finish_details.stop_sequence == (expected.generated_token_ids[2],)
    finally:
        generator.close()


@pytest.mark.parametrize("rows", [5, 8, 9, 12, 15, 16, 17, 24])
def test_device_small_row_batches_match_reference(tmp_path: Path, rows: int):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E")
    try:
        ref = NemochonkReference(spec, host, capacity=128)
        tokens = list(range(10, 10 + rows))
        runner.reset()
        device_logits = runner.forward(tokens, all_logits=True)
        reference_logits = ref.forward(tokens)
        np.testing.assert_allclose(device_logits, reference_logits, atol=2e-5, rtol=2e-5)
    finally:
        runner.close()
        weights.free()


def test_small_row_rowtile_matches_chunked_bitwise():
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.runtime.nemochonk_device import (
        _gemm_bf16_rowtile4,
        _gemm_bf16_rowtile_small,
    )

    runtime = get_hip_runtime()
    rng = np.random.default_rng(7)
    for in_features, out_features, rows in (
        (3074, 300, 17),
        (3072, 768, 8),
        (768, 3072, 24),
        (1536, 3072, 9),
    ):
        x = rng.standard_normal(rows * in_features).astype(np.float32)
        w = rng.standard_normal(in_features * out_features).astype(np.float32)
        xb = (x.view(np.uint32) >> 16).astype(np.uint16)
        wb = (w.view(np.uint32) >> 16).astype(np.uint16)
        x_ptr = runtime.malloc(xb.nbytes)
        w_ptr = runtime.malloc(wb.nbytes)
        chunked = runtime.malloc(rows * out_features * 2)
        small = runtime.malloc(rows * out_features * 2)
        try:
            runtime.memcpy(x_ptr, xb.ctypes.data, xb.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            runtime.memcpy(w_ptr, wb.ctypes.data, wb.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            _gemm_bf16_rowtile4(
                runtime, x_ptr, w_ptr, chunked, rows, in_features, out_features
            )
            _gemm_bf16_rowtile_small(
                runtime, x_ptr, w_ptr, small, rows, in_features, out_features
            )
            runtime.stream_synchronize(0)
            a = np.empty(rows * out_features, dtype=np.uint16)
            b = np.empty_like(a)
            runtime.memcpy(a.ctypes.data, chunked, a.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            runtime.memcpy(b.ctypes.data, small, b.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(a, b)
        finally:
            for ptr in (x_ptr, w_ptr, chunked, small):
                runtime.free(ptr)


def test_drafts_are_the_best_tokens_of_the_full_head(tmp_path: Path, _sure_drafts):
    """One draft and a batch of them, with their chances from the best 16 tokens."""

    from hipengine.loading.nemochonk import float32_to_bf16_bits
    from hipengine.runtime.nemochonk_device import NemochonkMTPBatchSegment, NemochonkMTPDeviceRunner

    spec, host, weights, runner = _build_runner(tmp_path, "*E", with_mtp=True, index_topk=8)
    runner.close()
    full, drafts = (NemochonkMTPDeviceRunner(spec, weights, context_length=128, state_slots=3) for _ in range(2))
    try:
        sketch = weights.head_sketch()
        assert sketch is weights.head_sketch()
        drafts.enable_screened_lm_head(sketch)
        rng = np.random.default_rng(11)
        rows = float32_to_bf16_bits(rng.standard_normal(3 * spec.hidden_size).astype(np.float32) * 0.1)
        found = []
        for mtp in (full, drafts):
            held = mtp.allocator.alloc(rows.nbytes)
            mtp._memcpy_h2d(held, rows)
            steps = [NemochonkMTPBatchSegment(slot=i, token_ids=(5 + i,), target_hidden_ptr=held + i * spec.hidden_size * 2,
                                              start_pos=0) for i in range(3)]
            batch, _ = mtp.forward_batch_device(steps, compute_logits=True)
            found.append((batch, mtp.argmax_logits(batch, 3), _sure_drafts(mtp, 3)))
            mtp.reset()
            one, _ = mtp.forward_device((5,), target_hidden_ptr=held, start_pos=0, compute_logits=True)
            assert mtp.argmax_logits(one, 1) == found[-1][1][:1]
        (logits_ptr, expected, none), (listed, tokens, chances) = found
        assert tokens == expected and none is None and listed == drafts.ws["shortlist"]
        mtp_logits, _ = full.forward_batch_device(
            [NemochonkMTPBatchSegment(slot=i, token_ids=(5 + i,), target_hidden_ptr=full.allocator._allocations[-1][0]
                                      + i * spec.hidden_size * 2, start_pos=0) for i in range(3)], compute_logits=True)
        for row, chance in enumerate(chances):
            best = np.sort(full.copy_logits_row(mtp_logits, row, 3).astype(np.float64))[::-1][:16]
            shares = np.exp(best - best[0])
            assert abs(chance - 1 / (shares.sum() + drafts.UNLISTED * shares[-1])) < 1e-3
    finally:
        drafts.close()
        full.close()
        weights.free()
    assert weights._head_sketch is None and not sketch._buffers


def test_generator_mtp_greedy_uses_device_resident_path(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        request = GenerationRequest(
            prompts=[(5, 6, 7, 8)],
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        ar = generator.generate_detailed(request)[0]
        mtp_runner = generator._ensure_mtp_runner()

        def host_forward_forbidden(*args, **kwargs):
            raise AssertionError("greedy MTP path should not call host forward")

        mtp_runner.forward = host_forward_forbidden
        mtp = generator.generate_speculative_mtp_detailed(request)[0]
        assert mtp.generated_token_ids == ar.generated_token_ids
        stats = generator.last_mtp_stats
        assert stats is not None
        assert stats["target_forwards"] == stats["iterations"]
    finally:
        generator.close()


def test_generator_mtp_penalties_stops_context_and_stats(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=32,
    )
    try:
        base = GenerationRequest(
            prompts=[(5, 6, 7, 8)],
            max_tokens=12,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        ar = generator.generate_detailed(base)[0]
        mtp = generator.generate_speculative_mtp_detailed(base)[0]
        assert mtp.generated_token_ids == ar.generated_token_ids
        stats = generator.last_mtp_stats
        assert stats is not None
        assert stats["emitted_tokens"] == 12
        assert stats["target_forwards"] == stats["iterations"]
        assert stats["drafts_accepted"] <= stats["drafts_drafted"]
        assert stats["verification_rows"] >= stats["target_forwards"]

        # Penalized sampled generation must preserve the target sampler.
        sampled = GenerationRequest(
            prompts=[(5, 6, 7, 8)],
            max_tokens=10,
            temperature=0.8,
            top_p=0.9,
            top_k=20,
            min_p=0.05,
            repetition_penalty=1.15,
            presence_penalty=0.2,
            frequency_penalty=0.1,
            seed=321,
            ignore_eos=True,
        )
        ar_sampled = generator.generate_detailed(sampled)[0]
        mtp_sampled = generator.generate_speculative_mtp_detailed(sampled)[0]
        assert mtp_sampled.generated_token_ids == ar_sampled.generated_token_ids
        assert mtp_sampled.text == ar_sampled.text

        # Stop tokens and EOS in verification slots must stop identically.
        stop_token = int(ar.generated_token_ids[1])
        for reason, stop_kwargs in (
            ("stop", {"stop_token_ids": (stop_token,), "ignore_eos": True}),
            ("eos", {"eos_token_id": stop_token, "ignore_eos": False}),
        ):
            stopped_request = GenerationRequest(
                prompts=[(5, 6, 7, 8)],
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                **stop_kwargs,
            )
            ar_stopped = generator.generate_detailed(stopped_request)[0]
            mtp_stopped = generator.generate_speculative_mtp_detailed(stopped_request)[0]
            assert mtp_stopped.generated_token_ids == ar_stopped.generated_token_ids
            assert mtp_stopped.text == ar_stopped.text
            assert mtp_stopped.finish_details.reason == ar_stopped.finish_details.reason == reason

        # Context boundary: prompt plus generation fills the declared context.
        boundary = GenerationRequest(
            prompts=[tuple(range(5, 33))],
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        ar_boundary = generator.generate_detailed(boundary)[0]
        mtp_boundary = generator.generate_speculative_mtp_detailed(boundary)[0]
        assert mtp_boundary.generated_token_ids == ar_boundary.generated_token_ids
    finally:
        generator.close()


def test_generator_mtp_forced_rejections_at_each_slot(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=64,
    )
    try:
        request = GenerationRequest(
            prompts=[(5, 6, 7, 8)],
            max_tokens=8,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        ar = generator.generate_detailed(request)[0]
        target = list(ar.generated_token_ids)
        mtp_runner = generator._ensure_mtp_runner()
        original_forward = mtp_runner.forward
        original_argmax = mtp_runner.argmax_logits
        old_budget = getattr(generator, "speculative_candidate_budget", None)
        try:
            generator.speculative_candidate_budget = 3

            def install_forced(forced: list[int]):
                state = {"index": 0}

                def patched_argmax(logits_ptr: int, rows: int) -> list[int]:
                    if rows == 1 and state["index"] < len(forced):
                        token = int(forced[state["index"]])
                        state["index"] += 1
                        return [token]
                    return original_argmax(logits_ptr, rows)

                def patched(*args, **kwargs):
                    result = original_forward(*args, **kwargs)
                    if kwargs.get("compute_logits", True) and state["index"] < len(forced):
                        token = int(forced[state["index"]])
                        state["index"] += 1
                        if isinstance(result, tuple):
                            logits = np.array(result[0], copy=True, dtype=np.float32)
                            logits[-1, :] = -1e9
                            logits[-1, token] = 1e9
                            return (logits, *result[1:])
                        logits = np.array(result, copy=True, dtype=np.float32)
                        logits[-1, :] = -1e9
                        logits[-1, token] = 1e9
                        return logits
                    return result

                mtp_runner.argmax_logits = patched_argmax
                mtp_runner.forward = patched
                return state

            for slot in range(3):
                forced = list(target[1:4])
                forced[slot] = (forced[slot] + 1) % params["vocab_size"]
                install_forced(forced)
                output = generator.generate_speculative_mtp_detailed(request)[0]
                assert list(output.generated_token_ids) == target
                stats = generator.last_mtp_stats
                assert stats is not None
                assert stats["correction_positions"][0] == slot

            # Two consecutive first-slot rejections must also recover exactly.
            wrong0 = (target[1] + 1) % params["vocab_size"]
            wrong1 = (target[2] + 1) % params["vocab_size"]
            install_forced([wrong0, 0, 0, wrong1])
            output = generator.generate_speculative_mtp_detailed(request)[0]
            assert list(output.generated_token_ids) == target
            stats = generator.last_mtp_stats
            assert stats is not None
            assert stats["correction_positions"][:2] == [0, 0]
        finally:
            mtp_runner.forward = original_forward
            mtp_runner.argmax_logits = original_argmax
            if old_budget is None:
                if hasattr(generator, "speculative_candidate_budget"):
                    delattr(generator, "speculative_candidate_budget")
            else:
                generator.speculative_candidate_budget = old_budget
    finally:
        generator.close()


def test_device_exact_verification_matches_sequential_decode(tmp_path: Path):
    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E", index_topk=8)
    try:
        prompt = [1, 2, 3]
        runner.reset()
        logits = runner.forward(prompt)[0]
        tokens: list[int] = []
        expected = []
        for _ in range(4):
            token = int(np.argmax(logits))
            tokens.append(token)
            logits = runner.forward([token])[0]
            expected.append(logits)
        runner.reset()
        runner.forward(prompt, compute_logits=False)
        batch = runner.forward(
            tokens,
            start_pos=len(prompt),
            update_position=False,
            all_logits=True,
            exact_arithmetic=True,
        )
        for row in range(len(tokens)):
            assert np.array_equal(batch[row], expected[row])
    finally:
        runner.close()
        weights.free()


def test_device_w8_trunk_exact_verification_matches_sequential_decode(tmp_path: Path):
    spec, host, weights, runner = _build_runner(
        tmp_path, "M-M*E", index_topk=8, use_w8_trunk=True
    )
    try:
        assert weights._w8_by_bf16_ptr
        prompt = [1, 2, 3]
        runner.reset()
        logits = runner.forward(prompt)[0]
        tokens: list[int] = []
        expected = []
        for _ in range(4):
            token = int(np.argmax(logits))
            tokens.append(token)
            logits = runner.forward([token])[0]
            expected.append(logits)
        runner.reset()
        runner.forward(prompt, compute_logits=False)
        batch = runner.forward(
            tokens,
            start_pos=len(prompt),
            update_position=False,
            all_logits=True,
            exact_arithmetic=True,
        )
        for row in range(len(tokens)):
            assert np.array_equal(batch[row], expected[row])
    finally:
        runner.close()
        weights.free()


def test_device_argmax_and_forward_device_parity(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.loading.nemochonk import bf16_bits_to_float32
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner

    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E", with_mtp=True)
    mtp_runner = NemochonkMTPDeviceRunner(spec, weights, context_length=128)
    runtime = runner.runtime
    allocator = runner.allocator
    hidden = spec.hidden_size

    def upload(array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        ptr = allocator.alloc(array.nbytes)
        runtime.memcpy(ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    def download(ptr: int, shape: tuple[int, ...], dtype) -> np.ndarray:
        array = np.zeros(shape, dtype=dtype)
        runtime.memcpy(array.ctypes.data, ptr, array.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        return array

    try:
        # Argmax ties must choose the lower token id like np.argmax.
        logits = np.array(
            [
                [1.0, 3.0, 3.0, 2.0, -5.0],
                [-1.0, -1.0, -2.0, -1.0, -3.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        logits_dev = upload(logits)
        ids_dev = allocator.alloc(logits.shape[0] * 4)
        runner.glue.argmax_f32(logits_dev, ids_dev, logits.shape[0], logits.shape[1])
        runtime.stream_synchronize(0)
        got_ids = download(ids_dev, (logits.shape[0],), np.int32)
        np.testing.assert_array_equal(got_ids, np.argmax(logits, axis=-1))

        tokens = [5, 6, 7]
        host_logits, host_hidden = runner.forward(
            tokens, all_logits=True, return_hidden=True
        )
        runner.reset()
        logits_ptr, hidden_ptr = runner.forward_device(
            tokens, all_logits=True, return_hidden=True
        )
        np.testing.assert_array_equal(
            runner.argmax_logits(logits_ptr, len(tokens)),
            np.argmax(host_logits, axis=-1),
        )
        got_hidden = bf16_bits_to_float32(
            download(hidden_ptr, (len(tokens), hidden), np.uint16).reshape(-1)
        ).reshape(len(tokens), hidden)
        np.testing.assert_array_equal(got_hidden, host_hidden)

        hidden_dst = allocator.alloc(len(tokens) * hidden * 2)
        runner.reset()
        logits_ptr, copied_ptr = runner.forward_device(
            tokens, all_logits=True, hidden_dst=hidden_dst
        )
        assert copied_ptr == hidden_dst
        np.testing.assert_array_equal(
            runner.argmax_logits(logits_ptr, len(tokens)),
            np.argmax(host_logits, axis=-1),
        )
        copied_hidden = bf16_bits_to_float32(
            download(hidden_dst, (len(tokens), hidden), np.uint16).reshape(-1)
        ).reshape(len(tokens), hidden)
        np.testing.assert_array_equal(copied_hidden, host_hidden)

        mtp_tokens = [6, 7]
        mtp_hidden = host_hidden[:2]
        mtp_runner.reset()
        mtp_logits, mtp_host_hidden = mtp_runner.forward(
            mtp_tokens, mtp_hidden, return_hidden=True
        )
        mtp_runner.reset()
        mtp_logits_ptr, mtp_hidden_ptr = mtp_runner.forward_device(
            mtp_tokens, target_hidden=mtp_hidden, return_hidden=True
        )
        assert mtp_runner.argmax_logits(mtp_logits_ptr, 1) == [
            int(np.argmax(mtp_logits[-1]))
        ]
        got_mtp_hidden = bf16_bits_to_float32(
            download(mtp_hidden_ptr, (len(mtp_tokens), hidden), np.uint16).reshape(-1)
        ).reshape(len(mtp_tokens), hidden)
        np.testing.assert_array_equal(got_mtp_hidden, mtp_host_hidden)
    finally:
        mtp_runner.close()
        runner.close()
        weights.free()


@pytest.mark.parametrize("room", [None, 1])
def test_greedy_screen_finds_the_token_of_the_full_head(tmp_path: Path, monkeypatch, room):
    """Without room for its candidates, the screen leaves the rows to the full head."""

    from hipengine.runtime import nemochonk_device

    if room is not None:
        monkeypatch.setattr(nemochonk_device.ScreenedHead, "ROOM", room)
    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E")
    runtime, screen, vocab = runner.runtime, runner._screen, spec.vocab_size
    full_heads = []
    gemm = runner._gemm_f32

    def multiply(x, weight, out, rows, *shape):
        if weight == weights.ptr("lm_head"):
            full_heads.append(rows)
        gemm(x, weight, out, rows, *shape)

    monkeypatch.setattr(runner, "_gemm_f32", multiply)
    try:
        for rows in (1, 2, 3, 4, 8, 16):
            tokens = list(range(3, 3 + rows))
            runner.reset()
            logits_ptr, _ = runner.forward_device(tokens, all_logits=True, exact_arithmetic=True)
            full_ids = runner.argmax_logits(logits_ptr, rows)

            runner.reset()
            full_heads.clear()
            screened, _ = runner.forward_device(
                tokens, all_logits=True, exact_arithmetic=True, argmax_only=True)
            assert screened == screen.result[0] and not full_heads
            assert runner.argmax_logits(screened, rows) == full_ids
            assert full_heads == ([] if screen.candidates <= screen.ROOM else [rows])
            assert runner.row_scores(screened, 0) == 0
            with pytest.raises(ValueError, match=f"the last pass has {rows} rows"):
                runner.argmax_logits(screened, rows + 1)
        if room is not None:
            assert full_heads

        # Every token is as good as any other. The lowest one wins.
        nothing = runner.allocator.alloc(spec.hidden_size * 2, zero=True)
        assert runner.argmax_logits(runner._screen_rows(nothing, 1), 1) == [0]
        assert screen.candidates == vocab

        # More rows than the screen takes use the full head.
        tokens = list(range(1, 18))
        runner.reset()
        logits_ptr, _ = runner.forward_device(tokens, all_logits=True, exact_arithmetic=True)
        full_ids = runner.argmax_logits(logits_ptr, len(tokens))
        runner.reset()
        logits_ptr, _ = runner.forward_device(
            tokens, all_logits=True, exact_arithmetic=True, argmax_only=True)
        assert logits_ptr == runner.ws["logits"]
        assert runner.argmax_logits(logits_ptr, len(tokens)) == full_ids
    finally:
        runner.close()
        assert runner._screen is None and not screen._buffers
        weights.free()


@pytest.mark.parametrize("room", [None, 1])
def test_draws_give_the_tokens_of_whole_rows(tmp_path: Path, monkeypatch, room):
    """What stays on the device settles a draw, or is read whole while it is still there."""

    from hipengine.generation.registry import GenerationRequest
    from hipengine.generation.row_scores import RowScores
    from hipengine.generation.sampling import RowSamplingState, select_token
    from hipengine.runtime import nemochonk_device

    if room is not None:
        monkeypatch.setattr(nemochonk_device.ScreenedHead, "ROOM", room)
    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E")
    temperatures, lists = (0.05, 0.3, 1.0, 1.5), 0
    try:
        for rows in (1, 2, 3, 8, 16):
            tokens = list(range(3, 3 + rows))
            runner.reset()
            logits_ptr, _ = runner.forward_device(tokens, all_logits=True, exact_arithmetic=True)
            whole = [np.array(runner.copy_logits_row(logits_ptr, row, rows)) for row in range(rows)]
            runner.reset()
            drawn_ptr, _ = runner.forward_device(
                tokens, all_logits=True, exact_arithmetic=True,
                temperatures=[temperatures[row % 4] for row in range(rows)])
            assert runner.argmax_logits(drawn_ptr, rows) == [int(np.argmax(row)) for row in whole]
            for row in reversed(range(rows)):
                scores = runner.copy_logits_row(drawn_ptr, row, rows)
                assert isinstance(scores, RowScores)
                lists += scores.shortlist is not None
                for seed in range(20):
                    request = GenerationRequest(
                        prompts=((1,),), max_tokens=1, temperature=temperatures[row % 4], ignore_eos=True,
                        top_p=(1.0, 0.8)[seed % 2], top_k=(0, 0, 5)[seed % 3])
                    one, other = (select_token(given, request, RowSamplingState(
                        prompt_tokens=(1,), seed=seed, row_index=0)) for given in (whole[row], scores))
                    assert one.token_id == other.token_id
                np.testing.assert_allclose(np.asarray(scores), whole[row], rtol=1e-6, atol=1e-6)
            runner.reset()
            with pytest.raises(ValueError, match="temperatures for"):
                runner.forward_device(tokens, all_logits=True, temperatures=[1.0] * (rows + 1))
            runner.reset()
            drawn_ptr, _ = runner.forward_device([5], temperatures=[1.0])
            late = runner.copy_logits_row(drawn_ptr, 0, 1)
            runner.forward_device([6], temperatures=[1.0])
            with pytest.raises(RuntimeError, match="has overwritten"):
                np.asarray(late)
        assert (lists > 0) == (room is None)
    finally:
        runner.close()
        weights.free()


def test_sampled_answers_do_not_depend_on_the_sketch(tmp_path: Path, monkeypatch):
    """Alone, with drafts, and side by side with greedy, penalized and constrained requests."""

    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner, NemochonkDeviceWeights
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8, vocab_size=1256))
    settings = (
        {"temperature": 0.7}, {"temperature": 0.0}, {"temperature": 1.3, "top_p": 0.8},
        {"temperature": 0.9, "top_k": 12, "presence_penalty": 0.7}, {"temperature": 1.0, "min_p": 0.1},
        {"temperature": 0.8, "grammar": {"format": "choice", "value": ["xyxyxyx", "yxyxyxy"]}})
    requests = [GenerationRequest(**{
        "prompts": (tuple(range(5 + 3 * n, 17 + 3 * n)),), "max_tokens": 24, "top_p": 1.0, "seed": n,
        "ignore_eos": "grammar" not in setting, **setting}) for n, setting in enumerate(settings)]
    passes, drawn = [], NemochonkDeviceRunner._draw_rows

    def draw_rows(self):
        rows = drawn(self)
        passes.append((len(rows), sum(row.shortlist is not None for row in rows)))
        return rows

    monkeypatch.setattr(NemochonkDeviceRunner, "_draw_rows", draw_rows)
    answers = {}
    for sketch in (True, False):
        if not sketch:
            monkeypatch.setattr(NemochonkDeviceWeights, "head_sketch", lambda self: None)
        generator = NemochonkGenerator(
            model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK, backend="hip_gfx1151",
            context_length=256)
        adapter = SubmitPollTextGenerator(generator, capacity=8, config=EngineLoopConfig(max_active_requests=8))
        try:
            passes.clear()
            found = [[generator.generate_detailed(request)[0].generated_token_ids for request in requests]]
            found.append([generator.generate_speculative_mtp_detailed(request)[0].generated_token_ids
                          for request in requests if request.grammar is None])
            assert (sum(listed for _, listed in passes) > 100) == sketch
            for submit in (adapter.submit_detailed, adapter.submit_speculative_detailed):
                passes.clear()
                submissions = [submit(request) for request in requests
                               if request.grammar is None or submit == adapter.submit_detailed]
                for _ in range(4000):
                    if all(adapter.generation_complete(submission) for submission in submissions):
                        break
                    adapter.poll(max_ticks=1)
                found.append([adapter.take_result(submission)[0].generated_token_ids for submission in submissions])
                assert (max((rows for rows, _ in passes), default=0) > 4) == sketch
        finally:
            adapter.close()
            generator.close()
        answers[sketch] = found
    assert answers[True] == answers[False]
    assert answers[True][0][:5] == answers[True][1]


def test_strict_reads_the_full_head(tmp_path: Path):
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner

    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E")
    strict = NemochonkDeviceRunner(spec, weights, context_length=128, screened_head=False)
    try:
        logits_ptr, _ = strict.forward_device([3, 4, 5], all_logits=True, argmax_only=True)
        assert strict._screen is None and logits_ptr == strict.ws["logits"]
        screened, _ = runner.forward_device([3, 4, 5], all_logits=True, argmax_only=True)
        assert strict.argmax_logits(logits_ptr, 3) == runner.argmax_logits(screened, 3)
    finally:
        strict.close()
        runner.close()
        weights.free()


def test_device_gdp_snapshot_restore_matches_prefix(tmp_path: Path):
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(tmp_path, "M-M*E", with_mtp=True)
    try:
        assert not runner._snapshot_rows
        ref = NemochonkReference(spec, host)
        prompt = [1, 2, 3, 4]
        batch = [10, 11, 12]
        nxt = [20, 21]
        for accepted in (1, 2):
            runner.reset()
            ref.reset()
            runner.forward(prompt, compute_logits=False)
            ref.forward(prompt)
            runner.forward(
                batch,
                start_pos=4,
                update_position=False,
                all_logits=True,
                return_hidden=True,
                save_snapshots=True,
            )
            runner.restore_gdp_snapshot(accepted)
            runner.position = 4 + accepted
            ref.forward(batch[:accepted])
            device = runner.forward(nxt, all_logits=True)
            reference = ref.forward(nxt)
            np.testing.assert_allclose(device, reference, atol=2e-5, rtol=2e-5)
    finally:
        runner.close()
        weights.free()


def test_device_fp8_kernels_match_python_quantization(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.loading.nemochonk import (
        NemochonkHostWeights,
        bf16_bits_to_float32,
        float32_to_bf16_bits,
        load_nemochonk_spec,
        round_bf16,
    )
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.quant.mxfp import (
        E4M3_VALUES,
        quantize_e4m3_blocks,
        quantize_e4m3_rows,
    )
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="*")
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    runner = NemochonkDeviceRunner(spec, weights, context_length=32)
    allocator = runner.allocator
    runtime = runner.runtime

    def upload(array: np.ndarray) -> int:
        array = np.ascontiguousarray(array)
        ptr = allocator.alloc(array.nbytes)
        runtime.memcpy(
            ptr, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE
        )
        return ptr

    def download(ptr: int, shape: tuple[int, ...], dtype) -> np.ndarray:
        array = np.zeros(shape, dtype=dtype)
        runtime.memcpy(
            array.ctypes.data, ptr, array.nbytes, HipMemcpyKind.DEVICE_TO_HOST
        )
        return array

    try:
        rng = np.random.default_rng(21)
        special = np.zeros(16, dtype=np.float32)
        special[:5] = [448.0, 2.0**-10, 1.5 * 2.0**-9, 1.0, -1.0]
        special[5:] = (rng.standard_normal(11) * 0.5).astype(np.float32)
        k_values = np.stack(
            [
                round_bf16(special),
                np.zeros(16, dtype=np.float32),
                round_bf16((rng.standard_normal(16) * 0.1).astype(np.float32)),
                round_bf16((rng.standard_normal(16) * 100.0).astype(np.float32)),
            ]
        )
        v_values = round_bf16(
            (rng.standard_normal((4, 16)) * 2.0).astype(np.float32)
        )
        k_bits = float32_to_bf16_bits(k_values)
        v_bits = float32_to_bf16_bits(v_values)
        k_dev = upload(k_bits)
        v_dev = upload(v_bits)
        k_cache = allocator.alloc(8 * 16, zero=True)
        v_cache = allocator.alloc(8 * 16, zero=True)
        k_scales = allocator.alloc(8 * 4, zero=True)
        v_scales = allocator.alloc(8 * 4, zero=True)
        runner.glue.mqa_kv_append_fp8(
            k_dev, v_dev, k_cache, v_cache, k_scales, v_scales, 1, 4, 16, 1, 0.0
        )
        runtime.stream_synchronize(0)
        got_k = download(k_cache, (8, 16), np.uint8)[1:5]
        got_v = download(v_cache, (8, 16), np.uint8)[1:5]
        got_ks = download(k_scales, (8,), np.float32)[1:5]
        got_vs = download(v_scales, (8,), np.float32)[1:5]
        exp_k, exp_ks = quantize_e4m3_blocks(k_values, 16)
        exp_v, exp_vs = quantize_e4m3_blocks(v_values, 16)
        np.testing.assert_array_equal(got_k, exp_k)
        np.testing.assert_array_equal(got_v, exp_v)
        np.testing.assert_array_equal(got_ks, exp_ks[:, 0])
        np.testing.assert_array_equal(got_vs, exp_vs[:, 0])
        # Explicitly check the tie-to-even and saturation values in row 0.
        np.testing.assert_array_equal(
            got_k[0, :5], np.array([0x7E, 0x00, 0x02, 0x38, 0xB8], dtype=np.uint8)
        )

        # Two 128-wide blocks in one 256-wide row.
        wide = round_bf16((rng.standard_normal((2, 256)) * 3.0).astype(np.float32))
        wide_bits = float32_to_bf16_bits(wide)
        wide_dev = upload(wide_bits)
        wide_cache = allocator.alloc(2 * 256, zero=True)
        wide_scales = allocator.alloc(2 * 2 * 4, zero=True)
        runner.glue.mqa_kv_append_fp8(
            wide_dev, wide_dev, wide_cache, wide_cache,
            wide_scales, wide_scales, 0, 2, 256, 2, 0.0,
        )
        runtime.stream_synchronize(0)
        got_wide = download(wide_cache, (2, 256), np.uint8)
        got_wide_s = download(wide_scales, (2, 2), np.float32)
        exp_wide, exp_wide_s = quantize_e4m3_blocks(wide, 128)
        np.testing.assert_array_equal(got_wide, exp_wide)
        np.testing.assert_array_equal(got_wide_s, exp_wide_s)

        # Fused LayerNorm + E4M3 indexer K cache write.
        idx_width = spec.index_head_dim
        raw = round_bf16(
            (rng.standard_normal((3, idx_width)) * 0.5).astype(np.float32)
        )
        norm_w = rng.standard_normal(idx_width).astype(np.float32)
        norm_b = rng.standard_normal(idx_width).astype(np.float32)
        raw_dev = upload(float32_to_bf16_bits(raw))
        norm_w_dev = upload(norm_w)
        norm_b_dev = upload(norm_b)
        idx_cache = allocator.alloc(8 * idx_width, zero=True)
        idx_scales = allocator.alloc(8 * 4, zero=True)
        runner.glue.indexer_k_norm_append_fp8(
            raw_dev, norm_w_dev, norm_b_dev, idx_cache, idx_scales,
            2, 3, idx_width, 1e-6, 0.0,
        )
        runtime.stream_synchronize(0)
        got_idx = download(idx_cache, (8, idx_width), np.uint8)[2:5]
        got_idx_s = download(idx_scales, (8,), np.float32)[2:5]
        mean = raw.mean(axis=-1, keepdims=True)
        var = np.mean((raw - mean) ** 2, axis=-1, keepdims=True)
        normed = round_bf16((raw - mean) / np.sqrt(var + 1e-6) * norm_w + norm_b)
        exp_idx, exp_idx_s = quantize_e4m3_rows(normed)
        np.testing.assert_array_equal(got_idx, exp_idx)
        np.testing.assert_array_equal(got_idx_s, exp_idx_s)

        # FP8 indexer scoring with folded query scales and per-row key scales.
        tokens, n_heads, capacity = 2, spec.index_n_heads, 16
        start_pos = 1
        q = round_bf16(
            (rng.standard_normal((tokens, n_heads, idx_width)) * 0.4).astype(
                np.float32
            )
        )
        k_rows = round_bf16(
            (rng.standard_normal((4, idx_width)) * 0.7).astype(np.float32)
        )
        weight_rows = round_bf16(
            (rng.standard_normal((tokens, n_heads)) * 0.3).astype(np.float32)
        )
        q_dev = upload(float32_to_bf16_bits(q.reshape(tokens, n_heads * idx_width)))
        w_dev = upload(float32_to_bf16_bits(weight_rows))
        k_codes, k_scales_arr = quantize_e4m3_rows(k_rows)
        k_cache_pad = np.zeros((capacity, idx_width), dtype=np.uint8)
        k_cache_pad[:4] = k_codes
        k_scales_pad = np.zeros((capacity,), dtype=np.float32)
        k_scales_pad[:4] = k_scales_arr
        k_cache_dev = upload(k_cache_pad)
        k_scales_dev = upload(k_scales_pad)
        scores_dev = allocator.alloc(tokens * capacity * 4, zero=True)
        weights_scale = float((idx_width ** -0.5) * (n_heads ** -0.5))
        runner.glue.indexer_score_fp8(
            q_dev, k_cache_dev, k_scales_dev, w_dev, scores_dev,
            tokens, start_pos, n_heads, idx_width, capacity, weights_scale, 0.0,
        )
        runtime.stream_synchronize(0)
        got_scores = download(scores_dev, (tokens, capacity), np.float32)
        q_codes, q_scales = quantize_e4m3_rows(
            q.reshape(tokens * n_heads, idx_width)
        )
        q_vals = E4M3_VALUES[q_codes].reshape(tokens, n_heads, idx_width).astype(
            np.float32
        )
        q_scales = q_scales.reshape(tokens, n_heads)
        k_vals = (E4M3_VALUES[k_codes].astype(np.float32) * k_scales_arr[:, None])
        weights_eff = (
            bf16_bits_to_float32(float32_to_bf16_bits(weight_rows)).astype(np.float32)
            * q_scales
            * weights_scale
        )
        expected = np.zeros((tokens, capacity), dtype=np.float32)
        for t in range(tokens):
            p = start_pos + t
            dots = np.einsum("hd,sd->hs", q_vals[t], k_vals[: p + 1])
            dots = np.maximum(dots, 0.0)
            expected[t, : p + 1] = np.sum(
                dots * weights_eff[t][:, None], axis=0
            )
        np.testing.assert_allclose(
            got_scores[:, : start_pos + tokens],
            expected[:, : start_pos + tokens],
            atol=1e-5,
            rtol=1e-5,
        )
    finally:
        runner.close()
        weights.free()


@pytest.mark.parametrize(
    ("fp8_indexer", "fp8_kv_cache"),
    [(True, False), (False, True), (True, True)],
)
def test_device_fp8_forward_matches_reference(
    tmp_path: Path, fp8_indexer: bool, fp8_kv_cache: bool
):
    from hipengine.loading.nemochonk import NemochonkHostWeights, load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from hipengine.runtime.nemochonk_reference import NemochonkReference
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(
        pattern="M-M*E",
        index_topk=8,
        fp8_indexer=fp8_indexer,
        fp8_kv_cache=fp8_kv_cache,
    )
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    host = NemochonkHostWeights(spec, index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    runner = NemochonkDeviceRunner(spec, weights, context_length=128)
    ref = NemochonkReference(
        spec,
        host,
        capacity=128,
        fp8_indexer=fp8_indexer,
        fp8_kv_cache=fp8_kv_cache,
    )
    try:
        tokens = list(range(10, 30))
        runner.reset()
        ref.reset()
        np.testing.assert_allclose(
            runner.forward(tokens, all_logits=True),
            ref.forward(tokens),
            atol=2e-4,
            rtol=2e-4,
        )
        runner.reset()
        ref.reset()
        chunks = np.concatenate(
            (
                runner.forward(tokens[:7], all_logits=True),
                runner.forward(tokens[7:], all_logits=True),
            )
        )
        reference_chunks = np.concatenate(
            (ref.forward(tokens[:7]), ref.forward(tokens[7:]))
        )
        np.testing.assert_allclose(chunks, reference_chunks, atol=2e-4, rtol=2e-4)
        runner.reset()
        ref.reset()
        for token in tokens[:6]:
            np.testing.assert_allclose(
                runner.forward([token], all_logits=True),
                ref.forward([token]),
                atol=2e-4,
                rtol=2e-4,
            )
    finally:
        runner.close()
        weights.free()


def test_device_fp8_dense_and_sparse_nonflash_paths(tmp_path: Path):
    from hipengine.loading.nemochonk import NemochonkHostWeights, load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from hipengine.runtime.nemochonk_reference import NemochonkReference
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    for topk, chunks in (
        (128, [[10, 11, 12]]),
        (128, [list(range(10, 30))]),
        (8, [[10, 11, 12], [13, 14, 15, 16, 17]]),
        (4, [[10, 11, 12], [13, 14, 15, 16, 17]]),
    ):
        params = tiny_params(
            pattern="*",
            index_topk=topk,
            fp8_indexer=True,
            fp8_kv_cache=True,
        )
        subdir = tmp_path / f"model-{topk}-{len(chunks)}-{len(chunks[0])}"
        path, _params, _weights = write_tiny_nemochonk_checkpoint(
            subdir, params=params
        )
        index = load_weight_index(path)
        spec = load_nemochonk_spec(index)
        host = NemochonkHostWeights(spec, index)
        weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
        runner = NemochonkDeviceRunner(spec, weights, context_length=128)
        ref = NemochonkReference(spec, host, capacity=128)
        try:
            runner.reset()
            ref.reset()
            for chunk in chunks:
                np.testing.assert_allclose(
                    runner.forward(chunk, all_logits=True),
                    ref.forward(chunk),
                    atol=2e-4,
                    rtol=2e-4,
                )
        finally:
            runner.close()
            weights.free()


def test_device_mtp_fp8_matches_reference(tmp_path: Path):
    from hipengine.loading.nemochonk import (
        NemochonkHostWeights,
        load_nemochonk_spec,
        round_bf16,
    )
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceWeights,
        NemochonkMTPDeviceRunner,
    )
    from hipengine.runtime.nemochonk_reference import NemochonkReference
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    for fp8_indexer, fp8_kv_cache in ((True, False), (False, True), (True, True)):
        params = tiny_params(
            pattern="M-M*E",
            with_mtp=True,
            index_topk=8,
            fp8_indexer=True,
            fp8_kv_cache=True,
            mtp_fp8_indexer=fp8_indexer,
            mtp_fp8_kv_cache=fp8_kv_cache,
        )
        path, _params, _weights = write_tiny_nemochonk_checkpoint(
            tmp_path / f"model-{int(fp8_indexer)}-{int(fp8_kv_cache)}",
            params=params,
        )
        index = load_weight_index(path)
        spec = load_nemochonk_spec(index)
        host = NemochonkHostWeights(spec, index)
        weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
        mtp_runner = NemochonkMTPDeviceRunner(spec, weights, context_length=128)
        ref = NemochonkReference(spec, host, capacity=128)
        try:
            tokens = list(range(10, 30))
            rng = np.random.default_rng(7)
            hidden = round_bf16(
                (rng.standard_normal((len(tokens), spec.hidden_size)) * 0.1).astype(
                    np.float32
                )
            )
            mtp_runner.reset()
            ref.reset()
            np.testing.assert_allclose(
                mtp_runner.forward(tokens, hidden, all_logits=True),
                ref.mtp_forward(tokens, hidden),
                atol=2e-4,
                rtol=2e-4,
            )
            mtp_runner.reset()
            ref.reset()
            chunks = np.concatenate(
                (
                    mtp_runner.forward(tokens[:7], hidden[:7], all_logits=True),
                    mtp_runner.forward(tokens[7:], hidden[7:], all_logits=True),
                )
            )
            reference_chunks = np.concatenate(
                (ref.mtp_forward(tokens[:7], hidden[:7]), ref.mtp_forward(tokens[7:], hidden[7:]))
            )
            np.testing.assert_allclose(
                chunks, reference_chunks, atol=2e-4, rtol=2e-4
            )
        finally:
            mtp_runner.close()
            weights.free()


def test_device_fp8_env_override(tmp_path: Path, monkeypatch):
    from hipengine.loading.nemochonk import load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import (
        NemochonkDeviceRunner,
        NemochonkDeviceWeights,
    )
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="*", fp8_indexer=True, fp8_kv_cache=True)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    weights = NemochonkDeviceWeights(spec, index, target_arch="gfx1151")
    try:
        monkeypatch.delenv("HIPENGINE_NEMOCHONK_FP8", raising=False)
        runner = NemochonkDeviceRunner(spec, weights, context_length=32)
        try:
            assert runner.fp8_indexer and runner.fp8_kv_cache
        finally:
            runner.close()
        monkeypatch.setenv("HIPENGINE_NEMOCHONK_FP8", "off")
        runner = NemochonkDeviceRunner(spec, weights, context_length=32)
        try:
            assert not runner.fp8_indexer and not runner.fp8_kv_cache
        finally:
            runner.close()
        monkeypatch.setenv("HIPENGINE_NEMOCHONK_FP8", "indexer")
        runner = NemochonkDeviceRunner(spec, weights, context_length=32)
        try:
            assert runner.fp8_indexer and not runner.fp8_kv_cache
        finally:
            runner.close()
        monkeypatch.setenv("HIPENGINE_NEMOCHONK_FP8", "kv")
        runner = NemochonkDeviceRunner(spec, weights, context_length=32)
        try:
            assert not runner.fp8_indexer and runner.fp8_kv_cache
        finally:
            runner.close()
        monkeypatch.setenv("HIPENGINE_NEMOCHONK_FP8", "invalid")
        with pytest.raises(ValueError, match="HIPENGINE_NEMOCHONK_FP8"):
            NemochonkDeviceRunner(spec, weights, context_length=32)
    finally:
        weights.free()


def test_device_runners_reject_out_of_range_token_ids(tmp_path: Path):
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner

    spec, _host, weights, runner = _build_runner(
        tmp_path, "M-M*E", with_mtp=True
    )
    try:
        for bad in (-1, spec.vocab_size, spec.vocab_size + 17):
            with pytest.raises(ValueError, match="token ids must be in"):
                runner.forward([1, bad])
        mtp_runner = NemochonkMTPDeviceRunner(spec, weights, context_length=128)
        try:
            hidden = np.zeros((1, spec.hidden_size), dtype=np.float32)
            for bad in (-1, spec.vocab_size, spec.vocab_size + 17):
                with pytest.raises(ValueError, match="token ids must be in"):
                    mtp_runner.forward([bad], hidden)
        finally:
            mtp_runner.close()
    finally:
        runner.close()
        weights.free()


@pytest.mark.parametrize("use_w8_trunk", [False, True])
def test_device_batch_segments_keep_per_slot_state(
    tmp_path: Path, use_w8_trunk: bool
):
    from hipengine.runtime.nemochonk_device import (
        NemochonkBatchSegment,
        NemochonkDeviceRunner,
    )
    from hipengine.runtime.nemochonk_reference import NemochonkReference

    spec, host, weights, runner = _build_runner(
        tmp_path,
        "M-M*E",
        use_w8_trunk=use_w8_trunk,
        state_slots=2,
        context_length=128,
        index_topk=8,
    )
    serial = NemochonkDeviceRunner(spec, weights, context_length=128)
    try:
        prompts = (tuple(range(5, 17)), tuple(range(20, 32)))
        first_tokens = []
        for slot, prompt in enumerate(prompts):
            device_logits, _ = runner.forward_batch(
                [NemochonkBatchSegment(slot, prompt, 0)], all_logits=False
            )
            first_tokens.append(int(runner.argmax_logits(device_logits, 1)[0]))
        # Two decode steps batched across both slots must match each sequence
        # advanced alone through the single-row device path.
        generated = [[first_tokens[slot]] for slot in range(2)]
        for step in range(2):
            device_logits, _ = runner.forward_batch(
                [
                    NemochonkBatchSegment(
                        slot,
                        (generated[slot][-1],),
                        len(prompt) + step,
                    )
                    for slot, prompt in enumerate(prompts)
                ],
                all_logits=True,
            )
            expected = []
            for slot, prompt in enumerate(prompts):
                serial.reset()
                serial.forward_batch(
                    [NemochonkBatchSegment(0, prompt, 0)],
                    all_logits=False,
                    compute_logits=False,
                )
                for index, token in enumerate(generated[slot][:-1]):
                    serial.forward_batch(
                        [
                            NemochonkBatchSegment(
                                0,
                                (token,),
                                len(prompt) + index,
                            )
                        ],
                        all_logits=False,
                        compute_logits=False,
                    )
                serial_logits, _ = serial.forward_batch(
                    [
                        NemochonkBatchSegment(
                            0,
                            (generated[slot][-1],),
                            len(prompt) + len(generated[slot]) - 1,
                        )
                    ],
                    all_logits=False,
                )
                expected_logits = serial.copy_logits_row(serial_logits, 0, 1)
                row = runner.copy_logits_row(device_logits, slot, 2)
                np.testing.assert_allclose(
                    row, expected_logits, atol=2e-5, rtol=2e-5
                )
                if not use_w8_trunk:
                    reference_logits = NemochonkReference(spec, host).forward(
                        prompt + tuple(generated[slot])
                    )[-1]
                    np.testing.assert_allclose(
                        row, reference_logits, atol=2e-5, rtol=2e-5
                    )
                expected.append(int(expected_logits.argmax()))
            assert runner.argmax_logits(device_logits, 2) == expected
            for slot in range(2):
                generated[slot].append(expected[slot])
    finally:
        serial.close()
        runner.close()
        weights.free()


def test_generator_resident_batch_matches_serial_and_prefix_reuse(tmp_path: Path):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        assert generator.resident_capacity == 8
        generator.declare_serving_capacity(2)
        assert generator.resident_capacity == 2
        generator.declare_serving_capacity(8)
        assert generator.resident_capacity == 8
        with pytest.raises(NotImplementedError):
            generator.declare_serving_capacity(9)
        generator.declare_serving_capacity(2)
        prompts = (tuple(range(5, 17)), tuple(range(20, 32)))
        requests = tuple(
            GenerationRequest(
                prompts=(prompt,),
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
            for prompt in prompts
        )
        serial = [generator.generate_detailed(req)[0] for req in requests]
        adapter = SubmitPollTextGenerator(
            generator,
            capacity=2,
            config=EngineLoopConfig(
                max_active_requests=2,
                max_prefill_chunk_tokens=5,
                prefill_decode_policy="protect_ttft",
            ),
        )
        try:
            batched = adapter.generate_detailed(
                GenerationRequest(
                    prompts=prompts,
                    max_tokens=4,
                    temperature=0.0,
                    top_p=1.0,
                    ignore_eos=True,
                )
            )
            assert [item.generated_token_ids for item in batched] == [
                item.generated_token_ids for item in serial
            ]
            assert [item.text for item in batched] == [item.text for item in serial]
            metadata = generator.last_batch_generation
            assert metadata["path"] == "nemochonk_resident_batch"
            assert metadata["batch_size"] == 2
            assert metadata["physical_batch_rows"] == 2

            sampled_request = GenerationRequest(
                prompts=(prompts[0],),
                max_tokens=4,
                temperature=0.8,
                top_p=0.9,
                seed=123,
                ignore_eos=True,
            )
            serial_sampled = generator.generate_detailed(sampled_request)[0]
            batched_sampled = adapter.generate_detailed(sampled_request)[0]
            assert (
                batched_sampled.generated_token_ids
                == serial_sampled.generated_token_ids
            )

            runner = adapter._runner
            runner._device_runner.max_tokens = 8
            prompt_a = tuple(range(5, 25))
            prompt_b = prompt_a[:16] + (70, 71, 72, 73)
            request_a = GenerationRequest(
                prompts=(prompt_a,),
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
                resident_session_key="session-a",
                resident_session_cache_action="append_all",
            )
            first = adapter.generate_detailed(request_a)[0]
            assert first.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 0
            assert max(entry.tokens for entry in generator._reuse._store) == 16
            request_b = GenerationRequest(
                prompts=(prompt_b,),
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
                resident_session_key="session-a",
                resident_session_cache_action="append_all",
            )
            reused = adapter.generate_detailed(request_b)[0]
            assert reused.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 16
            assert reused.telemetry.diagnostics["prefix_cache"]["prefilled_tokens"] == 4
            fresh_request = GenerationRequest(
                prompts=(prompt_b,),
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
            fresh = adapter.generate_detailed(fresh_request)[0]
            assert reused.generated_token_ids == fresh.generated_token_ids
            assert reused.text == fresh.text
        finally:
            adapter.close()
    finally:
        generator.close()


def test_dense_gemv_f32_rowtile8_matches_single_row_bitwise():
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
        dense_gemv_bf16_f32_out,
        dense_gemv_bf16_f32_out_rowtile8_full,
    )

    runtime = get_hip_runtime()
    rng = np.random.default_rng(23)
    for hidden, out_features in ((3072, 67), (768, 256)):
        x = rng.standard_normal(8 * hidden).astype(np.float32)
        w = rng.standard_normal(hidden * out_features).astype(np.float32)
        xb = (x.view(np.uint32) >> 16).astype(np.uint16)
        wb = (w.view(np.uint32) >> 16).astype(np.uint16)
        x_ptr = runtime.malloc(xb.nbytes)
        w_ptr = runtime.malloc(wb.nbytes)
        single_ptr = runtime.malloc(8 * out_features * 4)
        tile_ptr = runtime.malloc(8 * out_features * 4)
        try:
            runtime.memcpy(x_ptr, xb.ctypes.data, xb.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            runtime.memcpy(w_ptr, wb.ctypes.data, wb.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            for row in range(8):
                dense_gemv_bf16_f32_out(
                    x_ptr + row * hidden * 2,
                    w_ptr,
                    single_ptr + row * out_features * 4,
                    1,
                    hidden,
                    out_features,
                    runtime=runtime,
                )
            dense_gemv_bf16_f32_out_rowtile8_full(
                x_ptr,
                w_ptr,
                tile_ptr,
                hidden,
                out_features,
                runtime=runtime,
            )
            runtime.stream_synchronize(0)
            single = np.empty((8, out_features), dtype=np.float32)
            tile = np.empty_like(single)
            runtime.memcpy(single.ctypes.data, single_ptr, single.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            runtime.memcpy(tile.ctypes.data, tile_ptr, tile.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(tile, single)
        finally:
            for ptr in (x_ptr, w_ptr, single_ptr, tile_ptr):
                runtime.free(ptr)


def test_device_batch_eight_slots_w8_match_serial(tmp_path: Path):
    from hipengine.runtime.nemochonk_device import (
        NemochonkBatchSegment,
        NemochonkDeviceRunner,
    )

    spec, _host, weights, runner = _build_runner(
        tmp_path,
        "M-M*E",
        use_w8_trunk=True,
        state_slots=8,
        context_length=128,
        index_topk=8,
    )
    serial = NemochonkDeviceRunner(spec, weights, context_length=128)
    try:
        prompts = tuple(
            tuple((index * 9 + offset * 3) % 200 + 1 for offset in range(12))
            for index in range(8)
        )
        first_tokens = []
        for slot, prompt in enumerate(prompts):
            logits, _ = runner.forward_batch(
                [NemochonkBatchSegment(slot, prompt, 0)], all_logits=False
            )
            first_tokens.append(int(runner.argmax_logits(logits, 1)[0]))
        device_logits, _ = runner.forward_batch(
            [
                NemochonkBatchSegment(slot, (first_tokens[slot],), len(prompt))
                for slot, prompt in enumerate(prompts)
            ],
            all_logits=True,
        )
        expected = []
        for slot, prompt in enumerate(prompts):
            serial.reset()
            serial.forward_batch(
                [NemochonkBatchSegment(0, prompt, 0)],
                all_logits=False,
                compute_logits=False,
            )
            serial_logits, _ = serial.forward_batch(
                [NemochonkBatchSegment(0, (first_tokens[slot],), len(prompt))],
                all_logits=False,
            )
            row = runner.copy_logits_row(device_logits, slot, 8)
            expected_logits = serial.copy_logits_row(serial_logits, 0, 1)
            np.testing.assert_allclose(row, expected_logits, atol=2e-5, rtol=2e-5)
            expected.append(int(expected_logits.argmax()))
        assert runner.argmax_logits(device_logits, 8) == expected
    finally:
        serial.close()
        runner.close()
        weights.free()


def test_device_paged_kv_spans_share_prefix_pages_and_cow(tmp_path: Path):
    from hipengine.kvcache.spans import KVLiveSpans
    from hipengine.runtime.nemochonk_device import (
        NemochonkBatchSegment,
        NemochonkDeviceRunner,
    )

    spec, _host, weights, runner = _build_runner(
        tmp_path,
        "*",
        context_length=64,
        state_slots=2,
        kv_page_size=16,
        kv_pool_pages=4,
        index_topk=8,
    )
    serial = NemochonkDeviceRunner(
        spec,
        weights,
        context_length=64,
        state_slots=1,
        kv_page_size=16,
        kv_pool_pages=4,
    )
    cow_runner = NemochonkDeviceRunner(
        spec,
        weights,
        context_length=64,
        state_slots=2,
        kv_page_size=16,
        kv_pool_pages=4,
    )
    try:
        spans = runner.kv_store.spans(0)
        assert isinstance(spans, KVLiveSpans)
        assert spans.spans_mode == "uniform"
        assert spans.base_offsets.shape == (4,)
        assert spans.live_counts.shape == (1,)

        prompt = tuple(range(10, 42))
        runner.forward_batch(
            [NemochonkBatchSegment(0, prompt, 0)],
            compute_logits=False,
        )
        assert runner.kv_store.used_pages == 2
        stored = _keep_slot(runner, 0, prompt)
        assert stored is not None
        assert runner.kv_store.used_pages == 2
        _put_back(runner, 1, prompt, stored)
        assert runner.kv_store.used_pages == 2
        shared_page = runner.kv_store.block_table(0)[0]
        assert runner.kv_store.refcount(shared_page) == 3

        logits, _ = runner.forward_batch(
            [
                NemochonkBatchSegment(0, (50,), len(prompt)),
                NemochonkBatchSegment(1, (60,), len(prompt)),
            ],
            all_logits=True,
        )
        assert runner.kv_store.used_pages == 4
        for slot, token in ((0, 50), (1, 60)):
            serial.reset()
            serial.forward_batch(
                [NemochonkBatchSegment(0, prompt, 0)],
                compute_logits=False,
            )
            expected_logits, _ = serial.forward_batch(
                [NemochonkBatchSegment(0, (token,), len(prompt))],
                all_logits=False,
            )
            np.testing.assert_allclose(
                runner.copy_logits_row(logits, slot, 2),
                serial.copy_logits_row(expected_logits, 0, 1),
                atol=2e-5,
                rtol=2e-5,
            )

        short = tuple(range(10, 18))
        cow_runner.forward_batch(
            [NemochonkBatchSegment(0, short, 0)],
            compute_logits=False,
        )
        assert cow_runner.kv_store.used_pages == 1
        cow_stored = _keep_slot(cow_runner, 0, short)
        assert cow_stored is not None
        _put_back(cow_runner, 1, short, cow_stored)
        page0 = cow_runner.kv_store.block_table(0)[0]
        assert cow_runner.kv_store.refcount(page0) == 3
        cow_logits, _ = cow_runner.forward_batch(
            [
                NemochonkBatchSegment(0, (20,), len(short)),
                NemochonkBatchSegment(1, (30,), len(short)),
            ],
            all_logits=True,
        )
        assert cow_runner.kv_store.used_pages == 3
        assert cow_runner.kv_store.block_table(0)[0] != page0
        assert cow_runner.kv_store.block_table(1)[0] != page0
        assert cow_runner.kv_store.refcount(page0) == 1
        for slot, token in ((0, 20), (1, 30)):
            serial.reset()
            serial.forward_batch(
                [NemochonkBatchSegment(0, short, 0)],
                compute_logits=False,
            )
            expected_logits, _ = serial.forward_batch(
                [NemochonkBatchSegment(0, (token,), len(short))],
                all_logits=False,
            )
            np.testing.assert_allclose(
                cow_runner.copy_logits_row(cow_logits, slot, 2),
                serial.copy_logits_row(expected_logits, 0, 1),
                atol=2e-5,
                rtol=2e-5,
            )
    finally:
        cow_runner.close()
        serial.close()
        runner.close()
        weights.free()


def test_device_mtp_paged_state_slots_match_single_slot(tmp_path: Path):
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner

    spec, _host, weights, runner = _build_runner(
        tmp_path,
        "M-M*E",
        with_mtp=True,
        context_length=64,
        state_slots=2,
        kv_page_size=16,
        kv_pool_pages=8,
        index_topk=8,
    )
    multi = NemochonkMTPDeviceRunner(
        spec,
        weights,
        context_length=64,
        state_slots=2,
        kv_page_size=16,
        kv_pool_pages=8,
    )
    single = NemochonkMTPDeviceRunner(
        spec,
        weights,
        context_length=64,
        state_slots=1,
        kv_page_size=16,
        kv_pool_pages=8,
    )
    try:
        rng = np.random.default_rng(17)
        hidden = spec.hidden_size
        prompts = (
            tuple(range(5, 21)),
            tuple(range(40, 56)),
        )
        hidden_rows = [
            rng.standard_normal((len(prompt), hidden)).astype(np.float32)
            for prompt in prompts
        ]
        next_tokens = (123, 124)
        next_hidden = [
            rng.standard_normal((1, hidden)).astype(np.float32)
            for _ in prompts
        ]
        first_logits = []
        next_logits = []
        for slot in range(2):
            logits = multi.forward(
                prompts[slot],
                hidden_rows[slot],
                start_pos=0,
                all_logits=True,
                slot=slot,
            )
            first_logits.append(logits[-1].copy())
            follow = multi.forward(
                (next_tokens[slot],),
                next_hidden[slot],
                start_pos=len(prompts[slot]),
                all_logits=True,
                slot=slot,
            )
            next_logits.append(follow[-1].copy())
        for slot in range(2):
            single.reset()
            expected_first = single.forward(
                prompts[slot],
                hidden_rows[slot],
                start_pos=0,
                all_logits=True,
                slot=0,
            )
            expected_next = single.forward(
                (next_tokens[slot],),
                next_hidden[slot],
                start_pos=len(prompts[slot]),
                all_logits=True,
                slot=0,
            )
            np.testing.assert_allclose(
                first_logits[slot], expected_first[-1], atol=2e-5, rtol=2e-5
            )
            np.testing.assert_allclose(
                next_logits[slot], expected_next[-1], atol=2e-5, rtol=2e-5
            )
    finally:
        single.close()
        multi.close()
        runner.close()
        weights.free()


@pytest.mark.parametrize('default', [False, True])
def test_generator_resident_mtp_batch_matches_ar(tmp_path: Path, monkeypatch, default):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    gen = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    gen.speculative_candidate_budget = 3
    gen.speculative_candidate_budget_is_default = default
    original_forward_batch = NemochonkDeviceRunner.forward_batch
    verification_widths: list[int] = []

    def recording_forward_batch(self, segments, *args, **kwargs):
        if kwargs.get("exact_arithmetic") and kwargs.get("return_hidden"):
            verification_widths.append(
                sum(len(segment.token_ids) for segment in segments)
            )
        return original_forward_batch(self, segments, *args, **kwargs)

    monkeypatch.setattr(
        NemochonkDeviceRunner, "forward_batch", recording_forward_batch
    )
    from hipengine.generation.nemochonk import NemochonkResidentModelRunner

    original_cycles = NemochonkResidentModelRunner._run_speculative_cycles

    def recording_cycles(self, rows, device):
        for row in self._rows.values():
            if getattr(row, "speculative", False) and row.finish_details is None:
                assert not row.pending
        return original_cycles(self, rows, device)

    monkeypatch.setattr(
        NemochonkResidentModelRunner, "_run_speculative_cycles", recording_cycles
    )
    try:
        adapter = SubmitPollTextGenerator(
            gen,
            capacity=4,
            config=EngineLoopConfig(
                max_active_requests=4,
                max_prefill_chunk_tokens=5,
                prefill_decode_policy="protect_ttft",
            ),
        )
        try:
            prompts = (
                tuple(range(5, 17)),
                tuple(range(20, 32)),
                tuple(range(40, 52)),
                tuple(range(60, 72)),
            )
            for temperature, seed in ((0.0, None), (0.8, 123)):
                verification_widths.clear()
                requests = [
                    GenerationRequest(
                        prompts=(prompt,),
                        max_tokens=9,
                        temperature=temperature,
                        top_p=0.95,
                        seed=seed,
                        ignore_eos=True,
                    )
                    for prompt in prompts
                ]
                ar = [adapter.generate_detailed(request)[0] for request in requests]
                submissions = [
                    adapter.submit_speculative_detailed(request)
                    for request in requests
                ]
                ticks = 0
                while not all(
                    adapter.generation_complete(submission)
                    for submission in submissions
                ):
                    adapter.poll(max_ticks=1)
                    ticks += 1
                    if ticks > 400:
                        raise RuntimeError("resident MTP batch stalled")
                outputs = [
                    adapter.take_result(submission)[0]
                    for submission in submissions
                ]
                for expected, actual in zip(ar, outputs, strict=True):
                    assert actual.generated_token_ids == expected.generated_token_ids
                    assert actual.text == expected.text
                    spec = actual.telemetry.diagnostics["specdec2_mtp2"]
                    assert spec["cycles"] >= 1
                    assert spec["mtp_output_tokens"] == len(
                        actual.generated_token_ids
                    ) - 1
                # Four roots plus one draft apiece, or the three drafts the user pinned.
                assert max(verification_widths) == (8 if default else 16)
            # Mixed AR and MTP rows share one resident batch without crossing
            # state or sampler streams.
            requests = [
                GenerationRequest(
                    prompts=(prompts[index],),
                    max_tokens=8,
                    temperature=0.0,
                    top_p=1.0,
                    ignore_eos=True,
                )
                for index in (0, 1)
            ]
            expected = [
                adapter.generate_detailed(request)[0] for request in requests
            ]
            mtp_submission = adapter.submit_speculative_detailed(requests[0])
            ar_submission = adapter.submit_detailed(requests[1])
            ticks = 0
            while not (
                adapter.generation_complete(mtp_submission)
                and adapter.generation_complete(ar_submission)
            ):
                adapter.poll(max_ticks=1)
                ticks += 1
                if ticks > 400:
                    raise RuntimeError("mixed AR/MTP resident batch stalled")
            actual = [
                adapter.take_result(mtp_submission)[0],
                adapter.take_result(ar_submission)[0],
            ]
            for want, got in zip(expected, actual, strict=True):
                assert got.generated_token_ids == want.generated_token_ids
                assert got.text == want.text
        finally:
            adapter.close()
    finally:
        gen.close()


def test_device_paged_pool_evicts_prefix_entries_on_pressure(tmp_path: Path):
    from hipengine.kvcache.prompt_reuse import PromptReuse
    from hipengine.runtime.nemochonk_device import (
        NemochonkBatchSegment,
        NemochonkDeviceRunner,
    )

    spec, _host, weights, runner = _build_runner(
        tmp_path,
        "*",
        context_length=64,
        state_slots=1,
        kv_page_size=16,
        kv_pool_pages=4,
        index_topk=8,
    )
    serial = NemochonkDeviceRunner(
        spec,
        weights,
        context_length=64,
        state_slots=1,
        kv_page_size=16,
        kv_pool_pages=4,
    )
    try:
        reuse = PromptReuse(64)
        _SlotPrompt(reuse, runner, 0, range(10, 19), step=8).finish().end()
        assert runner.kv_store.used_pages == 1
        assert len(reuse) == 1
        long_prompt = tuple(range(20, 80))
        runner.forward_batch(
            [NemochonkBatchSegment(0, long_prompt, 0)],
            compute_logits=False,
        )
        assert runner.kv_store.used_pages == 4
        assert len(reuse) == 0
        tail = (99, 98, 97, 96)
        logits, _ = runner.forward_batch(
            [NemochonkBatchSegment(0, tail, len(long_prompt))],
            all_logits=True,
        )
        serial.reset()
        serial.forward_batch(
            [NemochonkBatchSegment(0, long_prompt, 0)],
            compute_logits=False,
        )
        expected, _ = serial.forward_batch(
            [NemochonkBatchSegment(0, tail, len(long_prompt))],
            all_logits=True,
        )
        np.testing.assert_allclose(
            runner.copy_logits_row(logits, 3, 4),
            serial.copy_logits_row(expected, 3, 4),
            atol=2e-5,
            rtol=2e-5,
        )
    finally:
        serial.close()
        runner.close()
        weights.free()


def test_generator_named_serving_feature_refusals(tmp_path: Path):
    from hipengine.generation.constraints import ToolCallConstraintSpec
    from hipengine.generation.nemochonk import (
        NemochonkGenerator,
        render_nemochonk_chat_prompt,
    )
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        base = dict(
            prompts=((5, 6, 7, 8),),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        cases = (
            (
                dict(
                    tool_call_constraint=ToolCallConstraintSpec(
                        tool_names=("search",)
                    )
                ),
                "tool-call constraints",
            ),
            (
                dict(
                    thinking_hard_token_cap=2,
                    thinking_close_token_ids=(1,),
                ),
                "thinking budgets",
            ),
            (dict(thinking_soft_close_window=1), "thinking budgets"),
            (dict(forced_tokens_pending=(1,)), "forced-token queues"),
            (
                dict(
                    thinking_hard_token_cap=2,
                    thinking_close_token_ids=(1,),
                    post_thinking_forced_tokens_pending=(1,),
                ),
                "forced-token queues",
            ),
            (
                dict(force_sequence_completion_token_sequences=((1, 2),)),
                "forced sequence completion",
            ),
        )
        for overrides, expected in cases:
            request = GenerationRequest(**base, **overrides)
            with pytest.raises(NotImplementedError, match=expected):
                generator._validate_request(request)
        grammar_request = GenerationRequest(
            **base, grammar={"format": "choice", "value": ["x"]}
        )
        generator._validate_request(grammar_request)
        with pytest.raises(NotImplementedError, match="grammar-constrained speculative"):
            generator._validate_request(grammar_request, speculative=True)
        forcing_request = GenerationRequest(
            **base, json_object_close_forcing=True
        )
        generator._validate_request(forcing_request)
        with pytest.raises(NotImplementedError, match="json_object close forcing"):
            generator._validate_request(forcing_request, speculative=True)
        rendered = render_nemochonk_chat_prompt(
            ({"role": "user", "content": "hi"},),
            generator.tokenizer,
            tools=({"type": "function", "function": {"name": "search"}},),
        )
        assert generator.tokenizer.special_token_ids["[AVAILABLE_TOOLS]"] in rendered.token_ids
    finally:
        generator.close()


def test_generator_stop_token_sequences_match_across_paths(tmp_path: Path):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    adapter = SubmitPollTextGenerator(
        generator,
        capacity=4,
        config=EngineLoopConfig(
            max_active_requests=4,
            max_prefill_chunk_tokens=64,
            prefill_decode_policy="protect_ttft",
            prefix_cache="off",
        ),
    )
    try:
        prompt = tuple(range(5, 17))
        for temperature, seed in ((0.0, None), (0.8, 123)):
            base_request = GenerationRequest(
                prompts=(prompt,),
                max_tokens=8,
                temperature=temperature,
                top_p=1.0,
                ignore_eos=True,
                seed=seed,
            )
            baseline = generator.generate_detailed(base_request)[0]
            sequence = tuple(baseline.generated_token_ids[2:4])
            assert len(sequence) == 2
            request = GenerationRequest(
                prompts=(prompt,),
                max_tokens=8,
                temperature=temperature,
                top_p=1.0,
                ignore_eos=True,
                seed=seed,
                stop_token_sequences=(sequence,),
            )
            ar = generator.generate_detailed(request)[0]
            assert ar.generated_token_ids == baseline.generated_token_ids[:4]
            assert ar.finish_details.reason == "stop"
            assert ar.finish_details.stop_sequence == sequence
            mtp = generator.generate_speculative_mtp_detailed(request)[0]
            assert mtp.generated_token_ids == ar.generated_token_ids
            assert mtp.finish_details.stop_sequence == sequence
            resident_requests = [
                GenerationRequest(
                    prompts=(prompt,),
                    max_tokens=8,
                    temperature=temperature,
                    top_p=1.0,
                    ignore_eos=True,
                    seed=seed,
                    stop_token_sequences=(sequence,),
                )
                for _ in range(4)
            ]
            resident = [
                adapter.generate_detailed(item)[0]
                for item in resident_requests
            ]
            for got in resident:
                assert got.generated_token_ids == ar.generated_token_ids
                assert got.finish_details.reason == "stop"
                assert got.finish_details.stop_sequence == sequence
            submissions = [
                adapter.submit_speculative_detailed(item)
                for item in resident_requests
            ]
            ticks = 0
            while not all(
                adapter.generation_complete(submission)
                for submission in submissions
            ):
                adapter.poll(max_ticks=1)
                ticks += 1
                if ticks > 800:
                    raise RuntimeError("resident stop-sequence MTP stalled")
            for submission in submissions:
                got = adapter.take_result(submission)[0]
                assert got.generated_token_ids == ar.generated_token_ids
                assert got.finish_details.reason == "stop"
                assert got.finish_details.stop_sequence == sequence
    finally:
        adapter.close()
        generator.close()


def test_generator_ar_logprobs_and_mtp_refusal(tmp_path: Path):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    adapter = SubmitPollTextGenerator(
        generator,
        capacity=4,
        config=EngineLoopConfig(
            max_active_requests=4,
            max_prefill_chunk_tokens=64,
            prefill_decode_policy="protect_ttft",
            prefix_cache="off",
        ),
    )
    try:
        prompt = tuple(range(5, 17))
        for temperature, seed in ((0.0, None), (0.8, 123)):
            plain = GenerationRequest(
                prompts=(prompt,),
                max_tokens=6,
                temperature=temperature,
                top_p=1.0,
                ignore_eos=True,
                seed=seed,
            )
            plain_output = generator.generate_detailed(plain)[0]
            request = GenerationRequest(
                prompts=(prompt,),
                max_tokens=6,
                temperature=temperature,
                top_p=1.0,
                ignore_eos=True,
                seed=seed,
                logprobs=True,
                top_logprobs=3,
            )
            output = generator.generate_detailed(request)[0]
            assert output.generated_token_ids == plain_output.generated_token_ids
            assert len(output.token_logprobs) == len(output.generated_token_ids)
            for token_id, record in zip(
                output.generated_token_ids, output.token_logprobs, strict=True
            ):
                assert record.token_id == token_id
                assert record.logprob is not None
                assert record.logprob <= 0.0
                assert len(record.top_logprobs) == 3
            resident = adapter.generate_detailed(request)[0]
            assert resident.generated_token_ids == output.generated_token_ids
            assert len(resident.token_logprobs) == len(output.token_logprobs)
            for want, got in zip(
                output.token_logprobs, resident.token_logprobs, strict=True
            ):
                assert got.token_id == want.token_id
                assert got.logprob == pytest.approx(want.logprob)
                assert [
                    (item[0], item[2]) for item in got.top_logprobs
                ] == pytest.approx(
                    [(item[0], item[2]) for item in want.top_logprobs]
                )
            stream_chunks = list(adapter.stream_detailed(request))
            stream_records = [
                record
                for chunk in stream_chunks
                for record in chunk.token_logprobs
            ]
            assert [record.token_id for record in stream_records] == list(
                output.generated_token_ids
            )
        speculative_request = GenerationRequest(
            prompts=(prompt,),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
            logprobs=True,
            top_logprobs=2,
        )
        with pytest.raises(NotImplementedError, match="logprobs with speculative MTP"):
            generator.generate_speculative_mtp_detailed(speculative_request)
        with pytest.raises(NotImplementedError, match="logprobs with speculative MTP"):
            adapter.submit_speculative_detailed(speculative_request)
    finally:
        adapter.close()
        generator.close()


def test_stored_prompts_stay_within_their_memory(tmp_path: Path):
    from hipengine.core.hip import HipError
    from hipengine.kvcache.prompt_reuse import PromptReuse

    _spec, _host, weights, runner = _build_runner(
        tmp_path, "M*E", context_length=64, state_slots=1, kv_pool_pages=16, index_topk=8)
    reuse = PromptReuse(64)
    try:
        prompts = [tuple(range(at, at + 17)) for at in (10, 30, 50, 70, 90, 110)]

        def start(prompt):
            request = _SlotPrompt(reuse, runner, 0, prompt).finish()
            request.end()
            return request.run.start

        assert start(prompts[0]) == 0
        size = reuse.nbytes
        assert size > 0
        assert [start(prompt) for prompt in prompts[1:]] == [0] * 5
        assert [start(prompt) for prompt in prompts] == [16] * 6 and reuse.nbytes == 6 * size
        reuse._store.budget = 5 * size
        assert start(tuple(range(130, 147))) == 0
        assert (len(reuse), reuse.nbytes) == (5, 5 * size)
        assert start(tuple(range(130, 147))) == 16 and start(prompts[-1]) == 16 and start(prompts[0]) == 0
        malloc, runner.runtime.malloc = runner.runtime.malloc, lambda size: (_ for _ in ()).throw(HipError(2, "full"))
        try:
            assert start(tuple(range(150, 167))) == 0
        finally:
            runner.runtime.malloc = malloc
        assert start(tuple(range(150, 167))) == 0
        reuse.clear()
        assert runner.kv_store.used_pages == 0 and not reuse.nbytes
    finally:
        reuse.close()
        runner.close()
        weights.free()


def test_streamed_conversations_reuse_their_prompts_and_say_so(tmp_path: Path):
    """Six conversations take turns, as agents do. Each second turn restores its own first prompt."""
    from contextlib import closing

    from hipengine import LLM, SamplingParams
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", index_topk=8, max_position_embeddings=4096)
    )
    first = [tuple(int(t) for t in np.random.default_rng(seed).integers(5, 200, 1100)) for seed in range(6)]
    params = SamplingParams(max_tokens=4, temperature=0.0, ignore_eos=True)

    def turns(mode):
        with closing(LLM(str(path), max_sequence_length=2048, prefix_cache=mode)) as llm:
            seen = []
            for prompt in first + [prompt + (7, 8, 9) for prompt in first]:
                last = list(llm.stream_detailed(prompt, params))[-1]
                seen.append((last.generated_token_ids, last.telemetry.diagnostics["prefix_cache"]["reused_tokens"]))
            return zip(*seen, strict=True)

    tokens, reused = turns("radix")
    assert reused == (0,) * 6 + (1024,) * 6
    assert (tokens, (0,) * 12) == tuple(turns("off"))


def test_device_forward_batch_selected_logits_and_segment_hidden(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.runtime.nemochonk_device import (
        NemochonkBatchSegment,
        NemochonkDeviceRunner,
    )

    spec, _host, weights, runner = _build_runner(
        tmp_path,
        "*",
        context_length=64,
        state_slots=2,
        kv_page_size=16,
        kv_pool_pages=8,
        index_topk=8,
    )
    try:
        hidden = int(spec.hidden_size)
        prompts = (tuple(range(10, 22)), tuple(range(30, 42)))
        serial_logits = []
        serial_hidden = []
        for slot, prompt in enumerate(prompts):
            buffer_ptr = runner.allocator.alloc(len(prompt) * hidden * 2)
            logits_ptr, _ = runner.forward_batch(
                [NemochonkBatchSegment(slot, prompt, 0)],
                compute_logits=True,
                hidden_dst=buffer_ptr,
            )
            serial_logits.append(runner.copy_logits_row(logits_ptr, 0, 1).copy())
            host = np.empty(len(prompt) * hidden, dtype=np.uint16)
            runner.runtime.memcpy(
                host.ctypes.data,
                buffer_ptr,
                host.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            serial_hidden.append(host)
            runner.allocator.free(buffer_ptr)
            runner.reset_slot(slot)

        batch_hidden_ptrs = [
            runner.allocator.alloc(len(prompt) * hidden * 2)
            for prompt in prompts
        ]
        try:
            batch_logits, _ = runner.forward_batch(
                [
                    NemochonkBatchSegment(slot, prompt, 0)
                    for slot, prompt in enumerate(prompts)
                ],
                compute_logits=True,
                segment_hidden_dsts=tuple(batch_hidden_ptrs),
                logit_segment_indices=(0, 1),
            )
            for index, prompt in enumerate(prompts):
                got_logits = runner.copy_logits_row(batch_logits, index, 2)
                np.testing.assert_allclose(
                    got_logits, serial_logits[index], atol=2e-5, rtol=2e-5
                )
                assert int(np.argmax(got_logits)) == int(
                    np.argmax(serial_logits[index])
                )
                host = np.empty(len(prompt) * hidden, dtype=np.uint16)
                runner.runtime.memcpy(
                    host.ctypes.data,
                    batch_hidden_ptrs[index],
                    host.nbytes,
                    HipMemcpyKind.DEVICE_TO_HOST,
                )
                np.testing.assert_array_equal(host, serial_hidden[index])
        finally:
            for pointer in batch_hidden_ptrs:
                runner.allocator.free(pointer)
    finally:
        runner.close()
        weights.free()


def test_generator_resident_prefill_batches_short_rows(tmp_path: Path):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    prompts = tuple(
        tuple((row * 11 + offset * 7) % 200 + 1 for offset in range(64))
        for row in range(8)
    )

    def make_generator():
        return NemochonkGenerator(
            model_path=path,
            weight_index=index,
            model_plugin=NEMOCHONK,
            backend="hip_gfx1151",
            context_length=1024,
        )

    packed_gen = make_generator()
    serial_gen = make_generator()
    packed_adapter = SubmitPollTextGenerator(
        packed_gen,
        capacity=8,
        config=EngineLoopConfig(
            max_active_requests=8,
            max_prefill_chunk_tokens=512,
            prefill_decode_policy="protect_ttft",
            prefix_cache="off",
        ),
    )
    serial_adapter = SubmitPollTextGenerator(
        serial_gen,
        capacity=8,
        config=EngineLoopConfig(
            max_active_requests=8,
            max_prefill_chunk_tokens=512,
            prefill_decode_policy="protect_ttft",
            prefix_cache="off",
        ),
    )
    serial_adapter._runner.packed_prefill_max_rows = 1
    prefill_calls: list[tuple[int, int]] = []
    original_forward_batch = NemochonkDeviceRunner.forward_batch

    def recording_forward_batch(self, segments, *args, **kwargs):
        if kwargs.get("logit_segment_indices") is not None:
            prefill_calls.append(
                (
                    len(segments),
                    sum(len(segment.token_ids) for segment in segments),
                )
            )
        return original_forward_batch(self, segments, *args, **kwargs)

    NemochonkDeviceRunner.forward_batch = recording_forward_batch
    try:
        requests = [
            GenerationRequest(
                prompts=(prompt,),
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
            for prompt in prompts
        ]
        submissions = [
            packed_adapter.submit_detailed(request) for request in requests
        ]
        assert packed_adapter._runner.packed_prefill_max_rows == 8
        ticks = 0
        while not all(
            packed_adapter.generation_complete(submission)
            for submission in submissions
        ):
            packed_adapter.poll(max_ticks=1)
            ticks += 1
            if ticks > 800:
                raise RuntimeError("packed resident prefill stalled")
        packed = [
            packed_adapter.take_result(submission)[0]
            for submission in submissions
        ]
        expected = [
            serial_adapter.generate_detailed(request)[0] for request in requests
        ]
        for want, got in zip(expected, packed, strict=True):
            assert got.generated_token_ids == want.generated_token_ids
            assert got.text == want.text
        assert (8, 512) in prefill_calls
    finally:
        NemochonkDeviceRunner.forward_batch = original_forward_batch
        packed_adapter.close()
        serial_adapter.close()
        packed_gen.close()
        serial_gen.close()

    long_gen = make_generator()
    long_adapter = SubmitPollTextGenerator(
        long_gen,
        capacity=8,
        config=EngineLoopConfig(
            max_active_requests=8,
            max_prefill_chunk_tokens=512,
            prefill_decode_policy="protect_ttft",
            prefix_cache="off",
        ),
    )
    try:
        long_prompt = tuple(
            (offset * 7 + offset * 3) % 200 + 1 for offset in range(512)
        )
        for _ in range(2):
            long_adapter.submit_detailed(
                GenerationRequest(
                    prompts=(long_prompt,),
                    max_tokens=1,
                    temperature=0.0,
                    top_p=1.0,
                    ignore_eos=True,
                )
            )
        assert long_adapter._runner.packed_prefill_max_rows == 1
    finally:
        long_adapter.close()
        long_gen.close()


def test_generator_resident_radix_prefix_reuses_without_session_key(tmp_path: Path):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    prompt = tuple((offset * 7 + offset * 3) % 200 + 1 for offset in range(520))

    def make_generator():
        return NemochonkGenerator(
            model_path=path,
            weight_index=index,
            model_plugin=NEMOCHONK,
            backend="hip_gfx1151",
            context_length=1024,
        )

    gen = make_generator()
    fresh = make_generator()
    try:
        request = GenerationRequest(
            prompts=(prompt,),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        adapter = SubmitPollTextGenerator(
            gen,
            capacity=2,
            config=EngineLoopConfig(
                max_active_requests=2,
                max_prefill_chunk_tokens=64,
                prefill_decode_policy="protect_ttft",
            ),
        )
        fresh_adapter = SubmitPollTextGenerator(
            fresh,
            capacity=1,
            config=EngineLoopConfig(
                max_active_requests=1,
                max_prefill_chunk_tokens=64,
                prefill_decode_policy="protect_ttft",
            ),
        )
        try:
            first = adapter.generate_detailed(request)[0]
            second = adapter.generate_detailed(request)[0]
            expected = fresh_adapter.generate_detailed(request)[0]
            assert first.generated_token_ids == expected.generated_token_ids
            assert second.generated_token_ids == expected.generated_token_ids
            assert first.text == expected.text
            assert second.text == expected.text
            first_prefix = first.telemetry.diagnostics["prefix_cache"]
            second_prefix = second.telemetry.diagnostics["prefix_cache"]
            assert first_prefix["reused_tokens"] == 0
            assert second_prefix["reused_tokens"] == 512
            assert second_prefix["prefilled_tokens"] == len(prompt) - 512
            assert gen._reuse._store.hits >= 1
            assert len(gen._reuse) >= 1
        finally:
            fresh_adapter.close()
            adapter.close()
    finally:
        fresh.close()
        gen.close()


def test_one_slot_keeps_the_prefixes_of_conversations_that_take_turns(tmp_path: Path):
    """Two prompts that together need more than one context, as an agent and its sub-agent send them."""
    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", index_topk=8)
    )
    prompts = [tuple((offset * step) % 200 + 1 for offset in range(900)) for step in (7, 11)]

    def answers(prefix_cache: str):
        generator = NemochonkGenerator(
            model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
            backend="hip_gfx1151", context_length=1024,
        )
        adapter = SubmitPollTextGenerator(
            generator, capacity=1, config=EngineLoopConfig(max_active_requests=1, prefix_cache=prefix_cache)
        )
        try:
            outputs = [adapter.generate_detailed(GenerationRequest(
                prompts=(prompt,), max_tokens=4, temperature=0.0, top_p=1.0, ignore_eos=True,
            ))[0] for prompt in prompts * 2]
            reused = [output.telemetry.diagnostics["prefix_cache"]["reused_tokens"] for output in outputs]
            return [output.generated_token_ids for output in outputs], reused
        finally:
            adapter.close()
            generator.close()

    expected, _ = answers("off")
    actual, reused = answers("radix")
    assert actual == expected
    assert reused == [0, 0, 512, 512]


def test_generator_resident_mtp_radix_prefix_reuses_hidden(
    tmp_path: Path, monkeypatch
):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    prompt = tuple((offset * 7 + offset * 3) % 200 + 1 for offset in range(520))
    divergent_prompt = prompt[:512] + tuple(
        (offset * 11 + 3) % 200 + 1 for offset in range(8)
    )
    original_mtp_forward = NemochonkMTPDeviceRunner.forward_device
    mtp_forward_tokens: list[int] = []

    def recording_mtp_forward(self, token_ids, *args, **kwargs):
        mtp_forward_tokens.append(len(token_ids))
        return original_mtp_forward(self, token_ids, *args, **kwargs)

    monkeypatch.setattr(
        NemochonkMTPDeviceRunner, "forward_device", recording_mtp_forward
    )

    def make_generator():
        return NemochonkGenerator(
            model_path=path,
            weight_index=index,
            model_plugin=NEMOCHONK,
            backend="hip_gfx1151",
            context_length=1024,
        )

    def run_speculative(adapter, request):
        submission = adapter.submit_speculative_detailed(request)
        ticks = 0
        while not adapter.generation_complete(submission):
            adapter.poll(max_ticks=1)
            ticks += 1
            if ticks > 400:
                raise RuntimeError("resident MTP prefix request stalled")
        return adapter.take_result(submission)[0]

    gen = make_generator()
    fresh = make_generator()
    try:
        request = GenerationRequest(
            prompts=(prompt,),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        divergent_request = GenerationRequest(
            prompts=(divergent_prompt,),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=True,
        )
        adapter = SubmitPollTextGenerator(
            gen,
            capacity=2,
            config=EngineLoopConfig(
                max_active_requests=2,
                max_prefill_chunk_tokens=64,
                prefill_decode_policy="protect_ttft",
            ),
        )
        fresh_adapter = SubmitPollTextGenerator(
            fresh,
            capacity=1,
            config=EngineLoopConfig(
                max_active_requests=1,
                max_prefill_chunk_tokens=64,
                prefill_decode_policy="protect_ttft",
            ),
        )
        try:
            first = run_speculative(adapter, request)
            first_mtp_tokens = list(mtp_forward_tokens)
            mtp_forward_tokens.clear()
            second = run_speculative(adapter, request)
            second_mtp_tokens = list(mtp_forward_tokens)
            mtp_forward_tokens.clear()
            divergent = run_speculative(adapter, divergent_request)
            divergent_mtp_tokens = list(mtp_forward_tokens)
            mtp_forward_tokens.clear()
            third = run_speculative(adapter, request)
            third_mtp_tokens = list(mtp_forward_tokens)
            ar = adapter.generate_detailed(request)[0]
            expected_ar = fresh_adapter.generate_detailed(request)[0]
            expected_mtp = run_speculative(fresh_adapter, request)
            expected_divergent = fresh_adapter.generate_detailed(
                divergent_request
            )[0]
            for actual in (ar, first, second, third):
                assert actual.generated_token_ids == expected_ar.generated_token_ids
                assert actual.text == expected_ar.text
            assert first.generated_token_ids == expected_mtp.generated_token_ids
            assert first.text == expected_mtp.text
            assert second.generated_token_ids == expected_mtp.generated_token_ids
            assert second.text == expected_mtp.text
            assert third.generated_token_ids == expected_mtp.generated_token_ids
            assert third.text == expected_mtp.text
            assert (
                divergent.generated_token_ids
                == expected_divergent.generated_token_ids
            )
            assert divergent.text == expected_divergent.text
            assert sum(first_mtp_tokens) == len(prompt)
            for reused_tokens in (
                second_mtp_tokens,
                divergent_mtp_tokens,
                third_mtp_tokens,
            ):
                assert sum(reused_tokens) == len(prompt) - 511
            first_prefix = first.telemetry.diagnostics["prefix_cache"]
            second_prefix = second.telemetry.diagnostics["prefix_cache"]
            divergent_prefix = divergent.telemetry.diagnostics["prefix_cache"]
            third_prefix = third.telemetry.diagnostics["prefix_cache"]
            assert ar.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 512
            assert first_prefix["reused_tokens"] == 0
            for reused_prefix in (
                second_prefix,
                divergent_prefix,
                third_prefix,
            ):
                assert reused_prefix["reused_tokens"] == 512
                assert reused_prefix["prefilled_tokens"] == len(prompt) - 512
            spec = second.telemetry.diagnostics["specdec2_mtp2"]
            assert spec["cycles"] >= 1
            assert spec["mtp_output_tokens"] == len(
                second.generated_token_ids
            ) - 1
            # Pages and recurrent state of the target, and pages and one hidden row for the draft head.
            assert any(len(entry.state.kept) == 4 for entry in gen._reuse._store)
            assert gen._reuse._store.hits >= 1
        finally:
            fresh_adapter.close()
            adapter.close()
    finally:
        fresh.close()
        gen.close()


def test_device_mtp_batch_forward_matches_single_slot(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.loading.nemochonk import float32_to_bf16_bits
    from hipengine.runtime.nemochonk_device import (
        NemochonkMTPBatchSegment,
        NemochonkMTPDeviceRunner,
    )

    spec, _host, weights, runner = _build_runner(
        tmp_path,
        "M-M*E",
        with_mtp=True,
        context_length=64,
        state_slots=3,
        kv_page_size=16,
        kv_pool_pages=12,
        index_topk=8,
    )
    multi = NemochonkMTPDeviceRunner(
        spec,
        weights,
        context_length=64,
        state_slots=3,
        kv_page_size=16,
        kv_pool_pages=12,
    )
    singles = [
        NemochonkMTPDeviceRunner(
            spec,
            weights,
            context_length=64,
            state_slots=1,
            kv_page_size=16,
            kv_pool_pages=4,
        )
        for _ in range(3)
    ]
    try:
        rng = np.random.default_rng(29)
        hidden = spec.hidden_size
        prompts = [
            tuple(range(5 + slot * 7, 13 + slot * 7))
            for slot in range(3)
        ]
        prompt_hidden = [
            rng.standard_normal((len(prompt), hidden)).astype(np.float32)
            for prompt in prompts
        ]
        for slot in range(3):
            expected = singles[slot].forward(
                prompts[slot],
                prompt_hidden[slot],
                start_pos=0,
                all_logits=True,
                slot=0,
            )
            actual = multi.forward(
                prompts[slot],
                prompt_hidden[slot],
                start_pos=0,
                all_logits=True,
                slot=slot,
            )
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
        next_tokens = [101, 102, 103]
        next_hidden = [
            rng.standard_normal((1, hidden)).astype(np.float32)
            for _ in range(3)
        ]
        hidden_ptrs = []
        for row in next_hidden:
            bits = float32_to_bf16_bits(row.reshape(-1))
            ptr = multi.allocator.alloc(bits.nbytes)
            multi.runtime.memcpy(
                ptr, bits.ctypes.data, bits.nbytes, HipMemcpyKind.HOST_TO_DEVICE
            )
            hidden_ptrs.append(ptr)
        single_logits = []
        single_hidden = []
        for slot in range(3):
            logits_ptr, hidden_ptr = singles[slot].forward_device(
                (next_tokens[slot],),
                target_hidden_ptr=hidden_ptrs[slot],
                start_pos=len(prompts[slot]),
                compute_logits=True,
                return_hidden=True,
                slot=0,
                force_logits=True,
            )
            single_logits.append(
                singles[slot].copy_logits_row(int(logits_ptr), 0, 1)
            )
            host_bits = np.empty((1, hidden), dtype=np.uint16)
            singles[slot].runtime.memcpy(
                host_bits.ctypes.data,
                int(hidden_ptr),
                host_bits.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            single_hidden.append(host_bits)
        batch_logits, batch_hidden = multi.forward_batch_device(
            [
                NemochonkMTPBatchSegment(
                    slot=slot,
                    token_ids=(next_tokens[slot],),
                    target_hidden_ptr=hidden_ptrs[slot],
                    start_pos=len(prompts[slot]),
                )
                for slot in range(3)
            ],
            compute_logits=True,
            return_hidden=True,
            force_logits=True,
        )
        for slot in range(3):
            actual_logits = multi.copy_logits_row(
                int(batch_logits), slot, 3
            )
            np.testing.assert_allclose(
                actual_logits, single_logits[slot], atol=2e-5, rtol=2e-5
            )
            host_bits = np.empty((1, hidden), dtype=np.uint16)
            multi.runtime.memcpy(
                host_bits.ctypes.data,
                int(batch_hidden) + slot * hidden * 2,
                host_bits.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            np.testing.assert_array_equal(host_bits, single_hidden[slot])
        # Two-token segments (bonus update shape) keep per-slot parity too.
        two_tokens = [(111, 112), (121, 122), (131, 132)]
        two_hidden = [
            rng.standard_normal((2, hidden)).astype(np.float32)
            for _ in range(3)
        ]
        two_ptrs = []
        for row in two_hidden:
            bits = float32_to_bf16_bits(row.reshape(-1))
            ptr = multi.allocator.alloc(bits.nbytes)
            multi.runtime.memcpy(
                ptr, bits.ctypes.data, bits.nbytes, HipMemcpyKind.HOST_TO_DEVICE
            )
            two_ptrs.append(ptr)
        single_two_logits = []
        single_two_hidden = []
        for slot in range(3):
            logits_ptr, hidden_ptr = singles[slot].forward_device(
                two_tokens[slot],
                target_hidden_ptr=two_ptrs[slot],
                start_pos=len(prompts[slot]) + 1,
                compute_logits=True,
                return_hidden=True,
                slot=0,
                force_logits=True,
            )
            single_two_logits.append(
                singles[slot].copy_logits_row(int(logits_ptr), 0, 1)
            )
            host_bits = np.empty((2, hidden), dtype=np.uint16)
            singles[slot].runtime.memcpy(
                host_bits.ctypes.data,
                int(hidden_ptr),
                host_bits.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            single_two_hidden.append(host_bits)
        batch_two_logits, batch_two_hidden = multi.forward_batch_device(
            [
                NemochonkMTPBatchSegment(
                    slot=slot,
                    token_ids=two_tokens[slot],
                    target_hidden_ptr=two_ptrs[slot],
                    start_pos=len(prompts[slot]) + 1,
                )
                for slot in range(3)
            ],
            compute_logits=True,
            return_hidden=True,
            force_logits=True,
        )
        row_offset = 0
        for slot in range(3):
            actual_logits = multi.copy_logits_row(
                int(batch_two_logits), slot, 3
            )
            np.testing.assert_allclose(
                actual_logits, single_two_logits[slot], atol=2e-5, rtol=2e-5
            )
            host_bits = np.empty((2, hidden), dtype=np.uint16)
            multi.runtime.memcpy(
                host_bits.ctypes.data,
                int(batch_two_hidden) + row_offset * hidden * 2,
                host_bits.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            np.testing.assert_array_equal(host_bits, single_two_hidden[slot])
            row_offset += 2
        for ptr in hidden_ptrs + two_ptrs:
            multi.allocator.free(ptr)
    finally:
        for single in singles:
            single.close()
        multi.close()
        runner.close()
        weights.free()


def test_dense_gemv_f32_rowtile8_chunks_match_single_row_bitwise():
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
        dense_gemv_bf16_f32_out,
        dense_gemv_bf16_f32_out_rowtile8_full,
    )

    runtime = get_hip_runtime()
    rng = np.random.default_rng(31)
    hidden, out_features = 768, 256
    for rows in (16, 32):
        x = rng.standard_normal(rows * hidden).astype(np.float32)
        w = rng.standard_normal(hidden * out_features).astype(np.float32)
        xb = (x.view(np.uint32) >> 16).astype(np.uint16)
        wb = (w.view(np.uint32) >> 16).astype(np.uint16)
        x_ptr = runtime.malloc(xb.nbytes)
        w_ptr = runtime.malloc(wb.nbytes)
        single_ptr = runtime.malloc(rows * out_features * 4)
        chunked_ptr = runtime.malloc(rows * out_features * 4)
        try:
            runtime.memcpy(
                x_ptr, xb.ctypes.data, xb.nbytes, HipMemcpyKind.HOST_TO_DEVICE
            )
            runtime.memcpy(
                w_ptr, wb.ctypes.data, wb.nbytes, HipMemcpyKind.HOST_TO_DEVICE
            )
            for row in range(rows):
                dense_gemv_bf16_f32_out(
                    x_ptr + row * hidden * 2,
                    w_ptr,
                    single_ptr + row * out_features * 4,
                    1,
                    hidden,
                    out_features,
                    runtime=runtime,
                )
            for offset in range(0, rows, 8):
                dense_gemv_bf16_f32_out_rowtile8_full(
                    x_ptr + offset * hidden * 2,
                    w_ptr,
                    chunked_ptr + offset * out_features * 4,
                    hidden,
                    out_features,
                    runtime=runtime,
                )
            runtime.stream_synchronize(0)
            single = np.empty((rows, out_features), dtype=np.float32)
            chunked = np.empty_like(single)
            runtime.memcpy(
                single.ctypes.data,
                single_ptr,
                single.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            runtime.memcpy(
                chunked.ctypes.data,
                chunked_ptr,
                chunked.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            np.testing.assert_array_equal(chunked, single)
        finally:
            for ptr in (x_ptr, w_ptr, single_ptr, chunked_ptr):
                runtime.free(ptr)


def test_device_mtp_batch_w8_draft_head_matches_single_slot(tmp_path: Path):
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.loading.nemochonk import float32_to_bf16_bits
    from hipengine.runtime.nemochonk_device import (
        NemochonkMTPBatchSegment,
        NemochonkMTPDeviceRunner,
    )

    spec, _host, weights, runner = _build_runner(
        tmp_path,
        "M-M*E",
        with_mtp=True,
        use_w8_trunk=True,
        context_length=64,
        state_slots=3,
        kv_page_size=16,
        kv_pool_pages=12,
        index_topk=8,
    )
    multi = NemochonkMTPDeviceRunner(
        spec,
        weights,
        context_length=64,
        state_slots=3,
        kv_page_size=16,
        kv_pool_pages=12,
    )
    singles = [
        NemochonkMTPDeviceRunner(
            spec,
            weights,
            context_length=64,
            state_slots=1,
            kv_page_size=16,
            kv_pool_pages=4,
        )
        for _ in range(3)
    ]
    multi.enable_screened_lm_head(weights.head_sketch())
    for single in singles:
        single.enable_screened_lm_head(weights.head_sketch())
    try:
        rng = np.random.default_rng(37)
        hidden = spec.hidden_size
        prompts = [
            tuple(range(5 + slot * 7, 13 + slot * 7))
            for slot in range(3)
        ]
        prompt_hidden = [
            rng.standard_normal((len(prompt), hidden)).astype(np.float32)
            for prompt in prompts
        ]
        for slot in range(3):
            singles[slot].forward(
                prompts[slot],
                prompt_hidden[slot],
                start_pos=0,
                all_logits=False,
                slot=0,
            )
            multi.forward(
                prompts[slot],
                prompt_hidden[slot],
                start_pos=0,
                all_logits=False,
                slot=slot,
            )
        next_tokens = [101, 102, 103]
        next_hidden = [
            rng.standard_normal((1, hidden)).astype(np.float32)
            for _ in range(3)
        ]
        hidden_ptrs = []
        for row in next_hidden:
            bits = float32_to_bf16_bits(row.reshape(-1))
            ptr = multi.allocator.alloc(bits.nbytes)
            multi.runtime.memcpy(
                ptr, bits.ctypes.data, bits.nbytes, HipMemcpyKind.HOST_TO_DEVICE
            )
            hidden_ptrs.append(ptr)
        single_tokens = []
        single_hidden = []
        for slot in range(3):
            logits_ptr, hidden_ptr = singles[slot].forward_device(
                (next_tokens[slot],),
                target_hidden_ptr=hidden_ptrs[slot],
                start_pos=len(prompts[slot]),
                compute_logits=True,
                return_hidden=True,
                slot=0,
            )
            single_tokens.append(
                singles[slot].argmax_logits(int(logits_ptr), 1)[0]
            )
            host_bits = np.empty((1, hidden), dtype=np.uint16)
            singles[slot].runtime.memcpy(
                host_bits.ctypes.data,
                int(hidden_ptr),
                host_bits.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            single_hidden.append(host_bits)
        batch_logits, batch_hidden = multi.forward_batch_device(
            [
                NemochonkMTPBatchSegment(
                    slot=slot,
                    token_ids=(next_tokens[slot],),
                    target_hidden_ptr=hidden_ptrs[slot],
                    start_pos=len(prompts[slot]),
                )
                for slot in range(3)
            ],
            compute_logits=True,
            return_hidden=True,
        )
        batch_tokens = multi.argmax_logits(int(batch_logits), 3)
        assert batch_tokens == single_tokens
        for slot in range(3):
            host_bits = np.empty((1, hidden), dtype=np.uint16)
            multi.runtime.memcpy(
                host_bits.ctypes.data,
                int(batch_hidden) + slot * hidden * 2,
                host_bits.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
            np.testing.assert_array_equal(host_bits, single_hidden[slot])
        for ptr in hidden_ptrs:
            multi.allocator.free(ptr)
    finally:
        for single in singles:
            single.close()
        multi.close()
        runner.close()
        weights.free()


def test_generator_resident_mtp_variable_budgets_match_ar(tmp_path: Path):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    for budget in (None, 3):
        gen = NemochonkGenerator(
            model_path=path,
            weight_index=index,
            model_plugin=NEMOCHONK,
            backend="hip_gfx1151",
            context_length=128,
        )
        if budget is not None:
            gen.speculative_candidate_budget = budget
        adapter = SubmitPollTextGenerator(
            gen,
            capacity=4,
            config=EngineLoopConfig(
                max_active_requests=4,
                max_prefill_chunk_tokens=5,
                prefill_decode_policy="protect_ttft",
            ),
        )
        try:
            prompts = [
                tuple(range(5 + row * 10, 17 + row * 10))
                for row in range(4)
            ]
            requests = [
                GenerationRequest(
                    prompts=(prompts[row],),
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=0.95,
                    seed=seed,
                    ignore_eos=True,
                )
                for row, (max_tokens, temperature, seed) in enumerate(
                    ((3, 0.0, None), (5, 0.8, 123), (9, 0.0, None), (4, 0.9, 7))
                )
            ]
            expected = [
                adapter.generate_detailed(request)[0]
                for request in requests
            ]
            submissions = [
                adapter.submit_speculative_detailed(request)
                for request in requests
            ]
            ticks = 0
            while not all(
                adapter.generation_complete(submission)
                for submission in submissions
            ):
                adapter.poll(max_ticks=1)
                ticks += 1
                if ticks > 500:
                    raise RuntimeError("variable-budget resident MTP stalled")
            actual = [
                adapter.take_result(submission)[0]
                for submission in submissions
            ]
            for want, got in zip(expected, actual, strict=True):
                assert got.generated_token_ids == want.generated_token_ids
                assert got.text == want.text
                spec = got.telemetry.diagnostics["specdec2_mtp2"]
                assert spec["cycles"] >= 1
        finally:
            adapter.close()
            gen.close()


@pytest.mark.parametrize("long_sampled_row", [False, True])
def test_generator_resident_mtp_ar_fallback_matches_ar(tmp_path: Path, monkeypatch, long_sampled_row):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import (
        NemochonkGenerator,
        _AdaptiveMTPDepth,
    )
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    gen = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    original_update = _AdaptiveMTPDepth.update

    def force_fallback(self, accepted, budget, *, width=1):
        original_update(self, accepted, budget, width=width)
        if int(width) >= 4:
            self.ar_fallback = True

    monkeypatch.setattr(_AdaptiveMTPDepth, "update", force_fallback)
    adapter = SubmitPollTextGenerator(
        gen,
        capacity=4,
        config=EngineLoopConfig(
            max_active_requests=4,
            max_prefill_chunk_tokens=5,
            prefill_decode_policy="protect_ttft",
        ),
    )
    try:
        prompts = tuple(
            tuple(range(5 + row * 10, 17 + row * 10)) for row in range(4)
        )
        requests = [
            GenerationRequest(
                prompts=(prompt,),
                max_tokens=30 if long_sampled_row and i == 3 else 10,
                temperature=0.8 if long_sampled_row and i == 3 else 0.0,
                seed=123,
                top_p=1.0,
                ignore_eos=True,
            )
            for i, prompt in enumerate(prompts)
        ]
        expected = [
            adapter.generate_detailed(request)[0] for request in requests
        ]
        submissions = [
            adapter.submit_speculative_detailed(request) for request in requests
        ]
        ticks = 0
        while not all(
            adapter.generation_complete(submission) for submission in submissions
        ):
            adapter.poll(max_ticks=1)
            ticks += 1
            if ticks > 500:
                raise RuntimeError("resident MTP AR fallback stalled")
        actual = [
            adapter.take_result(submission)[0] for submission in submissions
        ]
        for want, got in zip(expected, actual, strict=True):
            assert got.generated_token_ids == want.generated_token_ids
            assert got.text == want.text
            spec = got.telemetry.diagnostics["specdec2_mtp2"]
            assert spec["selected_depth_histogram"].get("0") == 1
            assert spec["ar_output_tokens_in_cycles"] == 1
            assert spec["first_fallback_position"] is not None
            before = spec["first_fallback_position"] - 1
            if long_sampled_row and got is actual[-1]:
                assert before < spec["mtp_output_tokens"] < len(got.generated_token_ids) - 1
            else:
                assert spec["mtp_output_tokens"] == before
            assert spec["ar_step_reason_counts"] == {
                "adaptive_mtp_ar_fallback": 1
            }
    finally:
        adapter.close()
        gen.close()


def test_generator_resident_mtp_sampled_processed_stops_and_context(tmp_path: Path):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    gen = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    adapter = SubmitPollTextGenerator(
        gen,
        capacity=8,
        config=EngineLoopConfig(
            max_active_requests=8,
            max_prefill_chunk_tokens=5,
            prefill_decode_policy="protect_ttft",
        ),
    )

    try:
        prompts = [
            tuple(range(5 + row * 10, 17 + row * 10)) for row in range(7)
        ]
        context_prompt = tuple(range(5, 129))  # 124 tokens, context 128

        def base_request(prompt, **kwargs):
            return GenerationRequest(
                prompts=(prompt,),
                max_tokens=kwargs.pop("max_tokens", 10),
                temperature=kwargs.pop("temperature", 0.0),
                top_p=kwargs.pop("top_p", 1.0),
                ignore_eos=kwargs.pop("ignore_eos", True),
                **kwargs,
            )

        stop_base = adapter.generate_detailed(base_request(prompts[5]))[0]
        stop_token = int(stop_base.generated_token_ids[2])
        eos_base = adapter.generate_detailed(base_request(prompts[6]))[0]
        eos_token = int(eos_base.generated_token_ids[2])
        requests = [
            base_request(prompts[0]),
            base_request(
                prompts[1], temperature=0.8, top_p=0.95, seed=123
            ),
            base_request(
                prompts[2],
                temperature=0.7,
                top_p=0.9,
                top_k=20,
                min_p=0.05,
                seed=7,
            ),
            base_request(
                prompts[3],
                repetition_penalty=1.15,
                presence_penalty=0.2,
                frequency_penalty=0.1,
            ),
            base_request(prompts[4], suppress_token_ids=(9,)),
            base_request(prompts[5], stop_token_ids=(stop_token,)),
            base_request(
                prompts[6], eos_token_id=eos_token, ignore_eos=False
            ),
            base_request(context_prompt, max_tokens=4),
        ]
        expected = [
            adapter.generate_detailed(request)[0] for request in requests
        ]
        submissions = [
            adapter.submit_speculative_detailed(request) for request in requests
        ]
        ticks = 0
        while not all(adapter.generation_complete(s) for s in submissions):
            adapter.poll(max_ticks=1)
            ticks += 1
            if ticks > 800:
                raise RuntimeError("resident MTP edge-case batch stalled")
        actual = [adapter.take_result(s)[0] for s in submissions]
        for index, (want, got) in enumerate(zip(expected, actual, strict=True)):
            assert got.generated_token_ids == want.generated_token_ids
            assert got.text == want.text
            spec = got.telemetry.diagnostics["specdec2_mtp2"]
            assert spec["cycles"] >= 1
            if index in (1, 2):
                assert got.telemetry.decode_state.sampler_mode != "greedy"
            else:
                assert got.telemetry.decode_state.sampler_mode == "greedy"
        assert actual[5].finish_details.reason == "stop"
        assert actual[6].finish_details.reason == "eos"
        assert len(actual[7].generated_token_ids) == 4
        with pytest.raises(ValueError):
            gen.generate_detailed(
                base_request(context_prompt, max_tokens=5)
            )
    finally:
        adapter.close()
        gen.close()


def test_generator_resident_mtp_forced_rejections_rollback_capacity8(
    tmp_path: Path, monkeypatch
):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    gen = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    adapter = SubmitPollTextGenerator(
        gen,
        capacity=8,
        config=EngineLoopConfig(
            max_active_requests=8,
            max_prefill_chunk_tokens=5,
            prefill_decode_policy="protect_ttft",
        ),
    )
    try:
        prompts = [
            tuple(range(5 + row * 10, 17 + row * 10)) for row in range(8)
        ]
        requests = [
            GenerationRequest(
                prompts=(prompt,),
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
            for prompt in prompts
        ]
        expected = [
            adapter.generate_detailed(request)[0] for request in requests
        ]
        mtp_runner = gen._ensure_mtp_runner(state_slots=8)
        original_forward_device = mtp_runner.forward_device
        original_argmax = mtp_runner.argmax_logits
        prime_slots: list[int] = []
        forced_slots = {0, 3, 7}

        def recording_forward_device(token_ids, *args, **kwargs):
            result = original_forward_device(token_ids, *args, **kwargs)
            if (
                len(token_ids) == 1
                and kwargs.get("compute_logits")
                and kwargs.get("return_hidden")
            ):
                prime_slots.append(int(kwargs.get("slot", 0)))
            return result

        def patched_argmax(logits_ptr, rows):
            tokens = original_argmax(logits_ptr, rows)
            if rows == 1 and prime_slots:
                slot = prime_slots.pop(0)
                if slot in forced_slots:
                    return [(int(tokens[0]) + 1) % params["vocab_size"]]
            return tokens

        monkeypatch.setattr(
            mtp_runner, "forward_device", recording_forward_device
        )
        monkeypatch.setattr(mtp_runner, "argmax_logits", patched_argmax)
        submissions = [
            adapter.submit_speculative_detailed(request) for request in requests
        ]
        ticks = 0
        while not all(adapter.generation_complete(s) for s in submissions):
            adapter.poll(max_ticks=1)
            ticks += 1
            if ticks > 800:
                raise RuntimeError("resident MTP forced-rejection batch stalled")
        actual = [adapter.take_result(s)[0] for s in submissions]
        accepted = 0
        drafted = 0
        for want, got in zip(expected, actual, strict=True):
            assert got.generated_token_ids == want.generated_token_ids
            assert got.text == want.text
            spec = got.telemetry.diagnostics["specdec2_mtp2"]
            assert spec["cycles"] >= 1
            accepted += int(spec["accepted_draft_tokens"])
            drafted += int(spec["generated_draft_tokens"])
        assert drafted > accepted
    finally:
        adapter.close()
        gen.close()


def test_generator_resident_mtp_prefix_reuse_capacity8(
    tmp_path: Path, monkeypatch
):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from hipengine.runtime.nemochonk_device import NemochonkMTPDeviceRunner
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    index = load_weight_index(path)
    base_prompt = tuple((offset * 7 + offset * 3) % 200 + 1 for offset in range(512))
    prompts = tuple(
        base_prompt
        + tuple((row * 13 + offset * 5) % 200 + 1 for offset in range(8))
        for row in range(8)
    )
    original_mtp_forward = NemochonkMTPDeviceRunner.forward_device
    mtp_forward_tokens: list[int] = []

    def recording_mtp_forward(self, token_ids, *args, **kwargs):
        mtp_forward_tokens.append(len(token_ids))
        return original_mtp_forward(self, token_ids, *args, **kwargs)

    monkeypatch.setattr(
        NemochonkMTPDeviceRunner, "forward_device", recording_mtp_forward
    )
    gen = NemochonkGenerator(
        model_path=path,
        weight_index=index,
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=1024,
    )
    adapter = SubmitPollTextGenerator(
        gen,
        capacity=8,
        config=EngineLoopConfig(
            max_active_requests=8,
            max_prefill_chunk_tokens=64,
            prefill_decode_policy="protect_ttft",
        ),
    )
    try:
        requests = [
            GenerationRequest(
                prompts=(prompt,),
                max_tokens=4,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )
            for prompt in prompts
        ]
        warm = adapter.submit_speculative_detailed(requests[0])
        ticks = 0
        while not adapter.generation_complete(warm):
            adapter.poll(max_ticks=1)
            ticks += 1
            if ticks > 800:
                raise RuntimeError("resident MTP prefix warmup stalled")
        adapter.take_result(warm)
        expected = [
            adapter.generate_detailed(request)[0] for request in requests
        ]
        assert [len(entry.state.kept) for entry in gen._reuse._store] == [4]
        mtp_forward_tokens.clear()
        submissions = [
            adapter.submit_speculative_detailed(request) for request in requests
        ]
        ticks = 0
        while not all(adapter.generation_complete(s) for s in submissions):
            adapter.poll(max_ticks=1)
            ticks += 1
            if ticks > 800:
                raise RuntimeError("resident MTP prefix batch stalled")
        actual = [adapter.take_result(s)[0] for s in submissions]
        assert sum(mtp_forward_tokens) == 8 * (len(prompts[0]) - 511)
        for want, got in zip(expected, actual, strict=True):
            assert got.generated_token_ids == want.generated_token_ids
            assert got.text == want.text
            prefix = got.telemetry.diagnostics["prefix_cache"]
            assert prefix["reused_tokens"] == 512
            assert prefix["prefilled_tokens"] == len(prompts[0]) - 512
        assert [len(entry.state.kept) for entry in gen._reuse._store] == [4]
        assert gen._reuse._store.hits >= 9
    finally:
        adapter.close()
        gen.close()


def _vision_reference(config, weights: dict[str, np.ndarray], pixels_chw: np.ndarray, gh: int, gw: int):
    """NumPy float32 reference for the Pixtral tower and projector."""

    from hipengine.generation.nemochonk_multimodal import nemochonk_patch_columns

    n = gh * gw
    h = int(config.hidden_size)
    inter = int(config.intermediate_size)
    heads = int(config.num_attention_heads)
    dim = int(config.head_dim)
    patch = int(config.patch_size)
    merge = int(config.spatial_merge_size)

    def rmsnorm(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * w

    def rope(x):
        out = x.copy()
        pos_h = np.repeat(np.arange(gh), gw)
        pos_w = np.tile(np.arange(gw), gh)
        quarter = dim // 4
        for token in range(n):
            for head in range(heads):
                base = head * dim
                for pair in range(dim // 2):
                    axis = pair // quarter
                    local = pair % quarter
                    pos = pos_h[token] if axis == 0 else pos_w[token]
                    exponent = (4 * local) / dim if axis == 0 else (4 * local + 2) / dim
                    angle = pos * config.rope_theta ** (-exponent)
                    cs, sn = np.cos(angle), np.sin(angle)
                    a, b = x[token, base + 2 * pair], x[token, base + 2 * pair + 1]
                    out[token, base + 2 * pair] = a * cs - b * sn
                    out[token, base + 2 * pair + 1] = a * sn + b * cs
        return out

    def gelu(x):
        if config.projector_gelu_tanh_approximate:
            return 0.5 * x * (1 + np.tanh(0.7978845608028654 * (x + 0.044715 * x**3)))
        from scipy.special import erf

        return 0.5 * x * (1 + erf(x / np.sqrt(2.0)))

    cols = nemochonk_patch_columns(pixels_chw, patch)
    x = cols @ weights["vision_encoder.patch_conv.weight"].reshape(h, -1).T
    x = rmsnorm(x, weights["vision_encoder.ln_pre.weight"])
    for layer in range(int(config.num_hidden_layers)):
        p = f"vision_encoder.transformer.layers.{layer}"
        xn = rmsnorm(x, weights[f"{p}.attention_norm.weight"])
        q = xn @ weights[f"{p}.attention.wq.weight"].T
        k = xn @ weights[f"{p}.attention.wk.weight"].T
        v = xn @ weights[f"{p}.attention.wv.weight"].T
        q = rope(q) * (dim ** -0.5)
        k = rope(k)
        attn = np.zeros_like(x)
        for head in range(heads):
            qh = q[:, head * dim : (head + 1) * dim]
            kh = k[:, head * dim : (head + 1) * dim]
            vh = v[:, head * dim : (head + 1) * dim]
            scores = qh @ kh.T
            scores -= scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            attn[:, head * dim : (head + 1) * dim] = probs @ vh
        x = x + attn @ weights[f"{p}.attention.wo.weight"].T
        xn = rmsnorm(x, weights[f"{p}.ffn_norm.weight"])
        gate = xn @ weights[f"{p}.feed_forward.w1.weight"].T
        up = xn @ weights[f"{p}.feed_forward.w3.weight"].T
        ff = (gate / (1 + np.exp(-gate))) * up
        x = x + ff @ weights[f"{p}.feed_forward.w2.weight"].T
    x = rmsnorm(x, weights["pre_mm_projector_norm.weight"])
    oh, ow = gh // merge, gw // merge
    merged = np.zeros((oh * ow, h * merge * merge), dtype=np.float32)
    index = 0
    for by in range(oh):
        for bx in range(ow):
            srcs = [
                (by * merge + dy) * gw + (bx * merge + dx)
                for dy in range(merge)
                for dx in range(merge)
            ]
            merged[index] = x[srcs].T.reshape(-1)
            index += 1
    projected = merged @ weights["patch_merger.merging_layer.weight"].T
    adapted = projected @ weights["vision_language_adapter.w_in.weight"].T
    adapted = gelu(adapted)
    return adapted @ weights["vision_language_adapter.w_out.weight"].T


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("shape", [(8, 8), (8, 4)])
@pytest.mark.parametrize("backend,h,heads,inter,error,gain,text_hidden", [
    ("native", 12, 3, 20, 2e-5, 1, 10),  # No matrix-unit shape: FP32 throughout.
    ("native", 256, 2, 384, 3e-3, 1, 32),
    ("native", 256, 2, 384, 3e-3, 1 << 17, 32),  # Gated values above the FP16 range, as for some photos.
    ("native", 256, 2, 384, 3e-3, 1, 10),  # An adapter that cannot be packed.
    ("other", 256, 2, 384, 3e-3, 1, 32),  # A backend with no fused attention and no packed products.
])
def test_vision_runner_matches_numpy_reference(
    shape: tuple[int, int], bf16: bool, backend: str, h: int, heads: int, inter: int, error: float, gain: int,
    text_hidden: int, monkeypatch
):
    from hipengine.generation.nemochonk_multimodal import preprocess_nemochonk_image
    from hipengine.kernels.backends import resolve_backend
    from hipengine.models.nemochonk import NemochonkVisionConfig
    from hipengine.runtime.nemochonk_vision import NemochonkVisionRunner

    fallback = backend == "other"
    backend = resolve_backend("auto")
    if fallback:
        monkeypatch.setattr("hipengine.runtime.nemochonk_vision._FUSED_ATTENTION", "absent")
        fused = False
    else:
        fused = h == 256
    config = NemochonkVisionConfig(
        hidden_size=h,
        num_hidden_layers=2,
        num_attention_heads=heads,
        intermediate_size=inter,
        patch_size=2,
        spatial_merge_size=2,
        image_size=8,
        max_image_size=8,
        num_channels=3,
        rope_theta=10000.0,
        image_token_id=10,
        image_break_token_id=12,
        image_end_token_id=13,
        mm_projector_id="patch_merge",
        add_pre_mm_projector_layer_norm=True,
        adapter_bias=False,
        projector_gelu_tanh_approximate=True,
    )
    rng = np.random.default_rng(42)

    def rand(*dims):
        return (rng.standard_normal(dims) * min(0.15, h**-0.5)).astype(np.float32)

    patch, merge = 2, 2
    weights: dict[str, np.ndarray] = {
        "vision_encoder.patch_conv.weight": rand(h, 3, patch, patch),
        "vision_encoder.ln_pre.weight": 1.0 + rand(h),
        "pre_mm_projector_norm.weight": 1.0 + rand(h),
        "patch_merger.merging_layer.weight": rand(h, h * merge * merge),
        "vision_language_adapter.w_in.weight": rand(text_hidden, h),
        "vision_language_adapter.w_out.weight": rand(text_hidden, text_hidden),
    }
    for layer in range(2):
        p = f"vision_encoder.transformer.layers.{layer}"
        weights[f"{p}.attention_norm.weight"] = 1.0 + rand(h)
        weights[f"{p}.ffn_norm.weight"] = 1.0 + rand(h)
        for projection in ("wq", "wk", "wv", "wo"):
            weights[f"{p}.attention.{projection}.weight"] = rand(h, h)
        weights[f"{p}.feed_forward.w1.weight"] = rand(inter, h)
        weights[f"{p}.feed_forward.w3.weight"] = rand(inter, h) * np.float32(gain)
        weights[f"{p}.feed_forward.w2.weight"] = rand(h, inter)

    stored = weights
    if bf16:
        stored = {name: (value.view(np.uint32) >> 16).astype(np.uint16) for name, value in weights.items()}
        weights = {name: (bits.astype(np.uint32) << 16).view(np.float32) for name, bits in stored.items()}
        monkeypatch.setattr("hipengine.runtime.nemochonk_vision._FFN_ROWS", 5)
    image = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    preprocessed = preprocess_nemochonk_image(image, config)
    reference = _vision_reference(
        config,
        weights,
        preprocessed.pixels_chw,
        preprocessed.patch_grid[0],
        preprocessed.patch_grid[1],
    )
    runner = NemochonkVisionRunner(
        backend=backend,
        config=config,
        weights=stored,
        text_hidden_size=text_hidden,
    )
    try:
        actual = runner.encode(preprocessed)
        assert actual.shape == (preprocessed.num_soft_tokens, text_hidden)
        np.testing.assert_allclose(actual, reference, atol=error * np.abs(reference).max(), rtol=error)
        assert (runner._attention is not None) == fused
        assert (runner._products is not None) == (runner._attention is not None and text_hidden == 32)
    finally:
        runner.close()


def test_generator_multimodal_tiny_injects_image_and_matches_count(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_vision=True, vocab_size=1256, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        rendered = generator.render_chat_prompt(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": " what color?"}]}]
        )
        red = np.zeros((8, 8, 3), dtype=np.uint8)
        red[..., 0] = 255
        blue = np.zeros((8, 8, 3), dtype=np.uint8)
        blue[..., 2] = 255
        media = {"items": [{"type": "image", "data": red}]}
        expected_prompt_tokens = generator.count_multimodal_tokens(rendered, media)
        outputs = []
        for temperature, seed, image in ((0.0, None, red), (0.8, 123, blue)):
            request = GenerationRequest(
                prompts=("what color?",),
                max_tokens=4,
                temperature=temperature,
                top_p=1.0,
                ignore_eos=True,
                seed=seed,
            )
            output = generator.generate_multimodal_detailed(
                rendered,
                {"items": [{"type": "image", "data": image}]},
                request,
            )
            assert output.prompt_tokens == expected_prompt_tokens
            assert len(output.generated_token_ids) == 4
            outputs.append(output.generated_token_ids)
        assert outputs[0] != outputs[1]
    finally:
        generator.close()


def test_generator_multimodal_prefix_reuses_image_and_rejects_different_image(tmp_path: Path):
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.prompt_images import PromptImage
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_vision=True, vocab_size=1256, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)
    index = load_weight_index(path)

    def make_generator():
        return NemochonkGenerator(
            model_path=path,
            weight_index=index,
            model_plugin=NEMOCHONK,
            backend="hip_gfx1151",
            context_length=128,
        )

    red = np.zeros((8, 8, 3), dtype=np.uint8)
    red[..., 0] = 255
    blue = np.zeros((8, 8, 3), dtype=np.uint8)
    blue[..., 2] = 255
    text = "Describe the image in detail. " * 2
    prompt_a = make_generator().render_chat_prompt(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    )
    prompt_b = make_generator().render_chat_prompt(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text + " Extra suffix."}]}]
    )
    generator = make_generator()
    fresh = make_generator()
    try:
        runner = generator._ensure_runner()
        runner.max_tokens = 8
        ids, placed = generator.expand_prompt_images(prompt_a.token_ids, [PromptImage(red)])
        image_end = placed.spans[0].end
        assert len(ids) > image_end + 8

        def request_for(prompt: str) -> GenerationRequest:
            return GenerationRequest(
                prompts=(prompt,),
                max_tokens=2,
                temperature=0.0,
                top_p=1.0,
                ignore_eos=True,
            )

        red_media = {"items": [{"type": "image", "data": red}]}
        blue_media = {"items": [{"type": "image", "data": blue}]}
        first = generator.generate_multimodal_detailed(prompt_a, red_media, request_for(prompt_a))
        assert first.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == 0
        assert len(generator._reuse) >= 1

        same_image = generator.generate_multimodal_detailed(prompt_b, red_media, request_for(prompt_b))
        reused = same_image.telemetry.diagnostics["prefix_cache"]["reused_tokens"]
        assert reused >= image_end
        fresh_same = fresh.generate_multimodal_detailed(prompt_b, red_media, request_for(prompt_b))
        assert same_image.generated_token_ids == fresh_same.generated_token_ids
        from hipengine import LLM, SamplingParams

        public_llm = object.__new__(LLM)
        public_llm._text_generator = generator
        public_same = public_llm.generate_multimodal_detailed(
            prompt_b, red_media, SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True)
        )
        assert public_same.generated_token_ids == fresh_same.generated_token_ids

        different_image = generator.generate_multimodal_detailed(prompt_b, blue_media, request_for(prompt_b))
        # The text before the image is the same.
        assert different_image.telemetry.diagnostics["prefix_cache"]["reused_tokens"] == placed.spans[0].start == 32
        fresh_different = fresh.generate_multimodal_detailed(prompt_b, blue_media, request_for(prompt_b))
        assert different_image.generated_token_ids == fresh_different.generated_token_ids
    finally:
        fresh.close()
        generator.close()


def test_resident_rows_read_their_own_images_and_encode_each_once(tmp_path: Path):
    """The path that serves HTTP: image and text prompts share passes, and a later turn adds an image."""

    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.prompt_images import PromptImage
    from hipengine.generation.registry import GenerationRequest, PreparedPromptInput
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(pattern="M-M*E", with_vision=True, vocab_size=1256, index_topk=8)
    path, _params, _weights = write_tiny_nemochonk_checkpoint(tmp_path / "model", params=params)

    def make_generator():
        return NemochonkGenerator(
            model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
            backend="hip_gfx1151", context_length=256,
        )

    generator, fresh = make_generator(), make_generator()
    images = [PromptImage(np.random.default_rng(seed).integers(0, 256, (8, 8, 3), np.uint8)) for seed in range(3)]
    shot, say = {"type": "image"}, lambda text: {"type": "text", "text": text}

    def prompt(messages, *shown):
        rendered = generator.render_chat_prompt(messages)
        ids, placed = generator.expand_prompt_images(rendered.token_ids, shown)
        return PreparedPromptInput(str(rendered), ids, media=placed if shown else None)

    first = [{"role": "user", "content": [say("Look at this picture closely. "), shot, say(" What is it?")]}]
    later = [*first, {"role": "assistant", "content": "A cat on a mat, seen from above."},
             {"role": "user", "content": [say("And this one?"), shot]}]

    def request(*prompts):
        return GenerationRequest(prompts=prompts, max_tokens=4, temperature=0.0, top_p=1.0, ignore_eos=True)

    def alone(value):
        return fresh.generate_detailed(request(value))[0].generated_token_ids

    encoded = []
    adapter = SubmitPollTextGenerator(generator, capacity=3, config=EngineLoopConfig(
        max_active_requests=3, max_prefill_chunk_tokens=8, prefill_decode_policy="protect_ttft"))
    try:
        adapter._runner.prepare()
        adapter._runner._device_runner.max_tokens = 8  # Also the distance between stored positions.
        vision = generator._ensure_vision_runner()
        encode = vision.encode
        vision.encode = lambda patches, **options: (encoded.append(patches), encode(patches, **options))[1]
        text = PreparedPromptInput("t", generator.tokenizer.encode("No picture here, only some words."))
        together = [prompt(first, images[0]), text, prompt(first, images[1])]
        outputs = adapter.generate_detailed(request(*together))
        assert [out.generated_token_ids for out in outputs] == [alone(value) for value in together]
        assert outputs[0].prompt_tokens == len(together[0]) and len(encoded) == 2
        encoded.clear()
        # The first image lies in the reused prefix, so only the new one is encoded.
        turn = prompt(later, images[0], images[2])
        (output,) = adapter.generate_detailed(request(turn))
        assert output.telemetry.diagnostics["prefix_cache"]["reused_tokens"] >= turn.media.spans[0].end
        assert len(encoded) == 1 and output.generated_token_ids == alone(turn)
    finally:
        adapter.close()
        fresh.close()
        generator.close()


def test_generator_grammar_matches_resident_path(tmp_path: Path):
    from hipengine.generation.engine_loop import (
        EngineLoopConfig,
        SubmitPollTextGenerator,
    )
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    params = tiny_params(
        pattern="M-M*E", with_mtp=True, index_topk=8, vocab_size=1256
    )
    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=params
    )
    generator = NemochonkGenerator(
        model_path=path,
        weight_index=load_weight_index(path),
        model_plugin=NEMOCHONK,
        backend="hip_gfx1151",
        context_length=128,
    )
    try:
        request = GenerationRequest(
            prompts=((5, 6, 7),),
            max_tokens=4,
            temperature=0.0,
            top_p=1.0,
            ignore_eos=False,
            grammar={"format": "choice", "value": ["x"]},
        )
        direct = generator.generate_detailed(request)[0]
        assert direct.text == "x"
        assert direct.generated_token_ids[0] == generator.tokenizer.encode("x")[0]

        adapter = SubmitPollTextGenerator(
            generator,
            capacity=1,
            config=EngineLoopConfig(
                max_active_requests=1,
                max_prefill_chunk_tokens=8,
                prefill_decode_policy="protect_ttft",
            ),
        )
        try:
            resident = adapter.generate_detailed(request)[0]
            assert resident.generated_token_ids == direct.generated_token_ids
            assert resident.text == direct.text
            assert resident.finish_details.sampler_mode == "greedy"
        finally:
            adapter.close()
    finally:
        generator.close()


@pytest.mark.parametrize("fp8", [False, True])
def test_kv_pool_bytes_match_the_allocated_layers(tmp_path: Path, fp8: bool):
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner

    spec, _host, weights, runner = _build_runner(tmp_path, "M-M*E*", index_topk=8)
    sized = None
    try:
        sized = NemochonkDeviceRunner(
            spec, weights, context_length=64, state_slots=4, fp8_kv_cache=fp8, fp8_indexer=fp8
        )
        per_token = sized._kv_bytes_per_token()
        store = sized.kv_store
        assert store.pool_pages == 4 * store.max_pages_per_slot
        sizes, tokens = dict(sized.allocator._allocations), store.pool_pages * store.page_size
        pointers = [
            getattr(layer, name)
            for layer in store.layers.values()
            for name in ("k_cache", "v_cache", "k_scales", "v_scales", "idx_cache", "idx_scales")
        ]
        assert sum(sizes[ptr] for ptr in pointers if ptr) == tokens * per_token
        sized.close()
        for room, pages in ((96, 6), (1, 4), (10_000, 16)):  # tokens of room; one full context is the least
            sized = NemochonkDeviceRunner(
                spec, weights, context_length=64, state_slots=4, fp8_kv_cache=fp8, fp8_indexer=fp8,
                kv_pool_bytes=room * per_token,
            )
            assert sized.kv_store.pool_pages == pages
            sized.close()
        sized = None
    finally:
        if sized is not None:
            sized.close()
        runner.close()
        weights.free()


@pytest.mark.parametrize("prefix_cache", ["off", "radix"])
def test_requests_share_a_kv_pool_smaller_than_their_contexts(tmp_path: Path, monkeypatch, prefix_cache: str):
    from hipengine.generation import nemochonk
    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", index_topk=8)
    )

    def request(index: int) -> GenerationRequest:
        prompt = tuple((offset * 7 + index * 31) % 200 + 1 for offset in range(150 + 90 * index))
        return GenerationRequest(prompts=(prompt,), max_tokens=12, temperature=0.0, top_p=1.0, ignore_eos=True)

    def generate(together: bool):
        generator = nemochonk.NemochonkGenerator(
            model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
            backend="hip_gfx1151", context_length=1024,
        )
        adapter = SubmitPollTextGenerator(
            generator, capacity=8, config=EngineLoopConfig(max_active_requests=8, prefix_cache=prefix_cache)
        )
        try:
            if not together:
                return [adapter.generate_detailed(request(i))[0].generated_token_ids for i in range(6)], 0
            pending = [adapter.submit_detailed(request(i)) for i in range(6)]
            most = ticks = 0
            device = adapter._runner._device_runner
            assert device.kv_store.pool_pages == 64  # one context of 1024 tokens; the six requests need 2,418
            while not all(adapter.generation_complete(submission) for submission in pending):
                adapter.poll(max_ticks=1)
                most = max(most, sum(row.slot is not None for row in adapter._runner._rows.values()))
                ticks += 1
                assert ticks < 2000, "requests stalled"
            generator._reuse.clear()
            assert device.kv_store.used_pages == 0
            return [adapter.take_result(submission)[0].generated_token_ids for submission in pending], most
        finally:
            adapter.close()
            generator.close()

    expected, _ = generate(together=False)
    monkeypatch.setattr(nemochonk, "_KV_POOL_BYTES", 1)
    actual, most = generate(together=True)
    assert actual == expected
    assert 2 <= most < 6


@pytest.mark.parametrize("capacity", [3, 4])
@pytest.mark.parametrize("survivor", [0, 3])
def test_nemochonk_automatic_drafts_follow_occupied_slots(tmp_path: Path, capacity, survivor, hip_test_target_arch):
    """The oldest and newest row can both resume. A queued fourth row does not count."""
    from dataclasses import replace

    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _, _ = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8))
    gen = NemochonkGenerator(model_path=path, weight_index=load_weight_index(path),
                             model_plugin=NEMOCHONK, backend=f"hip_{hip_test_target_arch}", context_length=128)
    adapter = SubmitPollTextGenerator(gen, capacity=capacity, config=EngineLoopConfig(
        max_active_requests=capacity, max_prefill_chunk_tokens=5, prefill_decode_policy="protect_ttft"))
    requests = [GenerationRequest(prompts=(tuple(range(i, i + 12)),), max_tokens=41 if j == survivor else 14,
                                  temperature=0.0, top_p=1.0, ignore_eos=True) for j, i in enumerate((5, 20, 40, 60))]
    try:
        expected = [adapter.generate_detailed(request)[0] for request in requests]
        for cancel in (False, True):  # Reuse the slots and cancel a peer while paused.
            submissions = [adapter.submit_speculative_detailed(replace(request, speculative_mtp_automatic=True))
                           for request in requests]
            runner = adapter._runner
            row = runner._rows[submissions[survivor].request_ids[0]]
            paused = resumed = cancelled = False
            for _ in range(500):
                adapter.poll(max_ticks=1)
                width = sum(other.slot is not None for other in runner._rows.values())
                if width == 4 and row.generated_ids and not row.speculative:
                    paused = True
                    before = row.mtp_stats.get("drafts_drafted", 0)
                    if cancel and not cancelled and len(row.generated_ids) >= 4:
                        assert adapter.cancel_submission(submissions[1]) == (True,)
                        cancelled = True
                if paused and width <= 3 and row.speculative and row.mtp_stats["drafts_drafted"] > before:
                    resumed = True
                if all(adapter.generation_complete(s) for s in submissions):
                    break
            actual = [adapter.take_result(s)[0] for s in submissions]
            for j, output in enumerate(actual):
                if cancelled and j == 1:
                    assert output.finish_details.reason == "cancelled"
                else:
                    assert output.generated_token_ids == expected[j].generated_token_ids
            stats = actual[survivor].telemetry.diagnostics["specdec2_mtp2"]
            if capacity == 4:
                assert paused and resumed and cancelled == cancel
                assert 0 < stats["mtp_output_tokens"] < 40
            else:
                assert not paused and stats["mtp_output_tokens"] == 40
                assert all(o.telemetry.diagnostics["specdec2_mtp2"]["cycles"] for o in actual)
            assert stats["mtp_output_tokens"] <= (
                stats["accepted_draft_tokens"] + stats["cycles"] - stats["selected_depth_histogram"].get("0", 0))
            assert not runner._rows and sorted(runner._free_slots) == list(range(capacity))
            assert runner._mtp_runner.kv_store.used_pages == 0
    finally:
        adapter.close()
        gen.close()


@pytest.mark.parametrize("policy", ["protect_decode", "protect_ttft"])
def test_a_request_that_did_not_ask_for_drafts_gets_them_only_while_few_run(tmp_path: Path, policy):
    from dataclasses import replace

    from hipengine.generation.engine_loop import EngineLoopConfig, SubmitPollTextGenerator
    from hipengine.generation.nemochonk import NemochonkGenerator
    from hipengine.generation.registry import GenerationRequest
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.models.nemochonk import NEMOCHONK
    from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint

    path, _params, _weights = write_tiny_nemochonk_checkpoint(
        tmp_path / "model", params=tiny_params(pattern="M-M*E", with_mtp=True, index_topk=8))
    generator = NemochonkGenerator(
        model_path=path, weight_index=load_weight_index(path), model_plugin=NEMOCHONK,
        backend="hip_gfx1151", context_length=128)
    first, second, third, last = (
        GenerationRequest(prompts=(prompt,), max_tokens=24, temperature=0.0, top_p=1.0, ignore_eos=True)
        for prompt in (tuple(range(5, 17)), tuple(range(20, 32)), tuple(range(40, 52)), tuple(range(60, 72))))
    unasked = lambda request, **fields: replace(request, speculative_mtp_automatic=True, **fields)
    drafts = lambda output: (output.telemetry.diagnostics or {}).get("specdec2_mtp2")
    adapter = None
    try:
        adapter = SubmitPollTextGenerator(
            generator, capacity=4, config=EngineLoopConfig(
                max_active_requests=4, max_prefill_chunk_tokens=16, prefill_decode_policy=policy))

        def finish(submission):
            for _ in range(400):
                if adapter.generation_complete(submission):
                    return adapter.take_result(submission)[0]
                adapter.poll(max_ticks=1)
            raise AssertionError("the request stalled")

        plain = [adapter.generate_detailed(request)[0].generated_token_ids for request in (first, second, third, last)]
        alone = finish(adapter.submit_speculative_detailed(unasked(first)))
        assert alone.generated_token_ids == plain[0]
        assert drafts(alone)["cycles"] >= 1 and drafts(alone)["first_fallback_position"] is None
        for asks in (False, True):
            group = [adapter.submit_speculative_detailed(unasked(request)) for request in (first, second, third)]
            for _ in range(5):
                adapter.poll(max_ticks=1)
            group.append(adapter.submit_speculative_detailed(last if asks else unasked(last)))
            rows = adapter._runner._rows
            late = rows[group[-1].request_ids[0]]
            for _ in range(40):
                adapter.poll(max_ticks=1)
                if len(late.generated_ids) >= 3:
                    break
            assert len(late.generated_ids) >= 3
            if policy == "protect_ttft":
                assert len(rows) == 4
                assert bool(late.mtp_stats["drafts_drafted"]) == asks
            else:  # Prefill waited for the earlier requests to end.
                assert len(rows) == 1 and late.mtp_stats["drafts_drafted"] > 0
            outputs = [finish(submission) for submission in group]
            assert [output.generated_token_ids for output in outputs] == plain
            for output in outputs[:3]:  # They drafted until the last came.
                assert (drafts(output)["first_fallback_position"] or 0) > 1
            # A late automatic request can draft only its tail after a peer finishes.
            assert drafts(outputs[3])["first_fallback_position"] is None
            delivered = drafts(outputs[3])["mtp_output_tokens"]
            if asks or policy == "protect_decode":
                assert delivered == len(plain[3]) - 1
            else:
                assert 0 < delivered <= len(plain[3]) - 3
        # Drafting cannot serve this one, and nobody asked for it.
        scored = finish(adapter.submit_speculative_detailed(unasked(first, logprobs=True)))
        assert scored.generated_token_ids == plain[0] and scored.token_logprobs and not drafts(scored)
    finally:
        if adapter is not None:
            adapter.close()
        generator.close()
