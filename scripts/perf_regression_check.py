#!/usr/bin/env python3
"""Quick per-GPU performance regression check.

Runs compact, representative operator microbenchmarks and an optional short
serving-load check, keeps the best of two measurements per group, and compares
the result with a stored per-GPU baseline.  A metric that exceeds tolerance is
re-measured once (best of two again); only a metric that is still over
tolerance is reported as a regression and exits non-zero.

Baselines live in ``benchmarks/perf-baselines/<gpu-slug>.json`` and are keyed
by GPU architecture plus device name; serving metrics also carry the model and
quantization in their key.  A saved baseline records the active ``hipcc`` and
compiler versions; a check refuses to compare against a baseline recorded under
a different toolchain.  Refresh a baseline after an accepted win or a toolchain
upgrade with ``--save``.  Metrics whose model files are absent are skipped, not
failed.

Usage::

    python3 scripts/perf_regression_check.py --save
    python3 scripts/perf_regression_check.py
    python3 scripts/perf_regression_check.py --only linear.q8_0.decode
    python3 scripts/perf_regression_check.py \\
        --model /path/to/Qwen3.5-0.8B-Q4_K_M.gguf --json /tmp/perf-check.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hipengine.benchmark.perf_baseline import (  # noqa: E402
    E2E_TOLERANCE,
    KERNEL_TOLERANCE,
    PerfBaselineError,
    default_baseline_path,
    gpu_identity,
    load_baseline,
    metric_sample,
    run_regression_check,
    save_baseline,
    select_best,
    slugify,
    toolchain_mismatch,
)

KERNEL_GROUP_NAMES = (
    "linear.q8_0.decode",
    "linear.q8_0.prefill",
    "linear.q4_k.decode",
    "attention.full_decode",
    "gdn",
)


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(values, dtype=np.float32)
    u32 = f32.view(np.uint32).copy()
    lsb = (u32 >> 16) & 1
    return ((u32 + 0x7FFF + lsb) >> 16).astype(np.uint16)


def _bench_us(
    fn: Callable[[], None],
    runtime: Any,
    *,
    warmup: int,
    iters: int,
    warmup_ms: float = 50.0,
    sample_ms: float = 25.0,
) -> float:
    if warmup < 0 or iters < 1:
        raise ValueError("warmup must be non-negative and iters positive")
    for _ in range(warmup):
        fn()
    runtime.device_synchronize()
    # Short warmup loops leave the GPU at an idle clock on a fresh process and
    # make the first timed batch read 15-30% slow.  Keep the device busy for a
    # fixed wall interval before timing so clock ramp is outside the sample.
    warmup_started = time.perf_counter()
    batch = max(1, min(64, iters))
    while (time.perf_counter() - warmup_started) * 1000.0 < warmup_ms:
        for _ in range(batch):
            fn()
        runtime.device_synchronize()
    # Average over at least sample_ms of device work.  A single 15 us kernel
    # call is dominated by launch/scheduling jitter and makes best-of-two
    # still swing more than the tolerance.
    started = time.perf_counter()
    calls = 0
    while calls == 0 or (time.perf_counter() - started) * 1000.0 < sample_ms:
        for _ in range(iters):
            fn()
        runtime.device_synchronize()
        calls += iters
    elapsed = time.perf_counter() - started
    return elapsed / calls * 1e6


def _warm_memory_clock(
    runtime: Any, *, duration_ms: float = 200.0, size_bytes: int = 64 << 20
) -> None:
    """Raise the device memory clock out of its idle DPM state before timing.

    Short kernels such as rows-1 Q8 decode are memory-bound, and on gfx1100 a
    cold process can sit at the lower memory DPM level for the whole run.  A
    brief device-to-device copy loop pins the memory clock high so the saved
    baseline and a later check measure the same state.
    """

    from hipengine.core.hip import HipMemcpyKind
    from hipengine.core.memory import free, malloc

    first = second = None
    try:
        first = malloc(size_bytes, runtime=runtime)
        second = malloc(size_bytes, runtime=runtime)
        started = time.perf_counter()
        while (time.perf_counter() - started) * 1000.0 < duration_ms:
            runtime.memcpy(second.ptr, first.ptr, size_bytes, HipMemcpyKind.DEVICE_TO_DEVICE)
            runtime.device_synchronize()
    finally:
        if first is not None:
            free(first, runtime=runtime)
        if second is not None:
            free(second, runtime=runtime)


def _upload(array: np.ndarray, runtime: Any) -> tuple[Any, np.ndarray]:
    from hipengine.core.memory import copy_host_to_device, host_array_ptr, malloc

    host = np.ascontiguousarray(array)
    buffer = malloc(host.nbytes, runtime=runtime)
    copy_host_to_device(buffer, host_array_ptr(host), runtime=runtime)
    return buffer, host


def _allocate(nbytes: int, runtime: Any) -> Any:
    from hipengine.core.memory import malloc

    return malloc(int(nbytes), runtime=runtime)


def _linear_q8_decode_runner(runtime: Any, iters_scale: float) -> tuple[Callable[[], dict[str, Any]], Callable[[], None]]:
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_gemv import (
        build_gguf_q8_0_t16_gemv,
        gguf_q8_0_t16_gemv_decode_bf16_bf16_out,
    )
    from hipengine.quant.gguf_t16 import repack_gguf_q8_0_tile16
    from tests._gguf_synthetic_weights import make_q8_0_weight

    in_features = out_features = 2048
    max_rows = 8
    library = build_gguf_q8_0_t16_gemv(load=True)
    tiles = repack_gguf_q8_0_tile16(make_q8_0_weight(out_features, in_features)).tiles
    rng = np.random.default_rng(20261221)
    x_bits = _bf16_bits(rng.standard_normal((max_rows, in_features)) * 0.1)
    x_buf, _x_host = _upload(x_bits, runtime)
    tiles_buf, _tiles_host = _upload(tiles, runtime)
    out_buf = _allocate(max_rows * out_features * 2, runtime)
    group = "linear.q8_0.decode"
    rows_list = (1, 2, 4, 8)

    def run() -> dict[str, Any]:
        samples: dict[str, Any] = {}
        for rows in rows_list:
            def launch(rows: int = rows) -> None:
                gguf_q8_0_t16_gemv_decode_bf16_bf16_out(
                    x_buf.ptr,
                    tiles_buf.ptr,
                    out_buf.ptr,
                    rows,
                    in_features,
                    out_features,
                    library=library,
                    runtime=runtime,
                )

            iters = max(5, int(round(40 * iters_scale)))
            us = _bench_us(launch, runtime, warmup=4, iters=iters)
            key = f"{group}.rows{rows}.{in_features}x{out_features}.us"
            samples[key] = metric_sample(
                key=key,
                group=group,
                value=us,
                unit="us",
                kind="kernel",
                metadata={"rows": rows, "in_features": in_features, "out_features": out_features,
                          "kernel": "q8_0_t16_gemv_decode"},
            )
        return samples

    def cleanup() -> None:
        for buffer in (x_buf, tiles_buf, out_buf):
            free(buffer, runtime=runtime)

    return run, cleanup


def _linear_q8_prefill_runner(runtime: Any, iters_scale: float) -> tuple[Callable[[], dict[str, Any]], Callable[[], None]]:
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_t16_prefill as prefill
    from hipengine.quant.gguf_t16 import repack_gguf_q8_0_tile16
    from tests._gguf_synthetic_weights import make_q8_0_weight

    in_features = out_features = 2048
    max_rows = 2048
    library = prefill.build_gguf_q8_0_t16_prefill(load=True)
    launch_fn = prefill.gguf_q8_0_t16_wmma_prefill_bf16_bf16_out
    tiles = repack_gguf_q8_0_tile16(make_q8_0_weight(out_features, in_features)).tiles
    rng = np.random.default_rng(20261222)
    x_bits = _bf16_bits(rng.standard_normal((max_rows, in_features)) * 0.1)
    x_buf, _x_host = _upload(x_bits, runtime)
    tiles_buf, _tiles_host = _upload(tiles, runtime)
    out_buf = _allocate(max_rows * out_features * 2, runtime)
    group = "linear.q8_0.prefill"
    rows_list = (16, 64, 512, 2048)
    base_iters = {16: 20, 64: 10, 512: 5, 2048: 2}

    def run() -> dict[str, Any]:
        samples: dict[str, Any] = {}
        for rows in rows_list:
            def launch(rows: int = rows) -> None:
                launch_fn(
                    x_buf.ptr,
                    tiles_buf.ptr,
                    out_buf.ptr,
                    rows,
                    in_features,
                    out_features,
                    library=library,
                    runtime=runtime,
                )

            iters = max(1, int(round(base_iters[rows] * iters_scale)))
            us = _bench_us(launch, runtime, warmup=2, iters=iters)
            key = f"{group}.rows{rows}.{in_features}x{out_features}.us"
            samples[key] = metric_sample(
                key=key,
                group=group,
                value=us,
                unit="us",
                kind="kernel",
                metadata={"rows": rows, "in_features": in_features, "out_features": out_features,
                          "kernel": "q8_0_t16_wmma_prefill"},
            )
        return samples

    def cleanup() -> None:
        for buffer in (x_buf, tiles_buf, out_buf):
            free(buffer, runtime=runtime)

    return run, cleanup


def _linear_q4_k_decode_runner(runtime: Any, iters_scale: float) -> tuple[Callable[[], dict[str, Any]], Callable[[], None]]:
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
        build_gguf_q4_k_gemv,
        gguf_q4_k_gemv_bf16_bf16_out,
    )
    from tests._gguf_synthetic_weights import make_q4_k_weight

    in_features = out_features = 2048
    max_rows = 16
    library = build_gguf_q4_k_gemv(load=True)
    raw = make_q4_k_weight(out_features, in_features)
    rng = np.random.default_rng(20261223)
    x_bits = _bf16_bits(rng.standard_normal((max_rows, in_features)) * 0.1)
    x_buf, _x_host = _upload(x_bits, runtime)
    w_buf, _w_host = _upload(raw, runtime)
    out_buf = _allocate(max_rows * out_features * 2, runtime)
    group = "linear.q4_k.decode"
    rows_list = (1, 4, 16)

    def run() -> dict[str, Any]:
        samples: dict[str, Any] = {}
        for rows in rows_list:
            def launch(rows: int = rows) -> None:
                gguf_q4_k_gemv_bf16_bf16_out(
                    x_buf.ptr,
                    w_buf.ptr,
                    out_buf.ptr,
                    rows,
                    in_features,
                    out_features,
                    library=library,
                    runtime=runtime,
                )

            iters = max(5, int(round(30 * iters_scale)))
            us = _bench_us(launch, runtime, warmup=4, iters=iters)
            key = f"{group}.rows{rows}.{in_features}x{out_features}.us"
            samples[key] = metric_sample(
                key=key,
                group=group,
                value=us,
                unit="us",
                kind="kernel",
                metadata={"rows": rows, "in_features": in_features, "out_features": out_features,
                          "kernel": "q4_k_gemv_decode"},
            )
        return samples

    def cleanup() -> None:
        for buffer in (x_buf, w_buf, out_buf):
            free(buffer, runtime=runtime)

    return run, cleanup


def _attention_runner(runtime: Any, iters_scale: float) -> tuple[Callable[[], dict[str, Any]], Callable[[], None]]:
    from hipengine.core.device import Device
    from hipengine.core.memory import free
    from hipengine.core.tensor import Tensor
    from hipengine.kernels.hip_gfx1100.attention.paged_attn_decode import (
        build_qwen35_paged_attn_decode,
        qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_spans,
    )
    from hipengine.kvcache import KVLiveSpans

    nqh, nkv, hd, bs = 24, 2, 256, 256
    context = 2048
    blen = (context + bs - 1) // bs
    scale = hd ** -0.5
    library = build_qwen35_paged_attn_decode(load=True)
    rng = np.random.default_rng(20261224)
    k_bits = _bf16_bits(rng.standard_normal((blen * bs, nkv, hd)) * 0.3)
    v_bits = _bf16_bits(rng.standard_normal((blen * bs, nkv, hd)) * 0.3)
    k_buf, _k_host = _upload(k_bits, runtime)
    v_buf, _v_host = _upload(v_bits, runtime)
    group = "attention.full_decode"
    rows_list = (1, 64)
    buffers: list[Any] = [k_buf, v_buf]

    def run() -> dict[str, Any]:
        samples: dict[str, Any] = {}
        for rows in rows_list:
            q_bits = rng.standard_normal((rows, nqh, hd)).astype(np.float32) * 0.3
            q_buf, _q_host = _upload(q_bits, runtime)
            live = np.full(rows, context, dtype=np.int64)
            bt = np.tile(np.arange(blen, dtype=np.int32), rows)
            live_buf, _live_host = _upload(live, runtime)
            bt_buf, _bt_host = _upload(bt, runtime)
            out_buf = _allocate(rows * nqh * hd * 4, runtime)
            buffers.extend((q_buf, live_buf, bt_buf, out_buf))
            spans = KVLiveSpans.paged_uniform(
                block_table=Tensor.from_handle(
                    bt_buf.ptr, (rows * blen,), "int32", Device("hip", 0)
                ),
                live_counts=Tensor.from_handle(
                    live_buf.ptr, (rows,), "int64", Device("hip", 0)
                ),
                max_live_count=context,
                storage_dtype="bf16",
            )

            def launch(
                rows: int = rows,
                q_buf: Any = q_buf,
                out_buf: Any = out_buf,
                spans: KVLiveSpans = spans,
            ) -> None:
                qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_spans(
                    q_buf.ptr,
                    k_buf.ptr,
                    v_buf.ptr,
                    out_buf.ptr,
                    spans,
                    rows,
                    context,
                    bs,
                    nqh,
                    nkv,
                    hd,
                    scale,
                    library=library,
                    runtime=runtime,
                )

            iters = max(2, int(round((30 if rows == 1 else 12) * iters_scale)))
            us = _bench_us(launch, runtime, warmup=3, iters=iters)
            key = f"{group}.rows{rows}.ctx{context}.us"
            samples[key] = metric_sample(
                key=key,
                group=group,
                value=us,
                unit="us",
                kind="kernel",
                metadata={"rows": rows, "context": context, "block_size": bs,
                          "num_q_heads": nqh, "num_kv_heads": nkv, "head_dim": hd},
            )
        return samples

    def cleanup() -> None:
        for buffer in buffers:
            free(buffer, runtime=runtime)

    return run, cleanup


def _gdn_runner(runtime: Any, iters_scale: float) -> tuple[Callable[[], dict[str, Any]], Callable[[], None]]:
    from hipengine.core.memory import free
    from hipengine.kernels.hip_gfx1100.linear_attn.gdn import (
        build_qwen35_linear_attn_gdn,
        qwen35_gdn_prefill_recurrent_f32,
        qwen35_gdn_prefill_rmsnorm_gate_bf16,
    )

    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(20261225)
    group = "gdn"
    buffers: list[Any] = []

    gate_tokens, gate_heads, gate_dim = 64, 32, 128
    gate_recurrent = rng.normal(0.0, 0.7, size=(gate_tokens, gate_heads, gate_dim)).astype(np.float32)
    gate_bits = _bf16_bits(rng.normal(0.0, 1.2, size=(gate_tokens, gate_heads, gate_dim)).astype(np.float32))
    gate_norm = rng.normal(1.0, 0.1, size=(gate_dim,)).astype(np.float32)
    gate_out = _allocate(gate_tokens * gate_heads * gate_dim * 2, runtime)
    gate_recurrent_buf, _ = _upload(gate_recurrent, runtime)
    gate_bits_buf, _ = _upload(gate_bits, runtime)
    gate_norm_buf, _ = _upload(gate_norm, runtime)
    buffers.extend((gate_recurrent_buf, gate_bits_buf, gate_norm_buf, gate_out))

    rec_tokens, rec_heads, rec_kdim, rec_vdim = 16, 8, 128, 128
    q = rng.normal(0.0, 0.2, size=(rec_tokens, rec_heads, rec_kdim)).astype(np.float32)
    k = rng.normal(0.0, 0.2, size=(rec_tokens, rec_heads, rec_kdim)).astype(np.float32)
    v = rng.normal(0.0, 0.2, size=(rec_tokens, rec_heads, rec_vdim)).astype(np.float32)
    beta = np.full((rec_tokens, rec_heads), 0.1, dtype=np.float32)
    decay = np.full((rec_tokens, rec_heads), 0.9, dtype=np.float32)
    state = rng.normal(0.0, 0.05, size=(rec_heads, rec_kdim, rec_vdim)).astype(np.float32)
    rec_out = _allocate(rec_tokens * rec_heads * rec_vdim * 4, runtime)
    rec_buffers: list[Any] = []
    rec_hosts: list[np.ndarray] = []
    for array in (q, k, v, beta, decay, state):
        buffer, host = _upload(array, runtime)
        rec_buffers.append(buffer)
        rec_hosts.append(host)
    buffers.extend(rec_buffers)
    buffers.append(rec_out)
    q_buf, k_buf, v_buf, beta_buf, decay_buf, state_buf = rec_buffers

    def run() -> dict[str, Any]:
        samples: dict[str, Any] = {}
        gate_iters = max(5, int(round(50 * iters_scale)))
        gate_us = _bench_us(
            lambda: qwen35_gdn_prefill_rmsnorm_gate_bf16(
                gate_recurrent_buf.ptr,
                gate_bits_buf.ptr,
                gate_norm_buf.ptr,
                gate_out.ptr,
                1e-6,
                gate_tokens,
                gate_heads,
                gate_dim,
                library=library,
                runtime=runtime,
            ),
            runtime,
            warmup=4,
            iters=gate_iters,
        )
        key = f"{group}.rmsnorm_gate_bf16.us"
        samples[key] = metric_sample(
            key=key,
            group=group,
            value=gate_us,
            unit="us",
            kind="kernel",
            metadata={"tokens": gate_tokens, "num_v_heads": gate_heads,
                      "head_dim": gate_dim, "kernel": "qwen35_gdn_prefill_rmsnorm_gate_bf16"},
        )
        rec_iters = max(5, int(round(20 * iters_scale)))
        rec_us = _bench_us(
            lambda: qwen35_gdn_prefill_recurrent_f32(
                q_buf.ptr,
                k_buf.ptr,
                v_buf.ptr,
                beta_buf.ptr,
                decay_buf.ptr,
                state_buf.ptr,
                rec_out.ptr,
                rec_tokens,
                rec_heads,
                rec_kdim,
                rec_vdim,
                library=library,
                runtime=runtime,
            ),
            runtime,
            warmup=3,
            iters=rec_iters,
        )
        key = f"{group}.recurrent_prefill_f32.us"
        samples[key] = metric_sample(
            key=key,
            group=group,
            value=rec_us,
            unit="us",
            kind="kernel",
            metadata={"tokens": rec_tokens, "num_v_heads": rec_heads,
                      "head_k_dim": rec_kdim, "head_v_dim": rec_vdim,
                      "kernel": "qwen35_gdn_prefill_recurrent_f32"},
        )
        return samples

    def cleanup() -> None:
        for buffer in buffers:
            free(buffer, runtime=runtime)

    return run, cleanup


def _load_runner(
    model: str | Path,
    *,
    backend: str,
    quant: str,
    tokens: int,
    concurrencies: Sequence[int],
) -> tuple[Callable[[], dict[str, Any]], Callable[[], None]]:
    from hipengine import LLM, SamplingParams

    model_path = Path(model)
    if not model_path.exists():
        raise PerfBaselineError(f"model path does not exist: {model_path}")
    model_slug = slugify(model_path.stem if model_path.is_file() else model_path.name)
    llm = LLM(str(model_path), backend=backend, quant=quant, max_sequence_length=2048,
              prefix_cache="off")
    state: dict[str, Any] = {"resolved_quant": quant}
    prompt = "The capital of France is"
    group_prefix = f"load.{model_slug}"

    def run() -> dict[str, Any]:
        samples: dict[str, Any] = {}
        for concurrency in concurrencies:
            prompts = [prompt] * int(concurrency)
            params = SamplingParams(max_tokens=int(tokens), temperature=0.0, ignore_eos=True)
            llm.generate(prompts, params)
            started = time.perf_counter()
            outputs = llm.generate(prompts, params)
            elapsed = time.perf_counter() - started
            if len(outputs) != len(prompts):
                raise PerfBaselineError(
                    f"serving load expected {len(prompts)} outputs, got {len(outputs)}"
                )
            resolved_quant = str(getattr(llm, "_resolved_quant", None) or quant or "auto")
            state["resolved_quant"] = resolved_quant
            tok_s = (int(concurrency) * int(tokens)) / max(elapsed, 1e-9)
            group = f"{group_prefix}.{resolved_quant}"
            key = f"{group}.c{int(concurrency)}.tok_s"
            samples[key] = metric_sample(
                key=key,
                group=group,
                value=tok_s,
                unit="tok_s",
                higher_is_better=True,
                kind="e2e",
                metadata={"model": model_path.name, "model_slug": model_slug,
                          "quant": resolved_quant, "concurrency": int(concurrency),
                          "tokens": int(tokens)},
            )
        return samples

    def cleanup() -> None:
        llm.close()

    return run, cleanup


def _detect_gpu(args: argparse.Namespace) -> dict[str, Any]:
    arch = str(args.gpu_arch or os.environ.get("HIPENGINE_HIP_ARCH") or "").strip()
    if not arch:
        try:
            from hipengine.kernels.backends import detect_hip_hardware_target_arches

            arches = detect_hip_hardware_target_arches()
        except Exception:
            arches = ()
        if arches:
            arch = str(arches[0])
    device_name = str(args.device_name or "").strip()
    if not device_name:
        try:
            from hipengine.benchmark.provenance import detect_device_name

            device_name = str(detect_device_name() or "")
        except Exception:
            device_name = ""
    if not arch:
        raise PerfBaselineError(
            "could not detect HIP architecture; pass --gpu-arch or set HIPENGINE_HIP_ARCH"
        )
    return gpu_identity(arch, device_name)


def _check_gpu_idle(args: argparse.Namespace) -> None:
    if args.skip_idle_check:
        return
    try:
        from hipengine.util.amdgpu_vram import list_amdgpu_cards, read_memory_used
    except Exception:
        return
    try:
        cards = list_amdgpu_cards()
    except Exception:
        return
    if args.pci_id:
        cards = [card for card in cards if card.pci_id == args.pci_id]
    if args.card_name:
        cards = [card for card in cards if card.card_name == args.card_name]
    if not cards:
        print("WARNING: no matching amdgpu sysfs card found; skipping GPU idle check", flush=True)
        return
    limit_bytes = int(args.idle_limit_mib) * (1 << 20)
    for card in cards:
        used = 0
        for domain in ("vram", "gtt"):
            path = card.memory_used_path(domain)
            if path.exists():
                try:
                    used = max(used, read_memory_used(card, domain=domain))
                except (OSError, ValueError):
                    continue
        if used > limit_bytes:
            raise PerfBaselineError(
                f"GPU {card.card_name} ({card.pci_id}) is not idle: "
                f"{used / (1 << 20):.1f} MiB exceeds {args.idle_limit_mib} MiB; "
                "stop the other GPU workload or pass --skip-idle-check"
            )


def _selected_groups(runners: Mapping[str, Callable[[], dict[str, Any]]], only: str) -> list[str]:
    if not only.strip():
        return sorted(runners)
    prefixes = [part.strip() for part in only.split(",") if part.strip()]
    selected = [
        name for name in sorted(runners)
        if any(name == prefix or name.startswith(prefix) for prefix in prefixes)
    ]
    if not selected:
        raise PerfBaselineError(
            f"--only {only!r} matched no groups; available: {', '.join(sorted(runners))}"
        )
    return selected


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=_REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _toolchain() -> dict[str, str] | None:
    """Identify the active HIP compiler so timings are not compared across SDKs."""

    try:
        result = subprocess.run(
            ["hipcc", "--version"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    toolchain = {"hipcc_version": lines[0]}
    for line in lines[1:]:
        if "clang version" in line:
            toolchain["compiler_version"] = line
            break
    return toolchain


def _check_toolchain(
    baseline_path: Path,
    baseline: Mapping[str, Any],
    current: Mapping[str, str] | None,
) -> None:
    recorded = baseline.get("toolchain")
    if recorded is None:
        return
    if current is None:
        raise PerfBaselineError(
            f"baseline {baseline_path} records a toolchain but `hipcc --version` "
            "could not be read; set PATH to the HIP compiler or refresh with --save"
        )
    mismatch = toolchain_mismatch(recorded, current)
    if mismatch:
        changes = ", ".join(
            f"{key}: {before!r} -> {after!r}"
            for key, (before, after) in mismatch.items()
        )
        raise PerfBaselineError(
            f"baseline {baseline_path} was measured with a different toolchain "
            f"({changes}); refresh it with --save under this toolchain"
        )


def _print_report(report: Mapping[str, Any]) -> None:
    for key in sorted(report["rows"]):
        row = report["rows"][key]
        baseline = row.get("baseline")
        current = row["current"]
        if baseline is None:
            print(f"{key}: NEW {current:.3f} {row['unit']}")
            continue
        delta = row.get("delta")
        delta_text = "n/a" if delta is None else f"{delta * 100.0:+.2f}%"
        marker = "REGRESSION" if row.get("confirmed") else (
            "transient" if row.get("status") == "transient" else (
                "unconfirmed (first pass passed)" if row.get("status") == "new_regression" else ""
            )
        )
        print(
            f"{key}: {baseline:.3f} -> {current:.3f} {row['unit']} "
            f"({delta_text}, tolerance {row['tolerance'] * 100.0:.1f}%) {marker}".rstrip()
        )
    for row in report.get("transient", ()):
        print(
            f"TRANSIENT {row['key']}: first {row['first_current']:.3f}, "
            f"re-measured {row['current']:.3f} (within tolerance)",
            flush=True,
        )
    for row in report.get("skipped_metrics", ()):
        print(f"SKIP {row['key']}: baseline {row['baseline']:.3f} {row['unit']} (not measured)")
    for row in report.get("regressions", ()):
        print(
            f"FAIL {row['key']}: {row['baseline']:.3f} -> {row['current']:.3f} "
            f"({row['delta'] * 100.0:+.2f}%, limit {row['tolerance'] * 100.0:.1f}%)",
            flush=True,
        )
    print("PASS" if report["passed"] else "FAILED")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--baseline", type=Path, default=None,
                        help="baseline JSON path (default: benchmarks/perf-baselines/<gpu-slug>.json)")
    parser.add_argument("--save", action="store_true",
                        help="merge current measurements into the baseline instead of comparing")
    parser.add_argument("--only", default="",
                        help="comma-separated group/prefix filter (default: all groups)")
    parser.add_argument("--model", action="append", default=[],
                        help="model path for the short serving-load group (repeatable)")
    parser.add_argument("--backend", default="auto", help="serving-load backend")
    parser.add_argument("--quant", default="auto", help="serving-load quantization")
    parser.add_argument("--load-tokens", type=int, default=8,
                        help="output tokens per serving-load request")
    parser.add_argument("--load-concurrency", default="1,4",
                        help="comma-separated serving-load concurrency levels")
    parser.add_argument("--kernel-tolerance", type=float, default=KERNEL_TOLERANCE)
    parser.add_argument("--e2e-tolerance", type=float, default=E2E_TOLERANCE)
    parser.add_argument("--iters-scale", type=float, default=1.0,
                        help="scale operator iteration counts (use <1 for smoke runs)")
    parser.add_argument("--gpu-arch", default="")
    parser.add_argument("--device-name", default="")
    parser.add_argument("--skip-idle-check", action="store_true")
    parser.add_argument("--idle-limit-mib", type=int, default=1024)
    parser.add_argument("--pci-id", default="")
    parser.add_argument("--card-name", default="")
    parser.add_argument("--json", type=Path, default=None, help="write the JSON report here")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.load_tokens < 1:
            raise PerfBaselineError("--load-tokens must be positive")
        concurrencies = tuple(int(part) for part in args.load_concurrency.split(",") if part.strip())
        if not concurrencies or any(value < 1 for value in concurrencies):
            raise PerfBaselineError("--load-concurrency must contain positive integers")
        if not (0.0 < args.iters_scale <= 100.0):
            raise PerfBaselineError("--iters-scale must be in (0, 100]")
        gpu = _detect_gpu(args)
        baseline_path = (
            args.baseline if args.baseline is not None else default_baseline_path(gpu)
        )
        _check_gpu_idle(args)
        toolchain = _toolchain()
        if not args.save and baseline_path.exists():
            _check_toolchain(baseline_path, load_baseline(baseline_path), toolchain)

        from hipengine.core.hip import get_hip_runtime

        runtime = get_hip_runtime()
        runners: dict[str, Callable[[], dict[str, Any]]] = {}
        cleanups: list[Callable[[], None]] = []
        try:
            model_entries: list[tuple[str, Path]] = []
            for model in args.model:
                model_path = Path(model)
                if not model_path.exists():
                    print(f"SKIP load group for absent model {model_path}", flush=True)
                    continue
                model_slug = slugify(model_path.stem if model_path.is_file() else model_path.name)
                model_entries.append((f"load.{model_slug}", model_path))
            available = list(KERNEL_GROUP_NAMES) + [name for name, _ in model_entries]
            selected = _selected_groups({name: (lambda: {}) for name in available}, args.only)
            selected_set = set(selected)
            factories = {
                "linear.q8_0.decode": _linear_q8_decode_runner,
                "linear.q8_0.prefill": _linear_q8_prefill_runner,
                "linear.q4_k.decode": _linear_q4_k_decode_runner,
                "attention.full_decode": _attention_runner,
                "gdn": _gdn_runner,
            }
            for name, factory in factories.items():
                if name not in selected_set:
                    continue
                run, cleanup = factory(runtime, args.iters_scale)
                runners[name] = run
                cleanups.append(cleanup)
            for name, model_path in model_entries:
                if name not in selected_set:
                    continue
                run, cleanup = _load_runner(
                    model_path,
                    backend=args.backend,
                    quant=args.quant,
                    tokens=args.load_tokens,
                    concurrencies=concurrencies,
                )
                runners[name] = run
                cleanups.append(cleanup)
            tolerances = {
                "kernel": float(args.kernel_tolerance),
                "e2e": float(args.e2e_tolerance),
            }
            if not all(np.isfinite(value) and value >= 0.0 for value in tolerances.values()):
                raise PerfBaselineError("tolerances must be non-negative and finite")

            def measure(groups: Sequence[str] | None) -> dict[str, Any]:
                _warm_memory_clock(runtime)
                chosen = selected if groups is None else list(groups)
                merged: dict[str, Any] = {}
                for group in chosen:
                    first = runners[group]()
                    second = runners[group]()
                    merged.update(select_best(first, second))
                return merged

            if args.save:
                samples = measure(None)
                baseline = save_baseline(
                    baseline_path,
                    gpu=gpu,
                    samples=samples,
                    commit=_git_commit(),
                    toolchain=toolchain,
                )
                report = {
                    "schema": "hipengine.perf_regression_save.v1",
                    "gpu": gpu,
                    "baseline_path": str(baseline_path),
                    "measured_groups": selected,
                    "toolchain": toolchain,
                    "metrics": {key: entry["value"] for key, entry in baseline["metrics"].items()},
                }
                if args.json is not None:
                    args.json.parent.mkdir(parents=True, exist_ok=True)
                    args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                print(f"wrote baseline {baseline_path} ({len(baseline['metrics'])} metrics)")
                return 0

            if not baseline_path.exists():
                raise PerfBaselineError(
                    f"no baseline at {baseline_path}; create it with "
                    f"`python3 scripts/perf_regression_check.py --save`"
                )
            baseline = load_baseline(baseline_path)
            if baseline["gpu"]["arch"] != gpu["arch"]:
                raise PerfBaselineError(
                    f"baseline {baseline_path} is for {baseline['gpu']['arch']!r}, "
                    f"this GPU is {gpu['arch']!r}"
                )
            report = run_regression_check(
                baseline["metrics"],
                measure,
                groups=selected,
                tolerances=tolerances,
            )
            report.update(
                {
                    "gpu": gpu,
                    "baseline_path": str(baseline_path),
                    "measured_groups": selected,
                    "tolerances": tolerances,
                    "toolchain": toolchain,
                    "host": platform.node(),
                    "command": [Path(sys.argv[0]).name, *(argv if argv is not None else sys.argv[1:])],
                }
            )
            _print_report(report)
            if args.json is not None:
                args.json.parent.mkdir(parents=True, exist_ok=True)
                args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return 0 if report["passed"] else 1
        finally:
            for cleanup in reversed(cleanups):
                try:
                    cleanup()
                except Exception:
                    pass
    except PerfBaselineError as exc:
        print(f"perf regression check error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
