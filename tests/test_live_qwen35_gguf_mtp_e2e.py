"""End-to-end GGUF NextN target verify/accept/commit gates."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr
from hipengine.generation.qwen35_gguf import Qwen35GGUFTokenizer
from hipengine.kernels.backends import load_backend_kernel_package, resolve_backend
from hipengine.kernels.hip_gfx1100.speculative.dflash_accept import dflash_accept_chain_i32
from hipengine.kernels.registry import KernelKey, register, resolve
from hipengine.kvcache import KVTransaction
from hipengine.loading.gguf import load_gguf_index
from hipengine.loading.qwen35_gguf_materialize import (
    LAYOUT_GGUF_Q6_K_T16_QMICRO_PLANAR,
)
import hipengine.runtime.gguf_linear as gguf_linear_module
from hipengine.runtime.qwen35_gguf_mtp import (
    Qwen35GGUFMTPDecodeSession,
    Qwen35GGUFTransactionalVerifier,
)
from hipengine.runtime.qwen35_gguf_nextn import (
    Qwen35GGUFNextNDraftProvider,
    borrow_qwen35_gguf_nextn_fallback_weights,
)
from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
from hipengine.speculative import (
    DraftBatch,
    TargetCommitPlan,
    TargetVerifyBatch,
)

_MODEL = Path("/models/gguf/Qwen3.6-35B-A3B-UD-Q3_K_M.gguf")
_DENSE_MODEL = Path(os.environ.get(
    "HIPENGINE_TEST_DENSE_GGUF_MODEL", "/models/gguf/Qwen3.8-27B-UD-Q4_K_M.gguf",
))


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


def _require_free_vram(gib: float) -> None:
    from hipengine.core.hip import get_hip_runtime

    free_bytes, _ = get_hip_runtime().mem_get_info()
    required = int(gib * 1024**3)
    if free_bytes < required:
        pytest.skip(
            f"GGUF MTP gate needs {gib:.1f} GiB free VRAM; "
            f"only {free_bytes / 1024**3:.2f} GiB available"
        )


def _target_batch(root: int, position: int, candidates: tuple[int, ...]) -> TargetVerifyBatch:
    request_id = 17
    draft = DraftBatch(
        request_ids=(request_id,),
        candidate_tokens=candidates,
        parent_positions=tuple(position + depth for depth in range(len(candidates))),
        draft_depths=tuple(range(1, len(candidates) + 1)),
        row_to_request=(request_id,) * len(candidates),
        mode="verify_chain",
    )
    return TargetVerifyBatch.from_draft(
        draft,
        root_tokens=(root,),
        root_positions=(position,),
    )


def _wrong_token(token: int, vocab_size: int) -> int:
    return (int(token) + 1) % int(vocab_size)


def _copy_buffer(buffer: DeviceBuffer, *, nbytes: int | None = None) -> np.ndarray:
    count = int(buffer.nbytes if nbytes is None else nbytes)
    out = np.empty((count,), dtype=np.uint8)
    copy_device_to_host(host_array_ptr(out), DeviceBuffer(buffer.ptr, count), count)
    return out


def _assert_committed_state_matches(
    actual: Qwen35GGUFResidentSession,
    expected: Qwen35GGUFResidentSession,
) -> None:
    actual_owner = actual._target_scratch_owner
    expected_owner = expected._target_scratch_owner
    assert actual_owner is not None and expected_owner is not None
    assert actual.position == expected.position
    for left, right in zip(
        (*actual_owner.layer_conv_states, *actual_owner.layer_recurrent_states),
        (*expected_owner.layer_conv_states, *expected_owner.layer_recurrent_states),
        strict=True,
    ):
        if left is None or right is None:
            assert left is None and right is None
            continue
        np.testing.assert_array_equal(_copy_buffer(left), _copy_buffer(right))

    live_positions = int(actual.position)
    for left, right in zip(
        (*actual_owner.full_key_caches, *actual_owner.full_value_caches),
        (*expected_owner.full_key_caches, *expected_owner.full_value_caches),
        strict=True,
    ):
        if left is None or right is None:
            assert left is None and right is None
            continue
        row_nbytes = int(left.nbytes) // int(actual_owner.max_positions)
        live_nbytes = live_positions * row_nbytes
        np.testing.assert_array_equal(
            _copy_buffer(left, nbytes=live_nbytes),
            _copy_buffer(right, nbytes=live_nbytes),
        )
    hidden_nbytes = actual.last_target_hidden.shape[1] * 2
    np.testing.assert_array_equal(
        _copy_buffer(DeviceBuffer(actual.last_target_hidden.ptr, hidden_nbytes)),
        _copy_buffer(DeviceBuffer(expected.last_target_hidden.ptr, hidden_nbytes)),
    )


@pytest.mark.parametrize(
    "quant",
    ("gguf_ud_q3_k_m", "gguf_q4_k_m", "gguf_q4_k_s"),
)
def test_gguf_mtp_uses_registered_shared_gpu_accept_route(quant: str) -> None:
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="dflash_accept_chain",
            quant=quant,
            variant="i32",
        )
        is dflash_accept_chain_i32
    )


@pytest.mark.skipif(not _MODEL.exists(), reason=f"local GGUF fixture not found: {_MODEL}")
@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_ud_q3_k_m_b1_b2_b3_target_logits_match_scalar_and_gpu_accept() -> None:
    """B=1/2/3 rows keep scalar logits and GPU/CPU accept summaries exact."""

    _require_free_vram(18.0)
    prompt = (9707, 11, 220, 264)
    with Qwen35GGUFResidentSession(
        _MODEL,
        max_sequence_length=64,
    ) as target:
        target.select_prefill_quant("gguf_ud_q3_k_m")
        assert target.runner is not None
        with Qwen35GGUFResidentSession(
            _MODEL,
            max_sequence_length=64,
            shared_runner=target.runner,
        ) as scalar, Qwen35GGUFTransactionalVerifier(
            target,
            max_candidate_budget=3,
        ) as verifier:
            for budget in (1, 2, 3):
                root = target.prefill(prompt, return_logits=False).token_id
                scalar_root = scalar.prefill(prompt, return_logits=False).token_id
                assert root == scalar_root
                oracle_tokens: list[int] = []
                scalar_logits: list[np.ndarray] = []
                current = int(root)
                scalar_step = scalar.step(current, return_logits=True)
                scalar_logits.append(scalar_step.logits)
                for _ in range(budget):
                    current = int(scalar_step.token_id)
                    oracle_tokens.append(current)
                    scalar_step = scalar.step(current, return_logits=True)
                    scalar_logits.append(scalar_step.logits)

                batch = _target_batch(int(root), len(prompt), tuple(oracle_tokens))
                key = ("verify_chain", budget)
                bucket = verifier.graph_bucket(key, batch)
                prepared = verifier.prepare(
                    batch,
                    transaction_id=budget,
                    graph_bucket=bucket,
                    remaining_decode=(budget + 1,),
                    return_logits=True,
                )
                try:
                    assert prepared.buffers.mode == "verify_chain"
                    assert prepared.gpu_accept_match_cpu
                    assert prepared.summary.accepted_counts == (budget,)
                    assert prepared.summary.full_accept == (True,)
                    assert prepared.target_top1 == tuple(
                        int(np.argmax(row[0])) for row in scalar_logits
                    )
                    np.testing.assert_array_equal(
                        prepared.target_logits,
                        np.concatenate(scalar_logits, axis=0),
                    )
                    spans = target.target_spans(slot_indices=(0,), span_role="verify_chain")
                    assert spans.span_role == "verify_chain"
                    assert spans.row_positions is not None
                finally:
                    verifier.rollback(prepared)
                assert target.position == len(prompt)


@pytest.mark.skipif(not _MODEL.exists(), reason=f"local GGUF fixture not found: {_MODEL}")
@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_ud_q3_k_m_reject_partial_full_commit_state_and_kv_match_ar() -> None:
    """Reject/partial/full accept publishes only the selected target prefix."""

    _require_free_vram(18.0)
    prompt = (9707, 11, 220, 264)
    with Qwen35GGUFResidentSession(
        _MODEL,
        max_sequence_length=64,
    ) as target:
        target.select_prefill_quant("gguf_ud_q3_k_m")
        assert target.runner is not None
        with Qwen35GGUFResidentSession(
            _MODEL,
            max_sequence_length=64,
            shared_runner=target.runner,
        ) as reference, Qwen35GGUFTransactionalVerifier(
            target,
            max_candidate_budget=3,
        ) as verifier:
            for case, accepted_count in (("reject", 0), ("partial", 1), ("full", 3)):
                root = int(target.prefill(prompt, return_logits=False).token_id)
                assert root == int(reference.prefill(prompt, return_logits=False).token_id)
                oracle: list[int] = []
                current = root
                for _ in range(3):
                    current = int(reference.step(current, return_logits=False).token_id)
                    oracle.append(current)
                candidates = list(oracle)
                if accepted_count < 3:
                    candidates[accepted_count] = _wrong_token(
                        oracle[accepted_count],
                        target.runner.vocab_size,
                    )
                batch = _target_batch(root, len(prompt), tuple(candidates))
                bucket = verifier.graph_bucket(("commit", case), batch)
                prepared = verifier.prepare(
                    batch,
                    transaction_id=100 + accepted_count,
                    graph_bucket=bucket,
                    remaining_decode=(4,),
                    return_logits=False,
                )
                assert prepared.summary.accepted_counts == (accepted_count,)
                assert prepared.summary.full_accept == (accepted_count == 3,)
                plan = TargetCommitPlan(
                    transaction_id=100 + accepted_count,
                    request_ids=batch.request_ids,
                    accepted_counts=prepared.summary.accepted_counts,
                    commit_rows=prepared.summary.commit_rows,
                    commit_tokens=prepared.summary.commit_tokens,
                    commit_positions=prepared.summary.commit_positions,
                    next_tokens=prepared.summary.next_tokens,
                    candidate_counts=batch.candidate_counts,
                    draft_depth=batch.draft_depth,
                    tree_shape=batch.tree_shape,
                    mode=batch.mode,
                )
                state_buffers = verifier.commit(prepared, plan)
                assert state_buffers.has_hidden_taps
                verifier.finish(prepared)

                reference.prefill(prompt, return_logits=False)
                reference.step(root, return_logits=False)
                for token in candidates[:accepted_count]:
                    reference.step(token, return_logits=False)
                _assert_committed_state_matches(target, reference)
                assert target.position == len(prompt) + 1 + accepted_count

                correction = prepared.summary.next_tokens[0]
                assert correction is not None
                actual_next = target.step(int(correction), return_logits=True)
                expected_next = reference.step(int(correction), return_logits=True)
                assert actual_next.token_id == expected_next.token_id
                np.testing.assert_array_equal(actual_next.logits, expected_next.logits)
                target.reset()
                reference.reset()


@pytest.mark.skipif(not _MODEL.exists(), reason=f"local GGUF fixture not found: {_MODEL}")
@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_ud_q3_k_m_real_nextn_chain_matches_mtp_disabled_greedy_output() -> None:
    """Real blk.40 proposal stays exact through scheduler verify/commit cycles."""

    _require_free_vram(21.0)
    prompt = (
        7734,
        264,
        12654,
        709,
        421,
        4523,
        279,
        307,
        12,
        337,
        76938,
        1324,
        1608,
        20781,
        1954,
        13,
        28763,
        264,
        4479,
        889,
        13,
    )
    decode_tokens = 16
    with Qwen35GGUFResidentSession(
        _MODEL,
        max_sequence_length=128,
    ) as target:
        target.select_prefill_quant("gguf_ud_q3_k_m")
        root = int(target.prefill(prompt, use_bulk=False, return_logits=False).token_id)
        expected = [root]
        while len(expected) < decode_tokens:
            expected.append(int(target.step(expected[-1], return_logits=False).token_id))

        assert target.runner.weights is not None
        borrowed_fallback_weights = borrow_qwen35_gguf_nextn_fallback_weights(
            target
        )
        provider = Qwen35GGUFNextNDraftProvider.from_model(
            _MODEL,
            max_positions=128,
            max_requests=1,
            runtime=target.runtime,
            require_cached_build=os.environ.get("HIPENGINE_REQUIRE_CACHED_BUILD") == "1",
            borrowed_fallback_weights=borrowed_fallback_weights,
        )
        try:
            with Qwen35GGUFMTPDecodeSession(
                target,
                provider,
                candidate_budget=1,
            ) as decoder:
                actual = decoder.generate(
                    prompt,
                    max_new_tokens=decode_tokens,
                    use_bulk_prefill=False,
                )
        finally:
            provider.close()

    assert actual.token_ids == tuple(expected)
    assert actual.gpu_accept_match_cpu
    assert actual.accepted_draft_tokens >= 1
    assert actual.visible_tokens_per_cycle > 1.0
    assert actual.graph_stats["entries"] == 1
    assert actual.graph_stats["hits"] >= 1
    assert all(record["span_role"] == "verify_chain" for record in actual.cycle_records)
    assert all(int(record["transaction_id"]) >= 0 for record in actual.cycle_records)


@pytest.fixture
def dense_virtual256_calls() -> Iterator[list[tuple[int, int, int]]]:
    """Count real native-verifier launches while restoring the registry safely."""

    key = KernelKey("hip_gfx1100", "dense_gemv", "bf16", "virtual256_out")
    original = resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )
    calls: list[tuple[int, int, int]] = []

    def counted(*args, **kwargs):
        calls.append((int(args[3]), int(args[4]), int(args[5])))
        return original(*args, **kwargs)

    register(key, counted, replace=True)
    gguf_linear_module.clear_gguf_linear_dispatch_cache()
    try:
        yield calls
    finally:
        register(key, original, replace=True)
        gguf_linear_module.clear_gguf_linear_dispatch_cache()


@pytest.fixture
def dense_f32_pair_calls() -> Iterator[list[tuple[int, int, int]]]:
    """Count real dense alpha/beta pair ownership across verifier buckets."""

    key = KernelKey(
        "hip_gfx1100",
        "linear_pair",
        "f32",
        "bf16_hidden_bf16_out",
    )
    original = resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )
    calls: list[tuple[int, int, int]] = []

    def counted(*args, **kwargs):
        calls.append((int(args[5]), int(args[6]), int(args[7])))
        return original(*args, **kwargs)

    register(key, counted, replace=True)
    try:
        yield calls
    finally:
        register(key, original, replace=True)


@pytest.fixture
def dense_virtual256_rowtile_calls() -> Iterator[list[tuple[int, int, int]]]:
    """Count the shape-qualified small-row local128 launches."""

    key = KernelKey(
        "hip_gfx1100", "dense_gemv", "bf16", "virtual256_rowtile_out"
    )
    original = resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )
    calls: list[tuple[int, int, int]] = []

    def counted(*args, **kwargs):
        calls.append((int(args[3]), int(args[4]), int(args[5])))
        return original(*args, **kwargs)

    register(key, counted, replace=True)
    gguf_linear_module.clear_gguf_linear_dispatch_cache()
    try:
        yield calls
    finally:
        register(key, original, replace=True)
        gguf_linear_module.clear_gguf_linear_dispatch_cache()


@pytest.fixture
def q5_t16_ssm_out_calls() -> Iterator[dict[str, list[tuple[int, int, int]]]]:
    """Count sole-resident Q5T16 recurrent-output ownership."""

    keys = {
        "decode": KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q5_k_t16_v1",
            "t16_gemv_decode_bf16_bf16_out",
        ),
        "rowtile": KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q5_k_t16_v1",
            "t16_gemv_rowtile_bf16_bf16_out",
        ),
    }
    originals = {
        name: resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        for name, key in keys.items()
    }
    calls: dict[str, list[tuple[int, int, int]]] = {
        "decode": [],
        "rowtile": [],
    }

    def counted(name: str):
        def wrapper(*args, **kwargs):
            calls[name].append((int(args[3]), int(args[4]), int(args[5])))
            return originals[name](*args, **kwargs)

        return wrapper

    for name, key in keys.items():
        register(key, counted(name), replace=True)
    gguf_linear_module.clear_gguf_linear_dispatch_cache()
    try:
        yield calls
    finally:
        for name, key in keys.items():
            register(key, originals[name], replace=True)
        gguf_linear_module.clear_gguf_linear_dispatch_cache()


@pytest.fixture
def chain_journal_calls() -> Iterator[dict[str, list[tuple[int, ...]]]]:
    """Count exact dense native Conv/GDN chain-journal ownership."""

    # Materialize lazy backend registrations before installing counted wrappers.
    # Otherwise first model construction may register the GDN package after this
    # fixture and replace only its wrappers, yielding a false empty route census.
    load_backend_kernel_package("hip_gfx1100")
    specs = {
        "conv": (
            KernelKey(
                "hip_gfx1100",
                "linear_attn_chain_conv_decode",
                "gguf_qwen35",
                "bf16_c1_exact_state_rows_tloop",
            ),
            (5, 6, 7),
        ),
        "gdn_unfused": (
            KernelKey(
                "hip_gfx1100",
                "gdn_chain_recurrent_rmsnorm_gate",
                "gguf_qwen35",
                "bf16_c1_exact_state_rows_tloop",
            ),
            (12, 13, 14, 15, 16),
        ),
        "gdn_fused": (
            KernelKey(
                "hip_gfx1100",
                "gdn_chain_recurrent_rmsnorm_gate+cast",
                "gguf_q5_k_t16_v1",
                "bf16_c1_exact_state_rows_tloop_f32_bf16_out",
            ),
            (13, 14, 15, 16, 17),
        ),
        "conv_snapshot": (
            KernelKey(
                "hip_gfx1100",
                "linear_attn_chain_conv_decode+snapshot",
                "gguf_qwen35",
                "bf16_c1_exact_state_rows_tloop",
            ),
            (6, 7, 8),
        ),
        "gdn_snapshot": (
            KernelKey(
                "hip_gfx1100",
                "gdn_chain_recurrent_rmsnorm_gate+snapshot",
                "gguf_qwen35",
                "bf16_c1_exact_state_rows_tloop",
            ),
            (13, 14, 15, 16, 17),
        ),
        "gdn_fused_snapshot": (
            KernelKey(
                "hip_gfx1100",
                "gdn_chain_recurrent_rmsnorm_gate+cast+snapshot",
                "gguf_q5_k_t16_v1",
                "bf16_c1_exact_state_rows_tloop_f32_bf16_out",
            ),
            (14, 15, 16, 17, 18),
        ),
    }
    calls: dict[str, list[tuple[int, ...]]] = {name: [] for name in specs}
    originals = {
        name: resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        for name, (key, _indices) in specs.items()
    }

    for name, (key, indices) in specs.items():
        original = originals[name]

        def counted(*args, _name=name, _indices=indices, _original=original, **kwargs):
            calls[_name].append(tuple(int(args[index]) for index in _indices))
            return _original(*args, **kwargs)

        register(key, counted, replace=True)
    try:
        yield calls
    finally:
        for name, (key, _indices) in specs.items():
            register(key, originals[name], replace=True)


@pytest.fixture
def gdn_decode_output_fusion_calls() -> Iterator[list[tuple[int, ...]]]:
    """Count scalar GDN FP32+BF16 boundary ownership."""

    load_backend_kernel_package("hip_gfx1100")
    key = KernelKey(
        "hip_gfx1100",
        "gdn_recurrent_rmsnorm_gate+cast",
        "gguf_q5_k_t16_v1",
        "bf16_lowp_f32_bf16_out",
    )
    original = resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )
    calls: list[tuple[int, ...]] = []

    def counted(*args, **kwargs):
        calls.append(tuple(int(args[index]) for index in (11, 12, 13, 14)))
        return original(*args, **kwargs)

    register(key, counted, replace=True)
    try:
        yield calls
    finally:
        register(key, original, replace=True)


@pytest.fixture
def shared_full_attn_batch_calls() -> Iterator[list[tuple[int, ...]]]:
    """Count exact shared-page verifier attention on real transactions."""

    key = KernelKey(
        "hip_gfx1100",
        "paged_attn_decode",
        "gguf_q4_k_m",
        "bf16_context_batch_shared_native_exact_spans",
    )
    original = resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )
    calls: list[tuple[int, ...]] = []

    def counted(*args, **kwargs):
        spans = args[4]
        calls.append(
            (
                int(args[5]),
                int(args[7]),
                int(args[8]),
                int(args[9]),
                int(args[10]),
                int(spans.base_offsets.numel),
                int(spans.live_counts.numel),
            )
        )
        return original(*args, **kwargs)

    register(key, counted, replace=True)
    try:
        yield calls
    finally:
        register(key, original, replace=True)


@pytest.fixture
def full_attn_k_grid_y_calls() -> Iterator[list[tuple[int, int, int]]]:
    """Count exact pack8 K fallbacks on real transactions."""

    key = KernelKey(
        "hip_gfx1100",
        "linear",
        "gguf_q4_k_m",
        "pack8_full_k_grid_y_native_exact_bf16_bf16_out",
    )
    original = resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )
    calls: list[tuple[int, int, int]] = []

    def counted(*args, **kwargs):
        calls.append((int(args[5]), int(args[6]), int(args[7])))
        return original(*args, **kwargs)

    register(key, counted, replace=True)
    try:
        yield calls
    finally:
        register(key, original, replace=True)


@pytest.fixture
def full_attn_v_qmicro_calls() -> Iterator[dict[str, list[tuple[int, int, int]]]]:
    """Count planar-Q6 ownership of real full-attention V AR/verifier rows."""

    keys = {
        "decode": KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_gemv_decode_bf16_bf16_out",
        ),
        "rowtile": KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_gemv_rowtile_bf16_bf16_out",
        ),
    }
    originals = {
        name: resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        for name, key in keys.items()
    }
    calls: dict[str, list[tuple[int, int, int]]] = {
        "decode": [],
        "rowtile": [],
    }

    def counted(name: str):
        def wrapped(*args, **kwargs):
            calls[name].append((int(args[3]), int(args[4]), int(args[5])))
            return originals[name](*args, **kwargs)

        return wrapped

    for name, key in keys.items():
        register(key, counted(name), replace=True)
    try:
        yield calls
    finally:
        for name, key in keys.items():
            register(key, originals[name], replace=True)


@pytest.fixture
def q4_dual_rowtile_silu_calls() -> Iterator[dict[str, list[tuple[int, int, int]]]]:
    """Count compact-T16 ownership and its exact pack8 fallback."""

    keys = {
        "t16": KernelKey(
            "hip_gfx1100",
            "linear_pair_silu",
            "gguf_q4_k_t16_v1",
            "dense_dual_rowtile_bf16_bf16_out",
        ),
        "pack8": KernelKey(
            "hip_gfx1100",
            "linear_pair_silu",
            "gguf_q4_k",
            "pack8_dual_rowtile_bf16_bf16_out",
        ),
    }
    originals = {
        name: resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        for name, key in keys.items()
    }
    calls: dict[str, list[tuple[int, int, int]]] = {
        "t16": [],
        "pack8": [],
    }

    def counted_t16(*args, **kwargs):
        calls["t16"].append((int(args[4]), int(args[5]), int(args[6])))
        return originals["t16"](*args, **kwargs)

    def counted_pack8(*args, **kwargs):
        calls["pack8"].append((int(args[8]), int(args[9]), int(args[10])))
        return originals["pack8"](*args, **kwargs)

    register(keys["t16"], counted_t16, replace=True)
    register(keys["pack8"], counted_pack8, replace=True)
    try:
        yield calls
    finally:
        for name, key in keys.items():
            register(key, originals[name], replace=True)


@pytest.fixture
def q4_single_rowtile_calls() -> Iterator[dict[str, list[tuple[int, int, int]]]]:
    """Count row-selective compact-T16 ownership and pack8 fallback."""

    keys = {
        "t16": KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q4_k_t16_v1",
            "dense_rowtile_bf16_bf16_out",
        ),
        "col4": KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q4_k_t16_v1",
            "dense_rowtile_col4_bf16_bf16_out",
        ),
        "pack8": KernelKey(
            "hip_gfx1100",
            "linear",
            "gguf_q4_k",
            "pack8_rowtile_bf16_bf16_out",
        ),
    }
    originals = {
        name: resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        for name, key in keys.items()
    }
    calls: dict[str, list[tuple[int, int, int]]] = {
        "t16": [],
        "col4": [],
        "pack8": [],
    }

    def counted_t16(*args, **kwargs):
        calls["t16"].append((int(args[3]), int(args[4]), int(args[5])))
        return originals["t16"](*args, **kwargs)

    def counted_col4(*args, **kwargs):
        calls["col4"].append((int(args[3]), int(args[4]), int(args[5])))
        return originals["col4"](*args, **kwargs)

    def counted_pack8(*args, **kwargs):
        calls["pack8"].append((int(args[5]), int(args[6]), int(args[7])))
        return originals["pack8"](*args, **kwargs)

    register(keys["t16"], counted_t16, replace=True)
    register(keys["col4"], counted_col4, replace=True)
    register(keys["pack8"], counted_pack8, replace=True)
    try:
        yield calls
    finally:
        for name, key in keys.items():
            register(key, originals[name], replace=True)


@pytest.fixture
def down_residual_calls() -> Iterator[dict[str, list[tuple[int, int, int]]]]:
    """Count exact Q4/Q6 FFN-down plus residual composite ownership."""

    keys = {
        "q4": KernelKey(
            "hip_gfx1100",
            "linear+residual",
            "gguf_q4_k_t16_v1",
            "dense_rowtile_bf16_residual_bf16_out",
        ),
        "q6": KernelKey(
            "hip_gfx1100",
            "linear+residual",
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_gemv_rowtile_bf16_residual_bf16_out",
        ),
    }
    originals = {
        name: resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        for name, key in keys.items()
    }
    calls: dict[str, list[tuple[int, int, int]]] = {"q4": [], "q6": []}

    def counted(name: str):
        def wrapper(*args, **kwargs):
            calls[name].append((int(args[4]), int(args[5]), int(args[6])))
            return originals[name](*args, **kwargs)

        return wrapper

    for name, key in keys.items():
        register(key, counted(name), replace=True)
    try:
        yield calls
    finally:
        for name, key in keys.items():
            register(key, originals[name], replace=True)


@pytest.fixture
def rounded_next_rms_calls() -> Iterator[list[tuple[int, int]]]:
    """Count exact dense rounded-add plus next-input RMSNorm ownership."""

    key = KernelKey(
        "hip_gfx1100",
        "add+rmsnorm",
        "gguf_f32_weight",
        "rounded_bf16_out",
    )
    original = resolve(
        backend=key.backend,
        layer=key.layer,
        quant=key.quant,
        variant=key.variant,
    )
    calls: list[tuple[int, int]] = []

    def counted(*args, **kwargs):
        calls.append((int(args[5]), int(args[6])))
        return original(*args, **kwargs)

    register(key, counted, replace=True)
    try:
        yield calls
    finally:
        register(key, original, replace=True)


@pytest.mark.skipif(not _DENSE_MODEL.exists(), reason=f"local GGUF fixture not found: {_DENSE_MODEL}")
@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_dense_q4_k_m_mtp_crosses_1024_via_prelaunch_eager_fallback() -> None:
    """The original sentinel-crossing body must never share a GPU process."""
    from tests._gguf_mtp_boundary_isolation import run_context_crossing_isolated

    run_context_crossing_isolated()


def _require_dense_mtp_boundary_inputs() -> None:
    if not _DENSE_MODEL.exists():
        pytest.skip(f"local GGUF fixture not found: {_DENSE_MODEL}")
    if not _hip_available():
        pytest.skip("HIP runtime is not available")
    if resolve_backend("auto") not in {"hip_gfx1100", "hip_gfx1151"}:
        pytest.skip("dense native MTP context crossing requires a gfx11 backend")
    _require_free_vram(19.0)


def _verifier_score_gap(target, tokens, *, first: int, last: int, rows: int = 4) -> dict[int, float]:
    """Return each span start's largest logit difference from serial decoding."""

    base = first - 1
    target.reset()
    target.prefill(tuple(tokens[:base]), use_bulk=True, return_logits=False)
    state = target._linear_state_snapshot()
    serial = {
        position: np.array(target.step(int(tokens[position])).logits, dtype=np.float32).reshape(-1)
        for position in range(base, last + rows)
    }
    gaps = {}
    for start in range(first, last + 1):
        target._restore_linear_state_snapshot(state, position=base)
        for position in range(base, start):
            target.step(int(tokens[position]), return_logits=False)
        block = target.verify_target_block(
            [int(token) for token in tokens[start:start + rows]],
            bulk_attention_mode="native", capture_lm_head_logits=True,
        )
        gaps[start] = round(max(
            float(np.abs(block.lm_head_logits_f32[row] - serial[start + row]).max())
            for row in range(rows)
        ), 3)
    return gaps


def _run_dense_mtp_context_crossing() -> None:
    """Run the original reproducer, guarded inside its isolated process."""
    _require_dense_mtp_boundary_inputs()
    # Real text, not a short repeated token cycle. On such a cycle the model
    # amplifies ordinary rounding until plain decoding disagrees with itself: moving
    # only the prefill split flips about a quarter of the tokens.
    info = load_gguf_index(_DENSE_MODEL)
    text = (Path(__file__).resolve().parents[1] / "LICENSE").read_text()
    tokens = Qwen35GGUFTokenizer.from_gguf_info(info).encode(text)
    assert len(tokens) >= 1018
    prompt = tuple(int(token) for token in tokens[:1018])
    seed = prompt[:15]
    require_cached = os.environ.get("HIPENGINE_REQUIRE_CACHED_BUILD") == "1"
    with Qwen35GGUFResidentSession(
        _DENSE_MODEL,
        max_sequence_length=1050,
        require_cached_build=require_cached,
    ) as target:
        target.select_prefill_quant("gguf_q4_k_m")
        root = int(target.prefill(prompt, use_bulk=True, return_logits=False).token_id)
        expected = [root]
        while len(expected) < 12:
            expected.append(int(target.step(expected[-1], return_logits=False).token_id))

        target.reset()
        borrowed_fallback_weights = borrow_qwen35_gguf_nextn_fallback_weights(target)
        provider = Qwen35GGUFNextNDraftProvider.from_model(
            _DENSE_MODEL,
            max_positions=1050,
            max_requests=1,
            runtime=target.runtime,
            require_cached_build=require_cached,
            borrowed_fallback_weights=borrowed_fallback_weights,
        )
        try:
            with Qwen35GGUFMTPDecodeSession(
                target,
                provider,
                candidate_budget=3,
                quant="gguf_q4_k_m",
                target_verify_mode="native",
            ) as decoder:
                actual = decoder.generate(
                    prompt,
                    max_new_tokens=12,
                    use_bulk_prefill=True,
                )
        finally:
            provider.close()

        context_misses = [
            record
            for record in actual.cycle_records
            if record["target_native_graph_fallback_reason"]
            == "target_graph_context_bucket_miss"
        ]
        assert actual.token_ids == tuple(expected), {
            "expected": expected,
            "actual": actual.token_ids,
            "cycles": actual.cycle_records,
        }
        assert any(
            record["target_native_graph_submitted"]
            for record in actual.cycle_records
        )
        assert context_misses, actual.cycle_records
        assert all(
            int(record["root_position"]) + int(record["budget"]) + 1 > 1023
            for record in context_misses
        )
        # Proposal admission checks the already-cached graph. Once eager
        # verification changes its bindings, that graph may be rejected as
        # stale before proposal admission reaches the context check.
        expected_proposal_refusals = {
            "target_graph_context_bucket_miss",
            "target_graph_binding_generation_miss",
        }
        unexpected_handoffs = [
            {key: record[key] for key in (
                "root_position", "budget", "target_native_graph_submitted",
                "proposal_target_device_chained", "device_proposal_fallback_reason",
            )}
            for record in context_misses
            if record["target_native_graph_submitted"]
            or record["proposal_target_device_chained"]
            or record["device_proposal_fallback_reason"] not in expected_proposal_refusals
        ]
        assert not unexpected_handoffs, unexpected_handoffs

        # Predictable text keeps its tokens even when rows attend with the wrong
        # query, so compare the scores too: within 0.4 when healthy, 4 or more then.
        worst = _verifier_score_gap(target, tokens, first=1019, last=1024)
        print(f"verifier score gap {worst}")
        assert max(worst.values()) < 1.0, worst

        target.reset()
        health = target.prefill(seed, use_bulk=False, return_logits=False)
        assert int(health.token_id) >= 0
        assert int(target.position) == len(seed)


def _run_dense_mtp_fresh_health() -> None:
    """Check GPU liveness only after a successful retired crossing child."""
    _require_dense_mtp_boundary_inputs()
    seed = (7734, 264, 12654, 709, 421, 4523, 279, 307)
    with Qwen35GGUFResidentSession(
        _DENSE_MODEL,
        max_sequence_length=64,
        require_cached_build=os.environ.get("HIPENGINE_REQUIRE_CACHED_BUILD") == "1",
    ) as target:
        target.select_prefill_quant("gguf_q4_k_m")
        result = target.prefill(seed, use_bulk=False, return_logits=False)
        assert int(result.token_id) >= 0
        assert int(target.position) == len(seed)


@pytest.mark.skipif(not _DENSE_MODEL.exists(), reason=f"local GGUF fixture not found: {_DENSE_MODEL}")
@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_dense_q4_k_m_nextn_transaction_and_provider_match_scalar_ar(
    dense_virtual256_calls: list[tuple[int, int, int]],
    dense_f32_pair_calls: list[tuple[int, int, int]],
    dense_virtual256_rowtile_calls: list[tuple[int, int, int]],
    q5_t16_ssm_out_calls: dict[str, list[tuple[int, int, int]]],
    chain_journal_calls: dict[str, list[tuple[int, ...]]],
    gdn_decode_output_fusion_calls: list[tuple[int, ...]],
    shared_full_attn_batch_calls: list[tuple[int, ...]],
    full_attn_k_grid_y_calls: list[tuple[int, int, int]],
    full_attn_v_qmicro_calls: dict[str, list[tuple[int, int, int]]],
    q4_dual_rowtile_silu_calls: dict[str, list[tuple[int, int, int]]],
    q4_single_rowtile_calls: dict[str, list[tuple[int, int, int]]],
    down_residual_calls: dict[str, list[tuple[int, int, int]]],
    rounded_next_rms_calls: list[tuple[int, int]],
) -> None:
    """Dense B1-B3 rows and reject/partial/full commits stay target-exact."""

    if resolve_backend("auto") != "hip_gfx1100":
        pytest.skip("dense sole-T16/PM4 product gate is gfx1100-specific")

    # The package-default sole-layout target+NextN route peaks below 18 GiB on
    # the 24-GiB XTX.  The old 32-GiB guard reflected the removed pack8+T16
    # dual residency and silently skipped this product gate on its target card.
    _require_free_vram(19.0)
    prompt = (9707, 9707, 9707, 9707)
    require_cached = os.environ.get("HIPENGINE_REQUIRE_CACHED_BUILD") == "1"
    with Qwen35GGUFResidentSession(
        _DENSE_MODEL,
        max_sequence_length=64,
        require_cached_build=require_cached,
    ) as target:
        target.select_prefill_quant("gguf_q4_k_m")
        assert target.runner is not None
        assert target.runner.weights is not None
        q6_attn_v_weights = [
            layer.weight("attn_v")
            for layer in target.runner.weights.layers
            if "attn_v" in layer.weights
            and layer.weight("attn_v").spec.source.ggml_type_name == "Q6_K"
        ]
        assert len(q6_attn_v_weights) == 8
        assert all(
            weight.spec.layout == LAYOUT_GGUF_Q6_K_T16_QMICRO_PLANAR
            and weight.spec.quant_key == "gguf_q6_k_t16_qmicro_planar_v1"
            and tuple(weight.allocations) == ("tiles",)
            for weight in q6_attn_v_weights
        )
        with Qwen35GGUFResidentSession(
            _DENSE_MODEL,
            max_sequence_length=64,
            shared_runner=target.runner,
            require_cached_build=require_cached,
        ) as reference, Qwen35GGUFTransactionalVerifier(
            target,
            max_candidate_budget=3,
            quant="gguf_q4_k_m",
            target_verify_mode="native",
        ) as verifier:
            assert verifier.journal.producer_capture_initial_state
            assert not verifier.journal.initial_state_captured
            assert int(target._verify_linear_initial_snapshot_users) == 1
            assert len(verifier.journal.state_rows) == 96
            assert sum(
                int(snapshot.nbytes)
                for _state, snapshot in verifier.journal.state_rows
            ) == 158_859_264
            assert all(
                int(state.nbytes) == int(snapshot.nbytes)
                for state, snapshot in verifier.journal.state_rows
            )

            for budget in (1, 2, 3):
                target.reset()
                reference.reset()
                root = int(target.prefill(prompt, use_bulk=False, return_logits=False).token_id)
                assert root == int(
                    reference.prefill(prompt, use_bulk=False, return_logits=False).token_id
                )
                oracle_tokens: list[int] = []
                scalar_logits: list[np.ndarray] = []
                current = root
                scalar_step = reference.step(current, return_logits=True)
                scalar_logits.append(scalar_step.logits)
                for _ in range(budget):
                    current = int(scalar_step.token_id)
                    oracle_tokens.append(current)
                    scalar_step = reference.step(current, return_logits=True)
                    scalar_logits.append(scalar_step.logits)

                batch = _target_batch(root, len(prompt), tuple(oracle_tokens))
                bucket = verifier.graph_bucket(("dense-logits", budget), batch)
                prepared = verifier.prepare(
                    batch,
                    transaction_id=budget,
                    graph_bucket=bucket,
                    remaining_decode=(budget + 1,),
                    return_logits=True,
                )
                assert prepared.gpu_accept_match_cpu
                assert prepared.target_verify_mode == "native"
                assert prepared.summary.accepted_counts == (budget,)
                assert prepared.summary.full_accept == (True,)
                assert prepared.native_graph_submitted
                assert prepared.native_graph_capture_ms > 0.0
                assert prepared.native_graph_submit_ms >= 0.0
                assert prepared.native_graph_readback_ms > 0.0
                assert prepared.native_graph_fallback_reason is None
                np.testing.assert_array_equal(
                    prepared.target_logits,
                    np.concatenate(scalar_logits, axis=0),
                )
                verifier.rollback(prepared)
                assert target.position == len(prompt)
                reference.reset()
                reference.prefill(prompt, use_bulk=False, return_logits=False)
                _assert_committed_state_matches(target, reference)

            # Simulate the real outer failure boundary: selected-state commit
            # succeeds, then scheduler/KV finalization throws. Rollback must use
            # the producer-folded original row, not merely restore cursors.
            target.reset()
            reference.reset()
            root = int(target.prefill(prompt, use_bulk=False, return_logits=False).token_id)
            assert root == int(
                reference.prefill(prompt, use_bulk=False, return_logits=False).token_id
            )
            rollback_candidates: list[int] = []
            current = root
            for _ in range(3):
                current = int(reference.step(current, return_logits=False).token_id)
                rollback_candidates.append(current)
            owner = target._target_scratch_owner
            assert owner is not None
            resident_states = tuple(
                state
                for state in (
                    *owner.layer_conv_states,
                    *owner.layer_recurrent_states,
                )
                if state is not None
            )
            original_states = tuple(_copy_buffer(state) for state in resident_states)
            original_hidden = _copy_buffer(
                DeviceBuffer(
                    target.last_target_hidden.ptr,
                    target.last_target_hidden.shape[1] * 2,
                )
            )
            rollback_batch = _target_batch(
                root,
                len(prompt),
                tuple(rollback_candidates),
            )
            rollback_prepared = verifier.prepare(
                rollback_batch,
                transaction_id=90,
                graph_bucket=verifier.graph_bucket(
                    ("dense-post-commit-rollback", 3),
                    rollback_batch,
                ),
                remaining_decode=(4,),
                return_logits=False,
            )
            assert verifier.journal.initial_state_captured
            assert rollback_prepared.native_graph_submitted
            assert rollback_prepared.native_device_accept_commit
            assert rollback_prepared.native_graph_capture_ms > 0.0
            rollback_plan = TargetCommitPlan(
                transaction_id=90,
                request_ids=rollback_batch.request_ids,
                accepted_counts=rollback_prepared.summary.accepted_counts,
                commit_rows=rollback_prepared.summary.commit_rows,
                commit_tokens=rollback_prepared.summary.commit_tokens,
                commit_positions=rollback_prepared.summary.commit_positions,
                next_tokens=rollback_prepared.summary.next_tokens,
                candidate_counts=rollback_batch.candidate_counts,
                draft_depth=rollback_batch.draft_depth,
                tree_shape=rollback_batch.tree_shape,
                mode=rollback_batch.mode,
            )
            verifier.commit(rollback_prepared, rollback_plan)
            committed_states = tuple(_copy_buffer(state) for state in resident_states)
            assert any(
                not np.array_equal(before, after)
                for before, after in zip(
                    original_states,
                    committed_states,
                    strict=True,
                )
            )
            verifier.rollback(rollback_prepared)
            assert target.position == len(prompt)
            for state, expected in zip(
                resident_states,
                original_states,
                strict=True,
            ):
                np.testing.assert_array_equal(_copy_buffer(state), expected)
            np.testing.assert_array_equal(
                _copy_buffer(
                    DeviceBuffer(
                        target.last_target_hidden.ptr,
                        target.last_target_hidden.shape[1] * 2,
                    )
                ),
                original_hidden,
            )

            for case, accepted_count in (("reject", 0), ("partial", 1), ("full", 3)):
                target.reset()
                reference.reset()
                root = int(target.prefill(prompt, use_bulk=False, return_logits=False).token_id)
                assert root == int(
                    reference.prefill(prompt, use_bulk=False, return_logits=False).token_id
                )
                oracle: list[int] = []
                current = root
                for _ in range(4):
                    current = int(reference.step(current, return_logits=False).token_id)
                    oracle.append(current)
                candidates = list(oracle[:3])
                if accepted_count < 3:
                    candidates[accepted_count] = _wrong_token(
                        oracle[accepted_count],
                        target.runner.vocab_size,
                    )
                batch = _target_batch(root, len(prompt), tuple(candidates))
                transaction_id = 100 + accepted_count
                bucket = verifier.graph_bucket(("dense-commit", case), batch)
                prepared = verifier.prepare(
                    batch,
                    transaction_id=transaction_id,
                    graph_bucket=bucket,
                    remaining_decode=(4,),
                    return_logits=False,
                )
                assert prepared.summary.accepted_counts == (accepted_count,)
                assert prepared.summary.full_accept == (accepted_count == 3,)
                assert target.last_native_spec_target_submitted
                assert target.last_native_spec_target_fallback_reason is None
                assert prepared.native_graph_submitted
                assert prepared.native_device_accept_commit
                # The post-commit rollback case above owns the first reusable
                # B3 capture; reject/partial/full all reuse that executable.
                assert prepared.native_graph_capture_ms == 0.0
                assert prepared.native_graph_submit_ms > 0.0
                assert prepared.native_graph_readback_ms > 0.0
                assert prepared.native_graph_fallback_reason is None
                plan = TargetCommitPlan(
                    transaction_id=transaction_id,
                    request_ids=batch.request_ids,
                    accepted_counts=prepared.summary.accepted_counts,
                    commit_rows=prepared.summary.commit_rows,
                    commit_tokens=prepared.summary.commit_tokens,
                    commit_positions=prepared.summary.commit_positions,
                    next_tokens=prepared.summary.next_tokens,
                    candidate_counts=batch.candidate_counts,
                    draft_depth=batch.draft_depth,
                    tree_shape=batch.tree_shape,
                    mode=batch.mode,
                )
                state_buffers = verifier.commit(prepared, plan)
                assert state_buffers.has_hidden_taps
                verifier.finish(prepared)

                reference.reset()
                reference.prefill(prompt, use_bulk=False, return_logits=False)
                reference.step(root, return_logits=False)
                for token in candidates[:accepted_count]:
                    reference.step(token, return_logits=False)
                _assert_committed_state_matches(target, reference)
                assert target.position == len(prompt) + 1 + accepted_count

                correction = prepared.summary.next_tokens[0]
                assert correction is not None
                actual_next = target.step(int(correction), return_logits=True)
                expected_next = reference.step(int(correction), return_logits=True)
                assert actual_next.token_id == expected_next.token_id
                np.testing.assert_array_equal(actual_next.logits, expected_next.logits)

                # Reuse the same B3 executable after the committed correction,
                # at three distinct later cursors across reject/partial/full
                # cases. This is the real-device guard against captured host
                # positions or stale per-row KVLiveSpans metadata.
                dynamic_start = int(target.position)
                dynamic_root = int(actual_next.token_id)
                dynamic_candidates: list[int] = []
                dynamic_top1: list[int] = []
                dynamic_input = dynamic_root
                for row in range(4):
                    dynamic_step = reference.step(dynamic_input, return_logits=False)
                    dynamic_token = int(dynamic_step.token_id)
                    dynamic_top1.append(dynamic_token)
                    if row < 3:
                        dynamic_candidates.append(dynamic_token)
                        dynamic_input = dynamic_token
                dynamic_batch = _target_batch(
                    dynamic_root,
                    dynamic_start,
                    tuple(dynamic_candidates),
                )
                dynamic_bucket = verifier.graph_bucket(
                    ("dense-dynamic-position", case),
                    dynamic_batch,
                )
                dynamic_prepared = verifier.prepare(
                    dynamic_batch,
                    transaction_id=200 + accepted_count,
                    graph_bucket=dynamic_bucket,
                    remaining_decode=(4,),
                    return_logits=False,
                )
                assert dynamic_prepared.target_top1 == tuple(dynamic_top1)
                assert dynamic_prepared.summary.accepted_counts == (3,)
                assert dynamic_prepared.native_graph_submitted
                assert dynamic_prepared.native_device_accept_commit
                assert dynamic_prepared.native_graph_capture_ms == 0.0
                assert dynamic_prepared.native_graph_submit_ms > 0.0
                assert dynamic_prepared.native_graph_readback_ms > 0.0
                assert dynamic_prepared.native_graph_fallback_reason is None
                verifier.rollback(dynamic_prepared)
                assert target.position == dynamic_start

        assert int(target._verify_linear_initial_snapshot_users) == 0
        natural_prompt = (
            7734,
            264,
            12654,
            709,
            421,
            4523,
            279,
            307,
            7324,
            76938,
            1324,
            1608,
            20781,
            1954,
            13,
            28763,
            264,
            4479,
            889,
            13,
        )
        target.reset()
        root = int(target.prefill(natural_prompt, use_bulk=False, return_logits=False).token_id)
        expected = [root]
        while len(expected) < 8:
            expected.append(int(target.step(expected[-1], return_logits=False).token_id))
        assert target.runner.weights is not None
        borrowed_fallback_weights = borrow_qwen35_gguf_nextn_fallback_weights(
            target
        )
        provider = Qwen35GGUFNextNDraftProvider.from_model(
            _DENSE_MODEL,
            max_positions=64,
            max_requests=1,
            runtime=target.runtime,
            require_cached_build=require_cached,
            borrowed_fallback_weights=borrowed_fallback_weights,
        )
        try:
            assert provider.executor.weights is not None
            assert provider.executor.weights.fallback("lm_head") is borrowed_fallback_weights["lm_head"]
            assert (
                provider.executor.weights.fallback("lm_head").spec.quant_key
                == "gguf_q6_k_t16_qmicro_planar_v1"
            )
            assert (
                provider.executor.weights.fallback("output_norm").spec.source.name
                == "blk.64.nextn.shared_head_norm.weight"
            )
            with Qwen35GGUFMTPDecodeSession(
                target,
                provider,
                candidate_budget=1,
                quant="gguf_q4_k_m",
                target_verify_mode="native",
            ) as decoder:
                actual = decoder.generate(
                    natural_prompt,
                    max_new_tokens=8,
                    use_bulk_prefill=False,
                )
            assert provider.executor.last_lm_head_path == "exact_q6_top1"
        finally:
            provider.close()

    assert actual.token_ids == tuple(expected)
    assert actual.gpu_accept_match_cpu
    assert actual.accepted_draft_tokens >= 1
    assert any(record["draft_tail_advanced"] for record in actual.cycle_records)
    assert actual.graph_stats["entries"] == 1
    assert actual.graph_stats["hits"] >= 1
    assert all(record["quant"] == "gguf_q4_k_m" for record in actual.cycle_records)
    assert all(record["experts_per_token"] == 0 for record in actual.cycle_records)
    assert all(record["target_verify_mode"] == "native" for record in actual.cycle_records)
    assert all(record["target_native_graph_submitted"] for record in actual.cycle_records)
    assert any(
        record["target_native_device_accept_commit"]
        for record in actual.cycle_records
    )
    # RF2 context-bucket target graphs are exact but not admitted to automatic
    # proposal handoff. The target graph may run, while proposal materialization
    # fails closed to the host path until that cache owns a separately qualified
    # cross-stream handoff contract.
    assert all(
        not record["proposal_target_device_chained"]
        for record in actual.cycle_records
    )
    assert all(
        record["device_proposal_fallback_reason"] == "target_graph_not_cached"
        for record in actual.cycle_records
    )
    # Full-room cycles use N2; the final output-cap cycle stays on the
    # independently cached N1 graph rather than overcommitting one correction.
    assert sum(
        record["target_native_graph_capture_ms"] > 0.0
        for record in actual.cycle_records
    ) == 2
    assert any(
        not record["target_native_device_accept_commit"]
        for record in actual.cycle_records
    )
    assert all(record["target_native_graph_submit_ms"] > 0.0 for record in actual.cycle_records)
    assert all(record["target_native_graph_readback_ms"] > 0.0 for record in actual.cycle_records)
    assert all(
        record["target_native_graph_fallback_reason"] is None
        for record in actual.cycle_records
    )
    assert all(record["span_role"] == "verify_chain" for record in actual.cycle_records)
    assert q4_single_rowtile_calls["t16"]
    assert {rows for rows, _, _ in q4_single_rowtile_calls["t16"]} == {2, 3, 4}
    assert {
        (in_features, out_features)
        for _, in_features, out_features in q4_single_rowtile_calls["t16"]
    } == {
        (5_120, 6_144),
        (5_120, 10_240),
        (5_120, 12_288),
        (6_144, 5_120),
        # Rounded add+next-RMSNorm leaves FFN-down as an ordinary projection.
        (17_408, 5_120),
    }
    assert q4_single_rowtile_calls["col4"]
    assert {
        (in_features, out_features)
        for _, in_features, out_features in q4_single_rowtile_calls["col4"]
    } == {(5_120, 1_024)}
    assert {
        rows
        for rows, in_features, out_features in q4_single_rowtile_calls["col4"]
        if (in_features, out_features) == (5_120, 1_024)
    } == {2, 3, 4}
    # Rank-2 Q4 weights are sole-resident T16. The old draft-projection pack8
    # assertion was the last test dependency on removed dual residency.
    assert not q4_single_rowtile_calls["pack8"]
    # Narrow V no longer owns a dense-BF16 allocation; scalar AR and
    # verifier rows consume one planar-Q6 representation.
    assert not dense_virtual256_calls
    # The exact dense alpha/beta pair and both cross-family composites remain
    # registry primitives only after their W7900 marked-wall/kernel gates fail;
    # production keeps scalar projections plus snapshot Conv/GDN owners.
    assert not dense_f32_pair_calls
    assert not dense_virtual256_rowtile_calls
    assert q5_t16_ssm_out_calls["decode"]
    assert {rows for rows, _, _ in q5_t16_ssm_out_calls["decode"]} == {1}
    assert q5_t16_ssm_out_calls["rowtile"]
    assert {rows for rows, _, _ in q5_t16_ssm_out_calls["rowtile"]} == {2, 3, 4}
    assert {
        (in_features, out_features)
        for calls in q5_t16_ssm_out_calls.values()
        for _, in_features, out_features in calls
    } == {(6_144, 5_120)}
    assert not chain_journal_calls["conv"]
    assert not chain_journal_calls["gdn_unfused"]
    assert not chain_journal_calls["gdn_fused"]
    assert chain_journal_calls["conv_snapshot"]
    assert {
        rows for rows, _, _ in chain_journal_calls["conv_snapshot"]
    } == {2, 3, 4}
    assert {
        (channels, kernel_size)
        for _, channels, kernel_size in chain_journal_calls["conv_snapshot"]
    } == {(10240, 4)}
    assert not chain_journal_calls["gdn_snapshot"]
    assert chain_journal_calls["gdn_fused_snapshot"]
    assert {
        rows for rows, *_ in chain_journal_calls["gdn_fused_snapshot"]
    } == {2, 3, 4}
    assert {
        (num_k_heads, num_v_heads, head_k_dim, head_v_dim)
        for _, num_k_heads, num_v_heads, head_k_dim, head_v_dim
        in chain_journal_calls["gdn_fused_snapshot"]
    } == {(16, 48, 128, 128)}
    assert gdn_decode_output_fusion_calls
    assert set(gdn_decode_output_fusion_calls) == {(16, 48, 128, 128)}
    # Scalar writers feed the shared-page attention batch; the rejected
    # shared-page writer primitive has been retired.
    assert shared_full_attn_batch_calls
    # Diagnostic full-logit N2 capture now exercises B2/rows3 through the
    # same exact shared-page attention owner as B1/B3.
    assert {rows for rows, *_ in shared_full_attn_batch_calls} == {2, 3, 4}
    assert {
        (block_size, num_q_heads, num_kv_heads, head_dim, table_blocks)
        for _, block_size, num_q_heads, num_kv_heads, head_dim, table_blocks, _
        in shared_full_attn_batch_calls
    } == {(256, 24, 4, 256, 1)}
    assert all(rows == live_rows for rows, *_, live_rows in shared_full_attn_batch_calls)
    # Compact K and sole-resident planar-Q6 V own the verifier rows; scalar AR
    # and prefill consume the same V bytes, and pack8 grid-Y remains K fallback.
    assert not full_attn_k_grid_y_calls
    q6_attn_v_decode_calls = [
        call
        for call in full_attn_v_qmicro_calls["decode"]
        if call[1:] == (5_120, 1_024)
    ]
    q6_attn_v_rowtile_calls = [
        call
        for call in full_attn_v_qmicro_calls["rowtile"]
        if call[1:] == (5_120, 1_024)
    ]
    assert q6_attn_v_decode_calls
    assert {rows for rows, _, _ in q6_attn_v_decode_calls} == {1}
    # Diagnostic full-logit N2 capture also exercises B2/rows3 through the
    # exact planar-Q6 V rowtile owner.
    assert q6_attn_v_rowtile_calls
    assert {rows for rows, _, _ in q6_attn_v_rowtile_calls} == {2, 3, 4}
    assert q4_dual_rowtile_silu_calls["t16"]
    assert {
        rows for rows, _, _ in q4_dual_rowtile_silu_calls["t16"]
    } == {2, 3, 4}
    assert {
        (in_features, out_features)
        for _, in_features, out_features in q4_dual_rowtile_silu_calls["t16"]
    } == {(5120, 17408)}
    assert not q4_dual_rowtile_silu_calls["pack8"]
    assert rounded_next_rms_calls
    # Diagnostic full-logit N2 capture also exercises the exact cross-layer
    # rounded residual/RMSNorm owner at B2/rows3.
    assert {rows for rows, _hidden in rounded_next_rms_calls} == {2, 3, 4}
    assert {hidden for _rows, hidden in rounded_next_rms_calls} == {5_120}
    # Q4 FFN-down remains an ordinary projection before the exact rounded
    # cross-layer residual/RMSNorm owner; only the planar-Q6 composite fires.
    assert not down_residual_calls["q4"]
    assert down_residual_calls["q6"]
    assert {rows for rows, _, _ in down_residual_calls["q6"]} == {2, 3}
    assert {
        (in_features, out_features)
        for _, in_features, out_features in down_residual_calls["q6"]
    } == {(17_408, 5_120)}


def test_target_commit_plan_fixture_keeps_shared_transaction_shape() -> None:
    plan = TargetCommitPlan(
        transaction_id=7,
        request_ids=(17,),
        accepted_counts=(2,),
        commit_rows=(2,),
        commit_tokens=(102,),
        commit_positions=(8,),
        candidate_counts=(3,),
        draft_depth=3,
        tree_shape=(0, 1, 2),
        mode="verify_chain",
    )
    transaction = KVTransaction(
        transaction_id=7,
        request_ids=(17,),
        draft_rows=3,
        role="verify_chain",
        candidate_counts=(3,),
    )

    assert plan.kv_accept_counts == (2,)
    assert transaction.role == plan.mode
    assert transaction.candidate_counts == plan.candidate_counts
