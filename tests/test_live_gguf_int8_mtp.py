"""Dense INT8 MTP transaction gate against the same INT8 autoregressive model."""

import ctypes
import json
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine.core.dtype import DType
from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr
from hipengine.kernels.backends import load_backend_kernel_package
from hipengine.kvcache import FixedPagedKVPolicy
from hipengine.runtime import qwen35_gguf_runner as runner_module
from hipengine.runtime.qwen35_gguf_mtp import Qwen35GGUFTransactionalVerifier
from hipengine.runtime.qwen35_gguf_mtp import Qwen35GGUFMTPDecodeSession
from hipengine.runtime.qwen35_gguf_nextn import (
    Qwen35GGUFNextNDraftProvider,
    borrow_qwen35_gguf_nextn_fallback_weights,
)
from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
from hipengine.speculative import DraftBatch, TargetCommitPlan, TargetVerifyBatch


def _hip_available():
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


_MODEL = Path(os.environ.get("HIPENGINE_INT8_MTP_MODEL", "/models/gguf/Qwen3.8-27B-Q4_K_M.gguf"))
pytestmark = pytest.mark.skipif(
    not _hip_available() or not _MODEL.is_file(), reason="HIP or dense GGUF model unavailable",
)


@pytest.fixture(autouse=True)
def restore_kernel_registrations(sessions):
    from hipengine.speculative.native_cycle_graph import register_native_spec_gguf_graphs

    load_backend_kernel_package(sessions[0].backend)
    register_native_spec_gguf_graphs()


@pytest.fixture(scope="module")
def sessions():
    # Exercise compact storage itself, not the legacy short-context BF16 mirror.
    # This diagnostic does not publish or forge artifact qualification.
    with pytest.MonkeyPatch.context() as patch:
        from hipengine.runtime import qwen35_gguf_planning

        patch.setattr(runner_module, "_GGUF_INT8_SHORT_BF16_MIRROR_MAX_POSITIONS", 0)
        patch.setattr(qwen35_gguf_planning, "_GGUF_INT8_SHORT_BF16_MIRROR_MAX_POSITIONS", 0)
        patch.setenv("HIPENGINE_GGUF_INT8_KV_BF16_PREFIX_FULL_LAYERS", "0")
        patch.setenv("HIPENGINE_GGUF_INT8_KV_ALLOW_UNVERIFIED_LONG", "1")
        kwargs = {
            "max_sequence_length": 1536, "kv_scale_dtype": DType.FP32,
            "kv_policy": FixedPagedKVPolicy(block_size=256, storage_dtype=DType.INT8_PER_TOKEN_HEAD),
        }
        with Qwen35GGUFResidentSession(_MODEL, **kwargs) as target:
            target.select_prefill_quant("gguf_q4_k_m")
            with Qwen35GGUFResidentSession(_MODEL, shared_runner=target.runner, **kwargs) as reference:
                assert all(buf is None for buf in target.scratch.full_bf16_mirror_key_caches)
                yield target, reference


def _read(buffer, size=None):
    size = buffer.nbytes if size is None else size
    host = np.empty(size, dtype=np.uint8)
    copy_device_to_host(host_array_ptr(host), DeviceBuffer(buffer.ptr, size), size)
    return host


# A block verifies its rows together and plain decoding runs them one at a time, so
# the two round differently. Relative L2 distance of verified from serial state,
# worst layer, on gfx1151 with Q4_K_M:
#   Conv and recurrent: usually 0.02, up to 0.14 on some phrases, where plain decoding
#     also moves by 0.08 when only its prefill split changes. One row early or late
#     gives 0.42 or more, and so does one wrong token.
#   KV and its scales: at most 0.016. One wrong token gives 0.18 or more.
_LINEAR_STATE_BOUND = 0.2
_KV_BOUND = 0.05
# Largest single logit difference: at most 0.49 when healthy.
_SCORE_BOUND = 1.0
# After a whole 24-token reply. KV is at most 0.082 on the 19 prompts below; giving one
# cycle the linear state of the cycle before leaves 0.15 or more.
_REPLY_KV_BOUND = 0.12
# A generated token may trail plain decoding's best token only where the two nearly tie.
# One of the 456 tokens below does, by 0.071; the same corruption costs 1.4 to 39.
_TIE_BOUND = 0.5
_MAX_TIES = 2


def _distance(actual, expected, dtype, size):
    left, right = (_read(DeviceBuffer(b.ptr, size)).view(dtype).astype(np.float64)
                   for b in (actual, expected))
    assert np.isfinite(left).all() and np.isfinite(right).all()
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-30))


def _state_distances(target, reference):
    """Relative distance per state kind, worst layer first."""
    worst = {}

    def note(name, actual, expected, dtype, size):
        if actual is None:
            assert expected is None
            return
        worst[name] = max(worst.get(name, 0.0), _distance(actual, expected, dtype, size))

    left, right = target.scratch, reference.scratch
    for name in ("layer_conv_states", "layer_recurrent_states"):
        for actual, expected in zip(getattr(left, name), getattr(right, name), strict=True):
            note(name, actual, expected, np.float32, getattr(actual, "nbytes", 0))
    for name in ("full_key_caches", "full_value_caches"):
        for actual, expected in zip(getattr(left, name), getattr(right, name), strict=True):
            size = target.position * (getattr(actual, "nbytes", 0) // left.max_positions)
            note(name, actual, expected, np.int8, size)
    for actual, expected in zip(left.full_kv_scale_metadata, right.full_kv_scale_metadata, strict=True):
        for name in ("k_scale", "v_scale"):
            scale = getattr(actual, name, None)
            size = 0 if scale is None else target.position * 4 * scale.dtype.itemsize
            note(name, scale, getattr(expected, name, None), np.float32, size)
    return worst


def _assert_live_state(target, reference, *, exact=False, kv_bound=_KV_BOUND):
    """``exact`` asks for the same bytes, which only a restored snapshot gives."""
    assert target.position == reference.position
    distances = _state_distances(target, reference)
    assert distances
    for name, distance in distances.items():
        bound = _LINEAR_STATE_BOUND if name.startswith("layer_") else kv_bound
        assert distance <= (0 if exact else bound), distances


def test_state_bounds_detect_a_state_one_token_off(sessions):
    target, reference = sessions
    prompt = (9707, 11, 220, 264)
    root = int(target.prefill(prompt, use_bulk=False, return_logits=False).token_id)
    target.step(root, return_logits=False)
    reference.prefill(prompt + (root + 1,), use_bulk=False, return_logits=False)
    distances = _state_distances(target, reference)
    assert max(distances.values()) > 2 * _LINEAR_STATE_BOUND, distances
    with pytest.raises(AssertionError):
        _assert_live_state(target, reference)


def _step_scores(session, token):
    # A copy: the two sessions share one runner.
    return np.array(session.step(token, return_logits=True).logits, dtype=np.float32).reshape(-1)


def _assert_same_scores(actual, expected):
    assert float(np.abs(actual - expected).max()) < _SCORE_BOUND


def _replay_margins(reference, prompt, tokens):
    """How far below plain decoding's best token each of ``tokens`` scores.

    Every score follows ``tokens`` themselves, so a decision after a near-tie is
    judged on the text that was generated and not on the other continuation.
    """
    first = reference.prefill(prompt, use_bulk=True, return_logits=True).logits
    margins = []
    scores = np.array(first, dtype=np.float32).reshape(-1)
    for index, token in enumerate(tokens):
        margins.append(float(scores.max() - scores[token]))
        if index + 1 < len(tokens):
            scores = _step_scores(reference, token)
    return margins


@pytest.mark.parametrize("accepted", [0, 1, 3])
@pytest.mark.parametrize("graph", [False, True])
def test_int8_mtp_commit_matches_int8_ar(sessions, accepted, graph):
    _run_commit_case(sessions, accepted, graph, (9707, 11, 220, 264))


@pytest.mark.parametrize("position,graph", [(254, False), (254, True), (1022, False), (1280, True)])
def test_int8_mtp_commit_at_page_and_split_transitions(sessions, position, graph):
    from hipengine.loading import load_gguf_index
    from hipengine.tokenization.gguf import Qwen35GGUFTokenizer

    # Real text: on one repeated token the model amplifies rounding, and a healthy
    # block at 1,022 already differs by 0.21, close to what a wrong row gives.
    text = (Path(__file__).resolve().parents[1] / "LICENSE").read_text()
    tokens = Qwen35GGUFTokenizer.from_gguf_info(load_gguf_index(_MODEL)).encode(text)
    assert len(tokens) >= position
    _run_commit_case(sessions, 1, graph, tuple(int(token) for token in tokens[:position]))


def _run_commit_case(sessions, accepted, graph, prompt):
    target, reference = sessions
    bulk = len(prompt) > 4
    root = int(target.prefill(prompt, use_bulk=bulk, return_logits=False).token_id)
    assert root == int(reference.prefill(prompt, use_bulk=bulk, return_logits=False).token_id)
    oracle = []
    token = root
    for _ in range(3):
        token = int(reference.step(token, return_logits=False).token_id)
        oracle.append(token)
    candidates = list(oracle)
    if accepted < 3:
        candidates[accepted] = (candidates[accepted] + 1) % target.runner.vocab_size
    draft = DraftBatch(
        request_ids=(17,), candidate_tokens=tuple(candidates),
        parent_positions=tuple(len(prompt) + i for i in range(3)),
        draft_depths=(1, 2, 3), row_to_request=(17, 17, 17), mode="verify_chain",
    )
    batch = TargetVerifyBatch.from_draft(draft, root_tokens=(root,), root_positions=(len(prompt),))
    with Qwen35GGUFTransactionalVerifier(
        target, max_candidate_budget=3, quant="gguf_q4_k_m", target_verify_mode="native",
    ) as verifier:
        prepared = verifier.prepare(
            batch, transaction_id=1, graph_bucket=verifier.graph_bucket("int8", batch),
            remaining_decode=(4,), allow_graph=graph,
        )
        assert prepared.summary.accepted_counts == (accepted,)
        assert prepared.gpu_accept_match_cpu
        if graph:
            assert target.last_native_spec_target_submitted, target.last_native_spec_target_fallback_reason
        plan = TargetCommitPlan(
            transaction_id=1, request_ids=batch.request_ids,
            accepted_counts=prepared.summary.accepted_counts,
            commit_rows=prepared.summary.commit_rows, commit_tokens=prepared.summary.commit_tokens,
            commit_positions=prepared.summary.commit_positions, next_tokens=prepared.summary.next_tokens,
            candidate_counts=batch.candidate_counts, draft_depth=batch.draft_depth,
            tree_shape=batch.tree_shape, mode=batch.mode,
        )
        verifier.commit(prepared, plan)
        verifier.finish(prepared)
    reference.prefill(prompt, use_bulk=bulk, return_logits=False)
    reference.step(root, return_logits=False)
    for token in candidates[:accepted]:
        reference.step(token, return_logits=False)
    _assert_live_state(target, reference)
    # The bound has to reject the state of a neighbouring row, not only accept this one.
    correction = int(prepared.summary.next_tokens[0])
    expected = _step_scores(reference, correction)
    late = _state_distances(target, reference)
    assert min(late["layer_conv_states"], late["layer_recurrent_states"]) > _LINEAR_STATE_BOUND, late
    _assert_same_scores(_step_scores(target, correction), expected)


@pytest.mark.parametrize("graph", [False, True])
def test_int8_mtp_rollback_restores_live_payload_and_scales(sessions, graph):
    target, reference = sessions
    prompt = (9707, 11, 220, 264)
    root = int(target.prefill(prompt, use_bulk=False, return_logits=False).token_id)
    reference.prefill(prompt, use_bulk=False, return_logits=False)
    draft = DraftBatch(
        request_ids=(17,), candidate_tokens=(1, 2, 3),
        parent_positions=(4, 5, 6), draft_depths=(1, 2, 3),
        row_to_request=(17, 17, 17), mode="verify_chain",
    )
    batch = TargetVerifyBatch.from_draft(draft, root_tokens=(root,), root_positions=(4,))
    with Qwen35GGUFTransactionalVerifier(
        target, max_candidate_budget=3, quant="gguf_q4_k_m", target_verify_mode="native",
    ) as verifier:
        prepared = verifier.prepare(
            batch, transaction_id=2, graph_bucket=verifier.graph_bucket("rollback", batch),
            remaining_decode=(4,), allow_graph=graph,
        )
        verifier.rollback(prepared)
    _assert_live_state(target, reference, exact=True)
    np.testing.assert_array_equal(
        target.step(root, return_logits=True).logits,
        reference.step(root, return_logits=True).logits,
    )


def _prompts():
    root = Path(__file__).resolve().parents[1] / "benchmarks/prompts"
    rows = []
    for filename in ("mtpbench-code-general-ja.jsonl", "gdn-prefill-category-heldouts.jsonl"):
        rows.extend(json.loads(line) for line in (root / filename).read_text().splitlines() if line.strip())
    return rows


@pytest.fixture(scope="module")
def provider(sessions):
    target, _ = sessions
    value = Qwen35GGUFNextNDraftProvider.from_model(
        _MODEL, max_positions=target.scratch.max_positions, max_requests=1,
        runtime=target.runtime,
        borrowed_fallback_weights=borrow_qwen35_gguf_nextn_fallback_weights(target),
    )
    try:
        yield value
    finally:
        value.close()


@pytest.mark.parametrize("prompt_row", _prompts(), ids=lambda row: row["id"])
def test_int8_real_nextn_matches_ar_category_suite(sessions, provider, prompt_row):
    from hipengine.loading import load_gguf_index
    from hipengine.tokenization.gguf import Qwen35GGUFTokenizer

    target, reference = sessions
    tokenizer = Qwen35GGUFTokenizer.from_gguf_info(load_gguf_index(_MODEL))
    text = "\n".join(message["content"] for message in prompt_row["messages"])
    prompt = tuple(tokenizer.encode(text))
    length = 24
    with Qwen35GGUFMTPDecodeSession(
        target, provider, candidate_budget=3, quant="gguf_q4_k_m", target_verify_mode="native",
    ) as decoder:
        result = decoder.generate(prompt, max_new_tokens=length, use_bulk_prefill=True, prefill_draft=True)
        repeat = decoder.generate(prompt, max_new_tokens=length, use_bulk_prefill=True, prefill_draft=True)
    # The same request takes the same schedule, so it must give the same tokens.
    assert repeat.token_ids == result.token_ids
    # Block and serial decoding round differently, so a near-tie may go the other way.
    # Everything after it is still judged, on the text that was generated.
    margins = _replay_margins(reference, prompt, result.token_ids)
    assert margins[0] == 0, "the first token comes from the same prefill"
    ties = [(index, round(margin, 3)) for index, margin in enumerate(margins) if margin]
    assert len(ties) <= _MAX_TIES and max(margins) < _TIE_BOUND, ties
    # The replay ends on the same tokens, so the committed state must agree too.
    _assert_live_state(target, reference, kv_bound=_REPLY_KV_BOUND)
    assert result.cycles > 0
    assert result.gpu_accept_match_cpu
