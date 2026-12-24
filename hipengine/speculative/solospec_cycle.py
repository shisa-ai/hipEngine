"""SoloSpec target-corrected greedy cycle over the Qwen3.5/3.8 GGUF session.

The released SoloSpec adapter drafts a chain with a bidirectional LoRA pass over
the target's own weights; the target verifies ``[pending] + drafts`` causally
with LoRA off. The accepted prefix plus the corrected token are committed via
the captured linear-state row, without replaying the accepted prefix. Every
emitted token is the verifier's own greedy choice. The verifier's kernels round
differently from one-row decoding, so a near-tie can resolve differently.
"""
from __future__ import annotations

import time

from hipengine.runtime.qwen35_gguf_solospec import propose_draft_block


def run_solospec_cycle(*args, **kwargs) -> dict:
    """Consume the same bounded steps used by serving."""
    result = None
    for update in iter_solospec_cycle(*args, **kwargs):
        if update is not None:
            result = update
    return result


def iter_solospec_cycle(
    session,
    lora_state,
    *,
    prompt_ids,
    max_new_tokens,
    width: int = 8,
    mask_token_id: int = 248063,
    stop_ids=(),
    eos_token_id=None,
    ignore_eos: bool = False,
):
    width = int(width)
    if width < 2:
        raise ValueError("SoloSpec draft width must be at least 2")
    max_new_tokens = int(max_new_tokens)
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    stop_ids = frozenset(int(token) for token in stop_ids)
    n_draft = width - 1

    session.reset()
    prefill = session.prefill(
        list(prompt_ids),
        return_logits=False,
        capture_hidden_seed_fp32=True,
    )
    pending = int(prefill.token_id)
    yield None  # Let the service handle cancellation after prefill.

    output_ids: list[int] = []
    produced_total = 0
    accepted_sum = 0  # drafts this cycle committed
    matched_sum = 0  # drafts equal to the target's choice, also past a stop or the limit
    draft_count = 0
    graph_verify_cycles = 0
    finish_reason = "length"
    stopped_eos = None
    elapsed = 0.0
    draft_seconds = 0.0
    verify_seconds = 0.0
    commit_seconds = 0.0
    while produced_total < max_new_tokens:
        t0 = time.perf_counter()
        start_pos = int(session.position)
        draft_start = time.perf_counter()
        proposal = propose_draft_block(
            session,
            pending,
            width=width,
            mask_token_id=int(mask_token_id),
            lora_state=lora_state,
        )
        draft_seconds += time.perf_counter() - draft_start
        drafts = [int(token) for token in proposal.proposal_token_ids]
        if len(drafts) != n_draft:
            raise RuntimeError(
                f"SoloSpec draft proposal returned {len(drafts)} tokens; "
                f"expected {n_draft}"
            )
        verify_start = time.perf_counter()
        verified = session.verify_target_block(
            [pending] + drafts,
            bulk_attention_mode="native",
            row_lm_head=True,
            capture_linear_state_rows=True,
            defer_linear_state_commit=True,
        )
        verify_seconds += time.perf_counter() - verify_start
        if bool(getattr(session, "last_native_spec_target_submitted", False)):
            graph_verify_cycles += 1
        target_rows = [int(token) for token in verified.token_ids]
        if len(target_rows) != width:
            raise RuntimeError(
                f"SoloSpec verify returned {len(target_rows)} rows; expected {width}"
            )

        max_accept = max_new_tokens - produced_total
        k = 0
        for j in range(n_draft):
            if k + 1 >= max_accept:
                break
            if target_rows[j] != drafts[j]:
                break
            k += 1

        accepted_tokens = [pending] + drafts[:k]
        emitted_this_cycle = 0
        for token in accepted_tokens:
            if produced_total >= max_new_tokens:
                break
            output_ids.append(token)
            produced_total += 1
            emitted_this_cycle += 1
            if token in stop_ids or (
                not ignore_eos
                and eos_token_id is not None
                and token == int(eos_token_id)
            ):
                finish_reason = "stop"
                stopped_eos = token
                break
        if emitted_this_cycle <= 0:
            raise RuntimeError("SoloSpec cycle emitted no tokens before length limit")

        # Commit the state after the last emitted token. Normally that is
        # accepted row k; when a stop token lands inside the accepted prefix it
        # is the stop row, so committed state matches the emitted prefix.
        commit_row = emitted_this_cycle - 1
        commit_start = time.perf_counter()
        session.commit_verified_prefix(emitted_this_cycle, start=start_pos)
        commit_seconds += time.perf_counter() - commit_start
        pending = int(target_rows[commit_row])
        accepted_sum += emitted_this_cycle - 1
        matched_sum += next(
            (j for j in range(n_draft) if target_rows[j] != drafts[j]), n_draft)
        draft_count += 1
        elapsed += time.perf_counter() - t0
        finished = finish_reason == "stop" or produced_total >= max_new_tokens
        if finished:
            break
        yield {
            "output_ids": list(output_ids),
            "elapsed_s": elapsed,
            "draft_forwards": draft_count,
            "graph_verify_cycles": graph_verify_cycles,
            "mean_acceptance": accepted_sum / (draft_count * n_draft),
            "finished": False,
        }

    yield {
        "finished": True,
        "output_ids": output_ids,
        "tokens_per_s": len(output_ids) / elapsed if elapsed else 0.0,
        "elapsed_s": elapsed,
        "mean_acceptance": (
            accepted_sum / (draft_count * n_draft) if draft_count else 0.0
        ),
        "accepted_per_draft": accepted_sum / draft_count if draft_count else 0.0,
        "draft_forwards": draft_count,
        "graph_verify_cycles": graph_verify_cycles,
        "diagnostics": {
            "accepted_draft_tokens": accepted_sum,
            "matched_draft_tokens": matched_sum,
            "proposed_draft_tokens": draft_count * n_draft,
            "draft_s": draft_seconds,
            "verify_s": verify_seconds,
            "commit_s": commit_seconds,
        },
        "finish_reason": finish_reason,
        "eos_token_id": stopped_eos,
    }
