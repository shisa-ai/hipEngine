"""Flash-Next MTP with greedy proposals and target-distribution verification."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Generator

from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.finish import finish_details_with_sampling_state, held_tokens, visible_tokens
from hipengine.generation.qwen4_exp_mtp_stages import (
    Qwen4ExpMTPProposal,
    consume_proposal_rows,
    prepare_proposal,
    verify_proposal_rows,
)
from hipengine.generation.qwen4_exp_profiles import QWEN4_35B_A3B_QUANT
from hipengine.generation.registry import (
    DecodeState,
    FinishDetails,
    GenerationOutput,
    GenerationRequest,
    GenerationStreamChunk,
    GenerationTelemetry,
    TokenLogprob,
)
from hipengine.generation.sampling import RowSamplingState, plan_sampler
from hipengine.generation.speculative_controls import (
    TARGET_DISTRIBUTION_CONTROLS,
    ControlSupport,
)
from hipengine.loading.gguf import GGUFReader, discover_gguf_files
from hipengine.loading.qwen4_exp_mtp_gguf import build_qwen4_exp_mtp_gguf_map
from hipengine.loading.qwen4_exp_mtp_materialize import (
    Qwen4ExpMTPResidentWeights,
    materialize_qwen4_exp_mtp_weights,
    plan_qwen4_exp_mtp_residency,
)
from hipengine.runtime.qwen4_exp_mtp import Qwen4ExpGGUFMTPDraftRunner
from hipengine.speculative.accounting import (
    record_autoregressive_step,
    record_speculative_outputs,
    speculative_output_accounting,
)
from hipengine.speculative.draft_policy import COPIED_DRAFTS, ChainPolicy, CopyDrafts
from hipengine.speculative.registry import (
    SpeculativeProviderConfig,
    SpeculativeProviderKey,
    register_speculative_provider,
)

_PROVIDER = "qwen4_exp_mtp"
# The depth an omitted caller gets. The adapter accepts 1..4; the registration
# carries this default so server capability reads need no load.
_DEFAULT_CANDIDATE_BUDGET = 4
# Why a scheduler-selected K0 step ran autoregressively. This provider has no
# planner of its own: the caller's per-step budget is the plan, and zero means
# a target-only step, so that is the reason the accounting block reports.
_K0_STEP_REASON = "scheduler_k0"


# How deep a request drafts at the default depth. The head is surer than it is right: of the chains that it gives
# 0.85, about half are right, and one more draft with its row is worth its time from about there.
CHAIN_POLICY = ChainPolicy(draft_on=0.8, check=0.6)


@dataclass(frozen=True)
class Qwen4ExpMTPCycle:
    start_position: int
    candidates: tuple[int, ...]
    accepted: int
    mismatch_token: int | None
    committed_position: int


@dataclass(frozen=True)
class Qwen4ExpMTPProgress:
    """One committed step of a Qwen4Exp MTP generation.

    ``token_ids`` are the tokens this step newly committed, never the running
    total. The initial root-token step and scheduler-selected K0 steps carry
    ``cycle=None``; speculative steps carry one :class:`Qwen4ExpMTPCycle`.
    ``finished`` marks the last step the iterator emits.
    """

    token_ids: tuple[int, ...]
    cycle: Qwen4ExpMTPCycle | None
    finished: bool
    token_logprobs: tuple[TokenLogprob, ...] = ()


class Qwen4ExpMTPTextProvider:
    """Deterministic proposals verified by raw argmax or processed target draws.

    For a deterministic draft q=delta(candidate), drawing x from p and accepting
    iff x==candidate is exact: acceptance has mass p(candidate), and a mismatch
    is already distributed as p conditioned on x!=candidate (the residual).
    No extra acceptance RNG or draft probabilities are required. Only consumed
    rows advance the request's sampler; uncommitted verifier rows do not.
    """

    provider_name = _PROVIDER
    max_candidate_budget = COPIED_DRAFTS
    controls = ControlSupport((*TARGET_DISTRIBUTION_CONTROLS, "grammar"), processed=True)
    supports_grammar = True

    def __init__(
        self,
        *,
        target_generator: Any,
        config: SpeculativeProviderConfig,
        draft_runner: Any | None = None,
        draft_resident: Qwen4ExpMTPResidentWeights | None = None,
    ) -> None:
        self.target_generator = target_generator
        self.config = config
        self.candidate_budget = int(config.candidate_budget)
        if not 1 <= self.candidate_budget <= self.max_candidate_budget:
            raise ValueError(
                f"{self.provider_name} candidate budget must be in 1..{self.max_candidate_budget}")
        self._resident = draft_resident
        self._owns_resident = draft_resident is None
        self._owns_runner = draft_runner is None
        self.closed = False
        self.last_cycles: tuple[Qwen4ExpMTPCycle, ...] = ()
        if draft_runner is None:
            paths = discover_gguf_files(Path(config.draft_model))
            readers = tuple(GGUFReader(path) for path in paths)
            model_map = build_qwen4_exp_mtp_gguf_map(
                tuple(reader.info for reader in readers)
            )
            plan = plan_qwen4_exp_mtp_residency(model_map)
            self._resident = materialize_qwen4_exp_mtp_weights(
                readers,
                plan=plan,
                backend=target_generator.backend,
                runtime=target_generator.runner.runtime,
            )
            try:
                draft_runner = Qwen4ExpGGUFMTPDraftRunner(
                    self._resident,
                    target_config=target_generator.runner.config,
                    max_sequence_length=int(target_generator.runner.max_sequence_length),
                    backend=target_generator.backend,
                    runtime=target_generator.runner.runtime,
                )
                # The draft layer is a c1 H256 QSA decode consumer, so it runs
                # the target's plan-published ordered decode prerequisite and
                # its ordered-v2 decision rather than a process-wide switch of
                # its own.
                draft_runner.mtp_eh_prefill = bool(getattr(target_generator, 'mtp_eh_prefill', False))
                draft_runner.qsa_ordered_decode = bool(
                    getattr(target_generator.runner, "qsa_ordered_decode", False)
                )
                draft_runner.qsa_ordered_decode_v2 = bool(
                    getattr(target_generator.runner, "qsa_ordered_decode_v2", False)
                )
            except Exception:
                self._resident.close()
                self._resident = None
                raise
        self.draft = draft_runner

    @property
    def max_drafts(self) -> int:
        """Most drafts of one check. At the default depth, copied text may be longer than a drafted chain.

        A depth that somebody asked for, or one that may not adapt, is exact.
        """

        return max(self.candidate_budget, COPIED_DRAFTS) if self.chooses_depth else self.candidate_budget

    @property
    def chooses_depth(self) -> bool:
        """Whether the drafter may choose how many drafts to check. Nobody has asked for a depth then."""

        return bool(getattr(self.target_generator, "speculative_candidate_budget_is_default", False)
                    and self.config.adaptive_depth)

    def begin_draft_vocabulary(self, draft_runner) -> None:
        begin = getattr(draft_runner, "begin_draft_vocabulary", None)
        if not callable(begin):
            return
        if not hasattr(self, "_draft_special_ids"):
            tokenizer = self.target_generator.tokenizer
            ids = {index for index, kind in enumerate(getattr(tokenizer, "token_types", ()))
                   if kind in (2, 3, 4)}
            for name in ("bos_token_id", "eos_token_id", "padding_token_id"):
                token = getattr(tokenizer, name, None)
                if token is not None:
                    ids.add(int(token))
            extra = getattr(tokenizer, "_extra_special_ids", None)
            if callable(extra):
                ids.update(extra())
            self._draft_special_ids = tuple(sorted(ids))
        begin(self._draft_special_ids)

    def capabilities(self) -> dict[str, Any]:
        return {
            "provider_name": self.provider_name,
            "attachment_mode": "model_attached",
            "supported_modes": ["verify_chain"],
            # The verify forwards the sampled token plus every draft.
            "max_verifier_rows": self.max_drafts + 1,
            "transaction_mode": "serial_exact_target_verify",
            "strict_fallback": "target_ar",
            "candidate_budget": self.candidate_budget,
            "context_limit": int(self.draft.max_sequence_length),
            "streaming_mode": "committed_tokens",
            "resident_streaming_mode": "committed_tokens",
            **self.controls.as_capabilities(),
            "compatibility_guard": "target_distribution_bf16_c1",
            "sampling_algorithm": "target_draw_match_deterministic_draft",
        }

    def _validate_sampling(self, request: GenerationRequest) -> None:
        plan_sampler(request)  # Validate before any model work, including max_tokens=0.
        if request.row_seeds and len(request.row_seeds) != len(request.prompts):
            raise ValueError("row_seeds must have one entry per prompt")
        self.controls.require(request, provider="Qwen4Exp MTP")

    def generate_detailed(self, request: GenerationRequest) -> list[GenerationOutput]:
        self._require_open()
        self._validate_sampling(request)
        outputs = [self._generate_one(prompt, request, row_index=index)
                   for index, prompt in enumerate(request.prompts)]
        return outputs

    def iter_generate(
        self,
        prompt: Any,
        request: GenerationRequest,
        *,
        target: Any | None = None,
        draft: Any | None = None,
        prefill_result: Any | None = None,
        draft_primed: bool = False,
        row_index: int = 0,
        sampling_state: RowSamplingState | None = None,
        grammar: Any | None = None,
    ) -> Generator[Qwen4ExpMTPProgress, int | None, GenerationOutput]:
        """Yield one committed MTP step at a time and return the final output.

        Lazy: creating the iterator performs no model work. The first step is
        the initial root token with ``cycle=None``; by default each later step
        is one existing verification cycle plus its committed tokens.
        After the step carrying ``finished=True``, the next ``next()`` raises
        ``StopIteration`` whose value is the complete ``GenerationOutput`` with
        the usual telemetry.

        ``target`` and ``draft`` are request-owned overrides for the loaded
        owners; the provider never swaps ``target_generator.runner`` or
        ``draft``. ``prefill_result`` reuses an existing target prefill and
        ``draft_primed=True`` reuses an already primed draft cursor. After each
        yield, ``send(k)`` selects the next cycle's candidate budget (zero is a
        target-only step with draft catchup). ``next()`` retains the configured
        budget. The scheduler owns cancellation rollback around a step and may
        pass its request-owned sampler and grammar for transactional snapshots.
        """

        self._require_open()
        self._validate_sampling(request)
        raise_if_generation_deadline_expired(request)
        token_ids = (
            [int(token) for token in prompt]
            if not isinstance(prompt, str)
            else [int(token) for token in self.target_generator.tokenizer.encode(prompt)]
        )
        if not token_ids:
            raise ValueError("Qwen4Exp MTP prompt produced no token IDs")
        target_runner = self.target_generator.runner if target is None else target
        draft_runner = self.draft if draft is None else draft
        capacity = min(
            int(target_runner.max_sequence_length),
            int(draft_runner.max_sequence_length),
        )
        if len(token_ids) + request.max_tokens > capacity:
            raise ValueError(
                "Qwen4Exp MTP request exceeds the admitted target/draft context "
                f"capacity ({capacity} tokens)"
            )
        # Shared AR sampler semantics, with one independent state per iterator.
        from hipengine.generation.qwen4_exp_gguf import _sampling_state, _token_finish

        sampling_state = sampling_state if sampling_state is not None else _sampling_state(request, token_ids, row_index)
        if grammar is None and request.grammar is not None:
            grammar = self.target_generator._grammar_session(request)
        controlled = sampling_state is not None
        sampler_mode = (
            "sampled_speculative_mtp" if request.temperature > 0 else
            "processed_speculative_mtp" if controlled else "greedy_speculative_mtp"
        )
        native_sampled = False
        native_params = request
        if controlled and request.temperature > 0:
            from hipengine.generation.qwen4_exp_gguf import _native_sampler_params
            native_params = _native_sampler_params(request, self.target_generator.tokenizer)
            native_sampled = (
                not sampling_state.has_token_text_constraint
                and not sampling_state.has_forced_tokens
                and not bool(getattr(request, "forced_tokens_pending", ()))
                and not bool(getattr(request, "post_thinking_forced_tokens_pending", ()))
                and not tuple(getattr(request, "force_sequence_completion_token_sequences", ()) or ())
                and callable(getattr(target_runner, "sample_native", None))
                and (
                    grammar is None
                    or callable(getattr(target_runner, "sample_native_with_grammar", None))
                )
                and (
                    not hasattr(target_runner, "verify_target_block_state_rows")
                    or callable(getattr(target_runner, "sample_verify_row_native", None))
                )
            )
            if native_sampled:
                from hipengine.generation.sampling import supports_native_gpu_sampling
                native_sampled = bool(supports_native_gpu_sampling(native_params))
        token_logprobs: list[TokenLogprob] = []
        capture_kwargs = {"capture_logits": not native_sampled} if controlled else {}

        def select(result):
            if not controlled:
                return int(result.token_id)
            if native_sampled:
                if getattr(result, "native_sample", None) is None:
                    mask = None if grammar is None else grammar.compute_mask_words()
                    row_index = getattr(result, "row_index", None)
                    if row_index is not None:
                        sample = target_runner.sample_verify_row_native(
                            int(row_index), native_params, sampling_state,
                            grammar_mask_words=mask,
                        )
                    elif mask is not None:
                        sample = target_runner.sample_native_with_grammar(
                            native_params, sampling_state, mask,
                        )
                    else:
                        sample = target_runner.sample_native(native_params, sampling_state)
                    sample = getattr(sample, "native_sample", None) or sample
                    result = SimpleNamespace(
                        token_id=int(sample.token_id), logits=None, native_sample=sample,
                    )
                return self.target_generator._controlled_token(
                    result, request, grammar, sampling_state, token_logprobs,
                )
            if getattr(result, "logits", None) is None:
                raise ValueError("processed Qwen4Exp MTP requires target logits")
            return self.target_generator._controlled_token(
                result, request, grammar, sampling_state, token_logprobs,
            )

        if request.max_tokens == 0:
            return GenerationOutput(
                text="",
                generated_token_ids=(),
                finish_details=FinishDetails(
                    reason="length", length_limit=0, sampler_mode=sampler_mode
                ),
            )

        phase_ms: dict[str, float] = {}
        phase_calls: dict[str, int] = {}

        def record_phase(name: str, started: float) -> None:
            phase_ms[name] = phase_ms.get(name, 0.0) + (
                time.perf_counter() - started
            ) * 1_000.0
            phase_calls[name] = phase_calls.get(name, 0) + 1

        # The target can leave out the last layer's output for a drafter that reads only taps.
        reads_hidden = getattr(draft_runner, "reads_hidden", True)
        prefill_started = time.perf_counter()
        if prefill_result is None:
            prefill_kwargs = dict(capture_kwargs)
            if callable(getattr(draft_runner, "prime_prompt_device_chunk", None)):
                draft_runner.reset()
                previous_hidden = None

                def consume_hidden(tokens, buffer):
                    nonlocal previous_hidden
                    previous_hidden = draft_runner.prime_prompt_device_chunk(
                        tokens, buffer, previous_hidden=previous_hidden,
                        check_cancelled=lambda: raise_if_generation_deadline_expired(request),
                        stands_at=len(token_ids),
                    )
                    return previous_hidden

                prefill_kwargs["hidden_seed_consumer"] = consume_hidden
                draft_primed = True
            result = target_runner.prefill(token_ids, capture_hidden_seeds=reads_hidden, **prefill_kwargs)
            record_phase("target_and_draft_prefill" if "hidden_seed_consumer" in prefill_kwargs
                         else "target_prefill_hidden_export", prefill_started)
        else:
            # The caller already prefilled this prompt; reuse those hidden rows
            # and the cursor they left behind instead of prefilling twice.
            result = prefill_result
        if reads_hidden and (result.hidden_seeds is None or result.hidden_seed is None):
            raise RuntimeError("Qwen4Exp target did not expose MTP hidden rows")
        if controlled and not native_sampled and getattr(result, "logits", None) is None:
            raise ValueError("processed Qwen4Exp MTP prefill requires target logits")
        if not draft_primed:
            draft_runner.prime_prompt(token_ids, result.hidden_seeds)
        if int(target_runner.position) != int(draft_runner.position):
            raise RuntimeError("Qwen4Exp target/draft prompt cursors diverged")

        self.begin_draft_vocabulary(draft_runner)
        committed_history = list(token_ids)
        committed_generated = 0
        copies = CopyDrafts(
            token_ids, sampled=request.temperature > 0, tokenizer=self.target_generator.tokenizer)
        can_copy = callable(getattr(draft_runner, "read_checked_tokens", None))
        generated: list[int] = [select(result)]
        root_token = generated[0]
        root_hidden = result.hidden_seed
        cycles: list[Qwen4ExpMTPCycle] = []
        # One duck-typed row object per iterator. The shared accounting helper
        # writes its counters as attributes and this iterator's terminal
        # telemetry is the only place they are published, so concurrent
        # requests on one provider never share a record.
        accounting = SimpleNamespace()
        accounting.mtp2_requested_budget = self.candidate_budget
        accounting.mtp2_candidate_budget = self.candidate_budget
        default_eos = int(self.target_generator.tokenizer.eos_token_id)
        finish = _token_finish(request, generated, grammar, default_eos)

        next_budget = yield Qwen4ExpMTPProgress(
            token_ids=(root_token,),
            cycle=None,
            finished=finish is not None,
            token_logprobs=tuple(token_logprobs),
        )

        # One prefill-shaped verify pass per cycle when supported; serial
        # steps remain necessary for external runners and single-token tails.
        batched_verify = hasattr(target_runner, "verify_target_block_state_rows")
        while finish is None:
            step_start = len(generated)
            raise_if_generation_deadline_expired(request)
            remaining = request.max_tokens - len(generated)
            most = self.max_drafts
            if isinstance(next_budget, tuple):
                next_budget, most = next_budget
            elif next_budget is not None:
                most = int(next_budget)  # Whoever sends a depth without a ceiling means that depth.
            selected_budget = self.candidate_budget if next_budget is None else int(next_budget)
            if not 0 <= selected_budget <= self.candidate_budget:
                raise ValueError("scheduler candidate budget exceeds provider bounds")
            if selected_budget == 0:
                if int(target_runner.position) != int(draft_runner.position):
                    raise RuntimeError("Qwen4Exp target/draft cursors diverged before K0")
                catchup_started = time.perf_counter()
                if not getattr(self, 'uses_mixed_taps', False):
                    draft_runner.forward(
                        root_token, root_hidden, capture_logits=False,
                        capture_hidden_seed=False, capture_token_id=False, run_head=False,
                    )
                record_phase("draft_k0_catchup", catchup_started)
                target_started = time.perf_counter()
                verified = target_runner.step(root_token, capture_hidden_seed=True, **capture_kwargs)
                if getattr(self, 'uses_mixed_taps', False):
                    draft_runner.trim(int(target_runner.position))
                record_phase("target_k0", target_started)
                if verified.hidden_seed is None:
                    raise RuntimeError("Qwen4Exp target did not expose K0 hidden row")
                if int(target_runner.position) != int(draft_runner.position):
                    raise RuntimeError("Qwen4Exp target/draft cursors diverged after K0")
                root_token = select(verified)
                root_hidden = verified.hidden_seed
                generated.append(root_token)
                finish = _token_finish(request, generated, grammar, default_eos)
                # A K0 step emits autoregressive output while the request is
                # still owned by the plan. It is not a fallback unless
                # speculative output came first, which the helper decides from
                # the output position.
                record_autoregressive_step(
                    accounting,
                    plan_reason=_K0_STEP_REASON,
                    emitted_tokens=len(generated) - step_start,
                    output_position=step_start,
                )
                next_budget = yield Qwen4ExpMTPProgress(
                    token_ids=(root_token,), cycle=None,
                    finished=finish is not None,
                    token_logprobs=tuple(token_logprobs[step_start:]),
                )
                continue
            # A batched cycle commits up to budget + 1 tokens (the row after the
            # last draft is a bonus), so leave that row of headroom.
            bonus_row = batched_verify and remaining >= 2
            budget = min(
                selected_budget, remaining - 1 if bonus_row else remaining,
                7 if bonus_row else remaining,
            )
            start_position = int(target_runner.position)
            proposal_started = time.perf_counter()
            committed_history.extend(generated[committed_generated:])
            committed_generated = len(generated)
            prepare_vocab = getattr(draft_runner, "prepare_draft_vocabulary", None)
            if callable(prepare_vocab):
                prepare_vocab(committed_history, anchor=root_token)
            # After a short match the head is right more often than the copied text.
            copied = copies.propose(
                generated, min(most, remaining - 1), sure=True) if can_copy and bonus_row else ()
            if len(copied) < budget:
                copied = ()
            if copied and int(draft_runner.position) != start_position:
                raise RuntimeError("Qwen4Exp target/draft cursors diverged before a copy")
            # The discrete production plan already paces a lone request by
            # committed acceptance. Its wider ceiling is for copies, not a
            # second controller overriding the scheduler's neural depth.
            policy = CHAIN_POLICY if (
                not getattr(self.target_generator, "mtp_adaptive_depth", False)
                and most > self.candidate_budget and bonus_row
                and getattr(draft_runner, "gives_probabilities", False)
            ) else None
            if policy is not None:
                budget = min(policy.max_drafts, most, remaining - 1)
            root_before = root_hidden
            proposal = Qwen4ExpMTPProposal(start_position, root_token, copied) if copied else prepare_proposal(
                draft_runner,
                start_position=start_position,
                root_token=root_token,
                target_hidden_seed=root_hidden,
                draft_n_max=budget,
                policy=policy,
                # Device-resident deterministic proposals, the same explicit
                # contract mixed resident serving uses: the draft returns token
                # ids only. The target still scores the full vocabulary and owns
                # every output decision, and the runner keeps its full-output
                # interface for diagnostic callers that need the logits.
                compact_output=True,
            )
            record_phase("proposal", proposal_started)
            # The drafter does not run for a copy, and its last timings are of an earlier cycle.
            for name, elapsed_ms in ({} if copied else getattr(
                draft_runner, "last_proposal_stage_timings_ms", {}
            )).items():
                phase_ms[name] = phase_ms.get(name, 0.0) + float(elapsed_ms)
            candidates = proposal.candidates
            accepted = 0
            mismatch: int | None = None
            serial_candidates = candidates
            if not candidates:
                # Not even the first draft was worth a check. The drafter has read the root token.
                verify_started = time.perf_counter()
                verified = target_runner.step(root_token, capture_hidden_seed=True, **capture_kwargs)
                record_phase("target_verify", verify_started)
                if verified.hidden_seed is None:
                    raise RuntimeError("Qwen4Exp target verify row has no hidden seed")
                root_hidden, root_token = verified.hidden_seed, select(verified)
                generated.append(root_token)
                finish = _token_finish(request, generated, grammar, default_eos)
            if bonus_row and candidates:
                # Rows [root, c1 .. cn] score every candidate: row i's target
                # token checks candidate i, the first mismatch ends the cycle
                # with the target's own token for that row, and when every
                # candidate matches the last row is one more (bonus) token.
                # Verification and acceptance are separate stages so a shared
                # target executor can supply the row results later.
                serial_candidates = ()
                verify_started = time.perf_counter()
                rows = verify_proposal_rows(
                    target_runner, proposal, capture_kwargs=capture_kwargs
                )
                record_phase("target_verify", verify_started)
                acceptance_started = time.perf_counter()
                acceptance = consume_proposal_rows(
                    proposal,
                    rows,
                    prior_tokens=tuple(generated),
                    select=select,
                    finish_for=lambda ids: _token_finish(
                        request, ids, grammar, default_eos
                    ),
                )
                target_runner.commit_target_block_rows(acceptance.consumed_rows)
                if copied:
                    taken = acceptance.consumed_rows
                    draft_runner.read_checked_tokens(
                        (proposal.root_token, *copied)[:taken], rows.hidden_seeds[:taken], root_before)
                elif acceptance.consumed_rows == rows.rows and not getattr(self, 'uses_mixed_taps', False):
                    # Every draft matched and the bonus row was committed: the
                    # draft has consumed root .. c(n-1), so it also takes cn,
                    # with the target's hidden row that produced it.
                    draft_runner.forward(
                        candidates[-1], rows.hidden_seeds[len(candidates) - 1],
                        capture_logits=False, capture_hidden_seed=False,
                        capture_token_id=False, run_head=False,
                    )
                generated.extend(acceptance.tokens)
                accepted = acceptance.accepted
                mismatch = acceptance.mismatch_token
                finish = acceptance.finish
                root_token = acceptance.root_token
                root_hidden = acceptance.root_hidden
                record_phase("acceptance_control", acceptance_started)
            for candidate in serial_candidates:
                raise_if_generation_deadline_expired(request)
                verify_started = time.perf_counter()
                verified = target_runner.step(root_token, capture_hidden_seed=True, **capture_kwargs)
                record_phase("target_verify", verify_started)
                acceptance_started = time.perf_counter()
                if verified.hidden_seed is None:
                    raise RuntimeError("Qwen4Exp target verify row has no hidden seed")
                truth = select(verified)
                root_hidden = verified.hidden_seed
                root_token = truth
                generated.append(truth)
                if truth == candidate:
                    accepted += 1
                else:
                    mismatch = truth
                finish = _token_finish(request, generated, grammar, default_eos)
                should_stop = mismatch is not None or finish is not None
                record_phase("acceptance_control", acceptance_started)
                if should_stop:
                    break
            trim_started = time.perf_counter()
            draft_runner.trim(int(target_runner.position))
            record_phase("draft_commit_or_rollback", trim_started)
            if copied:
                copies.observe(accepted)
            cycles.append(
                Qwen4ExpMTPCycle(
                    start_position=start_position,
                    candidates=candidates,
                    accepted=accepted,
                    mismatch_token=mismatch,
                    committed_position=int(target_runner.position),
                )
            )
            # Attribute this cycle's committed output, never its proposals: the
            # tokens appended above are the accepted drafts plus the target's
            # own correction or bonus token, and a cycle cut short by a stop
            # sequence or the output horizon appended fewer than its budget
            # allows.
            record_speculative_outputs(
                accounting,
                candidate_count=len(candidates),
                accepted_count=accepted,
                visible_count=len(generated) - step_start,
                output_position=step_start,
            )
            next_budget = yield Qwen4ExpMTPProgress(
                token_ids=tuple(generated[step_start:]),
                cycle=cycles[-1],
                finished=finish is not None,
                token_logprobs=tuple(token_logprobs[step_start:]),
            )
        self.last_cycles = tuple(cycles)
        proposed = sum(len(cycle.candidates) for cycle in cycles)
        accepted = sum(cycle.accepted for cycle in cycles)
        diagnostics: dict[str, Any] = {
            "speculative_provider": self.provider_name,
            "candidate_budget": self.candidate_budget,
            "proposed_draft_tokens": proposed,
            "accepted_draft_tokens": accepted,
            "draft_acceptance": (
                float(accepted / proposed) if proposed else 0.0
            ),
            "cycles": [
                {
                    "start_position": cycle.start_position,
                    "candidates": list(cycle.candidates),
                    "accepted": cycle.accepted,
                    "mismatch_token": cycle.mismatch_token,
                    "committed_position": cycle.committed_position,
                }
                for cycle in cycles
            ],
            "target_verify": (
                "batched_state_rows" if batched_verify else "serial_exact"
            ),
            "sampling_algorithm": (
                "target_draw_match_deterministic_draft" if controlled else "raw_argmax_match"
            ),
            "prompt_lookup": copies.diagnostics(),
            "draft_rollback": "cursor_trim",
            "draft_vocabulary": (
                draft_runner.draft_vocabulary_diagnostics()
                if callable(getattr(draft_runner, "draft_vocabulary_diagnostics", None)) else {}
            ),
            "target_hidden_handoff": "device_hc_mixed" if getattr(self, 'uses_mixed_taps', False) else "host",
            "phase_census": {
                "cycles": len(cycles),
                "target_verify_rows": phase_calls.get("target_verify", 0),
                "target_and_draft_prefill": {
                    "calls": phase_calls.get("target_and_draft_prefill", 0),
                    "ms": phase_ms.get("target_and_draft_prefill", 0.0),
                },
                "target_prefill_hidden_export": {
                    "calls": phase_calls.get("target_prefill_hidden_export", 0),
                    "ms": phase_ms.get("target_prefill_hidden_export", 0.0),
                },
                "proposal": {
                    "calls": phase_calls.get("proposal", 0),
                    "ms": phase_ms.get("proposal", 0.0),
                },
                "target_verify": {
                    "calls": phase_calls.get("target_verify", 0),
                    "ms": phase_ms.get("target_verify", 0.0),
                    "includes_hidden_export": True,
                },
                "target_k0": {
                    "calls": phase_calls.get("target_k0", 0),
                    "ms": phase_ms.get("target_k0", 0.0),
                },
                "acceptance_control": {
                    "calls": phase_calls.get("acceptance_control", 0),
                    "ms": phase_ms.get("acceptance_control", 0.0),
                },
                "draft_commit_or_rollback": {
                    "calls": phase_calls.get("draft_commit_or_rollback", 0),
                    "ms": phase_ms.get("draft_commit_or_rollback", 0.0),
                },
                "draft_stages_ms": {
                    name: elapsed_ms
                    for name, elapsed_ms in sorted(phase_ms.items())
                    if name.startswith("draft_")
                    and name != "draft_commit_or_rollback"
                },
            },
        }
        # The shared per-request block. This provider's cycles and K0 steps are
        # the only record of which emitted tokens came from speculation, so it
        # is published beside the legacy provider diagnostics rather than
        # replacing them.
        execution_accounting = speculative_output_accounting(accounting)
        if execution_accounting is not None:
            diagnostics["specdec2_mtp2"] = execution_accounting
        telemetry = GenerationTelemetry(
            decode_state=DecodeState(
                prompt_tokens=len(token_ids),
                generated_tokens=len(generated),
                step_index=len(generated),
                sampler_mode=sampler_mode,
                execution_path=(
                    "qwen4exp_mtp_batched_state_rows_verify"
                    if batched_verify else "qwen4exp_mtp_serial_exact_verify"
                ),
            ),
            event="generation_complete",
            timing={
                "mtp_generated_draft_tokens": proposed,
                "mtp_accepted_draft_tokens": accepted,
                "mtp_cycles_count": len(cycles),
            },
            diagnostics=diagnostics,
        )
        return GenerationOutput(
            text=self.target_generator.tokenizer.decode(
                visible_tokens(generated, finish), skip_special=False
            ),
            generated_token_ids=tuple(generated),
            token_logprobs=tuple(visible_tokens(token_logprobs, finish)),
            telemetry=telemetry,
            finish_details=finish_details_with_sampling_state(
                replace(finish, sampler_mode=sampler_mode), sampling_state,
            ),
        )

    def _generate_one(self, prompt: Any, request: GenerationRequest, *, row_index: int = 0) -> GenerationOutput:
        steps = self.iter_generate(prompt, request, row_index=row_index)
        while True:
            try:
                next(steps)
            except StopIteration as stop:
                return stop.value

    def stream_detailed(self, request: GenerationRequest):
        self._require_open()
        if len(request.prompts) != 1:
            raise ValueError("Qwen4Exp MTP streaming requires exactly one prompt")
        steps = self.iter_generate(request.prompts[0], request)
        generated: list[int] = []
        records, told = [], 0
        emitted = ""
        text_stream = self.target_generator.tokenizer.incremental_decoder()
        try:
            while True:
                try:
                    progress = next(steps)
                except StopIteration as stop:
                    output = stop.value
                    if not output.text.startswith(emitted):
                        raise RuntimeError("Flash-Next tokenizer rewrote published text")
                    yield GenerationStreamChunk(
                        text=output.text[len(emitted):],
                        token_logprobs=output.token_logprobs[told:],
                        finish_details=output.finish_details,
                        telemetry=output.telemetry,
                        generated_token_ids=output.generated_token_ids,
                    )
                    return
                generated.extend(progress.token_ids)
                records.extend(progress.token_logprobs)
                if progress.finished:
                    continue  # The output says which of these tokens are text.
                ready = len(generated) - held_tokens(generated, request.stop_token_sequences)
                delta = text_stream.feed(generated[told:ready])
                yield GenerationStreamChunk(
                    text=delta,
                    generated_token_ids=tuple(generated),
                    token_logprobs=tuple(records[told:ready]),
                )
                emitted, told = emitted + delta, ready
        finally:
            steps.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._owns_runner and self.draft is not None:
            self.draft.close()
        if self._owns_resident and self._resident is not None:
            self._resident.close()
            self._resident = None

    def _require_open(self) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp MTP provider is closed")


def make_qwen4_exp_mtp_provider(
    *,
    target_generator: Any,
    config: SpeculativeProviderConfig,
) -> Qwen4ExpMTPTextProvider:
    return Qwen4ExpMTPTextProvider(target_generator=target_generator, config=config)


def register_qwen4_exp_mtp_providers(*, replace: bool = True) -> None:
    for backend, quant, budget in (
        ("hip_gfx1151", "gguf_q4_k_m", _DEFAULT_CANDIDATE_BUDGET),
        ("hip_gfx1151", "gguf_ud_q4_k_xl", _DEFAULT_CANDIDATE_BUDGET),
        ("hip_gfx1151", QWEN4_35B_A3B_QUANT, _DEFAULT_CANDIDATE_BUDGET),
        ("hip_gfx1100", QWEN4_35B_A3B_QUANT, 3),
    ):
        register_speculative_provider(
            SpeculativeProviderKey(
                provider=_PROVIDER,
                target_model="qwen4_exp_gguf",
                backend=backend,
                quant=quant,
            ),
            make_qwen4_exp_mtp_provider,
            replace=replace,
            candidate_budget=budget,
        )


register_qwen4_exp_mtp_providers()


__all__ = [
    "Qwen4ExpMTPCycle",
    "Qwen4ExpMTPProgress",
    "Qwen4ExpMTPTextProvider",
    "make_qwen4_exp_mtp_provider",
    "register_qwen4_exp_mtp_providers",
]
