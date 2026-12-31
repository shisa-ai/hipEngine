"""Scheduler-owned proposal, shared target execution and acceptance for Flash-Next."""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
import time

from hipengine.chat.qwen4_exp import decode_generated_text
from hipengine.generation.decode_groups import decode_work_subset
from hipengine.generation.qwen4_exp_ar_batch import CHECK_ROWS
from hipengine.generation.qwen4_exp_mtp_stages import (
    Qwen4ExpMTPProposal, Qwen4ExpMTPTargetRows, consume_proposal_rows,
)
from hipengine.generation.qwen4_exp_request_drafts import (
    LONGEST_COPY, choose_drafters, offer_together, rows_to_check,
)
from hipengine.generation.registry import DecodeState, GenerationTelemetry
from hipengine.generation.row_scores import RowScores, draw_temperatures
from hipengine.generation.speculative_failure import has_device_fault
from hipengine.kernels.backends import backend_package_capability
from hipengine.kvcache import ClaimLifetime, ResourceClaimSet
from hipengine.speculative import (
    AcceptResult, ProviderAttachment, ProviderCatchupMode, SpecCycleResult,
    SpecCycleStage, SpecCycleTransaction, SpecPlanReason, SpecTransactionMode,
    SpeculativeCapability,
)
from hipengine.speculative.accounting import (
    record_speculative_outputs,
    speculative_output_accounting,
)


class Qwen4ExpMixedCycleError(RuntimeError):
    """A quiesced mixed pass failed.

    ``mutation`` names how much of the pass could have reached device state.
    ``'partial'`` means the pass provably never reached its canonical commit, so
    ``abort()`` rewound every provisional row and only its participating rows
    must retire. ``'unknown'`` means the pass could not establish that window;
    it is never a successful containment claim, so ``contain_execution_failure``
    refuses it and the failure stays fatal for the whole service.
    """

    def __init__(self, request_ids, cause, *, mutation='unknown'):
        self.request_ids = tuple(request_ids)
        self.cause = cause
        self.mutation = mutation
        super().__init__(f'Flash-Next mixed target failed for requests {list(self.request_ids)}: {cause}')


@dataclass
class _Entry:
    """One request's rows in a pass: the token the target has not read yet, then the drafts to check."""

    row: object
    lease: object
    root: int
    offer: object = None  # None for a request without a drafter.
    candidates: tuple[int, ...] = ()
    kept: int = 1


def _mixed_failure_mutation(*, commit_started, error):
    """Name a mixed-pass failure's mutation window, or ``'unknown'`` for none.

    ``'partial'`` is claimed only for a pass that provably never reached
    ``target.commit``: what it wrote for drafts is provisional, and it advanced
    nothing but the requests that end with it. A ``HipError`` anywhere in the chain means the device itself reported a
    fault, so shared device state is unproven even before the commit.

    A failure raised *by* ``commit`` is never narrowable from here. The pass runs
    its host preflight and its device copies inside that one call, so this layer
    cannot tell a refused commit from a partially applied one. The only signal
    that separates them is the pass's own ``resolved`` flag, which this layer
    does not own: making a containment decision depend on it would turn into an
    over-narrow claim the moment that ordering changes. Unresolved stays fatal.
    """

    if has_device_fault(error):
        return 'unknown'
    return 'unknown' if commit_started else 'partial'


@dataclass(frozen=True)
class _MixedCommit:
    """One committed mixed cycle, in the coordinates of the row's output.

    ``position`` is the index its first token occupies in ``generated_ids`` and
    ``tokens`` is how many it committed. ``depth`` is the candidate count the
    cycle selected, which is what the depth histogram reports even when only
    part of the cycle is delivered.
    """

    position: int
    tokens: int
    accepted: int
    depth: int
    reason: object


def _mixed_output_accounting(row):
    """Return one mixed row's shared MTP-versus-AR block for its *delivered* output.

    ``mtp_budget`` is the depth the request registered with the planner and it
    is both the requested and the effective depth: registration clamps it to the
    provider's budget, and the generic provider route rejects a request that
    asked for another. A row without one never carried speculative intent, so it
    publishes no split at all -- its peers in a shared pass are ordinary
    autoregressive decode.

    The block describes the tokens ``reclaim`` actually delivers, not the tokens
    the passes committed. ``reclaim`` rewrites a cancelled row's ids to the
    scheduler-committed prefix, which can end before a committed pass or inside
    one; publishing the committed totals there would attribute tokens the
    caller never received, and publishing nothing would fall back to the legacy
    cycle counters, which over-attribute the same way. So the recorded cycles
    are replayed onto a scratch record and cut at ``len(row.generated_ids)``.
    The cut is a prefix: the committed cycles are contiguous and in order, so
    the delivered ones are a prefix of the ledger and at most one is partial.

    A partially delivered cycle keeps only the tokens it delivered. Its first
    ``accepted`` tokens are the accepted drafts and the token after them is the
    target's own correction or bonus, so ``min(accepted, delivered)`` names the
    drafts inside the prefix; the depth is still the one the cycle selected.

    A row that counted cycles without a commit ledger recorded them through a
    writer that keeps its own per-cycle data, and no aggregate can be cut to a
    delivered prefix after the fact. That row publishes no block: a zero-cycle
    block would claim its delivered output was entirely autoregressive, which is
    exactly the false statement this function exists to avoid, so it defers to
    the legacy counters it already carries.
    """

    budget = int(row.mtp_budget) or int(getattr(row, "mtp_accounting_budget", 0) or 0)
    if not budget:
        return None
    commits = _mixed_commits(row)
    if not commits and row.mixed_cycles:
        return None
    record = SimpleNamespace(
        mtp2_requested_budget=budget,
        mtp2_candidate_budget=budget,
    )
    delivered = len(row.generated_ids)
    for commit in commits:
        visible = min(commit.tokens, delivered - commit.position)
        if visible <= 0:
            break
        record_speculative_outputs(
            record,
            candidate_count=commit.depth,
            accepted_count=min(commit.accepted, visible),
            visible_count=visible,
            output_position=commit.position,
            plan_reason=commit.reason,
        )
    return speculative_output_accounting(record)


def _mixed_commits(row):
    """The row's committed mixed cycles, oldest first.

    The list is created on first use and is the only per-cycle record the
    accounting keeps: the helper's own counters aggregate a row that can later
    be trimmed, and the recorded spans are a diagnostic switch rather than an
    always-present ledger. Nothing else reads it, so it lives beside the
    accounting instead of on the row's declared fields.
    """

    commits = getattr(row, 'mixed_commits', None)
    if not isinstance(commits, list):
        commits = []
        row.mixed_commits = commits
    return commits


class Qwen4ExpServingMixed:
    """Use the existing scheduler plan for MTP chains and ordinary batch peers."""

    def _in_shared_batch(self, request_ids):
        """Whether all of these take part in shared passes, now or once they have emitted their first token."""

        owner = self._ar_batch
        return bool(owner is not None and request_ids and all(
            owner.imported(rid) and (not self._row(rid).mtp_budget or self._row(rid).mixed_mtp)
            for rid in request_ids
        ))

    def _mixed_rows_ready(self, request_ids):
        return self._in_shared_batch(request_ids) and all(self._row(rid).generated_ids for rid in request_ids)

    def _mixed_capability(self, semantics):
        if not self._mixed_rows_ready(tuple(item.request_id for item in semantics)):
            return None
        if not any(self._row(item.request_id).mixed_mtp for item in semantics):
            return None
        provider = self.generator._speculative_provider
        max_candidates = max(provider.max_drafts, LONGEST_COPY)
        width = min(self.capacity, 64)
        max_rows = width * (max_candidates + 1)
        return SpeculativeCapability(
            capability_key='qwen4exp:shared-mtp-ar', target_key='qwen4_exp_gguf',
            provider_key=getattr(provider, 'provider_name', 'qwen4_exp_mtp'), method_key='verify_chain',
            policy_fingerprint='qwen4exp:shared-mtp-ar:v1',
            execution_profile=str(getattr(self.generator, 'execution_profile', None) or 'unprofiled'),
            kv_backend_key='bf16', attachment=ProviderAttachment.TARGET_ATTACHED,
            catchup_mode=ProviderCatchupMode.TARGET_OUTPUT,
            supported_modes=('verify_chain',), supported_sampling_modes=('greedy', 'processed'),
            max_requests=width, max_candidates_per_request=max_candidates,
            max_frontier_rows=max_rows, proposal_widths=(1,),
            target_row_buckets=tuple(range(1, max_rows + 1)),
            target_transaction_mode=SpecTransactionMode.REVERSIBLE_JOURNAL,
            provider_transaction_mode=SpecTransactionMode.RESERVED_APPEND,
            graph_supported=False, eager_supported=True, strict_fallback_key='qwen4_exp_gguf:ar',
            max_context_tokens=self._ar_batch.max_positions,
        )

    def _mixed_transaction(self, plan, rows, checkpoints):
        spec = [row for row in rows if row.mixed_mtp]
        batch = self._ar_batch.runner
        return SpecCycleTransaction(
            operation_id=plan.operation_id, transaction_id=plan.cycle_id, cycle_id=plan.cycle_id,
            request_ids=plan.request_ids,
            reserved_claims=ResourceClaimSet.from_mapping(
                plan.operation_id,
                {**{f'qwen4exp.slot.{id(batch)}.{self._ar_batch._leases[row.request_id].slot}': 1
                    for row in rows},
                 **{f'qwen4exp.draft.{id(row.draft)}': 1 for row in spec}},
                lifetime=ClaimLifetime.TRANSACTION,
            ),
            pre_target_cursors=tuple(batch.position(self._ar_batch._leases[row.request_id].slot) for row in rows),
            pre_rng_counters=tuple(0 if state is None else state.step_index for state, _, _ in checkpoints),
            target_transaction_mode=plan.target_transaction_mode, target_owner=f'qwen4exp.mixed.{id(batch)}',
            target_checkpoint_ids=tuple(f'{plan.cycle_id}:{row.request_id}' for row in rows),
            pre_provider_cursors=tuple(row.drafts.position for row in spec),
            provider_transaction_mode=plan.provider_transaction_mode,
            provider_owner=f'qwen4exp.drafts.{id(self)}',
            provider_request_ids=tuple(row.request_id for row in spec),
            provider_checkpoint_ids=tuple(f'draft:{plan.cycle_id}:{row.request_id}' for row in spec),
            target_open=True, provider_open=True,
        )

    def _offers(self, rows, plan, batch):
        """What each request puts into the pass, and the tokens that rows without a drafter emit now."""

        from hipengine.generation.qwen4_exp_gguf import _token_finish
        entries, drafting, ar_tokens, ar_finishes = [], [], {}, {}
        for row, count in zip(rows, plan.candidate_counts, strict=True):
            self._check_request_live(row)
            lease = self._ar_batch._leases[row.request_id]
            if row.mixed_mtp:
                entry = _Entry(row, lease, int(row.generated_ids[-1]))
                drafting.append((entry, int(count)))
            else:
                root = self.generator._controlled_token(
                    row.next_result, row.request, row.grammar, row.sampling_state, row.token_logprobs,
                )
                ar_tokens[row.request_id] = root
                ar_finishes[row.request_id] = _token_finish(
                    row.request, (*row.generated_ids, root), row.grammar,
                    self.generator.tokenizer.eos_token_id,
                )
                if ar_finishes[row.request_id] is not None:
                    continue  # A terminal AR token never needs another target step.
                entry = _Entry(row, lease, int(root))
            entries.append(entry)

        # Only unfinished peers occupy a root row. No candidate can use a
        # mandatory row or extend the measured check width on a wider server.
        width = len(entries)
        most = max(width, min(CHECK_ROWS, batch.check_rows))
        if any(count for _, count in drafting):
            choose_drafters(
                [(entry.row.drafts, count) for entry, count in drafting], requests=width, most=most,
                waiting=sum(not row.generated_ids for row in self._rows.values()), turn=int(plan.cycle_id) - 1)
        # A zero offer still validates the cursor and clears the last cost.
        offers = offer_together([
            (entry.row.drafts, entry.row.generated_ids, batch.position(entry.lease.slot), count)
            for entry, count in drafting])
        for (entry, _), offer in zip(drafting, offers, strict=True):
            entry.offer = offer
        if any(entry.offer.tokens for entry, _ in drafting):
            counts = rows_to_check(
                [(entry.offer, entry.row.drafts.cost) for entry, _ in drafting],
                requests=width, most=most)
            for (entry, _), count in zip(drafting, counts, strict=True):
                entry.candidates = tuple(entry.offer.tokens[:count])
        return entries, ar_tokens, ar_finishes

    def _gives_up_drafts(self, row) -> bool:
        """Whether a request that rests goes on without a drafter for good. It cannot come back: the drafter misses the rows."""

        try:
            rests = backend_package_capability(
                str(getattr(self.generator, "backend", None)), "GGUF_AUTO_MTP_RESTS_BEFORE_PLAIN", None)
        except ValueError:
            return False
        return rests is not None and getattr(row, "mtp_rest_streak", 0) >= rests

    def _mixed_native_sampling_eligible(self, row, batch) -> bool:
        """Whether a mixed MTP row can draw target rows on the native sampler."""

        if row.sampling_state is None or float(row.request.temperature) <= 0:
            return False
        if not callable(getattr(batch, "sample_native_row", None)):
            return False
        state = row.sampling_state
        if state.has_token_text_constraint or state.has_forced_tokens:
            return False
        request = row.request
        if (
            bool(getattr(request, "forced_tokens_pending", ()))
            or bool(getattr(request, "post_thinking_forced_tokens_pending", ()))
            or tuple(getattr(request, "force_sequence_completion_token_sequences", ()) or ())
        ):
            return False
        from hipengine.generation.qwen4_exp_gguf import _native_sampler_params
        from hipengine.generation.sampling import supports_native_gpu_sampling
        params = _native_sampler_params(request, self.generator.tokenizer)
        return bool(supports_native_gpu_sampling(params))

    def _accept(self, entry, result, first, batch=None, *, native=False):
        """Which of its checked rows a request keeps."""

        from hipengine.generation.qwen4_exp_gguf import _native_sampler_params, _token_finish
        row, rows = entry.row, slice(first, first + 1 + len(entry.candidates))
        width = rows.stop - rows.start
        if native:
            params = _native_sampler_params(row.request, self.generator.tokenizer)

            def select(scores):
                mask = None if row.grammar is None else row.grammar.compute_mask_words()
                index = first + int(getattr(scores, "row_index", 0))
                sample = batch.sample_native_row(
                    index, params, row.sampling_state, grammar_mask_words=mask,
                )
                return self.generator._controlled_token(
                    SimpleNamespace(
                        token_id=int(sample.token_id), logits=None, native_sample=sample,
                    ),
                    row.request, row.grammar, row.sampling_state, row.token_logprobs,
                )
        else:
            def select(scores):
                return self.generator._controlled_token(
                    scores, row.request, row.grammar, row.sampling_state, row.token_logprobs,
                )
        acceptance = consume_proposal_rows(
            Qwen4ExpMTPProposal(0, entry.root, entry.candidates),
            Qwen4ExpMTPTargetRows(
                token_ids=tuple(int(token) for token in result.tokens[rows]),
                logits=() if result.logits is None else tuple(result.logits[rows]),
                hidden_seeds=(None,) * width if result.hidden is None else result.hidden[rows],
            ),
            prior_tokens=tuple(row.generated_ids),
            select=select,
            finish_for=lambda ids: _token_finish(
                row.request, ids, row.grammar, self.generator.tokenizer.eos_token_id,
            ),
        )
        if native and result.logits is not None:
            for scores in result.logits[rows]:
                if isinstance(scores, RowScores):
                    scores.settled = True
        return acceptance

    def _execute_mixed_cycle(self, plan):
        """One pass of the target for all requests of ``plan``: some with drafts, some with a single token."""

        started = stage_started = time.perf_counter()
        stages_ms = {}

        def finish_stage(name):
            nonlocal stage_started
            now = time.perf_counter()
            stages_ms[name] = (now - stage_started) * 1000
            stage_started = now

        rows = [self._row(rid) for rid in plan.request_ids]
        batch = self._ar_batch.runner
        checkpoints = [(
            None if row.sampling_state is None else row.sampling_state.clone(),
            None if row.grammar is None else row.grammar.clone(),
            len(row.token_logprobs),
        ) for row in rows]
        transaction = self._mixed_transaction(plan, rows, checkpoints)
        entries, accepted = [], {}
        commit_started = False
        try:
            entries, ar_tokens, ar_finishes = self._offers(rows, plan, batch)
            finish_stage('proposal')
            native_rows = tuple(
                bool(entry.row.mixed_mtp and self._mixed_native_sampling_eligible(entry.row, batch))
                for entry in entries
            )
            check_kwargs = {}
            if any(native_rows):
                check_kwargs["require_logits"] = True
            result = batch.check(
                [(entry.lease.slot, entry.lease.owner, (entry.root, *entry.candidates)) for entry in entries],
                taps=[entry.row.drafts.taps if entry.row.mixed_mtp else None for entry in entries],
                capture_logits=draw_temperatures([entry.row for entry in entries]),
                capture_hidden=any(entry.row.mixed_mtp and entry.row.drafts.taps is None for entry in entries),
                **check_kwargs,
            )
            finish_stage('verify')
            for entry, first, native in zip(entries, result.first, native_rows, strict=True):
                if entry.row.mixed_mtp:
                    acceptance = accepted[entry.row.request_id] = self._accept(
                        entry, result, first, batch, native=native,
                    )
                    entry.kept = acceptance.consumed_rows
            # Whoever is cancelled from here on ends after the pass: the requests without drafts have advanced in it.
            for entry, first in zip(entries, result.first, strict=True):
                if entry.row.mixed_mtp:
                    entry.row.drafts.follow(
                        entry.root, len(entry.candidates), kept=entry.kept,
                        accepted=accepted[entry.row.request_id].accepted,
                        hidden_rows=None if result.hidden is None else result.hidden[first:])
            finish_stage('acceptance_catchup')
            commit_started = True
            batch.commit_check([entry.kept for entry in entries])
            finish_stage('commit')
        except BaseException as error:
            for row, (state, grammar, log_count) in zip(rows, checkpoints, strict=True):
                row.sampling_state, row.grammar = state, grammar
                scores = getattr(row.next_result, 'logits', None)
                if isinstance(scores, RowScores):
                    scores.settled = False  # Its token is chosen again.
                del row.token_logprobs[log_count:]
                if row.mixed_mtp:
                    row.drafts.withdraw()
            batch.discard_check()
            from hipengine.generation.qwen4_exp_serving_mtp import _RequestRetired
            if isinstance(error, _RequestRetired):
                cancelled = tuple(row.request_id for row in rows if self.request_cancel_reason(row.request_id))
                return SpecCycleResult(stage=SpecCycleStage.CANCELLED,
                                       transaction=replace(transaction, rolled_back=True),
                                       cancelled_request_ids=cancelled)
            # Only a successful synchronization permits request-scoped failure
            # containment. A device-wide error remains fatal to the service.
            batch.runtime.device_synchronize()
            affected = tuple(entry.row.request_id for entry in entries) or plan.request_ids
            raise Qwen4ExpMixedCycleError(
                affected, error,
                mutation=_mixed_failure_mutation(commit_started=commit_started, error=error),
            ) from error
        committed_tokens, accept_counts, finish_reasons = [], [], []
        corrections, provider_deltas = [], []
        by_request = {entry.row.request_id: entry for entry in entries}
        width, target_rows = len(entries), sum(1 + len(entry.candidates) for entry in entries)
        # A real plan carries one reason per request. The scheduler's K0 pass is
        # built without reasons, and its decision is exactly "decode these rows
        # autoregressively", so that is the reason recorded for it.
        plan_reasons = dict(zip(plan.request_ids, getattr(plan, 'reasons', ()) or ()))
        for row in rows:
            entry = by_request.get(row.request_id)
            if entry is not None:
                row.mixed_widths[width] = row.mixed_widths.get(width, 0) + 1
                row.mixed_target_rows += target_rows
            if row.mixed_mtp:
                acceptance = accepted[row.request_id]
                tokens, count = acceptance.tokens, acceptance.accepted
                committed_position = len(row.generated_ids)
                row.generated_ids.extend(tokens)
                finish = self._finish(row)
                row.mixed_proposed += len(entry.candidates)
                row.mixed_accepted += count
                row.mixed_cycles += 1
                # Attribute the committed tokens, never the proposals: ``tokens``
                # is the accepted drafts plus the target's own correction or
                # bonus token, already cut at the stop and horizon checks inside
                # ``consume_proposal_rows``. ``committed_position`` is the index
                # the first of them occupies, so the prompt root at 0 is never
                # counted as speculative output. The cycle is recorded rather
                # than attributed here because ``reclaim`` can still shorten the
                # row to the prefix the scheduler delivers.
                _mixed_commits(row).append(
                    _MixedCommit(
                        position=committed_position,
                        tokens=len(tokens),
                        accepted=count,
                        depth=len(entry.candidates),
                        reason=plan_reasons.get(
                            row.request_id, SpecPlanReason.POLICY_SELECTED_AR
                        ),
                    )
                )
                if finish is not None:
                    from hipengine.generation.registry import GenerationOutput
                    row.mtp_output = GenerationOutput(
                        text=decode_generated_text(self.generator.tokenizer, row.generated_ids),
                        generated_token_ids=tuple(row.generated_ids), finish_details=finish,
                        token_logprobs=tuple(row.token_logprobs), telemetry=self._mixed_telemetry(row),
                    )
            else:
                tokens, count = (ar_tokens[row.request_id],), 0
                row.generated_ids.extend(tokens)
                finish = self._finish(row)
                if entry is not None:
                    at = result.first[entries.index(entry)]
                    row.next_result = SimpleNamespace(
                        token_id=int(result.tokens[at]), logits=None if result.logits is None else result.logits[at])
            committed_tokens.append(tokens[:count])
            accept_counts.append(count)
            corrections.append(tokens[count] if len(tokens) > count else None)
            finish_reasons.append(None if finish is None else finish.reason)
            kept = 0 if entry is None else entry.kept
            provider_deltas.append(kept if row.mixed_mtp else 0)
            if row.mixed_mtp and entry is not None:
                resting = not entry.candidates and row.drafts is not None and row.drafts.resting
                row.mtp_rest_streak = getattr(row, "mtp_rest_streak", 0) + 1 if resting else 0
        # Where the backend says so, an automatic request that has rested for a
        # while goes over to the plain AR path: it stops paying hidden capture,
        # draft bookkeeping and verify rows. Consume its last committed token once so the plain
        # path has a fresh next_result, then release the draft owner. Explicit
        # MTP requests never take this fallback.
        switched = []
        for row in rows:
            entry = by_request.get(row.request_id)
            if (
                len(rows) == 1
                and width == 1
                and row.mixed_mtp
                and entry is not None
                and bool(getattr(row.request, "speculative_mtp_automatic", False))
                and self._gives_up_drafts(row)
                and row.generated_ids
                and self._finish(row) is None
            ):
                switched.append(row)
        try:
            for row in switched:
                last_token = int(row.generated_ids[-1])
                results = self._ar_batch.step(
                    [(row.request_id, last_token)],
                    capture_logits=draw_temperatures([row]),
                    contained_failure=True,
                )
                row.next_result = results[row.request_id]
                row.mtp_accounting_budget = int(row.mtp_budget)
                row.mixed_plain_switch_position = len(row.generated_ids)
                row.mtp_budget = 0
                row.mixed_mtp = False
                row.mtp_rest_streak = 0
                self._release_mtp(row)
        except BaseException as error:
            affected = tuple(row.request_id for row in switched)
            try:
                batch.runtime.device_synchronize()
            except BaseException as sync_error:
                fail_closed = getattr(self._ar_batch, "fail_closed", None)
                if callable(fail_closed):
                    fail_closed(f"handoff synchronization failed: {sync_error}")
                raise Qwen4ExpMixedCycleError(
                    affected, sync_error, mutation='unknown') from error
            owner_failure = getattr(self._ar_batch, "failure", None)
            if owner_failure is not None or has_device_fault(error):
                if owner_failure is None:
                    fail_closed = getattr(self._ar_batch, "fail_closed", None)
                    if callable(fail_closed):
                        fail_closed(f"handoff failure left shared state unproven: {error}")
                raise Qwen4ExpMixedCycleError(
                    affected, error, mutation='unknown') from error
            # The mixed pass already committed and both quiescence and cleanup
            # succeeded: the failed handoff step is row-local and the affected
            # row is retired while its peers stay canonical.
            raise Qwen4ExpMixedCycleError(
                affected, error, mutation='committed') from error
        target_deltas = tuple(
            int(batch.position(self._ar_batch._leases[row.request_id].slot))
            - int(transaction.pre_target_cursors[index])
            for index, row in enumerate(rows)
        )
        self._mixed_passes = getattr(self, '_mixed_passes', 0) + 1
        accepted_by_request = dict(zip(plan.request_ids, accept_counts, strict=True))
        self._last_mixed_pass = dict(
            request_width=width, target_rows=target_rows,
            request_ids=[entry.row.request_id for entry in entries],
            candidate_counts=[len(entry.candidates) for entry in entries],
            accepted_draft_tokens=[accepted_by_request[entry.row.request_id] for entry in entries],
            committed_input_rows=[entry.kept for entry in entries],
            planned_request_ids=list(plan.request_ids),
            planned_candidate_counts=list(plan.candidate_counts),
            stages_ms=stages_ms, timing_scope='host wall; verify includes result readback',
            wall_ms=(time.perf_counter() - started) * 1000,
        )
        samples = getattr(self, '_mixed_pass_samples', None)
        if samples is not None:
            samples.append(self._last_mixed_pass)
        return SpecCycleResult.committed(
            replace(transaction, target_committed=True, provider_committed=True),
            AcceptResult(
                request_ids=plan.request_ids, accepted_counts=tuple(accept_counts),
                accepted_tokens=tuple(committed_tokens), transaction_id=plan.cycle_id,
                correction_or_bonus_tokens=tuple(corrections), target_cursor_deltas=tuple(target_deltas),
                provider_cursor_deltas=tuple(provider_deltas), finish_reasons=tuple(finish_reasons),
            ),
        )

    def contain_execution_failure(self, error, *, phase, request_ids, work_kind):
        """Retire a quiesced mixed pass without disabling unrelated batch slots."""
        if not isinstance(error, Qwen4ExpMixedCycleError):
            return None
        ar_batch = getattr(self, '_ar_batch', None)
        if (
            getattr(ar_batch, 'failure', None) is not None
            or error.mutation == 'unknown'
            or has_device_fault(error)
            or has_device_fault(error.cause)
        ):
            # A device fault or unresolved mutation window cannot support a
            # request-local containment claim, regardless of wrapper metadata.
            return None
        if not set(error.request_ids) <= set(request_ids):
            return None
        from hipengine.generation.engine_loop import ExecutionFailure
        return ExecutionFailure(request_ids=error.request_ids, phase=phase, work_kind=work_kind,
                                mutation=error.mutation, reason=str(error), error=error)

    def _mixed_k0_decode(self, work):
        """Advance one target input per due row when no proposal fits the plan."""
        cancelled = tuple(rid for rid in work.request_ids if self.request_cancel_reason(rid))
        if cancelled:
            survivors = tuple(rid for rid in work.request_ids if rid not in cancelled)
            if not survivors:
                return ()
            return self._mixed_k0_decode(decode_work_subset(work, survivors))
        if not self._mixed_rows_ready(work.request_ids):
            ready = tuple(rid for rid in work.request_ids
                          if self._ar_batch is not None and self._ar_batch.imported(rid)
                          and self._row(rid).generated_ids
                          and (not self._row(rid).mtp_budget or self._row(rid).mixed_mtp))
            if not any(self._row(rid).mixed_mtp for rid in ready):
                return None
            ready_set = set(ready)
            mixed = self._mixed_k0_decode(decode_work_subset(work, ready))
            if mixed is None:
                return None  # The last drafting request was cancelled, and nothing has run yet.
            remaining = tuple(rid for rid in work.request_ids if rid not in ready_set)
            rest = self.decode_batch(decode_work_subset(work, remaining), commit=True)
            return (*mixed, *rest)
        if not any(self._row(rid).mixed_mtp for rid in work.request_ids):
            return None
        cycle = getattr(self, '_mixed_k0_sequence', 0) + 1
        self._mixed_k0_sequence = cycle
        result = self._execute_mixed_cycle(SimpleNamespace(
            request_ids=tuple(work.request_ids), candidate_counts=(0,) * len(work.request_ids),
            operation_id=f'qwen4exp-mixed-k0:{cycle}', cycle_id=cycle,
            target_transaction_mode=SpecTransactionMode.REVERSIBLE_JOURNAL,
            provider_transaction_mode=SpecTransactionMode.RESERVED_APPEND,
        ))
        if result.stage is SpecCycleStage.CANCELLED:
            survivors = tuple(rid for rid in work.request_ids if rid not in result.cancelled_request_ids)
            if not survivors:
                return ()
            return self._mixed_k0_decode(decode_work_subset(work, survivors))
        return tuple(self._published_token(self._row(rid), token, self._finish(self._row(rid)))
                     for rid, token in zip(work.request_ids, result.accept_result.correction_or_bonus_tokens, strict=True))

    def _mixed_telemetry(self, row):
        budget = int(row.mtp_budget) or int(getattr(row, 'mtp_accounting_budget', 0) or 0)
        speculative_history = bool(budget or row.mixed_cycles)
        execution_path = ('qwen4exp_shared_mtp_ar_target' if speculative_history
                          else 'qwen4exp_shared_target_ar_peer')
        provider = ({'speculative_provider': getattr(row, 'drafter', 'qwen4_exp_mtp'),
                     'cycle_count': row.mixed_cycles} if speculative_history else {})
        diagnostics = dict(execution_path=execution_path, **provider,
                           candidate_budget=budget, proposed_draft_tokens=row.mixed_proposed,
                           accepted_draft_tokens=row.mixed_accepted, cycles_count=row.mixed_cycles,
                           prompt_lookup=(row.drafts.diagnostics()
                               if getattr(row, 'drafts', None) is not None else {}),
                           draft_vocabulary=(row.draft.draft_vocabulary_diagnostics()
                               if callable(getattr(getattr(row, 'draft', None), 'draft_vocabulary_diagnostics', None)) else {}),
                           physical_request_width_histogram=dict(row.mixed_widths),
                           physical_target_rows=row.mixed_target_rows)
        accounting = _mixed_output_accounting(row)
        if accounting is not None:
            diagnostics['specdec2_mtp2'] = accounting
        switch_position = getattr(row, 'mixed_plain_switch_position', None)
        if switch_position is not None:
            diagnostics['plain_switch_position'] = int(switch_position)
        return GenerationTelemetry(
            decode_state=DecodeState(prompt_tokens=len(row.prompt_ids), generated_tokens=len(row.generated_ids),
                                     execution_path=execution_path),
            diagnostics=diagnostics,
        )
