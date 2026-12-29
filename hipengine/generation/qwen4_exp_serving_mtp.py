"""Flash-Next MTP provider support for the resident scheduler.

Mixed-capable batch owners use the scheduler-owned shared target executor.
Other owners keep the request-owned c1 iterator and serial partition hook.
"""
from __future__ import annotations

from dataclasses import replace

from hipengine.generation.deadline import generation_deadline_expired
from hipengine.kvcache import ClaimLifetime, ResourceClaimSet
from hipengine.runtime.qwen4_exp_mtp import Qwen4ExpGGUFMTPDraftRunner
from hipengine.speculative import (
    AcceptResult, ProviderAttachment, ProviderCatchupMode, SpecCycleResult,
    SpecCycleStage, SpecCycleTransaction, SpecTransactionMode, SpeculativeCapability,
)
from hipengine.speculative.transaction import SpeculativeStateJournal

# Most running requests with which one that did not ask for drafts gets them.
_UNASKED_DRAFT_ROWS = 2


class _RequestRetired(Exception):
    """Local unwind only; the scheduler owns cancellation and reclamation."""


class Qwen4ExpServingMTP:
    """Mixin using the resident runner's row table and target pool."""

    def _init_mtp(self):
        self._all_drafts = []
        self._available_drafts = []
        self._mtp_snapshot_ready = set()

    def _prepare_mtp(self):
        provider = self.generator._speculative_provider
        if provider is None:
            return
        if not callable(getattr(provider, "iter_generate", None)):
            raise NotImplementedError("Flash-Next serving requires a cooperative MTP provider")
        if not self._all_drafts:
            self._all_drafts.append(provider.draft)
            self._available_drafts.append(provider.draft)
        # The draft pool bounds speculative admissions. Mixed rows return their
        # staging runner after import, but retain a draft until retirement.
        while len(self._all_drafts) < getattr(self, "staging_capacity", self.capacity):
            if callable(getattr(provider, 'new_draft', None)):
                draft = provider.new_draft()
                self._all_drafts.append(draft)
                self._available_drafts.append(draft)
                continue
            draft = Qwen4ExpGGUFMTPDraftRunner(
                provider._resident, target_config=self.generator.runner.config,
                max_sequence_length=self.generator.runner.max_sequence_length,
                backend=self.generator.backend, runtime=self.generator.runner.runtime,
            )
            # Mirror the target runner's plan-published ordered decode
            # prerequisite and ordered-v2 decision; the draft is a c1 H256
            # decode consumer of the same plan.
            draft.mtp_eh_prefill = bool(getattr(self.generator, 'mtp_eh_prefill', False))
            draft.qsa_ordered_decode = bool(
                getattr(self.generator.runner, "qsa_ordered_decode", False)
            )
            draft.qsa_ordered_decode_v2 = bool(
                getattr(self.generator.runner, "qsa_ordered_decode_v2", False)
            )
            self._all_drafts.append(draft)
            self._available_drafts.append(draft)
        # Allocate reusable recurrent snapshots at model load, not admission.
        for target in self._all_runners:
            if id(target) not in self._mtp_snapshot_ready:
                checkpoint = target.begin_device_transaction(reuse_snapshot=True)
                target.commit_device_transaction(checkpoint)
                self._mtp_snapshot_ready.add(id(target))
                # A recording belongs to one runner and one draft. Only a lone slot
                # always pairs the same two.
                record = getattr(provider, "record_widths", None)
                if callable(record) and len(self._all_runners) == len(self._all_drafts) == 1:
                    record(target, self._all_drafts[0])

    def bind_request_lifetime(self, request_ids, original_request):
        for request_id in request_ids:
            self._row(request_id).lifetime_request = original_request

    def request_cancel_reason(self, request_id):
        row = self._row(request_id)
        request = row.lifetime_request or row.request
        if generation_deadline_expired(request.deadline_at):
            return "timeout"
        token = request.cancellation_token
        # Engine-owned tokens may be composites that only expose `cancelled`;
        # a probe that raises here would fail the whole driver tick.
        if token is not None and (
            getattr(token, "cancel_requested", False) or bool(token.cancelled)
        ):
            return "timeout" if token.finish_details.deadline_exceeded else "disconnect"
        return None

    def _check_request_live(self, row):
        if self.request_cancel_reason(row.request_id) is not None:
            raise _RequestRetired()

    def register_speculative_request(self, request_id, candidate_budget, *, static_eligibility=None):
        del static_eligibility
        row = self._row(request_id)
        request = row.request
        automatic = bool(getattr(request, "speculative_mtp_automatic", False))
        provider = self.generator._speculative_provider
        try:
            if provider is None:
                raise NotImplementedError("Flash-Next MTP provider is not attached")
            provider._validate_sampling(request)
            loaded = getattr(self.generator, "kv_storage", "bf16")
            if request.kv_storage not in ("auto", loaded):
                raise NotImplementedError(
                    f"this model was loaded with {loaded} K/V storage, not {request.kv_storage}")
            if len(row.prompt_ids) + request.max_tokens > min(
                self.generator.runner.max_sequence_length, provider.draft.max_sequence_length
            ):
                raise ValueError("Flash-Next MTP request exceeds target/draft capacity")
        except (NotImplementedError, ValueError):
            if not automatic:
                raise
            # The server chose MTP on its own; a request the MTP route cannot
            # serve (for example a resident session) decodes plainly instead,
            # and the plain path applies its own validation.
            row.mtp_budget = 0
            return
        if automatic and not self._drafts_beside(row):
            # The server chose MTP on its own and the shared batch serves the
            # requests that are registered faster, so this one decodes plainly.
            row.mtp_budget = 0
            return
        row.requires_mixed_taps = getattr(provider, 'uses_mixed_taps', False)
        row.mtp_budget = min(int(candidate_budget), provider.candidate_budget)
        # Keep the registered ceiling intact for mixed batching and accounting.
        if (row.mtp_budget == 3 and not getattr(provider.draft, 'adaptive', False)
                and getattr(self.generator, 'mtp_adaptive_depth', False)
                and provider.config.adaptive_depth):
            row.mtp_next_depth = 2

    def _drafts_beside(self, row) -> bool:
        """Whether a request that did not ask for drafts gets them beside the other requests.

        Two that both draft take turns, and that is faster than decoding both in
        the shared batch. With a third, or beside one that does not draft, the
        batch is as fast or faster.
        """

        others = [other for other in self._rows.values() if other is not row]
        return not others or (
            len(others) < _UNASKED_DRAFT_ROWS <= len(self._all_drafts)
            and all(other.mtp_budget for other in others)
        )

    def speculative_desired_candidate_count(self, request):
        return self.generator._speculative_provider.candidate_budget

    # The planner's ``sampled`` mode is the min(1, p/q) accept variant. This
    # provider serves temperature rows through its processed verifier and
    # reports them as ``sampled_speculative_mtp`` in its own telemetry, so it
    # keeps the ``processed`` plan mode instead of claiming that route.
    speculative_sampled_mode_supported = False

    @property
    def speculative_capability(self):
        # Method presence is the submit/poll capability probe. Do not advertise
        # staged MTP when this target was loaded without a sidecar.
        return self._mtp_capability if self.generator._speculative_provider is not None else None

    def _mtp_capability(self, semantics):
        mixed = self._mixed_capability(semantics)
        if mixed is not None:
            return mixed
        if len(semantics) != 1:
            return None
        row = self._row(semantics[0].request_id)
        if row.mixed_mtp:
            return None  # Initial roots are emitted before any shared target step.
        if not row.mtp_budget or not row.generated_ids:
            return None  # The prompt's initial root is emitted by decode_batch.
        if self._demotion_wanted(row):
            return None  # decode_batch returns this automatic row to the batch.
        depth = row.mtp_next_depth or row.mtp_budget
        provider = self.generator._speculative_provider
        # A request bounded below the default depth keeps its bound.
        most = provider.max_drafts if row.mtp_budget == provider.candidate_budget else depth
        return SpeculativeCapability(
            capability_key="qwen4exp:request-owned-mtp:c1",
            target_key="qwen4_exp_gguf", provider_key=getattr(
                self.generator._speculative_provider, 'provider_name', 'qwen4_exp_mtp'),
            method_key="verify_chain", policy_fingerprint="qwen4exp:bounded-mtp:v1",
            execution_profile=str(getattr(self.generator, "execution_profile", None) or "unprofiled"),
            kv_backend_key="bf16", attachment=ProviderAttachment.TARGET_ATTACHED,
            catchup_mode=ProviderCatchupMode.TARGET_OUTPUT,
            supported_modes=("verify_chain",), supported_sampling_modes=("greedy", "processed"),
            max_requests=1, max_candidates_per_request=depth, max_adaptive_candidates=most,
            max_frontier_rows=most + 1, proposal_widths=(1,),
            target_row_buckets=tuple(range(1, most + 2)),
            target_transaction_mode=SpecTransactionMode.REVERSIBLE_JOURNAL,
            provider_transaction_mode=SpecTransactionMode.RESERVED_APPEND,
            graph_supported=False, eager_supported=True,
            strict_fallback_key="qwen4_exp_gguf:ar",
            max_context_tokens=row.runner.max_sequence_length,
        )

    def speculative_eos_supported(self, request_id):
        return bool(self._row(request_id).mtp_budget)

    def speculative_live_candidate_count(self, request_id, registered):
        """The registered depth, or 0 once a row no longer speculates.

        An automatic MTP request that arrived while others were running never
        speculates, and one returned to the shared batch stops; reporting 0
        lets the engine decode those rows with every other plain row in one
        batch step.
        """

        row = self._rows.get(int(request_id))
        if row is None:
            return registered
        if not row.mtp_budget or self._demotion_wanted(row):
            return 0
        return registered

    def speculative_partition_max_requests(self, work):
        if work is not None and self._mixed_rows_ready(work.request_ids):
            return min(self.capacity, 64)
        return 1

    def speculative_claims_fit(self, plan):
        if plan.capability_key == 'qwen4exp:shared-mtp-ar':
            return self._mixed_rows_ready(plan.request_ids)
        if len(plan.request_ids) != 1:
            return False
        row = self._row(plan.request_ids[0])
        return row.runner is not None and row.draft is not None and row.mtp_steps is not None

    def _reserve_mtp(self, row):
        if row.mtp_budget and row.request.max_tokens:
            if not self._available_drafts:
                raise RuntimeError("Flash-Next scheduler has no free draft owner")
            row.draft = self._available_drafts.pop()
            row.draft.reset()
            if hasattr(row.draft, 'taps'):
                row.runner.mixed_taps = row.draft.taps
            begin = getattr(self.generator._speculative_provider, "begin_draft_vocabulary", None)
            if callable(begin):
                begin(row.draft)

    def _consume_mtp_hidden(self, row, tokens, buffer):
        before = getattr(row.draft._prefill_workspace, "append_calls", 0)
        row.previous_hidden = row.draft.prime_prompt_device_chunk(
            tokens, buffer, previous_hidden=row.previous_hidden,
            check_cancelled=lambda: self._check_request_live(row),
        )
        row.mtp_prefill_device_rows += len(tokens)
        row.mtp_prefill_cache_tiles += getattr(row.draft._prefill_workspace, "append_calls", 0) - before
        return row.previous_hidden

    def _prefill_mtp(self, row, chunk, result):
        if row.draft.position != row.prefill_tokens_seen + len(chunk):
            row.draft.prime_prompt_chunk(
                chunk, result.hidden_seeds, previous_hidden=row.previous_hidden,
                check_cancelled=lambda: self._check_request_live(row),
            )
        self._check_request_live(row)
        row.previous_hidden = result.hidden_seed
        if row.prefill_tokens_seen + len(chunk) == len(row.prompt_ids):
            if row.mixed_mtp:
                row.mixed_root_hidden = result.hidden_seed
                return
            # Lifetime is checked here and around each bounded step. Never let
            # a row's cancellation exception escape through a shared poll.
            request = replace(row.request, deadline_at=None, cancellation_token=None)
            row.mtp_steps = self.generator._speculative_provider.iter_generate(
                row.prompt_ids, request, target=row.runner, draft=row.draft,
                prefill_result=result, draft_primed=True,
                row_index=row.row_index, sampling_state=row.sampling_state, grammar=row.grammar,
            )

    def _advance_mtp(self, row, budget, *, plan=None):
        """Return (progress, transaction) after commit or cancellation rollback."""
        target, draft = row.runner, row.draft
        # One journal owns this step's undo: the target's device transaction, the
        # draft cursor, the row's sampler state and its grammar. Owners are
        # captured in the reverse of the order they have to be restored in, so
        # the target's device state goes back first and the host sampler/grammar
        # objects are rebound last. A restore that fails does not skip the rest,
        # and the iterator is closed by the enclosing ``finally`` either way.
        journal = SpeculativeStateJournal()
        transaction = None
        try:
            if row.grammar is not None:
                journal.capture(
                    "grammar", row.grammar.clone,
                    lambda snapshot: setattr(row, "grammar", snapshot),
                )
            sampling_checkpoint = (
                None if row.sampling_state is None else
                journal.capture(
                    "sampling", row.sampling_state.clone,
                    lambda snapshot: setattr(row, "sampling_state", snapshot),
                )
            )
            rng_counter = 0 if sampling_checkpoint is None else sampling_checkpoint.step_index
            draft_checkpoint = journal.capture("draft", draft.snapshot, draft.restore)
            target_checkpoint = journal.capture(
                "target",
                lambda: target.begin_device_transaction(reuse_snapshot=True),
                target.rollback_device_transaction,
            )
            if plan is not None:
                transaction = SpecCycleTransaction(
                    operation_id=plan.operation_id, transaction_id=plan.cycle_id,
                    cycle_id=plan.cycle_id, request_ids=plan.request_ids,
                    reserved_claims=ResourceClaimSet.from_mapping(
                        plan.operation_id,
                        {f"qwen4exp.target.{id(target)}": 1, f"qwen4exp.draft.{id(draft)}": 1},
                        request_id=row.request_id, lifetime=ClaimLifetime.TRANSACTION,
                    ),
                    pre_target_cursors=(target_checkpoint.position,), pre_rng_counters=(rng_counter,),
                    target_transaction_mode=plan.target_transaction_mode,
                    target_owner=f"qwen4exp.target.{id(target)}",
                    target_checkpoint_ids=(f"device:{id(target_checkpoint)}",),
                    pre_provider_cursors=(draft_checkpoint.position,),
                    provider_transaction_mode=plan.provider_transaction_mode,
                    provider_owner=f"qwen4exp.draft.{id(draft)}",
                    provider_request_ids=plan.request_ids,
                    provider_checkpoint_ids=(f"cursor:{id(draft_checkpoint)}",),
                    target_open=True, provider_open=True,
                )
            self._check_request_live(row)
            progress = (next(row.mtp_steps) if not row.generated_ids
                        else row.mtp_steps.send(budget if plan is None else (budget, plan.max_candidate_counts[0])))
            terminal = None
            if progress.finished:
                try:
                    next(row.mtp_steps)
                except StopIteration as stopped:
                    terminal = stopped.value
                else:
                    raise RuntimeError("Flash-Next finished iterator emitted another step")
            if (not progress.token_ids or len(row.generated_ids) + len(progress.token_ids) > row.request.max_tokens
                    or int(target.position) != int(draft.position)):
                raise RuntimeError("Flash-Next MTP step violated output/cursor bounds")
            if plan is not None:
                cycle = progress.cycle
                proposed = 0 if cycle is None else len(cycle.candidates)
                free = plan.max_candidate_counts[0] > budget  # The drafter may choose no draft at all.
                shorter = free or getattr(draft, 'adaptive', False)
                copied = budget < proposed <= plan.max_candidate_counts[0]
                if (cycle is None or not (proposed == budget or copied or (shorter and (free or proposed) and proposed < budget))
                        or not 0 <= cycle.accepted <= len(progress.token_ids)
                        or len(progress.token_ids) - cycle.accepted > 1):
                    raise RuntimeError("Flash-Next MTP step differs from the planned cycle")
            self._check_request_live(row)
            target.commit_device_transaction(target_checkpoint)
            # The target commit is published; only now is the undo dropped.
            journal.commit()
        except BaseException as error:
            try:
                journal.rollback()
            finally:
                row.mtp_steps.close()
            if not isinstance(error, _RequestRetired):
                raise
            return None, None if transaction is None else replace(transaction, rolled_back=True)
        row.generated_ids.extend(progress.token_ids)
        row.token_logprobs.extend(progress.token_logprobs)
        row.mtp_output = terminal
        if transaction is not None:
            transaction = replace(transaction, target_committed=True, provider_committed=True)
        return progress, transaction

    def execute_speculative_cycle(self, plan, *, commit):
        if commit and plan.capability_key == 'qwen4exp:shared-mtp-ar':
            return self._execute_mixed_cycle(plan)
        if not commit or len(plan.request_ids) != 1 or not self.speculative_claims_fit(plan):
            raise ValueError("Flash-Next MTP requires one reserved request and commit=True")
        row = self._row(plan.request_ids[0])
        progress, transaction = self._advance_mtp(row, plan.candidate_counts[0], plan=plan)
        if progress is None:
            return SpecCycleResult(stage=SpecCycleStage.CANCELLED, transaction=transaction,
                                   cancelled_request_ids=plan.request_ids)
        cycle = progress.cycle
        if cycle is None:
            raise RuntimeError("Flash-Next speculative step did not execute a cycle")
        ids = progress.token_ids
        accepted = cycle.accepted
        if row.mtp_next_depth is not None:
            row.mtp_next_depth = row.mtp_budget if accepted == len(cycle.candidates) else 2
        accept = AcceptResult(
            request_ids=plan.request_ids, accepted_counts=(accepted,),
            accepted_tokens=(ids[:accepted],), transaction_id=transaction.transaction_id,
            correction_or_bonus_tokens=(ids[accepted] if len(ids) > accepted else None,),
            target_cursor_deltas=(row.runner.position - transaction.pre_target_cursors[0],),
            provider_cursor_deltas=(row.draft.position - transaction.pre_provider_cursors[0],),
            finish_reasons=(row.mtp_output.finish_details.reason if row.mtp_output else None,),
        )
        return SpecCycleResult.committed(transaction, accept)

    def _release_mtp(self, row):
        if row.mtp_steps is not None:
            row.mtp_steps.close()
            row.mtp_steps = None
        draft, row.draft = row.draft, None
        if row.runner is not None and hasattr(draft, 'taps'):
            row.runner.mixed_taps = None
        if draft is not None and draft not in self._available_drafts:
            self._available_drafts.append(draft)

    def _close_mtp(self):
        provider = self.generator._speculative_provider
        for draft in reversed(self._all_drafts):
            if provider is None or draft is not provider.draft:
                draft.close()
        self._all_drafts.clear()
        self._available_drafts.clear()
