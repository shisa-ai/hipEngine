---
status: closed
owns: Execution-decision refactor outcomes, defect inventory and lessons for regression prevention.
---
# Execution-decision refactor: what became easier to change?

**23 December 2026.** The [campaign](EXECUTION-DECISION-REFACTOR.md) improved change locality most in server dispatch and key/value (KV) cache placement. A maintainer can now change a dispatch rule without teaching the response formatter to predict it, or change page placement without teaching every consumer how to translate block IDs. Speculative recovery became safer, but remains the hardest path to change: a developer still has to reason about target writes, draft state and tokens already visible to a client.

The first audit (`956d014ee`) closed too early. Review found, among other things, that a borrowed slot could release its parent's workspace and a deferred copy could write back a shared prompt. **Correct output alone would miss both bugs.** The most useful tests asked who could write or release a resource, and observed the actual operation.

## What changed for maintainers

| Change someone wants to make | Where to start now | What still crosses the boundary |
| --- | --- | --- |
| Change thinking limits or speculative admission | `hipengine/server/speculation_routing.py`: `_resolve_mtp_thinking_policy`, `_mtp_dispatch_sampling` and `_resolve_realized_generation_route` | Queueing records intent. Planning may load a provider; only dispatch knows the actual group and current availability. Share the rule, not a stale answer. |
| Change streaming error handling | `prepare_single_stream`, `submit_single_stream` and `report_stream_failure` in `hipengine/server/api.py`; the answer itself is chosen in `_failure_http_error` in `hipengine/server/error_payloads.py` | Chat still emits its own role event. A failure after headers must travel in the stream. |
| Move cached pages | `hipengine/kvcache/pool.py`: `backing_pages` and `contiguous_backing_page` | A direct view needs contiguous backing. A readable page is not necessarily writable. The runner still checks shared ownership before copying back. |
| Change slot or workspace lifetime | `resident_slot_view` and `close` in `hipengine/runtime/qwen35_gguf_runner.py` | Slots borrow scratch but have their own cursors and capture leases. The batch owner must check all borrowers before teardown. |
| Recover from a failed speculative step | [Execution ownership](../../reference/EXECUTION-OWNERSHIP.md) and `hipengine/generation/qwen35_gguf_mtp2.py` | The executor knows which rows may have changed. The scheduler knows which tokens it published. Neither fact alone proves retry is safe. |

`git diff --numstat 08e459d71..371dede39` shows **−271 lines** in `server/api.py`, **+323** in `qwen35_gguf_mtp2.py`, **+380** across `hipengine/` and **+4,951** across `tests/`. We removed duplicated stream handling but added rollback and failure handling that had been missing. The large runner and generator files still cost readers time. We did not measure developer effort, and we found no reason to put unrelated model families behind a universal runner (`469d310a5`).

## Defect inventory

The range above contains 40 `fix:` commits. A commit can repair several symptoms, and some fixes needed follow-ups during the campaign. The rows group related failures rather than count independent production incidents. H1–H6 and M1–M4 identify the final review findings. Use `git show <commit>` for the implementation, tests and any accompanying worklog.

### Serving, admission and streaming

Multi-token prediction (MTP) proposes tokens for the target model to verify. When speculation is unavailable, an automatic request can use ordinary autoregressive decoding (AR); an explicit request must receive a named refusal.

| Failure | Correction | Commit |
| --- | --- | --- |
| A breaker could open while a stream waited, leaving it on a stale route. A transitional zero-draft route also bypassed availability checks. | Recheck availability at dispatch and report the actual fallback or refusal. | `ee61fcbaf`, `d69ec4c3c` |
| A stream sharing a buffered call lost row details or reported the prepared route. Peers could inherit each other's rollback reasons. | Preserve the dispatch decision and reason for each request. | `1c8553942`, `5ceb68272` |
| A singleton plan could survive batching, even when the provider returned no plan or refused the wider group (H3/H4). | Replan at the actual width and require admission for that width. | `b27a82a4c`, `75216bf5e` |
| An automatic batch could use an explicit-only plan. | Check automatic eligibility on the realized plan. | `4099060ee` |
| Startup exercised a different thinking policy from real traffic. Provider loading during planning could leave the first request using obsolete capabilities. | Use the served policy for warmup, refresh plans after loading and report the controls dispatch kept. | `cd405eba7`, `3ac1b8e01`, `8b1272f20` |
| A budgeted greedy request could be rejected for lack of a sampling capability it did not need. | Admit processed argmax only with a matching plan and verifier. | `27eb5b761` |
| Streaming failures did not count toward the shared breaker, while retryable admission failures could count. | Count runtime failures across delivery modes; exclude retryable admission rejections. | `747c9a947`, `2fa6efebf` |
| One failed group could count once per stream. Successful speculation did not clear earlier failures. | Count one failure per group and scope. Clear a pending streak only after real drafting without recovery; an open breaker stays open until restart. | `fdcecee0d`, `475ac277b` |
| A longer queued prompt could determine a shorter peer's breaker scope (M2). | Separate groups by the same prompt-length bucket used for failure accounting. | `106389693` |
| Streamed preparation errors lost the remedy available to buffered clients. An expired waiter could still prepare the engine. | Preserve the preparation guidance and check cancellation and deadline after waiting for the lock. | `9035c86b7`, `a95b909b6` |

### Constraints and sampling

| Failure | Correction | Commit |
| --- | --- | --- |
| Concurrent packed verification emitted malformed JSON or left a forced closing token queued. It could evaluate unreachable descendants after a rejected draft. | Check decoded prefixes on private state, stop at rejection and advance live constraints only for published tokens. | `1db3223e4` |
| Draft depth and publication index gave different remaining budgets. Scoring could fail on a draft already rejected (H2/M3). | Compute the budget after the token in both conventions and distinguish draft observations from publication. | `7fbe0203d` |
| Cancellation or failed commit could consume random draws. Forced tokens and shortened results could shift the next seeded sample (M1). | Sample privately and commit only the draws used by the published prefix. | `29fac2efe`, `e0104a260` |

### KV placement and resident lifetime

| Failure | Correction | Commit |
| --- | --- | --- |
| Ordinary prefill wrote pages 0 and 1 when the lease covered 1 and 2. | Validate coverage before reset, offset contiguous views and use gather or paged access for gaps. Centralize page translation. | `a046fbed7`, `b5bae232d` |
| Reset could erase a slot before pending packed state was copied back. | Flush first; if that fails, do not publish a reset cursor. | `03596cd9c` |
| Repeated or nested slot lookup could create different views of the same physical slot, hiding active captures from teardown. | Resolve through the batch root and register one view per slot. | `742ebf03e`, `23feddfba` |
| Closing a borrowed view freed shared workspace and left a closed view in the registry (H5). | Only root teardown retires the view. Context exit leaves siblings and the registered view usable. | `2ca7f5fc1` |
| A failed block-table replacement left a freed pointer cached; a failed upload also leaked the replacement (H6). | Upload before publishing, release a failed replacement and retain the old table for retry. | `b5086ef83` |
| When a peer finished early, deferred packed decode copied from row zero, rewriting shared prompt pages (M4). | Skip reused and cache-retained prefixes, reject invalid ownership and preserve all pending private rows. | `d9a7645e8` |

### Speculative transactions and fault containment

| Failure | Correction | Commit |
| --- | --- | --- |
| Rebuilding a target after a commit failure could overwrite shared KV. | Plan the affected group before resetting any row. Restore the exact prefix snapshot and replay only private tokens. | `37856bde5` |
| A replay mismatch could abort recovery, and other rebuild failures could stop unrelated requests. | Keep the scheduler's token, record mismatches and retire only the proven group when ordinary replay fails and device health is established. | `37856bde5`, `aeb5066c7` |
| Failure after tokens were recorded could trigger AR fallback and silently omit tokens from the stream. | Track commit before publication and retire affected requests instead of continuing from a false pre-commit state. Cover dense and mixture-of-experts paths. | `13ee3ee06` |
| Rollback errors could mask a landed commit or device fault. A live page did not prove the request owned it. Clients lost the rebuild error. | Inspect the exception chain, verify the pool's allocation identity and preserve the underlying failure in diagnostics. | `b2e801cb5` |
| A host-result write could fail partway through. A submitted native graph could fail before confirming whether it committed. | Mark physical or uncertain commits explicitly; rebuild or retire rather than assuming no write. | `29fac2efe`, `99c30255c` |
| A proposal failure could leave another row advanced; a failed undo could lose its backup. | Attempt every captured restore and retain failed checkpoints for retry. | `29fac2efe`, `23feddfba` |
| AR could resume with a pending restore, or be refused after successful rollback. Final release could repeat a failed undo and stop the service. | Check actual pending state, allow fallback after successful undo and retire failed requests without restarting undo on release. | `83261689e`, `b0e1f080f`, `3e2087b6d` |
| Kernel wrappers and native graph launches surfaced device failures as generic runtime errors. | Raise typed `HipError` for HIP status failures, including graph launch and synchronization. | `6860c597a`, `fdcecee0d` |
| hipBLASLt failures used a different status space and could be treated as local replay failures. | Use `HipblasLtError` and classify it as a device fault during recovery. | `27aa1f944`, `26da1fb97` |
| An apparently consistent cursor or identifiable group could allow fallback despite a device fault (H1). | Check for device faults before either fallback or request-level containment. | `20b4cfea7` |

**Related work outside the count.** The lead-in separated incompatible thinking budgets (`5dec49c46`). A parallel [cache-history investigation](../REASONING-CONTROLS.md#qwen36-history-dependent-output) traced Qwen3.6 output changes on cache misses to gaps selecting a different prefill executor. `a78dbe62f` addressed that selection; `d2f717bc2` recorded the evidence here. Tests for stale KV bytes, shifted and gapped prefix attention, and swapped private suffixes (`978cb1e03`, `9dbb766a7`, `a4d634058`) also protected behavior that already worked. They were not additional bugs.

### Follow-up review, after the range above

An external reviewer (findings R1–R17) and our own checks found more after `371dede39`. Most were not wrong decisions. The code that decided no longer had the information it needed, or several places decided the same thing.

| Failure | Correction | Commit |
| --- | --- | --- |
| A queue group refused at its width failed every member, although fewer rows could run. | Split the group and ask for admission again at the new width. | `978b21694` |
| Cancelling during a split could leave a request waiting for ever. A split stream could run without fresh admission (R5/R6). | Settle every member on its own terms and admit each half separately. | `fadc3a08c` |
| Reasoning limits the client named were dropped, clamped or lost when the close token could not be tokenized (R3, R11, R12). | Enforce a named limit or refuse it by name. | `8c7134fbb`, `49d0a5e6a` |
| `speculative: true` skipped the checks that `speculative_mtp: true` gets on native MTP models. | Read the request once into `SpeculationIntent` and carry that to the engine call. | `41c6bb686` |
| Five places turned failures into answers and disagreed for 22 of 77 pairs of failure and endpoint. | Map typed failures in one function. | `95dbc46fd` |
| OpenAI SDKs retried permanent failures, because only the JSON body said not to. | Send `x-should-retry`, and split codes that needed different answers. | `5de9b6a8f` |
| A failure after generation counted a request twice, and some streams then ended without an error event. | Settle one outcome when the response ends. | `c60ef375f` |

## How to catch the next one

1. **Change a fact between admission and execution.** Load the verifier late, change group width or open the breaker while queued. Check actual draft activity and each request's reason, not just HTTP success. Start with `tests/test_integration_server_batcher.py`.
2. **Observe writes as well as answers.** Shift or split the lease, retain a publisher's page and finish one peer early. Check pointers, lengths and untouched bytes. A write of identical bytes passes a logits comparison. See `tests/test_live_qwen35_gguf_chunked_prefill.py` and `tests/test_unit_gguf_packed_verify_layout.py`.
3. **Fail on both sides of publication.** Inject failures before submission, after a device write, after token publication and during undo. Check the client's token sequence, another request, server health and the next random draw. See `tests/test_unit_uncertain_target_commit.py` and `tests/test_unit_mtp_sampled_concurrency.py`.
4. **Exercise the second user of a resource.** Close a borrowed slot, reuse its sibling, refuse teardown during capture, then retry. Fail replacement allocation and upload separately. Verify the old buffer stays live and each allocation is freed once. See `tests/test_unit_qwen35_gguf_state_ownership.py` and `tests/test_unit_gguf_gapped_slot_local_prefill.py`.
5. **Run every failure through every exit.** Cross each failure type with each endpoint and response mode, including failures after generation succeeds. Check the answer and the request count. See `tests/test_integration_server_failure_ownership.py`.
6. **Run two groups at once.** Mix plain and speculative requests, and let them join, leave and be cancelled. Every single-group test passed while two groups were reading each other's packed KV slots. Give each request its own words to copy, so another request's text is unmistakable. See `tests/test_live_gguf_mixed_decode_groups.py`.

## Evidence and remaining work

The [integrated audit](../../../worklog/entries/20261222T193438.658674Z-lhl-execution-decisions-integrated-audit-f3c361.md) records the passing default suite and live `hipengine serve` checks on zbook with Qwen3.8-27B Q4_K_M. All 36 serial responses matched the earlier capture on text, token IDs, finish details and recorded speculation fields. The [concurrent JSON reproducer](../../../worklog/entries/20261222T110634.552344Z-lhl-packed-mtp-constraints-5ae7df.md) went from six invalid responses to six valid ones matching serial IDs. These are different comparisons: preserving a good baseline and correcting a known failure.

The default suite was not `--suite all`. We did not establish identical output across batch schedules.

The follow-up work settled two questions left open here. An [alternating comparison](README.md#what-it-costs) of the packed-slot fix found no throughput change on two models; it does not cover the earlier steps. A [prefill stall](../../reference/DEBUG-GFX1151-STALL.md#fast-reproduction-with-short-prompts-24-december-2026) on this host also occurs before that fix and may be the earlier GPU hang; its cause is unknown.

For the next recovery change, make the commit outcome, outstanding undo and affected requests visible together. For the next KV change, look for a shared way to ask which ranges are writable. Extract those decisions when another consumer needs them; splitting files alone would leave the same assumptions in place.
