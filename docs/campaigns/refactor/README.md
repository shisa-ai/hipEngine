---
status: current
owns: Sequence, scope, effort estimates and stopping points for execution and resource ownership campaigns.
---
# Refactor roadmap: from execution decisions to resource ownership

**26 December 2026.** E, F, G, H and J are complete. The review of H and J asked for [one correction](#what-the-review-of-h-and-j-found), which is in. The reviewer approved E's [second round](#what-the-review-of-e-found); the review of F asked for [three corrections](#what-the-review-of-f-found), which are in. J named [two extractions](#what-j-found), and both are done. G's [recovery rule](#what-g-changed) is in, with [six corrections](#what-the-review-of-g-found) from two reviews, and its question about seeds is [answered](#g-one-recovery-decision-after-a-failed-cycle). Use Qwen as the first implementation and a different provider or architecture to check each shared rule. A–D below record prior work. E–L do not change the [architecture](../../ARCHITECTURE.md), [scheduler](../../reference/CONCURRENCY2.md) or [speculative execution contract](../../reference/SPECDEC2.md).

## Next campaigns

| Campaign | Start when | First change | Done when |
| --- | --- | --- | --- |
| **E. Provider controls** | [Complete](#what-e-changed) | One module owns Qwen GGUF token selection | A new sampling control is refused by every route that does not declare it, with no edits to the server, scheduler or other providers, and every declared control is shown to work |
| **F. Decode grouping** | [Complete](#what-f-changed) | A test that records how today's four split points group one tick | One function returns the groups for a tick; the loop only runs them |
| **G. Speculative recovery** | [Complete](#what-g-changed) | Adapters report facts; one function decides and records | A new adapter supplies facts and undo, not a recovery policy |
| **H. Resident state** | [Complete](#what-h-changed) | A list of what outlives the step that wrote it, and who may overwrite it | A new execution path cannot forget to collect deferred writes, or overwrite state another cycle still reads |
| **I. Generator composition** | [Complete](#what-i-found) | Trace one seeded request through direct, streaming and resident generation | A report names a specific extraction with the change it would have saved, or says why none is worth making |
| **J. Shared-state survey** | [Complete](#what-j-found) | Read the five classes listed below | Each has a specific extraction, a reason to stay whole, or a named question |
| **[K. Repeated host work](HOST-SCALING.md)** | After all currently scheduled work and reviews | Re-review then-current main for avoidable linear and superlinear work, including new regressions | Recheck old examples, rank current costs and verify retained changes end to end |
| **[L. Prompt reuse](PREFIX-OWNERSHIP.md)** | In progress: P1, the [inventory](PREFIX-OWNERSHIP.md#what-exists) and Qwen's [retention](PREFIX-OWNERSHIP.md#retention-follows-memory) are done | Trace how each family reuses prompts today | An ordinary paged-attention model reuses prompts with no prefix code of its own |

I is an investigation, not a planned rewrite. Do not run G and H at once.

Rules for all of them:

- Land a reproduced defect as its own fix, before or after the move, never inside it.
- One commit per numbered step. Each step leaves the default path working and can be the last one.
- Compare speed only against the parent commit on the same host, model and route.
- Stop when the "done when" test passes. Record what was skipped here.

The A–D hours further down do not forecast this work.

### E. One rule for what a speculative route honors

A request carries about twenty controls: temperature, penalties, stop rules, thinking budgets, grammars and so on. Each speculative route honors some of them. At `0180b8f31` that fact was written down separately in the server, the engine loop and each provider, and the copies disagreed:

| Where | What was wrong |
| --- | --- |
| `muse_glimmer_dflash.py:_prepare_request` | Names five controls to refuse. Bias, penalties, suppression, `min_tokens`, thinking budgets, JSON forcing and tool constraints were accepted and ignored. The same defect was fixed in EAGLE-4 and DSpine by `4d74fc779`. |
| `gemma4_mtp.py:capabilities` | The sampler honors penalties, bias, `min_tokens` and budgets, but none were declared. |
| EAGLE-4 and DSpine | Honor `ignore_eos` and `eos_token_id` when called directly; the server refused both. |
| `engine_loop.py:_speculative_sampling_mode` | A second copy of `sampling.py:speculative_sampling_mode` with extra rules. |
| `qwen35_gguf_dflash2.py:TargetControl` | Reached nine private helpers of the autoregressive route and rebuilt its telemetry by hand (R0537). |
| `dflash2_cycle.py:_read_verify_logits` | Read a shared session buffer and checked only the winning token (R0538). |

Steps:

1. **Baseline.** Triage the live MTP failures in the [results below](#e-baseline). Refactor on a known baseline.
2. **R0537.** Move token selection, finish rules and sampler telemetry to one Qwen GGUF module used by both routes.
3. **R0538.** The verify result carries a logits view that is valid only for its own block.
4. **One rule.** Each provider declares the controls it honors once. The server, the direct call and the capability report all ask the same function which requested controls are missing.
5. **One classifier.** Delete the engine loop's copy of the sampling-mode rule.
6. **Locality check.** Every field of `GenerationRequest` must be classified as a control or not; a new unclassified field fails the test. A stand-in provider on an existing execution mode needs no scheduler or server edit.

#### What E changed

| Step | Commit | Result |
| --- | --- | --- |
| Token selection | `417e07da1` | Plain decoding and DFlash2 use `qwen35_gguf_selection.py` |
| Verified logits | `8f0b94665` | A block's logits cannot be read after another write |
| One control rule | `00dec55cf` | Providers declare a `ControlSupport`; the direct check, the capability report and the server read it |
| Muse | `463ba9c4e` | Ten controls it ignored are now refused by name |
| One classifier | `f9579f08d` | The engine loop's and the server's copies are gone |
| Locality | `ca7975346` | An unclassified request field, or a provider without a declaration, fails a test |

Requests that behave differently:

- An explicit draft-model request with `top_p`, `top_k` or `min_p` at temperature 0 runs on every provider. Those that do not sample used to answer 400. The filters cannot change the best token.
- The server accepts `ignore_eos` and `eos_token_id` for EAGLE-4 and DSpine, and the controls Gemma 4 applies. This list first included Inkling, wrongly: its generator did not publish them until `1f4291b16`.
- Muse DFlash refuses the ten controls above.

Through `hipengine serve` on the baseline host, eight request types (greedy, filtered, sampled, penalties, logprobs, stop, tool call, thinking cap), with and without speculation, on DFlash2 and MTP, gave the same 32 answers as `0180b8f31`. Speed did not change: whichever server ran second was up to 6% slower, in either order. On DSpine, requests with filters at temperature 0 or with `ignore_eos` were refused before and now give plain decoding's text; sampling and `logit_bias` are still refused. EAGLE-4, Muse, Gemma 4, Inkling and Laguna were checked on CPU only, because their weights are not on this host.

The same seed gave different text on DFlash2 and on plain decoding; that question moved to [G](#g-one-recovery-decision-after-a-failed-cycle).

Out of scope: retiring whole-request compatibility (R0188) or prompt replay (R0190).

#### What the review of E found

The review kept the implementation and asked for proof that each declaration is true. Several were not.

| Finding | Commit | Result |
| --- | --- | --- |
| Session reuse | `35f50987e` | Gemma 4, Laguna, Muse, EAGLE-4 and DSpine declared a resident session none of their draft routes keeps. They no longer do. |
| Named sessions | `2e2c19181` | A chat with a session name got 400 on targets that cannot keep a session. It now runs and rebuilds its history. |
| Seeds | `fb671f24e` | `seed` and `row_seeds` are controls. A provider that does not declare them refuses them. |
| Inkling | `1f4291b16` | It applied its controls but did not publish them, so the server refused them. |
| Muse end tokens | `fb0f71ba8` | Both routes always stopped on the tokenizer's end tokens, so `ignore_eos` did nothing and `eos_token_id` only added a stop. The draft route declared both. |
| Request sizes | `1290ba857` | EAGLE-4 and DSpine did not publish theirs, so an impossible size failed during generation instead of at admission. |
| MTP divergence test | `2554e57a9` | It stopped checking at the first differing token. It now scores every decision, requires a repeat to be identical and compares the final state. |
| Unread declarations | `df5e7c809` | `SpeculativeProviderCapabilities` described reservations nobody made. Removed. |

A contract test runs all ten providers against every control: a declared control must change the result as plain decoding does, and any other must be refused by name, directly and over HTTP. [Where each fact lives](../../reference/SPECDEC2.md#where-each-fact-lives) records the remaining capability types, reservations and execution paths.

Checked on real weights: Qwen3.8-27B with MTP and DFlash2, and DSpine's size limits, through `hipengine serve`. Every other provider is checked on CPU only, because its weights are not on this host.

Plain decoding on Qwen GGUF and Gemma 4 still accepts `resident_session_key` in a direct call and ignores it. The server does not send it there. [I](#i-which-generation-steps-the-model-families-repeat) covers it.

#### E baseline

Three older live files had not been run for this campaign. At `0180b8f31` on `zbook` (gfx1151), with Qwen3.8-27B Q4_K_M, all three failed. None of the failures was a wrong commit, a leak or a page-boundary defect, and none came from the execution refactor.

| File | At `0180b8f31` | Cause | Change |
| --- | --- | --- | --- |
| `test_live_gguf_mtp_eos.py` | Stopped at the first byte comparison | A block verifies its rows together and plain decoding runs them one at a time, so the two round differently. | State and scores have measured bounds. |
| `test_live_gguf_int8_mtp.py` | 11 of 30 failed | The same. One category prompt also chose between two nearly equal tokens. | The same bounds. Undo must still restore the exact bytes. A token may differ only where the target scores the two within 1.0. |
| `test_live_int8_mtp_prefix_reuse_cancel.py` | 2 of 2 failed | Prefill releases one 36-byte block table that the next verify recreates. A cancellation between the two leaves one allocation fewer. | One fewer is allowed; the next full request must return to the starting count. |

The bounds separate healthy from broken. Verified Conv and recurrent states differ from plain decoding by at most 0.14 (relative L2, worst layer), against 0.42 or more for a state one row off; the bound is 0.2. KV differs by at most 0.016, against 0.18 for one wrong token; the bound is 0.05. The 0.14 looked like a page-boundary defect because it sat at position 1,280. Shifting the text by ten tokens moved it by ten, and plain decoding shows 0.08 there when only its prefill split changes. Use real text for such checks: on one repeated token a healthy block already differs by 0.21.

### F. One owner for which rows run together

F has two parts. The ownership part needs no measurement: which rows form a group, who admits them, and what happens when one is refused, cancelled or arrives late. Steps 1 and 2 do that and keep today's groups.

The performance part (step 3) needed a profile of the packed slots before a design was chosen. On Qwen3.8-27B, two groups of two took 14.2 s where one group of four took 9.9 s ([what it costs](#what-it-costs)). The rule was fixed before the profile ran:

| If the profile shows | Step 3 |
| --- | --- |
| Copies and recapture dominate, and rows are compatible | Groups may mix plain and speculative rows |
| Copies and recapture dominate, and rows are not compatible | Groups are assigned to a workspace; a second one is charged against context capacity |
| Lost batching or waiting dominates | Nothing more; keep the function from step 2 |

All three steps are done. `plan_decode_groups` in `generation/decode_groups.py` returns the groups of a tick, in order, with a reason per row; `ResidentEngineLoop._run_decode` runs them. It replaced four functions that each split the tick after their own capability query. `test_unit_decode_groups.py` holds the table of groups.

Steps:

1. Record today's groups for each split point in a table test: widths below, at and above the limit, a plain peer, a refused row, a late arrival and a cancellation.
2. Extract one function that returns ordered groups with a reason per row. It must reproduce the table. Each row is admitted, run and published once, whichever group it lands in. F can stop here.
3. Run the profile, then apply the design it chose, with its own before-and-after measurement.

The scheduler still owns ready rows and slot identity; the runner still confirms resources. Do not add a second scheduler. Everything after a group starts executing belongs to G. Reject any gain that comes from starvation, less work or a silent fallback.

Tests to start from: `test_integration_generation_batch_scheduler.py`, `test_unit_specdec2_engine_frontier.py`, `test_live_gguf_mixed_decode_groups.py`.

#### What F changed

| Step | Commit | Result |
| --- | --- | --- |
| Table of groups | `b767c9e6a` | Each case checks which rows ran, that each ran once, and what each client received |
| One planner | `d39edf895` | Same groups and tokens as before in 12,273 random runs, except after an injected cycle failure, which now regroups only its own rows. A row is reported and prepared once, not once per attempt |
| Width limit | `d00987289` | The limit also applies to drafting rows beside a plain row, which could lose their drafts |
| One plain batch | `862553281` | Rows that do not draft share one batch per tick, each with a reason |
| Verify graph | `051272ac3` | Capturing a longer graph no longer ends drafting for the request |
| Drafter input | `bb81d71bd` | Each slot keeps its own last hidden row |

The last one was found by the step 3 profile and matters most. All slots wrote their last hidden row to one address, and the drafter read it a cycle later. In a group of MTP rows all but one drafted from another row's state; beside a plain row all of them did. The target rejects bad drafts, so the text stayed right and no test failed. Qwen3.8-27B through the server, 64 tokens per request, medians of three runs before and two after:

| Workload | Before | After |
| --- | --- | --- |
| Four MTP requests | 14.05 s | 7.95 s |
| Two MTP and two plain | 18.20 s | 12.18 s |
| The same pairs in series | 14.65 s | 12.34 s |
| Four plain requests | 10.11 s | 10.05 s |

**Step 3 result: nothing more.** With the drafter fixed, alternating the pairs takes 0.99 of the time of running them in series. A step costs the same either way: 212 against 209 ms for the MTP pair, 105 against 104 ms for the plain pair. So copies and recapture are not the cost; the rest of the gap to one group of four is lost batching.

One option is left for a decision, not started: put the plain rows in the MTP pair's verify pass. Going from a pair to four MTP rows adds 8 target rows and 113 ms, so two plain rows should add about 30 ms where their own step takes 105 ms. That is a projection from step times, not a measurement.

#### What the review of F found

| Finding | Fix | Reach |
| --- | --- | --- |
| A cycle that also carried plain rows was not held to the width limit | `e9f666edb` | No current runner: Qwen4Exp's shared cycle has a limit equal to its capacity, and the dense adapter refuses mixed groups |
| A row that had stopped drafting was still planned to draft where the provider would accept it | `c46cd0209` | Qwen4Exp with `HIPENGINE_QWEN4_EXP_SHARED_MTP_TARGET=1`, off by default. On Qwen4-35B the plan claimed 4 drafts for such a row in 24 of 25 cycles; the runner made none, so the text was right |
| The live test of accepted drafts did not prove that the rows ran together | `e29ce9cf2` | It now records the groups the engine runs, and fails if requests run one at a time |

Both planner defects were there before F. The random comparison missed the first because its width rule skipped cycles with plain rows, and the second because its stopped rows were always refused by the provider too. The table now checks every rule on every tick.

Correct text does not show that speculation worked. Any test of a speculative path should also check what was drafted, what was accepted and which rows ran together.

Measuring MTP at two to four requests afterwards led to two more changes:

- **A crash, `c218fddbf`.** A long prompt in a group grows the shared slots, whose pages are then out of order. The decode graph reported that case under a name the execution manifest refused, so later pairs of short greedy requests failed with HTTP 500. v0.11.0 does the same. The unit test had stubbed the manifest.
- **Automatic groups.** Default requests on Qwen3.8-27B now draft in groups of up to four on gfx1151, 1.12 to 1.35 times as fast ([measurement](../../../benchmarks/experiments/2026-12-25-automatic-mtp-width-2-4-4yznqoq4rezD.md)).

**Older MTP figures.** `scripts/gguf_mtp_c1c8_server_bench.py` sends the same prompt in every row. All rows then have the same hidden state, so its figures were not lowered by the shared hidden row, and it could not have found that defect. Sweeps over different prompts before `bb81d71bd` were affected. Check which kind a figure is before reusing it or the decision it supports.

### G. One recovery decision after a failed cycle

`speculative_failure.py:CycleFailure` already answers whether requests may continue. Three adapters still wrap it in their own policy (`recover_cycle_failure` in the dense, mixture-of-experts and PARO MTP adapters). They differ in whether they report an unfinished undo, record a reason, or disable the row. Start by checking whether the mixture-of-experts adapter, which reports no unfinished undo, can leave one.

Also decide how long a request stays off drafting. The dense adapter turns it off for the rest of the request after any recovered failure, even one raised before anything launched. `051272ac3` fixed one such case, a verify graph closed by a longer one. The text was right and the failure was in the response diagnostics, but nothing checked them, so the lost drafts went unnoticed.

Steps: write a table test over failure point × adapter; move the decision, the recorded reason and row retirement to the shared module; leave undo mechanics in the adapters. Fail before submission, after a write, during undo and after partial publication. Check a surviving peer, the next random draw, the next token and service health. Tests: `test_unit_uncertain_target_commit.py`, `test_unit_mtp_sampled_concurrency.py`.

**Design question: what does a seed promise when the server picks the route?**

| Property | Answer |
| --- | --- |
| Every route samples the target's distribution | Required |
| The same seed on the same route repeats the text | Required |
| The same seed on another route draws the same numbers | True for every route that uses `RowSamplingState` or the GPU sampler. See [SAMPLING.md](../../reference/SAMPLING.md) |
| The same seed on another route repeats the text | Usual, not promised: a batch or a drafted chain rounds the logits differently |

DFlash2 takes requests automatically when it is idle, so server load could change a seeded answer. The routes the server swaps used three rules: the GPU sampler hashed the seed, the position and the batch row; host sampling read one sequential stream per request; and host-sampled MTP took up to two numbers per token from that stream. All now use the seed and the position.

Checked on gfx1151 with Qwen3.8-27B, three prompts and two seeds at temperature 0.8: plain and MTP decoding with the GPU and the host sampler, both MTP routes with a failed cycle, and DFlash2. Five of the six texts are the same on every route. In the sixth, all drafting routes leave the plain text at the same character. Before, host sampling and DFlash2 left it at the first or second character.

The comparison also found that a lone drafted request ignored its sampler on a server with several slots, in v0.12.0 too. `53f822320` fixed that.

#### What G changed

`CycleRecovery` in `speculative_failure.py` now decides for all three MTP adapters what each request does after a failed cycle: draft again after one plain step, go on without drafting, end, or stop the service. The adapters supply facts and undo their own cycle. The rule is in [EXECUTION-OWNERSHIP.md](../../reference/EXECUTION-OWNERSHIP.md).

A request used to lose drafting for good after one recovered failure. It now takes one plain step, reported as `cycle_failed`, and drafts again. A second failure ends drafting for that request. PARO still stops at the first, because its drafts cannot follow a plain step.

Drafting again needed one more undo. Verification writes over the hidden row the next draft starts from, even when nothing is committed. The shared adapter now puts that row back.

It also needed a plain step to be safe between two cycles. A lone request on Qwen3.6-35B-A3B records its plain step as a graph. The graph takes its next token from memory that verification writes, and expects the position where the last plain step ended. An undone cycle between two plain steps gave a wrong token, and a committed one gave HTTP 500. The GGUF runner now closes that graph when the request drafts. `main` answers HTTP 500 too if its planner is made to take plain steps between drafts; by itself it was not seen to.

The mixture-of-experts adapter reports no unfinished undo because it cannot leave one: its draft cursor moves only when a cycle completes.

Checked on gfx1151, through the server, with failures raised at nine points of a cycle, from finding its frontier to releasing its claims:

| Check | Result |
| --- | --- |
| Qwen3.8-27B, one 48-token request, one failure before or after drafting | 14 cycles in 3.5 s. Before: 2 cycles in 5.1 s. Without a failure: 3.4 s |
| Qwen3.6-35B-A3B, one failure | 16–18 cycles; 16–19 without a failure |
| Second failure in one request | Drafting ends, the request finishes, and the next request drafts |
| Without failures, against its parent `11576ee7d` | Same speed: 3.35 s and 3.40 s for that request; `test_live_gguf_draft_prefix_reuse.py` takes 92 s and 93 s on the 27B, 59 s on both for the mixture of experts |
| State before the failed cycle against state after the undo | 50 comparisons over both models, alone and in groups: K/V, recurrent and convolution state, position and tokens have no different byte. Disabling the undo makes the comparison fail |

A failed cycle gives the same text as a planned plain step in the same place. This was compared in the `strict` profile on Qwen3.6-35B-A3B, with one slot and with four. On this model the greedy text itself depends on which steps draft and on who shares a step. `main` does the same without any failure, also in `strict`: one slot gives other tokens with drafts than without from token 45 on, and one of three prompts has two texts in a group of three.

Working on it found two defects, fixed on their own:

| Defect | Commit | Where it showed |
| --- | --- | --- |
| A sampled request that drafts failed with HTTP 500 on a mixture-of-experts server with one slot | `3594a6ebc` | Since `42c4cc4fc`; not in v0.12.0 |
| A seeded request drew other random numbers when it ran in a later row of a batch | `11576ee7d` | Every GGUF model that samples on the GPU |

Not checked: gfx1100, a real device fault, and PARO on hardware, because its weights are not on this host. PARO is covered by unit tests.

#### What the review of G found

Two passes, all in the first commit of G.

| Finding | Correction |
| --- | --- |
| PARO forgot that it had committed just before it built the result. A failure there sent the request back to plain decoding, and the client lost the tokens in between | The runner records the commit and the next cycle clears it, so the record lasts until the engine has the result. PARO now uses the same record as GGUF |
| The limit of one retry was applied while undoing a cycle. A cycle that failed before it held its claims was never undone, so it could fail once per token forever | The recovery decision applies the limit, and it runs after every failure |
| Each adapter still held part of the decision | `CycleRecovery` holds all of it. The adapters keep facts, undo, rebuild and release |
| A reservation whose release failed stayed held. The planner then refused drafting to every later request, and nothing reported a failure. `main` had this before G: after one failed release, seven more requests to a live server ran 0 cycles each and reported no failure | The recovery frees it if the failed cycle owns it and the device is quiet. Otherwise the service stops |
| A cycle that failed very early was judged by the commits of the cycle before, so a request that had just published tokens was ended. `main` had this before G | The engine announces each cycle to the runner before anything else in it |
| A broken page lease found while releasing drafts was noted and ignored | It stops the service, like one found anywhere else |

Fixing them turned up one more: PARO stopped the whole service when only one request was lost. Its runner now ends that request, as the GGUF runner does.

`test_unit_cycle_failure_engine.py` fails a cycle at ten points through the engine loop, from finding its owner to releasing its claims. It compares every token the client gets, and checks that the requests after it draft again.

For the host-scaling review: the recovery now computes one answer for the whole group instead of one per request.

### H. Two operations on the packed slots

The defects found in B, E and F have one shape: a result was still needed after the storage that held it had been handed on. `8221e5ce7` had made `PackedSlots` the only record of what the slots hold, but callers still had to remember to ask it: 15 checks in `runtime/qwen35_gguf_runner.py` read it directly. H lists what outlives the step that wrote it, then makes the storage answer instead of the caller.

| State | Read later by | What stops another request from overwriting it |
| --- | --- | --- |
| Layer scratch | Nobody, once the pass returns | Nothing needed. One exception: the token buffer is also the next input of a lone request's recorded graph. The scheduler closes that graph when a second request arrives. |
| Last hidden row | The next draft | Each slot has its own row (`bb81d71bd`) |
| Verifier logits and top tokens | Sampling and log probabilities of the same block | `VerifyHeadStorage` hands out the buffer and counts writes; a later read of an older block fails |
| Packed recurrent state | The group's next step; the commit of a verified block | `PackedSlots`. A commit fails unless the session it writes to still holds the slot its rows were left in |
| Recorded graphs | Every replay | Work that takes the slots closes them. A session's own buffer growth closes its graphs, and the session records them again |
| Shared prefixes | Every borrower | Whole pages, counted per borrower. New rows go to private pages, and the recurrent state is copied |

#### What H changed

| Step | Commit | Result |
| --- | --- | --- |
| Two operations | `e5f6c4cc4` | Work that overwrites the slots takes them over; work on one session's own state collects only that session's results. One refusal stays, before the workspace is freed |
| One way in | `62b11df07` | Fetching the slot buffers takes the slots. A caller must name the group that continues there |
| Verifier logits | `6027f6cda` | One owner for the logits and the five buffers beside them. No writer has to retire old views. Growth allocates before it frees |
| Prefix watch | `a9e4cb31c` | `test_live_gguf_shared_prefix.py` reads the shared pages, saved state and draft checkpoint at every scheduler step |

Listing the writers and readers found five defects. All are fixed:

| Defect | Commit | Where it showed |
| --- | --- | --- |
| A long INT8 prompt is prefilled in pieces, and resumed on memory that decoding in between had replaced. Every active request failed with HTTP 500 | `a69766054` | gfx1100's default route for INT8 without the prefix cache. Reproduced on gfx1151 with gfx1100's plan |
| The first sampled MTP request of a server failed with HTTP 500 if its last cycle drafted less than the others. Recording the deeper graph had closed the shallower one | `cd70e793b` | Mixture-of-experts models, one request at a time. v0.11.0 fails too |
| A sampled MTP request verified without its graph for good once any other request had arrived | `de57c5e24` | 220 tokens took 14.6 s after a one-token guest, now 13.2 s |
| Pieces of a long INT8 prompt ran without the prefill kernel settings | `2f9a72e5e` | The same route as the first; 1.3% faster |
| A failed growth of the verifier buffers left freed pointers behind | `6027f6cda` | Found by reading; never seen |

One retained prefix was followed through borrowing, slot reuse, workspace growth, graph replay and eviction under a borrower. No shared byte changed, no borrower could write a shared page, and the pages were freed once, after the last borrower. Flipping one byte from outside fails the test. Qwen GGUF does not use the pool's copy-on-write.

PARO keeps the same rule another way. It compares every live address before a replay, and closes its graphs before a buffer shrinks. It never leaves results waiting in shared slots. Nothing is shared beyond the rule.

Checked at `62b11df07` on gfx1151: the full unit and integration tiers, and the live files for INT8 drafting, mixed groups, graph churn, pool ownership, suspended prefill and the shared prefix. Speed did not change. With Qwen3.8-27B through the server, 48 tokens per request, two runs each in the order before, after, after, before:

| Workload | Before | After |
| --- | --- | --- |
| One default request | 3.82 s | 3.86 s |
| One sampled request | 3.23 s | 3.25 s |
| Four default requests | 8.46 s | 8.55 s |
| Four plain requests | 8.42 s | 8.45 s |
| Two default and two plain | 11.48 s | 11.45 s |

The text was the same in every run. The same version varied by up to 9% as the machine warmed up.

Left open:

- None of this ran on gfx1100. The INT8 fixes used its prefill plan on gfx1151.
- A long INT8 prompt that alternates with decoding reallocates the workspace at each switch. It is correct, but not free.
- ~~Sampled requests never reuse a prefix on Qwen GGUF.~~ They do since `42c4cc4fc`; see J. This entry first said no reason was recorded for the limit. There was one: `AGENTIC-OPT.md` asks for the same tokens from a seed with and without the cache first.

#### What the review of H and J found

The review kept H's implementation and accepted J as a first pass. It asked for one correction, fixed in `d90d75c08`.

A verification can leave its rows in the slots until the accept is known. Since `e5f6c4cc4` the commit checked one counter for all slots, which moves when the slots are taken but not when one slot is released. After a slot was reset, the commit would still have written the old rows into its session. No scheduler sequence is known that does this.

Each slot now has its own ticket. A commit needs the ticket its rows were left under, and a destination that holds that slot. Writing the tests showed the same gap in two more places: a slot whose state was replaced by a prefix clone, and a commit aimed at another session. A group is now checked completely before its first write, so one lost row no longer leaves its peers half committed. `test_unit_gguf_packed_verify_commit_ownership.py` watches every write of the three commit paths; 11 of its 32 cases fail on the old code.

### I. Which generation steps the model families repeat

Trace the same seeded request through direct, streaming and resident generation in `generation/qwen35_gguf.py`, then in Gemma 4 or NemoChonk. Mark where construction, capacity, session acquisition, preparation, execution and result assembly are decided more than once. Include a failure during preparation and one after generation.

E already found three cases. Muse decided its end tokens separately on each route. Inkling's generator did not pass on what its provider declared. The request sizes existed for DFlash2 but not for the two providers that share its base class. A fourth is open: a direct call on plain Qwen GGUF or Gemma 4 accepts `resident_session_key` and ignores it. Look for a common cause before proposing a structure. A new family must not have to implement Qwen's recurrent state, draft alignment or numerical schedules to reuse lifecycle handling.

#### What I found

I traced one seeded request on each route and noted every function of hipEngine that ran (NemoChonk Nano and Qwen3.6-35B-A3B, `zbook`):

- **Direct, streaming and server calls take the same path.** A streaming call runs 511 functions on Nano and 1,230 on Qwen. All but 13 and 12 of them also run in a direct call, and those are the collector that hands out chunks. The server adds its own code and calls the same engine. All of these routes gave the same text on each model.
- **Drafting is a path of its own**: 1,179 more engine functions on Qwen, 184 on Nano. The drafted text differs on Qwen, which reads the prompt with other kernels then.
- **Two families share what is around a step.** Of the functions in `generation/`, Nano runs 271, Qwen 339, and 190 are the same ones. Among the others, 12 have the same name in both. These are the methods that the engine loop calls, such as `prefill_batch`, `decode_batch` and `reclaim`.

So the generators repeat many steps, and most of those have an owner by now: F has the groups, G the recovery, H the slots, L the stored prompts. [P6](PREFIX-OWNERSHIP.md#a-model-without-a-line-about-prefixes) made one loop for a model that reads one prompt at a time, and Hy4 and dense Llama use it. What was left without an owner is **when an answer ends, which of its last tokens are not text, and what a stream holds back until that is known.** Nineteen places in ten modules decided the first two and six the third, besides Gemma 4 and Muse Glimmer, and they disagreed:

| Question | Answers before |
| --- | --- |
| What is reported for the model's end token? | `eos` in Qwen GGUF, PARO, Qwen 4, Hy4, dense Llama and for drafts; `stop` in NemoChonk, Maple and Inkling, and for Laguna's second end token. The [API](../../API.md) documents `eos` |
| What is reported for a stop token that the request names? | `stop_sequence` in most; `eos_token_id` in NemoChonk, Maple and Inkling |
| What does `min_tokens` hold back? | The end token only, as [documented](../../reference/SAMPLING.md); in Qwen 4, Laguna, Hy4, dense Llama and the final trim of drafts also what the request names |
| Two stop sequences match at the same token. Which one counts? | The longest, or the first in the list. With the first, the text can still contain the other one |
| Is the stop part of the text? | In a stream no. In a whole answer of NemoChonk, Qwen GGUF, PARO, Maple and Inkling yes. Seen on Nano and on Qwen3.6-35B-A3B: `seven, eight, nine,` and `seven, eight,` for the same request. An answer that ended by itself had `<\|im_end\|>` in its text |
| Are its log-probabilities part of the answer? | In a stream, Hy4, dense Llama and Gemma 4 no. In a whole answer of the others yes |
| Does the server name the stop string that matched? | For whole answers, because the engine had left it in. In streams never |

**The extraction is `generation/finish.py`:** `answer_end` says whether the last token ends an answer and why, `visible_tokens` cuts what is not text from tokens, records and pieces alike, and `held_tokens` says what a stream may not publish yet. Ordinary decoding, the check of drafts, the final trim, whole answers and streams use them. `tests/test_unit_finish_rule.py` runs one table of cases through all of these. In `hipengine/generation` and `hipengine/speculative` the change removes about 800 lines and adds 320.

The server had relied on the difference: it found a stop string in the text because whole answers kept it, and the end of a tool call too. It now puts back the text of the stop that the engine reports and cuts it by its own rule, for both kinds of answer.

What it would have saved: each of these changed the rule in one family or one route only.

| Commit | What it repaired |
| --- | --- |
| `fb0f71ba8` | Muse Glimmer ignored `ignore_eos` and an end token of the request |
| `09a5d6f53` | PARO ignored the end token of the request |
| `4c1995a02` | NemoChonk had no stop sequences on any route |
| `90c4022fa`, `ccb65a3e3`, `e015e4407` | Drafting routes ended at another token than ordinary decoding, or showed the stop as text |

What is not worth extracting:

- **Gemma 4 and Muse Glimmer keep their own check.** Gemma's sits in its sampler, which can take tokens back and also counts the thinking budget. Muse Glimmer leaves its end token in the text, and there are no weights here to check a change. Both report `stop` for the end token, and the engine has a line for that.
- **One base class for resident and single-prompt generators.** As the trace shows, what they share has owners. The steps themselves differ in batching, recurrent state and drafts. A common class would need a switch for each.
- **The cohort planners of Qwen GGUF and Qwen 4.** They let the first of several equal prompts read alone and the others wait. `PromptReuse.later` does the same for NemoChonk. Replacing them saves code and changes when requests start, so it needs its own measurement.

The open question from E, `resident_session_key`, answers itself: since stored prompts are found by their tokens, no generator picks state by that key. Laguna reads only its `append_none`. A direct call may therefore ignore it.

### J. Survey the shared-state classes

J read five classes that hold mutable state several paths share, and traced one recent change through every place in each that had to decide something. Length alone is not a finding: a long set of distinct kernels may need no change.

#### What J found

| Class | Change traced | Verdict |
| --- | --- | --- |
| `Qwen35GGUFResidentSession`, 17,662 lines | `bb81d71bd`, one last hidden row per slot | Extract how a slot is made: **done**, below |
| `Qwen35GGUFResidentModelRunner`, 7,035 | `8221e5ce7`, groups kept out of each other's slots | Extract how a prefill is published: **done**, below |
| `Qwen35GGUFMTP2Adapter`, 6,568 | `de57c5e24` and `cd70e793b`, graphs closed by other work | A question for G, below |
| `Qwen35ParoResidentSession`, 13,333 | `4d12a81de`, delayed PM4 graphs | Stay whole. Each decision was made once: when to record in the generator, and who owns the submission in the session. Its three scratch maps are re-pointed between widths, but every graph checks their addresses |
| `Qwen35ParoDecodeState`, 9,999 | `16d561748`, residuals written straight to the next layer | Stay whole. It launches kernels and writes ten attributes of its own, mostly caches. The change passed one argument down |

**How a slot is made.** `resident_slot_view` copied every field of the batch owner's session and then reset the ones that must not be shared, by hand. A new field was shared unless somebody remembered it, which is how the last hidden row came to be shared. Now [the view names what it takes](../../reference/QWEN-GGUF-RUNTIME.md#what-a-slot-takes-from-its-batch-owner) and everything else starts empty. `bb81d71bd` would have been unnecessary.

| Step | Commit | Result |
| --- | --- | --- |
| Commit tables | `41d7c3abb` | One owner instead of four copies of the logic over 14 shared fields; 598 lines fewer |
| Last hidden row | `5c19aa8f7` | Its address and whether it is normalized are one value. They were set separately, in 17 places in 5 files |
| The view | `bf8a44723` | 48 hand-written lines become 12, and two lists of what is taken. A test fails if construction sets anything that neither list nor the test names |

The first step fixed a leak: every change in the number of rows allocated a new set of tables and kept the old one until the model closed. With Qwen3.8-27B and four slots, each wave of four requests added 9 buffers, 105 to 141 over five waves. It now stays at 95 to 96. The last step fixed a second one, found by reading: a slot that prefilled through AOTriton never destroyed its stream and two events.

Checked at `bf8a44723` on gfx1151: the full unit and integration tiers, and the live files for INT8 drafting, mixed groups, graph churn, draft, sampled and shared prefix reuse, and suspended prefill. Speed did not change beyond drift. With Qwen3.8-27B through the server, 48 tokens per request, in the order before, after, after, before, each run timed twice:

| Workload | Before, first run | After, two runs | Before, last run |
| --- | --- | --- | --- |
| One default request | 4.82 s | 4.95, 4.93 s | 4.93 s |
| Four default requests | 10.52 s | 10.63, 10.68 s | 10.67 s |
| Four plain requests | 9.56 s | 9.72, 9.76 s | 9.73 s |
| Two default and two plain | 12.94 s | 12.92, 12.98 s | 12.96 s |

The text was the same in every run. None of this ran on gfx1100.

**How a prefill is published.** Done in `42c4cc4fc` and `e0fdc5782`. Nine places each ran a prefill, set its time and chunk count and refreshed the prefix cache. `_publish_prefill` now does all three. The DMS route keeps its own cache and stays apart. Sampled prompts had two routes of their own, now one, which runs in scheduler chunks and stops at the cached boundary as greedy does. Measured on gfx1151 with Qwen3.8-27B through the server:

| Sampled workload | Before | After |
| --- | --- | --- |
| Follow-up with 3,840 of 3,890 tokens cached | 16.9 s | 0.66 s |
| Four requests that share 768 of 800 tokens | 15.7 s | 8.6 s |
| Longest wait of a decoding request while a 1,950-token prompt arrives | 8.7 s | 1.3 s |
| That prompt itself, beside the decoding request | 9.3 to 9.6 s | 9.9 to 10.0 s |

A seed gives the same tokens with and without the cache; [the runtime contract](../../reference/QWEN-GGUF-RUNTIME.md) names the two exceptions, which greedy shares. `test_live_gguf_sampled_prefix_reuse.py` checks it, and fails if one layer's restored state is zeroed.

The work found two defects in the prefix cache, both also in v0.11.0:

| Defect | Commit |
| --- | --- |
| A prompt of 1,024 tokens or more could get HTTP 429 on an idle server, because cached prefixes left no free run of pages long enough | `4c4a92f5c` |
| The prefix index kept about 2 MB for each finished 3,840-token prompt, and a refused insert left its prefix uncacheable until a restart | `f4ddef827` |

The review of this work kept it and asked for two corrections, both in code it had added:

| Correction | Commit |
| --- | --- |
| Cancelling a prompt climbed the prefix index again from every page boundary: 2,113,536 node checks for 32,768 tokens, now 32,768 | `5df143785` |
| A cache callback that frees pages without saying so was taken as a refusal. Qwen's callback always says how much | `14f547d41` |

It also asked for more combinations. The live tests now cover greedy and sampled requests over one prefix in both orders, penalties over the whole prompt, a second seed, cancellation, and eviction under a sampled borrower.

Two older gaps in reuse were closed afterwards. `test_live_gguf_draft_prefix_reuse.py` checks both:

| Gap | Commit | Measured on gfx1151 |
| --- | --- | --- |
| A request that drafts on a mixture-of-experts model never reused a prefix. The drafter runs the last prompt row late, so its position read 1 at the boundary and its checkpoint was refused | `699c72bdc` | A repeated 4,202-token prompt on Qwen3.6-35B-A3B: 4.2 s to 0.22 s |
| A greedy hit that left exactly one token to prefill decoded without drafts | `7cd6fe0a5` | Accepted drafts after a hit, 0 to 15, the same as without the cache |

**Question for G.** The adapter verifies one row in `execute_target_frontier` (484 lines) and several in `_execute_target_frontier_batch` (630). They share two helper calls and commit separately, so `8221e5ce7` had to record accepted rows in one of them only. Six places decide what to do when a target graph is missing. Can one row be a group of one without losing the device-side draft handoff? If so, G has one recovery path to unify per adapter instead of two.

[L](PREFIX-OWNERSHIP.md) is in progress. I follows, so that it builds on shared prompt reuse and not on the present copies. [K](HOST-SCALING.md) waits for both.

The five classes are a first pass, not the whole engine, and leaving the two PARO classes whole holds for the changes traced, not for every responsibility in them. The review names where to look next: `runtime/gguf_linear.py`, `runtime/qwen4_exp_runner.py`, `runtime/laguna_gguf_runner.py`, `runtime/nemochonk_device.py`, generation for Qwen GGUF and PARO, and loading and capacity planning.

## Prior campaigns A–D

The original estimates and source spans below are from the planning snapshot at `a521ab2a2`. Work deferred here has moved to the campaigns above.

| Campaign | Status | Done | Not done |
| --- | --- | --- | --- |
| A. Server lifecycle | Complete | One lifecycle ends every request; one stream object sends usage, errors and `[DONE]` (`571325f0e`). | |
| B. Resident session | Ownership defect fixed | One record says what the shared packed slots hold, which stopped text mixing between requests (`8221e5ce7`). | Splitting the session class further: moved to H and J. |
| C. Adapters | Recovery rule shared | PARO now follows the same failure rule as the GGUF adapters (`3153e7f36`). | Construction, compatibility paths and shared preparation were not restructured. Shared controls moved to E, recovery to G. |
| D. Shared engine | Two lifecycle gaps fixed | Whole-model work waits for an idle engine, within the queue bound, and is dropped when its caller leaves (`d97993d0f`, `0f4ed6ba5`). | How the engine loop splits a tick into groups: moved to F. |

The server and runtime face different versions of the same problem. A generator can finish while the HTTP response still fails. A device kernel can finish while the result still needs to be published or discarded. In each case, find the component that knows the outcome and give it responsibility for the transition.

## Campaign records

- [Execution decisions: plan and review procedure](EXECUTION-DECISION-REFACTOR.md) — the original work order, baseline checks and rollback criteria.
- [Execution decisions: post-mortem](EXECUTION-DECISION-POSTMORTEM.md) — what became easier to change, defects found and regression lessons.

Keep new plans and post-mortems for this series here. Link them above when work starts. Keep current subsystem contracts in [Architecture](../../ARCHITECTURE.md) and its references, and individual removal conditions in the [cleanup ledger](../../REFACTOR.md). This roadmap records priorities, not new execution rules.

## Original A–D effort and order

| Proposed campaign | Relative effort | Projected active time | Main uncertainty |
| --- | ---: | ---: | --- |
| A. Server lifecycle and orchestration, remaining work | 0.15–0.30× | 2–3 h | Sharing stream completion without changing event order |
| B. Qwen resident-session ownership | 0.45–0.85× | 5–9 h | Device lifetimes, replay and performance validation |
| C. Generation and speculative adapters | 0.25–0.50× | 3–5 h | Which paths genuinely share execution semantics |
| D. Shared engine and scheduling | 0.15–0.30× | 2–3 h | Cancellation races and publication across queues |
| **A + B, then reassess** | **0.60–1.15×** | **6–12 h** | |
| **A through D if all are justified** | **1.00–1.95×** | **10–20 h** | |

**What 1× means.** On `zbook`, the branch range `b019a18a4..a521ab2a2` contained 87 commits: 50 fixes, 11 refactors, 12 tests, 11 documentation changes and 3 features by subject prefix. The net diff under `hipengine/` touched 79 files, with 19,347 lines added and 17,556 removed. The earliest and latest author timestamps were 29.4 hours apart. Reproduce with:

```sh
range=b019a18a4..a521ab2a2
git log --format='%at %s' "$range" | sort -n
git diff --shortstat "$range" -- hipengine/
git log --format= --name-only "$range" -- hipengine/ | sort | uniq -c | sort -rn | head
```

The ratios are engineering estimates; plan by them. The hours multiply each range by 10.5 h, rounded after summing. That is the 29.4 h span without its six gaps of more than an hour between commits, which total 19.0 h. The cutoff matters: dropping gaps over 30 minutes leaves 7.8 h, and over two hours 13.5 h. Commit times cannot show unattended work inside a gap or idle time between close commits, so the hours are a rough guide, not labor or compute cost. Waiting for review, a lead decision or a free GPU comes on top. The projections assume comparable staffing and GPU access, no new algorithms and no change to the numerical schedules. Budget for defects uncovered during extraction; commit counts alone cannot tell us what fraction of time went into fixes. Refresh each estimate against a new baseline before starting it.

## A. Finish the server lifecycle

At the snapshot, `server/api.py` had changed in 31 commits. Its `create_app()` still spanned 5,262 lines, including 837 for `eager_load_model()` and separate single- and multiple-choice chat stream handlers. The reason to extract them is that a change to one request outcome still reaches several handlers.

Already in place at `c60ef375f`:

- `SpeculationIntent` carries what the client asked for to the engine call, separate from the route decision and the dispatch record. An explicit request runs or gets a named refusal (`41c6bb686`; `9c029eb0d` closed the case where a provider had some sampling controls but not the requested one).
- `error_payloads._failure_http_error` maps every typed failure to its answer (`95dbc46fd`), and every emitted code has a retry verdict (`5de9b6a8f`).
- `_RequestOutcome` counts a request once, when its response ends (`c60ef375f`).

Done in `571325f0e`, `866db0ab2` and `d97993d0f`:

- `_RequestLifecycle` owns the deadline, cancellation, cleanup and the single count. `GenerationStream` alone sends usage, error events and `[DONE]`. The [architecture owner table](../../ARCHITECTURE.md) lists the modules.
- Buffered answers, chat streams, media chat, tool and reasoning formatting live outside `create_app()`, which fell from 5,262 to 841 lines.
- Model loading, smoke checks and readiness moved to `server/startup.py`.

Defects found and fixed on the way: streamed chat turns were missing from stored sessions; a tool call cut off by the token limit ended as a finished call; a cancelled multi-choice stream lost its usage; a stream nobody read never ended its request; and image generation ran beside resident text, which could close the engine.

**Done when:** a change to how a request ends is made in one place for all response modes. A failure after successful generation must still produce one failed request and, on a stream, an error event; `tests/test_integration_server_failure_ownership.py` holds that. Exercise buffered and streaming responses, single and multiple choices, cancellation, deadlines and failures before and after headers. Compare the live HTTP surface with the pinned baseline, including the route actually used.

## B. Give resident state transitions explicit owners

`runtime/qwen35_gguf_runner.py` spanned 37,153 lines; `Qwen35GGUFResidentSession` alone spanned 17,746. The [runtime boundary map](../../reference/QWEN-GGUF-RUNTIME.md) already separates storage, planning, layer execution and diagnostics. Keep those owners. Focus on who may change the state and when.

| Sequence | Question the next change should answer locally | Regression to exercise |
| --- | --- | --- |
| Root and slot lifetimes | Who allocates, lends, replaces and releases each buffer? | Close borrowed slots in different orders; fail a replacement upload before publication. |
| Packed decode | Who binds rows, advances positions and publishes or discards pending writes? | Flush after a layout change without rewriting shared prefixes. |
| Verification | Which state is provisional, committed or already visible? | Inject failures on both sides of acceptance and publication; check for lost or repeated tokens. |
| Prefill | Which preparation and completion rules are common to the different schedules? | Compare cold, reused and gapped layouts, including interrupted and resumed work. |
| Graph replay | What invalidates captured pointers before storage changes? | Grow or replace a workspace, then exercise replay and teardown. |

### What B found

Prefill, decode, verification and graph replay share the same packed slots. Each kept its own notes on their contents, and none updated the others. When two decode groups alternated, one read or replayed the other's rows. On Qwen3.8-27B through `hipengine serve`, two plain and two MTP requests gave text mixed from different prompts or HTTP 500. One MTP request beside two plain ones garbled plain text in 6 of 6 runs. `origin/main` at `4f35216d0` did the same.

`PackedSlots` replaced those notes; the [boundary map](../../reference/QWEN-GGUF-RUNTIME.md#what-the-packed-slots-hold) states its rules. The other rows of the table needed no new owner:

| Transition | Owner | Held by |
| --- | --- | --- |
| Root and slot lifetimes | `CanonicalResidentState`; only the root frees | `test_unit_qwen35_gguf_state_storage.py` |
| Packed decode | `PackedSlots` | `test_unit_gguf_packed_churn_reuse.py`, `test_unit_gguf_packed_verify_layout.py` |
| Verification | `PackedSlots` for rows, the state journal for undo | `test_unit_gguf_packed_churn_reuse.py`, `test_unit_qwen35_gguf_mtp2_c1_journal.py` |
| Prefill | `PackedSlots`; suspended state in its own checkpoint | `test_unit_gguf_resumable_layer_outer_prefill.py` |
| Graph replay | `Qwen35GGUFGraphLifetime`; closed when the slots change hands | `test_unit_gguf_packed_workspace_stability.py`, `test_unit_gguf_packed_decode_graph.py` |

The lesson matches A's: every single-group test passed. Only two groups side by side showed the defect, so test shared state with two users.

**Done when:** each transition has an identifiable owner, a failure path and a test. Check scalar and packed execution across widths, prefix reuse, speculation and replay through the production entry point. Compare allocation behavior, memory use, throughput and latency on the same host. Extra synchronization or copies can erase the value of an otherwise clean extraction.

### What it costs

Measured through `hipengine serve` on one gfx1151 host, comparing `d97993d0f` with `d9154c5bb` in alternating fresh servers. Medians of 2 or 3 servers per side, three timed repeats each:

| Workload | Qwen3.8-27B tok/s | Qwen3.6-35B-A3B tok/s |
| --- | --- | --- |
| One plain request | 10.20 → 10.15 | 47.85 → 47.99 |
| One MTP request | 18.51 → 18.78 | 47.97 → 48.15 |
| Four plain requests | 24.53 → 24.50 | 80.28 → 80.18 |
| Four MTP requests | 24.11 → 24.11 | 80.02 → 79.95 |

The 35B model accepts the MTP setting but runs no MTP cycles, so its MTP rows are plain decoding.

The old code gave wrong text for two groups at once, so it is no reference there. Compared with running the same groups one after the other on the fixed code, medians of three:

These figures predate `bb81d71bd`, so drafts were mostly wrong in every group of two or more MTP rows; [F has newer ones](#what-f-changed).

| Two groups together | 27B | 35B |
| --- | --- | --- |
| 2 plain + 1 MTP | 0.91 of the time | 0.79 |
| 2 plain + 2 MTP | 0.97 | 0.70 |

Taking turns therefore costs no more than waiting in line, but on the 27B it gives up most of the gain from batching: one group of four takes 9.9 s where two groups of two take 14.2 s. Device memory did not change over 20 and 32 mixed requests.

`tests/test_live_gguf_mixed_decode_groups.py` keeps the reproduction: groups joining, leaving, repeating prompts and being cancelled. Before the fix 10 of its first 17 cases failed. It also checks that MTP drafted, that the groups overlapped and that the deadline ended a running request, so a fallback cannot pass it.

## C. Simplify model and speculative adapters if duplication remains

The Qwen bring-up generator and resident model runner in `generation/qwen35_gguf.py` spanned 5,631 and 7,041 lines respectively. `generation/qwen35_gguf_mtp2.py` changed in 15 commits. After B, trace one request through direct, scheduled and packed generation before extracting anything shared.

Separate construction and capacity planning from execution. Share preparation, publication and failure handling where the contracts match. Keep draft arithmetic, hidden-state alignment and model-specific state restoration with the adapter. Trace compatibility callers before removing a path.

**Done when:** changing a shared acceptance or recovery rule no longer requires parallel policy edits across single, batch, dense and mixture-of-experts paths. Validate the relevant variants independently; shared policy does not imply identical kernels.

**Outcome.** Only the acceptance and recovery question was answered. `speculative_failure.py` already decides fallback and retirement for both GGUF adapters, and `speculative/transaction.py` owns commit and undo. PARO was the exception: it continued autoregressively after any failure, including a device fault, a failed restore and partly recorded tokens. It now applies the same rule (`3153e7f36`). The other items in this section are deferred, not resolved.

## D. Revisit the shared generation engine only for remaining gaps

Trace submission through `generation/engine_service.py`, `generation/engine_loop.py` and `generation/batch_scheduler.py`. Distinguish selection, state mutation, scheduler commit, output publication and client delivery. Preserve the distinction between HTTP backpressure and device admission.

**Done when:** cancellation at each boundary retires a request once, published tokens survive recovery, and request-local failures do not unnecessarily close the service. Use the [failure containment contract](../../reference/EXECUTION-OWNERSHIP.md) to check which failures really do require shutdown. If A–C already establish these properties, skip D.

**Outcome.** No restructuring, but real lifecycle gaps. Image generation drove the whole model between the steps of resident text; it now waits for an idle engine (`d97993d0f`). That fix had two defects of its own, found in review and fixed in `0f4ed6ba5`: waiting work escaped `command_queue_size`, and an image ran after its caller had timed out. A command is now claimed once, by the driver that starts it or the caller that leaves. A second review found that a command moving to the held list briefly gave up its place in the queue; it now keeps one reservation until it runs or is dropped.

Two decode groups still take turns on one set of slots and copy state at every switch. [What it costs](#what-it-costs) is measured. F's profile found the switch itself nearly free; what remains is lost batching.

## Starting and closing a campaign

Start with a reproduced defect, a history of fixes that repeatedly missed a
consumer, or a decision that several places make separately. Name the owner, the obligation the change should remove, the baseline
and the stopping point. Keep unrelated optimizations separate.

For shared resources, concurrency or recovery, ask for an independent review
of the handoff most likely to fail. Give the reviewer a revision range and
the contract to challenge, not just the implementation summary. The lead can
request a [deeper audit](../../../audit/README.md#periodic-ownership-review)
when a pattern spans multiple changes.

At closeout, separate what changed from what was verified. List skipped paths
and the missing model, hardware or check needed to cover them. Cite the ancestor
and reproduction for pre-existing failures. Distinguish deferred work from
work that investigation showed was unnecessary. Record reusable rules in the
current subsystem or testing docs, not only in the post-mortem.

## Evidence and stopping rule

Source spans above count the definition line through the last body line (`ast` on `git show a521ab2a2:hipengine/<path>`). Use `scripts/code_graph.py impact`, `fields` and `state` to choose what to inspect. A short list does not establish safety.

Test the ending as well as the answer. The first version of the single-count change passed every test while still counting a request twice when formatting failed after generation, because no test failed at that point. For each owner, inject a failure on both sides of the moment it takes over.

For each extraction, pin the revision, model, host and route. Reproduce defects first and land their fixes separately. Exercise `hipengine.LLM.generate()` or `hipengine serve` and check the selected route and fallback reason. Follow [Testing](../../TESTING.md), [Benchmarking](../../BENCHMARK.md) and the [production quality gate](../../EXECUTION-PROFILES.md#4-the-production-quality-gate). Require identity for explicitly exact comparisons; do not use it as the general quality criterion across arithmetic variants.

Stop when the next change is local and the relevant failure and performance checks hold. Review unclear handoffs proactively. Expand implementation only where the review shows a repeated decision, untestable transition, concrete defect or measured bottleneck. Preserve `KVLiveSpans`, the four-axis registry and model-specific numerical schedules. File size alone does not justify a rewrite.
