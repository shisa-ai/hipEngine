---
status: current
owns: The what-works-where MTP serving policy matrix across models, backends, sampling modes, concurrency widths, and automatic-versus-explicit admission, plus the per-request force semantics.
---

# MTP serving policy matrix

This page describes native multi-token prediction (MTP) by model, backend,
sampling mode and concurrency. Separate draft providers use a different
request option. It reflects the retained declarations and
evidence rows in `hipengine/models/*.py` and the resolver in
`hipengine/speculative/serving.py`; reprofiling updates land here as
measured (gfx1151 first, gfx1100 separately, with no cross-arch transfer).

## Separate draft providers

Use `speculative_provider` and `draft_model` to configure a separate drafter
in Python. For a provider supported by the server, the corresponding options
are `--speculative-provider` and `--draft-model`. Request generic drafting
with `speculative`, not the native `speculative_mtp` switch. A provider name
does not make an arbitrary target and draft checkpoint compatible.

| Provider | Target and scope |
| --- | --- |
| `dflash` | [Muse Glimmer 30B and 1.5](API.md#muse-glimmer-prefix-reuse) with a matching draft file, BF16 cache and greedy sampling. Use `dflash` for the 1.5 DFlash2 file too. [Laguna](campaigns/LAGUNA.md) uses its own drafter. |
| `dflash2` | [Qwen3.8-27B `Q4_K_M` GGUF](model-cards/MODEL-QWEN3.8-27B.md#dflash2-speculative-decoding) with its DFlash2 drafter on `hip_gfx1151`. Serves ordinary requests by default, up to four at a time. |
| `dspark` | [Inkling 2 Mini GGUF](model-cards/MODEL-INKLING2-MINI.md), both AMD backends. Keep verification non-streaming. |
| `dspine`, `eagle4` | Qwen3.5 `Q4_K_M` GGUF on `hip_gfx1151`, with a compatible feature drafter for greedy generation. |
| `qwen4_exp_dflash2` | [Qwen4-35B-A3B](model-cards/MODEL-QWEN4-35B-A3B.md#artifact) with a matching DFlash2 GGUF, on both AMD backends. Used without options on `gfx1151`, and on `gfx1100` where the target has no MTP head. |
| `qwen4_exp_mtp` | [Qwen4-35B-A3B](model-cards/MODEL-QWEN4-35B-A3B.md) with an explicit matching head. Do not infer a speedup from the presence of the head. |

See the [server examples](API.md) for configuration and request bodies. The
native admission rules below are not a list of generic providers.

## How a request is admitted

Three inputs decide, in order:

1. **Request mode.** Set `"speculative_mtp": false` or `"speculative": false`
   to turn off automatic drafting. Only omitting both fields leaves the choice
   to the server. An explicit `true` must run or fail with a named reason.
   If the server has a separate provider, disabling one route while explicitly
   requesting the other selects the requested route.
2. **Model-plugin scope.** `speculative_mtp_serving_implementations` declares
   what the kernels implement (backend, KV storage, sampling modes, max depth
   per width). Explicit requests may admit on a declaration alone — an
   implementation contract is not a performance claim. `speculative_mtp_serving_evidence`
   rows are *retained measured scopes*; automatic admission requires an
   `automatic_eligible` row (or automatic-eligible declaration) matching the
   cell. An evidence row never withholds a declared implementation from an
   explicit request.
3. **Physical cell.** The backend package's cell table and the resolved
   capability bound the (width, depth) pair the adapter will actually run; a
   cell nothing lists falls to whole-group AR rather than running unmeasured
   work. Resources, context room, graph availability, and the circuit breaker
   are checked before mutation.

An automatic request falls back to exact strict AR when the circuit breaker
opens or the operator rolls back MTP. The response names the reason
(`mtp_circuit_breaker_open` or `mtp_operator_rollback`). An explicit request
fails with `speculation_unavailable` and the same reason.

## Per-request force semantics

| Request | Behavior |
| --- | --- |
| `speculative_mtp: false` | AR unless the client explicitly requests a separate provider |
| `speculative_mtp: true` | Explicit: admitted by declaration or evidence for the loaded artifact's cell, or HTTP 501 naming the missing capability; never a silent downgrade |
| omitted | Automatic policy: only `automatic_eligible` scopes matching the cell; otherwise AR |
| depth (`speculative_mtp_num_tokens`) | Explicit requests may ask up to the declared/evidenced maximum; deeper is refused by name, not clamped silently |
| width | The due group forms only within the declaration's `max_group_rows` and the backend's listed cells; a wider explicit group is refused by name (`*_group_above_offered_width` or the physical-bucket reason). When the HTTP batcher formed that group, it splits the group and replans each part, so only a request refused at its own width gets the 501 |
| breaker/rollback open | Automatic: AR with the named reason. Explicit: HTTP 503 or an error event if streaming has started |

PARO supports one resident request with greedy sampling and BF16 KV. When
MTP is active, it defaults to two draft candidates. You can request one,
two, or three. Sampled requests and wider groups are refused by name.

## The matrix (current head)

### Dense Qwen (Qwen3.6 / Qwen3.8 GGUF, `Qwen35GGUFModel`)

| Backend | KV | Width/depth (declared) | Sampling | Automatic today | Explicit today |
| --- | --- | --- | --- | --- | --- |
| gfx1100 | bf16 | C1 K≤7; group C2–C8 K≤3 | greedy_fast, sampled | Qwen3.6 Q4_K_M: C1/K3, C2/K2 (dual-promotion rows); Qwen3.8: **no automatic cells** (withdrawn, see below) | all declared cells, incl. Qwen3.8 C2/K2–K3 and C8/K3 rows |
| gfx1100 | int8_per_token_head | C1 K≤7; group C2–C4 K≤3 | greedy_fast, sampled | declaration-scoped (no rows of its own) | yes |
| gfx1151 | bf16 | C1 K≤7; group C2–C4 K≤3 | greedy_fast, sampled | Qwen3.8 C1–C4/K3, greedy and sampled | yes |
| gfx1151 | int8_per_token_head | C1 K≤7; group C2–C4 K≤3 | greedy_fast, sampled | declaration-scoped | yes |

Sampled admission on dense is storage-blind and keyed on the artifact's
weight quant through `sampled_route_qualified_for`; the device accept samples
from the target's own law over verifier row logits.

**Qwen3.8 gfx1100 automatic withdrawal (evidence-referenced).** The
better-MTP campaign measured every retained cell losing to current AR, so the
fingerprinted automatic policy selects K0 (plain AR) for Qwen3.8 on gfx1100:
all 20 measured C1–C8 cells miss the win threshold, the C2/K2, C2/K3 and
C8/K3 rows stay explicit-only, and W7900 C1 evidence was withdrawn (its runs
used the legacy singleton target). This is the decision the gfx1100 reprofile
task re-validates on current head — see
[`QWEN38-27B-GFX1100-CONCURRENCY2-BETTER-MTP.md`](campaigns/QWEN38-27B-GFX1100-CONCURRENCY2-BETTER-MTP.md)
and the S5/S6 closure in [`SPECDEC2.md`](reference/SPECDEC2.md). gfx1151 is
governed separately and retains its automatic keys above.

**Qwen3.8 gfx1151 automatic groups.** Default requests draft alone and in groups
of up to four. Through the server with 64-token replies to 24 different prompts,
groups of 2, 3 and 4 ran 1.35, 1.12 and 1.18 times as fast as the same requests
decoding plainly; groups with a long prompt came out about even
([measurement](../benchmarks/experiments/2026-12-25-automatic-mtp-width-2-4-4yznqoq4rezD.md)).
More than four at once decode plainly.

### MoE Qwen (Qwen3.6 GGUF, `Qwen35MoeGGUFModel`)

For `UD-Q4_K_M`, use [the MTP checkpoint](reference/GGUF.md#qwen36-35b-a3b-with-mtp).
Unsloth’s ordinary GGUF has the same filename but lacks the embedded NextN
weights. On `gfx1151`, request `speculative_mtp: true` explicitly.

| Backend | KV | Width/depth | Sampling | Automatic today | Explicit today |
| --- | --- | --- | --- | --- | --- |
| gfx1100 | bf16 | C1–C2, K≤2 | greedy_fast, sampled | Q4_K_M C1/K2 and C2/K2 (dual-promotion rows) | yes; **sampled resolves at c1–c2** (c1 via the native-cycle device accept, c2 via the dense adapter's packed per-row sampled accept), c3+ refused by name (`moe_group_above_offered_width`) |
| gfx1151 | bf16 | C1–C2, K≤2 | greedy_fast, sampled | no; automatic selects AR | yes, via `gguf_moe_bf16_gfx1151_native_chain` |

Sampled MTP at c=N runs through the dense adapter that serves MoE groups at
capacity > 1: the packed target asks for each row's logits span and draws
per-row tokens with the same sorted sampler as AR **before any commit**
(`_sample_packed_target_rows`), with per-prefix state for history processors
and a host fallback. A sampled row reaching a lane that cannot decide it
raises by name (`MoeSampledRouteUnsupportedError` on the C1 adapter's own
width-2 lane; `sampled physical verification requires resident device
results` on the host-batch lane) and is contained, never silently decided by
argmax. The c2 sampled cell's GPU qualification on gfx1100 is the recorded
gate for promoting it beyond explicit-only.

### PARO (W4, `Qwen35ParoMoeModel`)

| Backend | Width/depth | Sampling | Automatic | Explicit today |
| --- | --- | --- | --- | --- |
| gfx1100 | C1, K≤3 | greedy only | declaration-scoped (no evidence rows yet) | **resolvable through the OpenAI route** via the `paro_w4_gfx1100_c1_native_chain` declaration; sampled is refused by name (`mtp_sampling_unsupported`) until the decider lands |
| gfx1151 | C1, K≤3 | greedy only | declaration-scoped | yes, via `paro_w4_gfx1151_c1_native_chain`; sampled is refused by name (`mtp_sampling_unsupported`) |

Both backends use the shared staged adapter. When repeated text supplies
all candidates for a cycle, the adapter checks the copy instead of asking
MTP to predict the chain. It replays only the accepted prefix into MTP,
then feeds it the target's next token. A shorter match leaves the device
chain unchanged. The copy never increases the number of verification rows.

The gfx1151 public-generation
checks confirm real speculative cycles, repeatable outputs, and cleanup.
The existing bulk verifier can produce different greedy trajectories from
ordinary decoding; cross-route token identity is not promised. See the
[adapter validation record](../benchmarks/results/2026-10-23-gfx1151-paro-mtp-adapter/validation.json)
for the comparisons and numerical diagnostics. This repair does not change
kernel arithmetic or publish an MTP throughput result.

### Gemma 4 (assistant-head MTP)

| Backend | Width/depth | Sampling | Automatic | Explicit |
| --- | --- | --- | --- | --- |
| gfx1100 | C1, K≤8 | greedy_fast, sampled | yes (declaration, W7900 evidence) | yes |
| gfx1151 | C1, K≤8 | greedy_fast, sampled | yes (declaration) | yes |

Gemma 4 serves through the whole-request assistant-head provider
(`gemma4_mtp.py`), not the staged adapter seam; both blocking and streaming
routes reach the provider and refuse by name when unconfigured.

### NemoChonk / Mistral Large 5 (model-owned sequential drafter)

| Backend | KV | Width/depth | Sampling | Automatic today | Explicit today |
| --- | --- | --- | --- | --- | --- |
| gfx1151, gfx1100 | bf16 | 1–8 active requests, up to 5 neural drafts for one request, 1–3 for several | greedy_fast, processed_argmax, sampled | Greedy on gfx1151 with up to two occupied slots on Nano or four on ternary Flash | `SamplingParams(speculative_mtp=True)` or `"speculative_mtp": true` over HTTP, up to the resident slot count |

The single-layer MTP head lives in the checkpoint and runs through
`NemochonkGenerator`, not the shared staged adapter. Greedy requests keep the
MTP and target hidden rows and verification logits on the device and select
each row's highest score on the GPU. A lone request drafts up to five tokens, as long
as the head is sure of them, and copies up to seven where text repeats
([Drafting](reference/DRAFTING.md)). Sampled and processed-argmax requests
keep host logits for their sampler.

Two counts matter:

- **Occupied slots** decide whether automatic requests draft. Above the
  model's limit they decode plainly until enough slots free up. A request
  waiting for a slot does not count. An explicit request can still draft.
- **Requests drafting together** decide the default depth of each check.
  Two can draft up to three tokens each. Three or more draft one each, so
  four requests fit their current tokens and drafts in eight rows. The next
  check can go deeper if fewer requests draft. `--speculative-candidate-budget`
  pins the depth even for a wide check.

Use AR for logprobs, grammar constraints and JSON close forcing. The `bf16`
serving setting does not disable the checkpoint's internal FP8 cache. See
[the Nano card](model-cards/MODEL-NEMOCHONK.md) and
[the Flash card](model-cards/MODEL-NEMOCHONK-FLASH.md).

### Compact DMS

Speculative serving is refused by name with its clearing setting
(`speculative_mtp_serving='off'`); the config gate is the recorded boundary,
not a missing implementation. Dense INT8 and BF16 KV are unaffected.

## Recorded gaps (each with an owner)

These are the cells between "declared and working" and "every model, every
common scenario" — each is in flight, and this section shrinks as they land:

- ~~**PARO explicit through the server**~~ — **closed 2026-10-16**: the
  plugin now declares the C1 scope and the generator exposes the resolver, so
  an explicit PARO request resolves through the OpenAI route (greedy, gfx1100)
  and every out-of-scope axis is refused by name.
- **PARO sampled MTP** — the declaration stays greedy-only until the sampled
  decider is real: the device sampled accept (the shared native-spec
  `sampled_accept`/workspace machinery the dense/MoE lanes use) ports behind a
  graph-warmup gate. The shared adapter runs on gfx1100 and gfx1151; a sampled
  decider would need validation on each backend. Owner: the PARO sampled-decider unit.
- **MoE sampled at c=N** — closed as misrecorded: the production c2 lane
  (dense adapter) already decides sampled rows exactly per-row before commit;
  the "C1-only" reading came from the C1 adapter's own width-2 lane, which
  production never routes to. Remaining: GPU qualification of the c2 sampled
  cell on gfx1100 before it is promoted beyond explicit-only.
- **C8 speculative owner** — no qualified C8-width speculative frontier
  exists on gfx1151, so explicit MTP at concurrency 8 has no physical path
  there. Current-head ladder (2026-10-16, 8060S, UD-Q4_K_M): AR c1 9.95 /
  c4 11.05 / **c8 11.13 tok/s**, with the M5 production rule routing c5-c8
  due batches to whole-batch AR before any priming - confirmed on current
  head. No measurable C8 MTP path exists to evaluate (no native R16/R32
  bucket; the legacy arm serves c1 only), so qualification is a kernel
  campaign: develop the native bucket + oracle, then beat both the sweep
  decomposition and the 11.13 baseline under the full S5/S6 gates. The
  1.741x c1 MTP win on the same hardware is the campaign's opening signal.
  gfx1100 is separate: its explicit-only C8/K3 row keeps explicit MTP at c8
  forceable there. Owner: the C8 campaign.
- **MoE on gfx1151** — explicit MTP is available. Automatic selection stays
  off because drafting was slower on the paired workload.

## Reprofile status

- **gfx1151**: reprofiled 2026-10-16 on the current head (Radeon 8060S;
  artifacts in `benchmarks/results/2026-10-16-gfx1151-qwen38-udq4km-*`).
  Measured: whole-request native MTP at C1/K3 on the host-resident
  Qwen3.8-27B-UD-Q4_K_M runs **1.741x true AR** (17.32 vs 9.95 tok/s, greedy
  IDs exact 30/30) — but automatic still selects AR for that artifact because
  it has no gfx1151 evidence row (its plugin rows are gfx1100-scoped), and
  the retained strict rows cannot engage because the gfx1151 cell table lists
  production widths/depths only. The skip currently in force is
  evidence-absence, not a measured loss. Follow-ups: a production-C1/K3
  promotion packet for the resident UD artifact, and a strict cell-table
  decision (add the entry or withdraw the strict rows).
- **gfx1100**: separate reprofile on the W7900 host follows; no gfx1151 rate,
  threshold, or fingerprint transfers.

Evidence artifacts for every retained row live under `benchmarks/results/`
(cited per row in `hipengine/models/qwen35.py` and `gemma4.py`); the per-arch
campaign ledgers (`SPECDEC2.md`, `SPECDEC2-PERF*.md`,
`MTP-CONCURRENCY2-DUAL-PROMOTION.md`) own the measurement history.
