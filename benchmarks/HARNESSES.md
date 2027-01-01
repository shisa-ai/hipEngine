# Benchmark Harness Catalog

There is no single "run everything" benchmark. Different questions are answered
by different harnesses, each with a specific timing scope, numerical contract,
and shape. The table below maps each harness to the axes it owns so results are
only compared like for like. A check mark means the harness measures that axis;
a blank does not mean zero. Run hipEngine rows through the hermetic thecrock
wrapper for the target architecture; see [`docs/BENCHMARK.md`](../docs/BENCHMARK.md).
For gfx1151 release-rate refreshes, [`scripts/run_gfx1151_bench.sh`](../scripts/run_gfx1151_bench.sh)
wraps a command with the TheRock 10.2 environment, power/idle checks, a GPU
lock, [`scripts/bench_host_env.py`](../scripts/bench_host_env.py) host/version
capture, and [`scripts/bench_gpu_monitor.py`](../scripts/bench_gpu_monitor.py)
peak/busy/power monitoring; follow
[`docs/reference/BENCHMARK-REFRESH-CHECKLIST.md`](../docs/reference/BENCHMARK-REFRESH-CHECKLIST.md).

## Capacity testing: ALWAYS probe first (two-tier protocol)

**Never run a full-prompt ladder point to answer "does context N fit".**
The resident scratch's per-layer KV caches, scales, and metadata tables
are sized by `max_positions` at session initialization - not by the
prompt - and the bulk prefill workspace acquires before any attention
work. The allocation decision (and the tracked peak) is therefore fully
determined within the first ~3 minutes, while a full synthetic prompt
at 160K+ tokens costs ~90 minutes per point on the 27B. This cost was
actually paid on 2026-09-09 (three full ladder points bracketing a bound
that two 3-minute probes would have bracketed); do not repeat it.

- **Tier 1 - allocation probe** (`scripts/gguf_capacity_probe.py`,
  ~3 min/point): session at the target `--max-sequence-length` with the
  route's env vars, one short bulk prefill, a few decode steps, finite
  logits, tracked peak reported. Answers every *does-it-fit* question:
  bracketing bounds, OOM checks, memory-regression checks across
  changes. Binary-search the bound here.
- **Tier 2 - full-prompt harness point** (`qwen35_gguf_bench.py`,
  ~1 min per 32K tokens): only when the question requires the prefill
  path to actually RUN at that depth - kernel stability across the full
  context, finite logits after deep attention, or a tok/s-at-depth
  claim. Use it to CONFIRM the bound Tier 1 found, with at most a
  pass/fail point or two; never to search for one.

A "capacity ladder" artifact should state which tier produced each point.
A Tier-1 point is a memory-envelope claim; a Tier-2 point additionally
carries a completion/stability claim at depth.

**Legend:** AR = true no-MTP autoregressive decode; MTP = speculative
multi-token-prediction decode with a true-AR denominator where a ratio is
reported; Prefill = prompt-processing tok/s; Decode = generation tok/s; Mem =
graphics-memory usage; Conc = a concurrency sweep.

| Harness (`scripts/`) | What it answers | AR | MTP | Prefill | Decode | Mem | Conc | Canonical entrypoint |
| --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | --- |
| `hy4_ar_bench.py` | Hy4 Flash single-request prefill and plain decode on exact token IDs. `ab` compares grouped and independent projections at width 1; `prefill-ab` compares serial and chunked prefill with grouped projections; `dense-ab` compares scalar and tiled Q8_0 dense projections; `selected-ab` compares grouped GEMV and eight-column tiles for selected head and expert projections; `wavecol-ab` isolates the Q4_K wave-per-column kernel against the eight-column control; `selected-pair-ab` isolates shared routed gate/up transfers against separate transfers; `routed-tail-ab` compares host and device expert reduction between the same down and up projections; `dense-group-ab` compares shared and separate staging for independent attention and feed-forward projections; `expert-pairrows-ab` compares the original Q4_K wave-column kernel with a kernel that shares expert weights between prefill routes; `router-prefill-ab` compares serial and four-worker host FP32 routing for multi-token prompt chunks; `head-pairrows-ab` compares eight-column and paired-token Q8_0 attention head projections. Neither changes decode dispatch. The A/B modes balance run order and check full-logit hashes. Separate `hipengine` and `llama.cpp` runs capture one engine at a time, with repeat checks and peak GTT usage. | ✓ | | ✓ | ✓ | ✓ | | `--engine hipengine --model <first-shard> --depths 512,1024,4096 --outputs 129 --repeats 3 --hash-model --output out.json` |
| `qwen35_readme_sweep.py` | Single-request prefill/decode/memory per shape (llama-bench-style), one resident session, per-shape reset | ✓ | | ✓ | ✓ | ✓ | | `--engine gguf --model <model> --backend hip_gfx1151 --workloads 512/128 1K/128 ...` |
| `gguf_c1_graph_eager_gate.py` | Low-level C1 graph/eager identity over category and heldout prompts; generated IDs, final logits, and state fingerprints, not cross-batch qualification | | | | ✓ | | | `--model <model> --backend hip_gfx1151 --max-sequence-length 4226 --decode-steps 32 --output gate.json` |
| `qwen35_gguf_bench.py` | GGUF c=1 AR prefill/decode, fresh resident session per run, HIP-graph decode | ✓ | | ✓ | ✓ | ✓ | | `--model <model> --prompt-length 512 --decode-tokens 128` |
| `gguf_prefill_route_ab.py` | **Prefill entry-point A/B and multi-chunk oracle anchor**: scalar bulk parent vs the packed slot-local route the server is forced onto, one process, deterministic varied prompt - tok/s, tracked peak, greedy IDs, logit agreement. `--assert-entry-agreement` exits non-zero when the entries disagree; above the 1,024-row chunk cap that is the multi-chunk oracle-history contract (fixed 2026-09-10, per-layer keying). Always pass the shipping selectors (defaults on) or absolute rates are ~6x low | ✓ | | ✓ | | ✓ | | `--prompt-length 2048 --max-sequence-length 16384 --assert-entry-agreement` (route envs set by caller) |
| `gguf_packed_kv_import_profile.py` | **Packed slot-local KV-import census**: counts the per-slab whole-history KV imports (calls/rows/`memcpy` dispatches/bytes), Conv/GDN import preservation, per-slab sync counts, wall time, a sync-neutralized CPU-submission pass, and final-logits sha256 + greedy IDs so an import change can be gated on exactness. Measures copy work directly - never infer import cost from throughput alone (2026-09-10: removing the import changed no wall time) | | | ✓ | | ✓ | | `--rows 1024,2048,4096,8192 --json out.json` (route envs set by caller) |
| `gguf_server_cwidth_probe.py` | **C-width decode baseline (IKV-C2 reference)**: N concurrent fixed-fixture completions on the real int8 server per width, plus a measured same-server serial control, reporting complete-request throughput, per-lane walls, per-lane `usage` token counts, and measured decode/prefill model-step and route/fallback counter deltas. No decode-only rate: the withdrawn subtraction estimate is not replaced by another inference. `--server-log-dir` captures each width's server stdout/stderr (previously discarded, which made a failed width undiagnosable) and `--min-vram-free-gib` skips a width whose pre-launch free VRAM is too low, so a device still held by another process cannot be published as an out-of-memory rate | | | | | | | | `--widths 1,2,4 --server-log-dir /tmp/cw --json out.json` |
| `qwen38_int8_packed_transition_gate.py` | **IKV-C2 packed transition gate**: prefills six sessions through the exact scalar path, then replays a 4 -> 2 -> 4 lane schedule (two lanes retire, two newcomers take the freed lanes) as packed steps, diffing every active row's token, logits, captured hidden state, and Conv/GDN + INT8 KV payload/scale state against its own c1 trajectory, and asserting excluded retired lanes stay byte-frozen. Correctness/ownership, never a benchmark | ✓ | | | ✓ | | | `--diagnostic-direct-rows 4 --json out.json` |
| `qwen38_int8_batch_decode_gate.py` | **IKV-C2 steady-state model gate**: four packed-AR sessions at a fixed physical width versus independent c1 - token exactness, full-vocabulary logit KL, captured hidden hashes, Conv/GDN and INT8 KV payload/scale state, and the per-step route/physical-width manifest. `--diagnostic-direct-rows N` runs a pre-promotion width the artifact has not admitted yet | ✓ | | | ✓ | | | `--diagnostic-direct-rows 4 --decode-steps 4 --json out.json` |
| `qwen38_int8_batch_decode_ownership_trace.py` | **IKV-C2 packed-ownership trace**: runs `rocprofv3 --kernel-trace` over the `c4-ragged` primitive-gate case and reduces the CSV to the launch-count and kernel-time evidence that the packed INT8 producer and its strided reducer each launch once for all rows while the c1 leaf launches once per row. Warms the JIT cache outside the profiler and sets `HIPENGINE_REQUIRE_CACHED_BUILD=1` so an accidental compile inside the profiler fails instead of corrupting the trace; refuses a per-row batch path rather than certifying it; resolves the capability snapshot live so the artifact cannot record an admitted width the registry has moved past. `--trace-dir` re-parses an existing trace without a GPU run | | | | ✓ | | | `--case c4-ragged --json out.json` |
| `gguf_p6e_cancel_refill_proof.py` | **P6e service cancel/refill proof**: drives the real FastAPI app under `uvicorn` on a loopback socket, streams a reference short completion, then sends a multi-round long prompt over a **raw TCP connection** and closes it 600 ms after admission to cancel a prefill that is genuinely in flight (`bytes_before_close` is 0, so no token had been produced yet). Then refills the short prompt and verifies **eight** gates: the cancellation counter moved, the refill reproduces the reference text exactly (sha256), the short survivor stays exact when the concurrent long request is **blocking (non-streaming)** and when the concurrent reader is a **slow consumer** (throttled per SSE line), acknowledgement and inter-token gaps stay inside limits declared before measuring, the scheduler drains with prefill owner bytes back to baseline, and — the load-bearing one — **`resumable_path_engaged`**, which requires the layer-outer route's shared per-layer oracle owner to be observed non-zero during a long prefill. That last gate exists because the resumable prefill lives on the layer-outer route (`HIPENGINE_GGUF_PACKED_LAYER_OUTER`, default ON, and additionally requiring `kv_attention_source == "int8_direct"`); without it the other gates can pass on the chunk-outer decline path without exercising resumable prefill. The recorded [service proof](results/2026-09-11-w7900-p6e-cancel-refill-service-proof.json) passed, including `resumable_path_engaged`; its optional native-sampling arm was skipped. A raw socket is required because during prefill the SSE stream carries no bytes, so a blocked reader cannot observe an abort and a `TestClient` close only takes effect once the reader returns. Exits non-zero when a gate fails; `performance_claim` false | | | | ✓ | | | `--long-prompt-rows 3072 --short-prompt-rows 512 --cancel-delay-ms 600 --slow-consumer-line-delay-ms 40 --packed-layer-outer` |
| `gguf_resumable_prefill_gpu_proof.py` | **P6e resumable-prefill GPU proof**: proves on hardware what P6c only proved with monkeypatched CPU tests. Creates one resident INT8-direct batch with three sessions (one-shot target, resumable target, interleaved decoder), reads the real bulk-prefill row capacity, prefills a multi-round prompt through the one-shot packed entry (Arm A) and through `prefill_batch_native_layer_outer_resumable` in bounded layer segments (Arm B), and runs a decode step on the third session between every pair of segments. Four gates, all declared before measuring: exact continuation (equal sampled token), real yield (more than one segment, each above a work floor), bounded decode gap (interleaved p95/max within declared factors of the standalone decode step), and cleanup (the suspended scratch does not outlive the checkpoint). Exits non-zero when a gate fails. Eager, greedy, prefix-off, MTP-off; `performance_claim` false | | | | ✓ | | | `--prompt-rounds 3 --layer-budget 4 --decode-tokens 24` |
| `gguf_c1_decode_attribution.py` | **C1 decode attribution (P5)**: runs the raw resident session (the ladder's R0 arm) with a ROCTx range around every measured decode step, traces kernels, markers, HIP runtime calls, and memory copies with `rocprofv3`, and slices everything to the decode-step windows so model load, prefill, and warmup are excluded. Reports kernel families, the device union, HIP API time and its top functions, copy counts and time by direction, and an additive decomposition `window = device union + HIP API union + residual` that asserts it balances; the residual is reported rather than attributed to a guessed cause. States graph capture cost and amortization explicitly (this route is eager, so no capture cost is inside the windows). Copy byte counts are not available from these trace types and are not invented. Warms the JIT cache outside the profiler with `HIPENGINE_REQUIRE_CACHED_BUILD=1`; `--trace-dir` re-parses without a GPU run | | | | ✓ | | | `--prompt-rows 2048 --decode-tokens 63 --json out.json` |
| `gguf_decode_boundary_ladder.py` | **R0-R4 decode-boundary ladder (P5)**: same model/quant/KV policy/prompt token IDs/sampler/eager mode at each stack layer - R0 raw session prefill+step per-token walls, R1 the packed slot-local server entry, R3 the public LLM token-ID path; per-token median/p95 and stage deltas. Run with PYTHONPATH pinned to the repo (site-packages may point at another worktree) | | | | | | | | `--prompt-rows 2048 --decode-tokens 64 --json out.json` |
| `gguf_server_allocation_probe.py` | **Server-faithful allocation probe (tier 1, server route)**: one request through the real server process with selectable BF16/INT8 KV, MTP, DMS, prefix cache, and automatic or pinned context/capacity. Records raw readiness/capability documents, response metadata, owner-deduplicated allocation gauges, and failure artifacts. Inherits the production environment; `--legacy-int8-diagnostic-overrides` explicitly reproduces the older probe's INT8 overrides. Use short prompts to search allocation bounds and full-depth prompts only to confirm them | | | | | ✓ | | `--kv-storage bf16 --speculative-mtp-serving auto --prefix-cache default --max-context-tokens auto --max-active-requests auto --json out.json` |
| `gguf_capacity_probe.py` | **Capacity-tier-1 probe**: does a context size FIT (allocation validity, tracked peak) - minutes per point, no full prefill | | | | | ✓ | | `--max-sequence-length 229376` (route envs set by caller) |
| `gguf_packed_lease_probe.py` | **Packed workspace lease probe**: what the eager packed-execution workspace lease costs at a given serving capacity, and whether the workspace can still open every geometry the loop asks for. Drives the real in-process server (`TestClient`) with a short auto prompt, a short explicit `speculative_mtp` request, and a long prompt that must still prefill, while recording every union-geometry request, every workspace allocation (including a fail-closed refusal), the pool's `current`/`pinned`/`free` pages, `packed_workspace_lease_pages`, and sampled HIP usage, plus the source digest of the tree measured | ✓ | ✓ | ✓ | ✓ | ✓ | | `HIPENGINE_GGUF_AUTO_CONTEXT=0 python scripts/gguf_packed_lease_probe.py --capacity 1 --max-sequence-length 8192 --out /tmp/lease-c1.json` |
| `qwen38_prefill_sweep_trace.py` + `qwen38_prefill_sweep_analyze.py` | Fixed-row prefill wall/HIP-event capture plus dispatch-matched quant-family sweep attribution | | | ✓ | | | | `--rows 16,35,48,72,96,256,288,536,1024` |
| `gguf_true_ar_category_bench.py` | True no-MTP AR baseline over the mtp-bench category suite (the legitimate MTP speed denominator) | ✓ | | ✓ | ✓ | | | `--model <model> --prompts benchmarks/prompts/mtpbench-code-general-ja.jsonl` |
| `gguf_mtp_category_bench.py` | MTP category matrix over budgets 1..8 with guarded objective extraction; attach a true-AR baseline for ratios | | ✓ | | ✓ | | | `--budgets 1,3,5 --objective-budget b5` |
| `gguf_mtp_long_context_gate.py` | Eager-native MTP correctness vs serial-exact teacher across context/page/budget/acceptance boundaries; optional real host-proposal AR-ID gate (no speed claim) | ✓ | ✓ | | | | | `--cycle-ends 1016-1032,4K --candidate-budgets 1,2,3 --fail-on-fail` |
| `gguf_mtp_route_owner_probe.py` | **Which long-context verifier route actually ran**, alongside the gate's verdict: wraps `gguf_mtp_long_context_gate.py`, passes every gate flag through unchanged, and counts staged-chain calls, scalar row-wise owner calls (with the call stacks that reached them), FFN rows per layer, and each staged split-K plan resolution. Teacher equality alone cannot separate the two routes, because both must emit the same tokens, so a route-change claim cites this report beside the gate's `passed` field. `HIPENGINE_LC_PROBE_FORCE_SCALAR=1` keeps the per-row views but forces the scalar owner, separating a row-view defect from a staged-chain defect; the report records whether that diagnostic arm was active | ✓ | ✓ | | | | | `--cycle-ends 1024,1025 --candidate-budgets 1,2,3 --acceptance-cycle-ends 1024 --generation-contexts ''` |
| `gguf_mtp_server_pair_bench.py` | **Same-server AR/MTP pair for one verifier route**: one server process per arm, the automatic MTP route and the true no-MTP AR control selected by the request's own `speculative_mtp` field, over fixed shapes or the committed mtp-bench prompt suites (`--prompts-file`, optional deterministic `--pad-to-tokens`). Each row reports the routing block it observed about itself (effective route, decision reason, MTP output coverage, cycles, fallback counts) plus, with `--identity-tokens`, a non-streaming greedy probe whose exact generated ids make the two arms comparable token for token | ✓ | ✓ | ✓ | ✓ | | | `--url http://127.0.0.1:8081 --shapes 945,3530 --decode 128 --repeats 3 --identity-tokens 32` |
| `gguf_mtp_pair_rollup.py` | Joins paired same-server AR/MTP arm artifacts (candidate route and strict control) into one compact rollup: paired rate and ratio per shape/prompt, each arm's own routing block, text and exact-id identity between arms, and a cross-arm comparison that shows whether the candidate changed the route or only its configuration | ✓ | ✓ | | ✓ | | | `--pair candidate=<mtp>.json,<ar>.json --pair control=<mtp>.json,<ar>.json --out <artifact>.json` |
| `gguf_ar_mtp_suite.py` | One-command AR-vs-MTP decode ratio over the category suite under one enforced decode config | ✓ | ✓ | | ✓ | | | `--scope partial --output <json>` |
| `specdec2_perf_bridge.py` | Current-source Generation-2 true AR vs staged SPECDEC2 plus C1 direct control; complete/decode timing, ownership stages, physical C/K, exact IDs, and ROCTX leaf mode | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | `--backend hip_gfx1151 --concurrency 1 --budgets 1,2,3 ...` then separate `--concurrency 2,4 --budgets 2 ...` |
| `qwen35_batch_retained_bench.py` | PARO-path compact c>N batch decode; aggregate + per-request tok/s, equality vs c1, optional MTP draft depth | ✓ | ✓ | | ✓ | ✓ | ✓ | `--batch-size 8 --decode-tokens 128` |
| `qwen35_batch_gguf_diagnostic.py` | GGUF c>N generated-token correctness equality vs independent c1 (no throughput claim) | ✓ | | | | | ✓ | `--rows 8 --execute` |
| `sharegpt_mtp_routing_pass.py` | Real-workload routing breakdown: realized (`effective_route`) versus planned (`selected_route`) route per request, the refusal reason and its spanned autoregressive token cost, the four separately published refusal facts (`activation_reason`, `provider_readiness`, `provider_decline_reason`, `plan_group_rows`/`plan_ar_only`/`plan_reason`) so an engaged row's initial provider wait is distinguishable from a row refused at admission for its whole life, the MTP-versus-AR output split and per-bucket `prompt_activation_in_flight`/`no_provider` counts, the in-stream error body of a rejected request, and the three speculation-coverage cases (never entered / left mid-stream / ended inside) with the per-window decode rate around `first_fallback_position`. Drives the server directly with the same load definition `vllm bench serve --dataset-name sharegpt` uses. With `--turns N` each conversation becomes one growing multi-turn conversation (turn `t` submits the dataset's first `t` user turns), so every turn after the first shares a token-exact prefix with the turn before it and a prefix cache has a real hit beside its miss; the per-request `by_prefix` and `by_turn` slices report the hit's own TTFT and decode rate, from the backend's `prefix_cache` telemetry rather than inferred from a shorter TTFT | | ✓ | | ✓ | | | `--num-prompts 4 --turns 4 --min-prompt-len 256 --route-mix off,on` |
| `prefix_cache_multiturn_bench.py` (+ `session_replay_convert.py`) | **Prefix-cache multi-turn A/B**: off / radix / radix-retained arms over ShareGPT, synthetic agentic-fixture, and real-session replay lanes (a recorded agent transcript re-sent cumulative request by request), one process per arm, with per-turn hit/match/reuse/prefill telemetry differenced from the server's counters, the cumulative client's longest-common-prefix reuse potential computed locally, and cache-resident entry/page/byte gauges per turn. `session_replay_convert.py` builds the replay fixture from a Jouzu session `.jsonl` by walking its `parentId` ancestry (file order is not chain order) | ✓ | | ✓ | ✓ | ✓ | | `--backend hip_gfx1151 --lane-kinds all --turn-limit 3 --modes radix --baseline-artifact off.json` (campaign) or `--lane-kinds session --session-replay benchmarks/prompts/agentic-session-replay-v1.json` (real-session replay) |
| `agentic_session_compare.py` | **Cross-engine agentic session replay over HTTP**: replays a recorded agent transcript against any OpenAI-compatible endpoint so hipEngine, llama.cpp, and any other server receive byte-identical requests and the rates are attributable to the engine rather than the client. Every request resends the whole transcript, growing by one assistant tool-call round plus its tool results, which is how an agent client actually drives a server and why session wall time is the headline rather than a single-request decode rate. Request fidelity is enforced rather than flattened: assistant `tool_calls`, each tool result's `tool_call_id`, and the fixture's `tools` array are sent verbatim, because a flattened prompt would prefill different tokens per engine. Records per request the engine's own `usage` (requested via `stream_options.include_usage`), TTFT, `decode_tok_s` as `(completion_tokens - 1) / (last_delta - first_delta)` because the token that arrives at TTFT was produced during prefill, and total wall; aggregates cold and warm passes separately plus a per-turn TTFT profile. `--dry-run` checks payload fidelity offline without contacting a server | ✓ | | ✓ | ✓ | | | `--base-url http://127.0.0.1:8080 --model qwen3.8-27b-q4km --passes 2 --json out.json` |
| `load_bench.py` | **Sustained load over HTTP, the same for every engine**: N requests kept in flight with fresh prompts (`steady`), N at once (`wave`), or N recorded coding sessions side by side (`agent`). Tokens per second in a window, first-token time, speed of each request, share of drafted tokens. Arms are request fields, run in turn on one server. Prompts: `benchmarks/prompts/load-v1.json`, not to be tuned on | ✓ | ✓ | | ✓ | | ✓ | `--url http://127.0.0.1:8123 --start "python3 -m hipengine.cli serve --model <model> --port 8123" --arm 'default={}' --arm 'plain={"speculative_mtp":false}' --requests 1,2,4,8 --output load.json` |
| `server_f1_concurrency_bench.py` | Matched gfx1151 F1 HTTP concurrency through c32; profile-aware throughput, SLOs, routes, control, and memory | ✓ | | | ✓ | ✓ | ✓ | `--engine hipengine --model <model> --concurrencies 1,2,4,8,17,32` |
| `gguf_concurrency_baseline.py` | GGUF c1 + explicit serial c2/c4 timing controls (Phase-A route baseline) | ✓ | | ✓ | ✓ | | ✓ | `--model <model> --concurrencies 1,2,4` |
| `qwen4exp_prefill_peer_fairness.py` | **Prefill/decode peer fairness on one engine loop** - the axis the five concurrency rows above do not own. Two rows share one resident loop: a 4096-token prefill and a decoding peer, and it reports the *peer's* per-token inter-token latency and time-to-first-token rather than aggregate request throughput. Separates the two chunk knobs that are easy to conflate: the **engine-loop cap** (`HIPENGINE_MAX_PREFILL_CHUNK_TOKENS`, changes the tick decomposition only) and the **generator chunk** (sizes the prefill workspace). Engagement is recorded from inside the run, not inferred - the session's `_prefill_workspaces[*].prefill_chunk_size`, the loop's `prefill_chunk_size`, `prefill_token_ids.nbytes`, and every `prefill_batch` call with its row count are read back, so an arm cannot silently run the wrong chunk. `--order queued` enqueues both rows before the first tick so the loop's own FIFO decides and arms stay comparable; `peer_first` primes a long-lived decoding peer; `prefill_first` exists but is **unusable** at large caps because `poll()` runs a whole tick synchronously and the peer gets enqueued after the prefill. The harness passes the generator chunk at construction and verifies the allocated workspace; the profile binder does not rewrite it | ✓ | | ✓ | ✓ | | ✓ | `--order queued --arms g1024_l1024 g4096_l1024 --work-root <dir> --output <json>` |
| `mtp-bench.py` | llama.cpp-compatible MTP prompt-suite benchmark (server economics); can wrap hipEngine verifier economics | ✓ | ✓ | | ✓ | | | `--mode hipengine-current` |
| `prefix_pressure_gate.py` | **Served prefix reuse under eviction pressure**: more conversations than the retained budget, re-requested through the live chat route with speculative MTP on and off, so the oldest boundaries are evicted before the re-request pass. Asserts the newest conversations reuse their captured boundary at the expected depth, the evicted ones report a clean miss rather than a stale hit, every re-request reproduces its cold run's text token for token, and the `/ready` hit/miss deltas equal what the requests reported. Correctness gate, not a throughput claim; exits non-zero on any failed expectation | ✓ | ✓ | | | | | `--server http://127.0.0.1:8000 --json out.json` |
| `exact_token_generation.py` | Direct/HTTP generated-token identity gate (correctness, not throughput) | ✓ | ✓ | | | | | `direct --model-path ...` then `http --oracle ...` |
| `benchmark_matrix.py` | Join exact-token direct/server rows into a validated matrix report | ✓ | ✓ | | | | | `build --manifest ...` |
| `perf_regression_check.py` | Compact per-GPU baseline check over representative quantized linear (Q8_0 decode/prefill, Q4_K decode), full-attention decode, GDN and optional short c1/c4 serving load; best-of-two with 8% kernel / 6% e2e tolerances and one re-measure confirmation; baselines in `benchmarks/perf-baselines/<host>/<gpu-slug>.json` | ✓ | | ✓ | ✓ | | ✓ | `--model <model> --json out.json`; refresh with `--save` |
| `tools/replay_bridge/` (`capture_packet.py`, `replay_ab.py`) | **Identical-operand cross-engine replay for one operation**: captures the resolved dispatch key, raw weight (sha256 identity), activation and output of a real prefill projection, then runs hipEngine's recorded kernel and the pinned comparator's MMB entry point on the same bytes. Reports complete-operation ms, the comparator's measured activation-conversion cost, four-reference float64 numerical attribution, and kernel names from one shared `rocprofv3` trace. Both adapters refuse to report a fallback. Not a model-level rate and not a whole-prefill comparison | ✓ | | ✓ | | | | `capture_packet.py --model-root <model> --output <stem> --profile production --layer 8 --chunk 0` then `replay_ab.py --packet <stem> --shim <libmmb_replay.so> --output <json>` (build the shim with `build_shim.sh <comparator-build-dir>`) |
| `vibevoice_tts_session_bench.py` | VibeVoice-TTS 1.5B session end-to-end latency on the pinned single-speaker request: pooled RTF over produced audio seconds, warm synthesis, time to first audible chunk, and an LM/diffusion/decode/semantic/prompt stage split. Measures the real request path (reference PCM -> voice-prompt encode -> prompt rows -> positive LM and the session's own negative LM -> diffusion -> decode -> semantic feedback -> PCM); only the recorded random operands are injected, because a seed does not align torch and HIP streams | | | | | | | `--repeats 3` |
| `vibevoice_tts_quality_suite.py` | **Unassisted generated-audio quality** over a held-out multi-request set: builds each prompt in-tree, draws its own VAE noise, diffusion noise and negative conditions, caps generation from a declared audio budget rather than the oracle's token count, then transcribes the output with the in-tree ASR lane for word error rate and checks turn structure, duration, level, silence, and repeated speech. Voice attribution is measured on the acoustic encoder's own window assignment, not on the ASR's speaker labels, which were measured to be unreliable here. Reports per-seed stability; exits non-zero on a failed request | | | | | | | `--seeds 20260915,20260916,20260917` |

The concurrency scoreboards primarily come from
`qwen35_batch_retained_bench.py` (direct engine) and
`server_f1_concurrency_bench.py` (OpenAI server). Single-request tables come
from `qwen35_readme_sweep.py` and `qwen35_gguf_bench.py`. Speculative-decode
tables use `gguf_ar_mtp_suite.py` or `gguf_mtp_category_bench.py` with a
`gguf_true_ar_category_bench.py` true-AR denominator.

## Environment knobs: verify the server resolved them (read before launching)

A launcher that builds a clean environment for the server can strip a tuning
variable without failing. `exec env -i ...` clears everything, and a wrapper
that forwards a hand-written list of variables forwards only those. The server
then keeps its default and the run measures the default while the report claims
the raised value. Nothing errors, and the numbers look plausible.

A real instance: a shape sweep exported a tuning variable
through a wrapper that forwarded two other variables. The server kept the
qualified 1,023-token window and the "forced window" arm reproduced the default
to the digit (11.40 tok/s both arms). The near-miss was publishing "raising the
window changes nothing" as a finding about the model.

Two habits prevent this. First, forward the whole namespace instead of a list:

```bash
mapfile -t hipengine_env < <(env | grep -E '^HIPENGINE_[A-Z0-9_]+=')
exec env -i "${hipengine_env[@]}" PATH="$PATH" ... ./serve.sh
```

Second, assert the resolution instead of trusting the launch. The server
reports what it resolved in the startup log line (`EFFECTIVE_MTP: ...
mtp2_context_window=env:... resolved:...`) and in
`/v1/hipengine/capabilities`, which carries `effective_env` (every
`HIPENGINE_*` variable, with credentials redacted) and the MTP block's
`context_window` (`exported` beside `resolved`).

```bash
python3 scripts/bench_env_preflight.py --url http://127.0.0.1:8097 \
    HIPENGINE_GGUF_STAGED_LINEAR_ROWS_LONG=1
```

The preflight exits non-zero unless every requested value is confirmed in
effect, and a missing or unreadable `effective_env` block is a failure rather
than a pass, so a check that cannot see its evidence never reports success. Run
it after the server is ready and before the measurement. `--unset NAME`
asserts a variable is absent, which catches a stale export from an earlier
launch in the same shell.
## Qwen4Exp rate regression check (canonical and 1K/8K/16K fixtures)

`scripts/qwen4exp_canonical_ar_bench.py hipengine` runs an exact-token
fixture of four categories at three prompt lengths. Two fixtures are
committed: `benchmarks/fixtures/qwen4exp_canonical_ar_p512_p1024_p4096.json`
(the default) and `qwen4exp_canonical_ar_p1024_p8192_p16384.json` (pass it
with `--fixture`). Each run takes about 10 minutes on Radeon 8060S.

After a prefill or decode change, run both with `--prefill-chunk-size 4096
--capture-mode compact --ple-cache-mode warm --execution-profile production`
and compare each artifact with the current baseline on the same host:

```bash
python3 scripts/qwen4exp_rate_regression_check.py \
  --baseline benchmarks/results/2026-10-14-qwen4exp-prefill-select-fusion/hipengine-production-p1024-p8192-p16384.json \
  --candidate <new artifact> [--require-identical-output]
```

It fails on a weighted prefill or decode drop of more than 3% at any prompt
length, on a non-deterministic case, on a different fixture or host, and,
with `--require-identical-output`, on any changed output token ids (use that
flag for a change that claims bit-identity). When a change is kept, its
artifacts become the next baseline; update the paths above.

## Per-GPU performance regression baselines

`scripts/perf_regression_check.py` is the compact (seconds, not minutes) check
for quiet cross-shape regressions after a kernel or dispatch change. It runs
quantized-linear decode/prefill shapes, full-attention decode, GDN operators,
and an optional short c1/c4 serving load; each group is measured best-of-two
with a clock-ramp warmup, a brief device-memory copy warmup that pins the memory
clock out of its idle DPM state, and a minimum sample window. Kernel groups use
an 8% tolerance and serving groups 6%. A metric that looks worse is re-measured
once (best-of-two again) and fails only if it is still over tolerance.

Baselines live in `benchmarks/perf-baselines/<host>/<gpu-slug>.json`, keyed by
hostname, GPU architecture and device name; serving keys include model and
quantization. Checks and merges require matching host, GPU, `hipcc` and compiler
versions. Unattributed files in the parent directory are history. Measure a
trusted control with `--save` before comparing candidates. After a compiler
change use `--save --baseline NEW_PATH` and compare with `--baseline NEW_PATH`.
Do not copy or relabel old rows.
The runner refuses to measure while the GPU already holds more than 1 GiB in
VRAM/GTT unless `--skip-idle-check` is passed. Metrics for model files that are
absent are skipped rather than failed.

```bash
# deliberate baseline refresh on a matched idle host, after investigating misses
python3 scripts/perf_regression_check.py --save

# check the current tree against the stored baseline
python3 scripts/perf_regression_check.py

# include the short serving-load group and save a JSON report
python3 scripts/perf_regression_check.py \
  --model <model.gguf> --json /tmp/perf-regression.json

# narrow a check while iterating on one kernel family
python3 scripts/perf_regression_check.py --only linear.q8_0.decode
```

## Qwen4Exp diagnostics (short and long prompts)

Use [execution profiles §4](../docs/EXECUTION-PROFILES.md#4-the-production-quality-gate)
for promotion. To investigate drift or reproduce old results on a clean tree:

- `scripts/qwen4exp_layer2_profile_gate.py --candidate <id>`: the 18-prompt
  calibrated envelope against `strict` (about 5 minutes).
- `scripts/qwen4exp_long_context_gate.py --candidate <id>`: the long-prompt
  diagnostic. The AR batch arm uses
  `--candidate ar_batch --batch-width 1|2`; width 4 is rejected rather than run
  below its 2,048-position bound. Its KL limits come from `strict` reruns with
  one rounding flip in the prompt embeddings, and it scores retrieval answers at
  8K and 16K tokens (about 25 minutes, most of it `strict` prefilling the 16K
  prompts at about 63 tok/s).

## Profiling these harnesses under rocprofv3 (read before launching)

A profiled Python/ctypes process must never discover the compiler: the
profiler preloads into children, and a `hipcc --version` probe inside
`rocprofv3` can block indefinitely (two stalled attempts on 2026-09-10, each
stopped after ~15-30 min with no trace written). The recipe, and the fuller
trap catalog, live in [`docs/KERNELS.md`](../docs/KERNELS.md) and
[`RDNA3-TUNING-GUIDE.md`](../docs/RDNA3-TUNING-GUIDE.md) section 4.9:

1. **Prewarm the JIT cache outside the profiler first** - run the exact
   harness once uninstrumented so every kernel is built and cached.
2. Export `HIPENGINE_COMPILER_VERSION_FILE=<file>` containing the `hipcc
   --version` output (captured on the host, not under the profiler) so the
   cache key resolves without probing the compiler.
3. Export `HIPENGINE_REQUIRE_CACHED_BUILD=1` so any cache miss fails closed
   instead of spawning `hipcc` under the profiler.
4. Prefer a short configuration (a few seconds of device work); per-launch
   interception makes launch-dense host-bound workloads many times slower
   than their uninstrumented wall time.

### Phase-tagged speculative profiles across context lengths

To split a speculative cycle into draft / verify / inject / AR-step kernels at
several contexts, wrap each phase in a ROCTx range and attribute kernels to the
ranges. `scripts/muse_glimmer_context_profile.py` is the Muse Glimmer driver
(public generator/provider, coding-agent prompt, optional `--needle`, DFlash
IDs == AR check, `--ar-steps` graph decode timing); copy its `wrap()`/`push()`
pattern for other models. After the prewarm steps above:

```bash
ROCTX_LIB=<rocm>/lib/librocprofiler-sdk-roctx.so \
HIPENGINE_COMPILER_VERSION_FILE=<file> HIPENGINE_REQUIRE_CACHED_BUILD=1 \
rocprofv3 --kernel-trace --marker-trace --output-format csv -d OUT -o run -- \
  .venv/bin/python scripts/muse_glimmer_context_profile.py \
  --contexts 512,32768,126000 --max-tokens 64 --no-ar --ar-steps 16 --output OUT/run.json
python3 scripts/rocprof_marker_breakdown.py OUT/run_kernel_trace.csv OUT/run_marker_api_trace.csv
```

The driver's unprofiled mode (no `ROCTX_LIB`) gives per-phase wall times with
device syncs. Each context above ~32K costs a full prefill (126K ≈ 9.5 min,
256K ≈ 30 min on gfx1151), so profile several contexts in one process.

Companion diagnostics that need no long prefill:

| Script | Answers |
| --- | --- |
| `scripts/muse_glimmer_decode_attn_scale.py` | Isolated decode/verify attention ms vs context and rows, against the K/V DRAM floor (`--tokens 1,5`). |
| `scripts/muse_glimmer_verify_amortization.py` | Verify cost vs block rows relative to one decode step, at a synthetic live length (`--context 131072`). |
| `scripts/muse_glimmer_verify_gemv_bitidentity.py` | Whether the exact verify projections still equal per-row decode bit-for-bit after a GEMV change. |
| `scripts/muse_glimmer_dispatch_probe.py` | Which registry variant the default linear dispatcher picks per projection and row count. |
| `scripts/muse_glimmer_dflash_budget_sweep.py` | DFlash tok/s, acceptance and exactness per `candidate_budget` on the mtpbench suite. |
| `scripts/sampler_host_cost_probe.py` | Host `select_token` ms/token vs prompt length (CPU only). |
| `scripts/measure_mixed_length_itl.py` | End-to-end mixed-length serving ITL: one long request alone, then with short co-resident requests (HTTP, window-average timing). |
| `scripts/probe_splitk_rocprof_breakdown.py` | rocprofv3 driver splitting split-K batch attention into context-kernel vs reducer time. |

Update this catalog in the same logical unit whenever a harness gains or loses
an axis.

## Mixed-length serving ITL A/B (empty-split class changes)

`scripts/measure_mixed_length_itl.py` measures the end-to-end decode-rate
effect of batched-attention scheduling changes: one ~64K-token request
decodes alone, then alongside three ~520-token requests, then alone again.
Primary metric is the **window-average decode rate** per phase. Protocol
requirements, each learned from a confounded run:

- Server: `--prefix-cache off` (identical cold prefill every run),
  `HIPENGINE_SPECULATIVE_MTP_SERVING=off`, retained decode profile
  (`HIPENGINE_GGUF_DECODE_REPACK=1 HIPENGINE_GGUF_GEMV_DECODE=1`).
- Requests: `ignore_eos=true` **and** a seeded counting continuation tail
  ("... Begin: one, two, three,"). Without the tail the model finishes its
  answer and emits invisible special tokens; the server streams only
  non-empty text deltas, so event counts silently undercount tokens.
- Never use median inter-chunk interval as ITL: SSE delivery is bursty
  (most intervals near zero). Window totals over token counts are
  burstiness-invariant.
- A/B arms must be separate server processes built from the two commits on
  the same host; alternate repetitions to cancel thermal drift. Expect the
  effect to be a few percent of decode at best — the kernel-level probe
  (`scripts/probe_paged_decode_pool_invariance.py`) is the rigorous isolating
  evidence; this harness bounds the realized in-vivo share.

## Parity measurement manifest (R0-R4)

Server/direct parity comparisons never assemble a ratio from unrelated runs.
The matched case manifest with exact token-ID fixtures, boundary definitions
(R0 raw session → R4 HTTP), stage timing list, and control freeze list is
[`parity/r0r4-c1-fixture.json`](parity/r0r4-c1-fixture.json); the boundary
semantics live in
[`docs/reference/SERVER-DIRECT-PARITY-ROADMAP.md`](../docs/reference/SERVER-DIRECT-PARITY-ROADMAP.md)
section 3. Every R0-R4 timing harness must name the manifest it consumed and
record per-stage times and independent peaks.
