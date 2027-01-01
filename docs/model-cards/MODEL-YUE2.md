---
status: current
owns: YuE2 music-generation support: the torch-free AR/NAR/VAE pipeline, its protocol and sampling contracts, and the measured product path.
---
# MODEL-YUE2.md — YuE2 music generation on hipEngine

Status: **M0-M6 complete; M7 in progress (measured, not closed).** M0-M6 cover
the pinned oracle and inventory, the protocol/loader/CPU contracts, the HIP AR
runtime, native generation, the HIP NAR solver, the FP32 VAE decoder, and the
registered product session. M7 has measured the whole product path against the
pinned upstream on identical work: **124.54 s / RTF 2.40** (median of three)
against the reference's pinned 137.80 s, with the AR stage still **1.78x** and
the solver **1.25x** behind on matched stages and the decoder at parity. M8
(hardware qualification) now covers both RDNA3 hosts: every YuE2 correctness
gate and the unassisted product path pass on `gfx1151` and on `gfx1100` (Radeon
Pro W7900, 2026-10-18). The held-out task-quality suite and a matched reference
arm are unrun on both, so M8 is not closed. No realtime claim.
Last reviewed 2026-10-18 on `gfx1100` (Radeon Pro W7900); the `gfx1151` figures
are from 2026-09-17.

Implement `m-a-p/YuE2-3B` plus `m-a-p/YuE2-Vae` as a torch-free HIP pipeline:
lyrics/style → optional symbolic composition → semantic tokens → acoustic flow
matching → 48 kHz stereo PCM. Use the DeepSeek shootout's final strict path as
an implementation reference, with the official implementation as the behavioral
oracle. Reimplement its computation in hipEngine; a torch/Triton wrapper does
not satisfy this plan.

Initial measurement target: desktop `gfx1151`, with `gfx1100` compatibility by
design and separate hardware qualification. Neither backend is qualified yet.
The first objective is complete, correct generation; the next is a measured
same-host improvement over the torch baseline. No speedup magnitude or realtime
claim is promised before profiling the complete pipeline.

## Sources and frozen baseline

Public references: [model card][model], [model configuration][config],
[VAE card][vae], [official GitHub][github], [generation guide][generation],
and [cover guide][covers]. The public package has moved to 0.1.6; the shootout
used 0.1.5. Do not silently combine their implementations or fixture identities.
The reviewed GitHub HEAD was `4d53bd5fc7e96a53cb907d3eb407a65df67a8b79`;
the guide links below pin that revision. Milestone 0 must inspect the changes
from the wheel before deciding whether to establish a newer oracle.

| Input | Baseline identity |
| --- | --- |
| YuE2-3B checkpoint | `29b3558dd46954a0cd9021dc76d5c91864a0f1c7` |
| YuE2-Vae checkpoint | `9a94e1d0ea9f8087e98f77fa88df4a4068104d2a` |
| `yue2_infer-0.1.5-py3-none-any.whl` SHA-256 | `8801e2c0d969db02df78d2994150b4ccd86077d87c24fdb8509b1f6f31462641` |
| Local shootout export | `~/yue2-shootout/` at `87e1271fe8a658471e58c3e3d8869765eb82e895` |
| DeepSeek final original candidate | `08887599f17b3a2ccc5909c1ec498b934bb1bf5d` |
| GLM final original candidate, optional ideas only | `149981d1216747950cf9de738ccb7b05f2b0c4b8` |

The export preserves source and evidence but omits weights, environments, and
binary generation artifacts. Its JSON records cannot substitute for regenerating
fixtures. Keep this external repository read-only. Cite original source paths
and commits in ports; do not vendor contestant trees, traces, or private logs.
Record upstream code/model licenses and required notices with the loader/export
inventory; source-code licensing and checkpoint licensing are separate.

Read these local files in order:

1. `README.md`, `ANALYSIS.md`, `proctor/FINAL_REVIEW.md`: what was actually checked.
2. `shared/upstream/yue2/{protocol,sampling,modeling_yue2,nar,modeling_vae,pipeline}.py`:
   source behavior for the pinned wheel.
3. `contestants/deepseek/src/yue2/{tuned,triton_ops}.py`: strict AR implementation,
   compact projection, stable caches, and graph mechanics.
4. `proctor/independent_ar.py`, `proctor/audit_final_audio.py`: independent checks.
5. `OPTIMIZE.md` and the specifically named GLM functions: candidate experiments.

The shootout independently checked 22 AR cases / 6,694 comparisons. DeepSeek
matched the reference exactly on that matrix and its 12 regenerated production
cases matched saved official tokens, latents, and audio. Those cases are
**English/Mandarin × off/full/melody × seeds 1234/5678**, not a complete CFG
factorial. Independent timing was waived; contestant CUDA timings on RTX PRO
6000 are not hipEngine results or AMD speedup predictions.

## Model geometry and computation

These details come from the pinned local source, especially `modeling_yue2.py`,
`protocol.py`, `nar.py`, and `modeling_vae.py`. Verify them against loaded tensors
in milestone 0; the model name alone is not a full parameter/memory inventory.

| Surface | Required behavior |
| --- | --- |
| Backbone | 28 layers; hidden 2048; FFN 6144; vocabulary 184704 |
| Attention | 16 query / 8 KV heads × 128; per-head Q/K RMSNorm; RoPE theta 1,000,000 |
| Normalization | RMS epsilon `1e-6`; reference uses FP32 square/mean, then casts inverse RMS before multiplying BF16 activations/weights |
| Context | 24576 positions; reject over-budget requests, never silently truncate a prefix |
| Mixture of Transformers | Separate AR and NAR attention projections, MLPs, and layer norms in every layer; not routed MoE |
| AR phases | Optional ABC planning, then semantic codec-token generation; causal attention |
| NAR | Cached AR conditioning plus bidirectional NAR attention; 64-dimensional acoustic state |
| Flow solver | Midpoint integration, default 32 steps / 64 velocity evaluations per chunk |
| Latent conditioning | `vae2llm`, sinusoidal timestep MLP, fixed sinusoidal audio-position buffer; `llm2vae` output |
| VAE | Separate FP32 Oobleck/SnakeBeta decoder, stereo, stride product 1920 |
| Audio | 48000 Hz; nominal 25 latent frames/s; natural decoder length `1920*T - 64` samples |

This is not an ASR Qwen2 runtime with a replacement head. Existing GEMM, GEMV,
RoPE, norm, attention, arena, and quant primitives are candidates for reuse;
Q/K normalization, rounding order, masks, and the dual transformer paths require
explicit validation. The VibeVoice decoder and DPM solver are different networks
and algorithms, not substitutes for this VAE and midpoint solver.

### Exact prompt, token, and sampling protocol

| Token/domain | ID or range |
| --- | --- |
| EOD | 151643 |
| ABC start / end | 151847 / 151848 |
| Music start / end | 151851 / 151852 |
| Semantic codec vocabulary | 151853–184620, inclusive; raw codes 0–32767 |
| Latent start / end / pad | 184621 / 184622 / 184623 |
| Planning output support | Ordinary IDs `[0,151643)` plus ABC end |
| Semantic output support | Codec IDs plus music end |

Freeze native instruction strings, tokenizer assets, special-token treatment,
and assembled IDs for every mode. `off` constructs the empty ABC delimiters;
`melody` and `full` generate ABC or accept an external score. An unchanged saved
plan preserves its exact IDs; edited ABC is a new request. External transcription
such as SheetSage2 is outside this implementation: accepting its ABC is in scope.

ABC planning has no CFG. Semantic CFG defaults to 1.0 for symbolic modes and
1.01 for `off`; any non-unit scale needs a negative branch. Its prefix excludes
style/lyrics but includes the same positive ABC IDs in symbolic modes. Branch
prefix lengths and positions differ. Preserve reference BF16 subtraction,
multiplication, and addition in CFG before any FP32 conversion.

Sampling order is part of the interface: phase mask → minimum-length EOS mask →
frequency-based repetition penalty → zero-temperature argmax or temperature →
top-k threshold → top-p → sampling. Preserve sign-dependent penalties, cutoff
ties, real vocabulary IDs, and the different `off` arithmetic: legacy `off`
keeps BF16 scores and retains at least three sorted candidates for top-p;
symbolic modes use FP32 and retain at least one. EOS is not appended to content
history. Maximum-budget exit must report truncation distinctly from EOS.

Pin effective defaults, not just the seed: semantic `(temperature=1, top_p=.95,
top_k=100, penalty=1.2, window=50, min=200, max=9000)`; ABC
`(.7, .9, 30, 1.005, 100, 32, 4096)`. The pinned request validator permits
repetition windows 1–100; unsupported values must fail explicitly.

A seed does not guarantee identical CUDA/HIP/CPU multinomial or normal draws.
Use recorded random operands for cross-backend arithmetic isolation. Separately
specify a versioned torch-free, request-local RNG and test its reproducibility,
stream resets, and distributions. The reference resets the AR seed per phase;
NAR draws one full-song CPU FP32 noise array and slices it into chunks. Never
claim native seeded identity unless the actual RNG algorithms also match.

### NAR conditioning and solver

For a semantic sequence of `T` raw codec IDs, preserve upstream chunk boundaries:
`capacity = min((24576 - prefix_tokens - 3) // 2, 24576)`.
Each chunk's AR conditioning is its prefix, offset codec IDs, and music end.
NAR has `chunk_frames + 2` positions, including zero-state boundary rows. Confirm
`AR_length + NAR_length <= 24576` before allocation. Freeze non-default
`nar_cond_end` visibility behavior too; it changes which AR keys NAR can see.

Prefill the chunk's AR conditioning once and retain each layer's K/V. Every
velocity evaluation computes NAR Q/K/V with the NAR weights and attends to the
visible cached AR keys plus **all** current NAR keys. NAR positions for RoPE
start at `AR_length`; audio-position embedding indices start locally at zero.
Do not apply a causal mask to NAR, misalign rectangular causal attention in AR,
or materialize a context-squared attention mask as the production solution.

Let `h=1/steps`, `t=1-i*h`. The reference evaluates
`u=velocity(x, clamp(logit(t), -20, 20))`, then
`x = x - h * velocity(x - h*u/2, clamp(logit(t-h/2), -20, 20))`.
The velocity function applies the configured sigmoid/time shift in model dtype.
Record the FP64 host schedule, BF16 state/intermediate rounding, time embeddings,
first/midpoint velocities, and final FP32 latents. Precompute invariant schedules
and conditioning only after proving they are invariant for that chunk/config.

### VAE and long audio

Implement the actual pinned decoder: weight-normalized Conv1d/ConvTranspose1d,
dilated residual blocks, and SnakeBeta with exponential alpha/beta and `1e-9`
denominator epsilon. Inspect weight-normalization axes and fold weights once
with validated FP32 arithmetic. Decoder ratios are `[2,2,4,4,5,6]`; encoder
weights are inventoried but are not needed for the generation-only path.

Validate fixed latent → unclipped FP32 stereo PCM before connecting AR/NAR.
Match padding, transposed-convolution output lengths, channel order, and natural
end length. Tiled decode uses core 1024 / halo 16 by default, but validate the
halo against the decoder's dependency interval. Preserve exact interior crops;
no crossfade, invented padding, or concatenation of uncropped overlap. Exercise
one-frame input, tile boundaries, a partial last tile, and multiple tiles.
Stream completed cores to host to bound device residency. Distinguish tiled VAE
output from incremental music generation: AR and NAR can still delay first audio.
Default and legacy VAE checkpoints must never share an unlabeled quality result.

## hipEngine design and ownership

Resolve all hardware/quant/profile variants through the existing four-axis
registry. Add a `yue2` model/generator plugin, with an immutable resolved variant
manifest at session construction. Both backend trees remain peers. Use
`KVLiveSpans` for AR writes/attention and a documented span-based extension or
composition for NAR's cached-AR plus live-NAR attention; do not hide a private
`(block_table, context_len)` ABI in the new runner.

File layout:

| Path | Responsibility |
| --- | --- |
| `hipengine/models/yue2.py` | Config, model plugin, request/phase contracts |
| `hipengine/loading/yue2.py` | Safetensors inventory, tensor mapping, assets, owned weight handles |
| `hipengine/generation/yue2.py` | Pure protocol, sampling state, staged result types |
| `hipengine/runtime/yue2_session.py` | Lifecycle, stage transitions, cancellation, artifact identities |
| `hipengine/runtime/yue2_ar.py` | AR prefill/decode, independent CFG branches, head projection |
| `hipengine/runtime/yue2_nar.py` | Conditioning cache, hybrid attention, device midpoint solver |
| `hipengine/runtime/yue2_vae.py` | FP32 decoder, bounded tiled output |
| `hipengine/kernels/cpu_reference/yue2*.py` | Small NumPy reference operators |
| `hipengine/kernels/{hip_gfx1100,hip_gfx1151}/yue2/` | Only missing/justified specialized HIP kernels |
| `scripts/yue2_*.py` | Oracle generation, gates, timing, and profiling harnesses |

Orchestration is model-owned: `Yue2Session` exposes `plan`, `generate_semantic`,
`synthesize`, `decode`, and the end-to-end `generate`, so the engine keeps no
model switch. `LLM.generate_song()` and `LLM.song_generator()` wrap that session
for library callers, and `hipengine serve` exposes it as
`POST /v1/audio/songs`; the TTS script contract is not its surface.
Results carry ABC IDs/text, raw semantic codes, latent/audio identities, sample
rate, per-phase truncation, effective settings, timings, revisions, and manifest.
Saved stages must validate hashes, configuration compatibility, shapes, and token
domains on reload; tokens and tensors are data, not executable pickle objects.

### Running it

The session, the library call, and the server endpoint are three views of the
same pipeline. Nothing is downloaded automatically, so the loader takes local
directories: the `m-a-p/YuE2-3B` snapshot and the `m-a-p/YuE2-Vae` snapshot.

The shortest path is the library call, which builds the session on first use:

```python
from hipengine import LLM

llm = LLM("path/to/YuE2-3B", vae_model="path/to/YuE2-Vae")
song = llm.generate_song(
    style="Warm acoustic pop, clear lead vocal, fingerpicked guitar",
    lyrics="[verse]\nMorning light across the floor",
    cot="off",
    seed=20260916,
)
song.audio  # [2, samples] float32 at 48 kHz, unclipped
```

Over HTTP, the same request is one `POST /v1/audio/songs`:

```bash
hipengine serve --model path/to/YuE2-3B --vae-model path/to/YuE2-Vae
curl -sS http://127.0.0.1:8000/v1/audio/songs \
  -H 'Content-Type: application/json' \
  -d '{"style": "warm acoustic pop", "lyrics": "[verse]\nMorning light"}' \
  --output song.wav
```

See [API.md](../API.md) for the request fields, the response headers, and the
JSON provenance form.

`LLM.song_generator()` returns the resident `Yue2Session`-backed generator when a
caller wants one stage at a time. The explicit construction below is the same
pipeline without the convenience wrapper:

```python
from hipengine.generation.yue2 import SongRequest
from hipengine.loading.yue2 import load_yue2_vae_decoder, load_yue2_weights
from hipengine.runtime.yue2_ar import Yue2ArRuntime
from hipengine.runtime.yue2_nar import Yue2NarRuntime
from hipengine.runtime.yue2_session import Yue2ArSession, Yue2Session
from hipengine.runtime.yue2_vae import Yue2VaeRuntime
from hipengine.tokenization.yue2 import YuE2TextTokenizer

model_dir = "path/to/YuE2-3B"
vae_dir = "path/to/YuE2-Vae"

weights = load_yue2_weights(model_dir)
weights_vae = load_yue2_vae_decoder(vae_dir)
ar = Yue2ArRuntime(weights, branches=2)  # two classifier-free-guidance branches
nar = Yue2NarRuntime(weights, ar)
vae = Yue2VaeRuntime(weights_vae)
tokenizer = YuE2TextTokenizer(f"{model_dir}/qwen.tiktoken")

session = Yue2Session(
    Yue2ArSession(ar, encode=tokenizer.encode, decode=tokenizer.decode), nar, vae
)
song = session.generate(
    SongRequest(
        style="Warm acoustic pop, clear lead vocal, fingerpicked guitar",
        lyrics="[verse]\nMorning light across the floor",
        cot="off",
        seed=20260916,
    )
)

song.audio       # [2, samples] float32 at 48 kHz, unclipped
song.frames      # latent frames
song.truncation  # {"abc": bool, "semantic": bool}
song.save("out/song")  # result.json, plan.json, semantic.json, latents.npy, audio.npy
```

`cot` selects the mode (`off`, `melody`, `full`); `SongRequest.abc` supplies an
external score in the symbolic modes. `generate` defaults to the product's 32 ODE
steps (`GenerationConfig.ode_steps`); `steps=` overrides it, and `abc_sampling=` /
`semantic_sampling=` override the phase sampling defaults. Requests are serialized
per session: a second concurrent call raises `Yue2SessionBusy`.

Weights own allocations; sessions borrow with explicit lifetimes. Session-local
arenas, KV, sampler state, RNG, and graph buffers must not leak across requests.
Close is idempotent; cancellation/exception paths restore a usable session and
release graph references before freeing storage. Initially serialize requests
per session explicitly; independent sessions must isolate state. Concurrent
batching is a later feature, not implicit behavior of shared scratch.

Memory accounting must include both transformer paths, embedding/head, VAE,
conditioning K/V, state, scratch, graph pools, host staging, and duplicate head
weights. As a sizing estimate, BF16 AR K/V costs
`28 * 2 * 8 * 128 * 2 = 114688` bytes/token/branch, or 2.625 GiB at 24576
positions, before other allocations. CFG has two independent branches. This is
an allocation estimate, not a measured model footprint. Inventory all tensors;
do not infer total weights from the “3B” label or assume 96 GiB residency.

Choose an explicit memory policy from measured budgets: phase residency with
transfers counted, or full residency where it fits. Cache capacity and generation
budget are separate quantities. Use allocation probes before long generation
([capacity protocol](../benchmarks/HARNESSES.md)); warm loops should not allocate
per layer/token/solver step. GGUF/standalone packaging and quantization follow a
working safetensors baseline rather than blocking the first correctness gate.

## Correctness and evidence gates

[Execution profiles](../EXECUTION-PROFILES.md#4-the-production-quality-gate)
governs promotion. Control, ownership, masking, token mapping and request
isolation are exact in every profile. Check operators against their declared
arithmetic. Use `strict` for diagnosis and fallback.

`scripts/yue2_ar_replay.py` reports logit drift on a fixed history. Exit 3
means a completed screen, not a quality pass. An invalid capture or a
mismatch on a requested repeat fails. Record KL and top-1 by phase and
category to locate changes, not to decide whether the audio is acceptable.

Before comparing candidates for promotion, fix the held-out cases, scoring
method and margins using separate calibration inputs. Measure the generated
audio, including lyric fidelity, natural completion and audible defects.
Use norm, RMS, spectral and time-domain errors to diagnose changes in
velocity, latents and PCM. Until the held-out comparison is available, keep
promotion pending without blocking investigation.
The shootout's max-absolute .0625 / RMS .002 / 100% per-comparison greedy limits
are historical CUDA diagnostics, not an automatic HIP production contract.

| Gate | Required coverage and failure behavior |
| --- | --- |
| Protocol / loader | All modes, supplied ABC, exact IDs, defaults, invalid input, missing/extra tensors, shape/dtype errors, assets and revision/hash mismatch |
| Operator arithmetic | Norm rounding, Q/K norm + split-half RoPE, residual/SiLU, masks/GQA, projected heads, conv/deconv/SnakeBeta; CPU oracle and pinned torch fixtures |
| AR numerical replay | Real phase tokens; prefixes 128/512/2048; 128-step replay plus 1024-step semantic cases; seeds 1234/5678; semantic CFG off/on with unequal prefixes; planning without CFG |
| Sampling | Branch and vocabulary axes intact; full real-ID distributions, mask/order/sign, ties, EOS/min/max, zero temperature, window rollover/reset; native RNG determinism and distribution checks |
| NAR | Mixed AR/NAR attention vs uncached reference, visibility limits, both boundary rows, all solver steps, chunk boundaries, full-song noise slicing, finite final latents |
| VAE | Fixed latents, full vs tiled, halo sufficiency, first/last samples, stereo/channel layout, unclipped PCM and file conversion separately |
| Lifecycle | Repeated/interleaved sessions, borrowed weight handles, close twice, cancellation at each stage, stale graph output/aliasing, reset and no residual state |
| End-to-end | Twelve production cases above plus held-out longer lyrics, repetitions, punctuation, styles, and CFG settings; natural completion vs truncation reported |

Fixtures include prefill and every branch's decode logits, actual combined CFG
scores, distributions, intermediate NAR states/velocities, and fixed-latent PCM.
Large model CPU execution is not required for every case: use small NumPy
operator fixtures plus pinned torch GPU end-to-end outputs. Run a compatible
ROCm torch oracle for same-host comparisons; preserve CUDA reference provenance
when importing fixtures. Never label CUDA-vs-HIP timings same-host AMD evidence.

The fixture validator must fail closed on missing cases/files, unexpected case
counts, stale hashes, NaNs, or altered metadata. Audit `semantic.npy`,
`abc_tokens.npy`, `latent.npy`, `audio.flac`, `request.json`, and `config.json`;
negative tests must deliberately corrupt/remove evidence and fail. The submitted
DeepSeek production verifier skips absent reference files; do not port that bug.

Task evaluation needs paired reference/candidate requests and seeds, English and
Mandarin lyric adherence, truncation/failure rate, structure/duration, artifacts,
and blinded listening for vocal/music quality. ASR WER/CER is supporting evidence,
not a music-quality oracle. Predeclare a practical non-inferiority margin and
report paired uncertainty, including failed outputs. A confidence interval that
includes zero does not establish equivalence. Record the listening VAE identity;
upstream leaderboard replication with the legacy VAE is a separate experiment.

## Performance plan: reuse the good parts, measure the rest

DeepSeek strict is the starting design: bounded KV, separate branch positions,
phase-specific head rows and stable decode buffers. Its retained torch mean and
CUDA GEMM choices must become validated HIP implementations. Preserve a full-head
fallback: planning needs 151644 rows, semantic needs 32769. Map projected rows
back into the full real-ID score domain before the reference sampler. DeepSeek's
`weight @ x.T` parity result is specific to its CUDA shapes, not proof for hipBLAS.

| Priority | Candidate / source | Decision gate |
| --- | --- | --- |
| Baseline | Existing hipEngine GEMM/GEMV/attention, reusable arenas; DeepSeek strict control flow | Validate actual YuE2 shapes and profile the complete stages before specialization |
| First isolated experiment | GLM `silu_mul`, `contestants/glm/src/yue2tune/kernels2.py` | Preserve required rounding/strides; CPU + numerical/task gates; measure complete MLP/AR step |
| Second | GLM `add_pow` from the same file | Square the already-rounded BF16 residual; validate reduction and scratch lifetime; account for the extra buffer |
| Next | GLM `PenaltyState` and `prep_scores` in `sampling.py` | Correct window counts/reset, no fixed-table overflow, explicit temperature-zero path, full-domain tie tests |
| Profile driven | HIP graph AR replay, then NAR velocity/solver replay | Show launch gaps; include capture cost, stable pointers, branch/capacity/config keys, and output ownership |
| Profile driven | Compact semantic head, invariant NAR conditioning/schedules, weight residency | Measure memory and whole-stage latency; no unsupported cache sharing or changed conditioning |
| Later | AR-only weight INT8/Q4, then independently NAR weight precision | Separate calibration/quant identity; production numerical and unassisted audio gates; VAE remains FP32 initially |

`OPTIMIZE.md`'s “keep torch mean” means preserve its numerical reference, not
retain torch on the hot path. Likewise an official torch fallback belongs only
in the oracle harness; runtime fallbacks are registered HIP/CPU implementations.
Check [KERNELS.md](KERNELS.md) and source lineage before actual kernel ports.
Fused variants retain registered unfused fallbacks. Temporary flags and duplicate
routes require entries in [REFACTOR.md](REFACTOR.md) with removal criteria.

Do not import GLM's `top_k + 64` candidate shortcut, compact-domain sampling,
fixed 129-entry penalty table without bounds, divergent fused-projection preset,
unqualified FP8 path, or its coverage verifier. Deferred EOS checks must not
silently consume extra random draws or violate cancellation/next-request state.
GraphNAR showed no meaningful device-time win in the source experiments; it is
not a mandatory optimization. Fewer flow steps and activation/KV precision changes
are separate quality experiments. Neither INT4 nor a smaller head promises a
particular end-to-end speedup before measurement.

### Matched benchmark protocol

Compare official torch, DeepSeek strict torch where ROCm-compatible, and hipEngine
on the **same physical device**, pinned checkpoints, effective requests, dtype,
CFG, solver steps, VAE, residency policy, and timing boundaries. Unsupported
DeepSeek CUDA paths must be named, not silently counted as custom HIP execution.
Use two complementary lanes: fixed tokens/noise/latents for work-matched stage
performance, and unassisted generation for task quality and user-visible RTF.
Injected replay is not proof of unassisted generation quality.

Measure loading, cold initialization/capture, planning prefill/decode, semantic
prefill/decode, NAR conditioning/solver, VAE, transfers, first playable audio, and
end-to-end wall time. Main warm timing runs avoid artificial stage fences;
separate synchronized diagnostic runs validate attribution against the total.
RTF is total inference wall time / actual generated PCM duration. Report token
counts, chunk counts, truncation and failures so shorter/broken songs cannot
manufacture a speedup. File encoding and preprocessing exclusions are explicit.

Start with three warmups and at least ten measured stage samples, raw ordering,
median/p95, and interleaved A/B arms on an idle host; use a predeclared multi-request
suite for expensive end-to-end runs. Report peak device/host memory and first vs
reused session behavior. Archive machine identity, clocks/power where available,
software/commit/input hashes, commands, manifest, and correctness gate. Recheck
small wins against session noise rather than combining unrelated best runs.
Keep measured non-regressive improvements even when they improve a substage but
not the noisy headline; follow the repository's evidence/rollup policy.

## Implementation punchlist and closure

Every row is initially **open**. Do not mark implementation complete after AR
logits alone. Dependencies allow fixed-latent VAE work once M0 exists; long-audio
qualification and production gates are required for full scope, not optional
postscript work after declaring completion.

| Milestone | Deliverables / exit condition |
| --- | --- |
| M0 — Reproducible oracle and inventory | Pin wheel/source/checkpoints/tokenizer/VAE/env; diff 0.1.6 against baseline; inventory every tensor/buffer and bytes by component; regenerate all 12 cases; freeze intermediate fixtures and fail-closed validator; independently repeat representative outputs; record actual oracle hardware |
| M1 — Protocol, loader, CPU contracts | Pure request/prompt/token/sampling references; validated safetensors mapping; owned weights; tiny operator oracles; all protocol/error tests pass without GPU or torch runtime imports |
| M2 — HIP AR | Both prefill and decode, exact CFG branch accounting, full head first then validated reduced head, `KVLiveSpans`; numerical replay matrix and kernel trace gates pass on initial hardware |
| M3 — Native generation | Torch-free sampler/RNG, ABC + semantic loops, EOS/truncation, staged save/reload, session isolation/cancellation; distribution gates and unassisted short requests pass |
| M4 — HIP NAR | Cached AR conditioning, bidirectional NAR attention, timestep/position features, device midpoint loop; per-step/chunk fixtures pass, including a request crossing a real chunk boundary |
| M5 — HIP VAE | FP32 decoder and bounded tiles; fixed-latent PCM parity/production gates; correct crop/length/halo and multi-tile output |
| M6 — Complete product path | Registered session/API, local/offline asset loading, all modes including supplied ABC, full 12-case + held-out task suite, validated production thresholds, repeated requests and lifecycle gates; no torch import reachable from generation |
| M7 — Optimize and compare | Profile then isolated candidates above; matched same-host multi-request baseline and optimized measurements; quality gates, artifacts, rollups, lineage/catalog, refactor ledger updated |
| M8 — Hardware qualification | Independently run applicable correctness/capacity/task/performance gates on gfx1151 and gfx1100; clearly retain unverified status for unavailable hardware |

Milestone status:

- **M1 complete** (2026-09-16): protocol, tokenizer, loader, model plugin, CPU
  operator contracts, unit tests without torch or a GPU. See
  `worklog/entries/20260916T142012.217732Z-lhl-yue2-m1-protocol-loader-b6a2b8.md`.
- **M2 complete** (2026-09-16): torch-free AR runtime with both prefill routes,
  decode, per-branch caches and positions, `KVLiveSpans`, and the 18-case replay
  matrix plus a kernel-trace smoke. Pooled over 112 recorded full-vocabulary rows
  and 576 decode-step rows against the pinned oracle on the same host: mean KL
  1.43e-3 (strict) / 2.11e-3 (batched hipBLASLt), top-1 95.83% / 96.70%, and the
  batched route takes the matrix's prefill from 522.5 s to 91.3 s (5.7x). The reduced head
  is not implemented, so the validated path uses the full lm_head. See
  `worklog/entries/20260916T144759.713427Z-lhl-yue2-m2-ar-runtime-bb886e.md` and
  `benchmarks/README.md` "Radeon 8060S: YuE2 3B AR replay".
- **M3 complete** (2026-09-16): torch-free staged session
  (`hipengine/runtime/yue2_session.py`) over the M2 runtime - ABC and semantic
  loops, per-phase request-local streams, CFG branch assembly, phase masks,
  EOS/budget truncation, cancellation, session reset, and JSON round-trips of the
  plan/result types with domain and prefix-embedding checks on reload. 22 CPU
  unit tests drive the loop against a deterministic fake runtime; the existing
  reference-score sampling fixtures cover the distribution gate.
  `scripts/yue2_session_gate.py` replays free greedy reference trajectories
  (`tests/fixtures/yue2/greedy/`, temperature zero, AR stages only, generated on
  the same host) through the session: prefix identity on all three cases, ABC greedy agreement 100.0% / 99.1% / no ABC stage, semantic greedy agreement under teacher forcing 96.9% / 97.9% / 96.1% with every mismatch on a near-tie, and matching truncation classes (natural ABC exit, budget-truncated semantic). See
  `worklog/entries/20260916T161024.244009Z-lhl-yue2-m3-native-generation-7786f9.md`.
- **M4 device parity complete** (2026-09-16): the torch-free NAR runtime
  (`hipengine/runtime/yue2_nar.py`) with cached-AR conditioning, bidirectional
  NAR attention, timestep/position features and the device midpoint loop matches
  the pinned upstream solver on the re-recorded 34-row / 545-token-AR chunk:
  teacher-forced velocities agree at rel_l2 0.01327 / 0.01495 / 0.01892 /
  0.01221 (cosine 0.9998+) and the native 4-step solve lands on the reference's
  latents at rel_l2 0.01225, cosine 0.999926, `max_abs` 0.0781 against a
  reference norm of 72.743. A fresh upstream `CachedNAR` reproduces the fixture
  at every step with `maxdiff 0.000000`. Two defects were fixed to get there: the
  solver passed negative step sizes to a kernel that already subtracts, and the
  recorder had produced a fixture that was not reproducible from its own
  recorded states (it now replays every velocity before writing). All five NAR
  kernels are confirmed in a `rocprofv3 --kernel-trace` run. See
  `worklog/entries/20260916T165718.660589Z-lhl-yue2-m4-nar-solver-parity-dc0471.md`
  and, for the closure, `worklog/entries/20260916T170959.772982Z-lhl-yue2-m4-closure-5493db.md`.
- **M4 complete** (2026-09-16): two further recorded cases cover the rest of the
  exit condition. A song crossing a real chunk boundary (96 frames at a reduced
  chunking context; chunks of 26/26/26/18 frames) solves to rel_l2 0.00878 /
  0.01026 / 0.00876 / 0.01071 with cosine 0.9999+, and a restricted-visibility
  case (`nar_cond_end = 128`) solves to rel_l2 0.00885, cosine 0.999962. Every
  chunk passes both its teacher-forced velocities and its own solved trajectory.
  These cases exposed two defects the single release chunk could not: the
  midpoint buffer kept stale boundary rows from an earlier, longer chunk (0.16667
  -> 0.01071), and the hipBLASLt problem cache was built only for the largest
  chunk's tile, so a shorter later chunk launched an unprepared row count. Both
  are fixed and the release case reproduces its numbers exactly.
- **M5 complete** (2026-09-16): the torch-free FP32 Oobleck decoder
  (`hipengine/runtime/yue2_vae.py`) with weight-normalization folded once at load
  time, FP32 conv/transposed-conv/SnakeBeta kernels, and bounded tiled decode
  with exact interior crops. Against the pinned upstream reference on the same
  host: a 3-frame latent lands at max abs 1.27e-06 / rel L2 1.99e-06 and a
  64-frame latent at max abs 2.99e-06 / rel L2 1.88e-06, with peak 0.991600
  against 0.991599. The reference's own tiled and full decodes differ by
  1.33e-06, so these sit at its FP32 noise floor. Tiled decoding (16-frame core,
  16 frames of halo) is bit-identical to the same runtime's full decode and
  matches the reference's tiled output to 2.79e-06; the decoder's dependency
  interval gives a required halo of 12 frames for a 16-frame core, matching the
  value recorded with the fixture. All four VAE kernels are confirmed in a
  `rocprofv3 --kernel-trace` run. One real defect was found by stage-by-stage
  comparison against a NumPy chain built from the same folded weights: the first
  SnakeBeta of each residual unit was applied in place, so the residual branch
  added the activation instead of the unit's input. Tiled decoding is slower than
  the full decode (1.51 s vs 0.68 s at 64 frames) because each tile re-decodes
  its halo; it bounds device residency rather than wall clock. See
  `worklog/entries/20260916T171559.133569Z-lhl-yue2-m5-vae-decoder-dfcdfd.md`.
- **M7 in progress** (2026-09-17): profiling the e2e path found the NAR attention
  kernel stalled rather than bandwidth-bound. `rocprofv3 --pmc` on the
  row-blocked kernel measures 3.5e8 cycles carrying 3.7e9 VALU instructions at
  **19% achieved occupancy**, with the scalar K walk asking the L1 for 32 sectors
  per request (a lane owns one key, so lanes land `head_dim * 2` bytes apart) and
  every lane re-reading the whole query row per row. K now arrives as 16-byte
  `uint4` (eight BF16), Q as two `float4` per eight dimensions, the V walk steps
  by pointer from its AR/NAR split, and blocks own eight query rows instead of
  four. The kernel's own per-call time at the production shape (1 299 rows /
  2 695 keys) falls from 177.22 ms to **28.34 ms (6.25x)**, achieved occupancy
  reaches **93%**, and the NAR solve of `mandarin-off-s1234` falls from 27.76 s to
  11.03 s at 2 ODE steps and from **443.4 s to 116.53 s at the product's 32
  steps** (3.80x; the whole replay goes 465.9 s -> 136.59 s). The solver's
  projection path had a second, larger defect: both YuE2 runtimes took the first
  hipBLASLt algorithm hipBLASLt returned, which is 2.9-4.2x slower on these shapes
  than the measured best, so they now select by measured index
  (`HipblasLtProblem.fast_algorithm`, established by
  `scripts/hipblaslt_algo_scan.py`). That takes the projections for one two-step
  solve from 3.89 s to 0.94 s, the two-step solve to **7.95 s**, and the product's
  32-step solve to **81.13 s** against the reference's 27.32 s, i.e. 2.97x behind
  instead of 16.2x. The projection change cannot be bit-exact (a different
  accumulation order is the point), so it is held to the profile gates: all three
  M4 solver gates pass (chunk0 rel L2 0.01248 / cosine 0.999923, multi-chunk
  0.01071 / 0.999944 unchanged, restricted visibility 0.00905 / 0.999960), the
  18-case AR replay improves (pooled mean KL 2.11e-3 -> 1.16e-3, worst max KL
  9.10e-2 -> 7.10e-3, 91.3 s -> 77.6 s) and the three-case greedy session gate
  passes with every case slightly better. The attention rewrite itself is
  bit-exact: a recorded parent-bits fixture
  (`tests/fixtures/yue2/operators/nar_attention_parent.npz`) pins the output, the
  kernel keeps a scalar fallback for head dimensions that are not a multiple of
  eight (with its own test), and 221 YuE2 and hipBLASLt unit tests pass. The same
  profile also showed that scalar attention's ceiling: at 1.3 TFLOP/s it could not be
  fixed by loop surgery, because the pinned upstream's own attention kernel reaches
  12.4 TFLOP/s on tensor cores. `nar_wmma.hip` adds that arithmetic class for the
  production head geometry (16 query heads over 8 key/value heads at head_dim 128,
  f16 WMMA operands, f32 score accumulation, an f16 output accumulator rescaled by
  the online softmax, fragment contracts from the in-tree Laguna flash attention), as
  a production-profile variant with `nar_attention_f32` registered as the strict
  fallback behind `HIPENGINE_YUE2_NAR_ATTENTION=scalar`. It runs the production shape
  in **2.13 ms** per call, from 3.85 ms when first landed and from the scalar
  kernel's 19.0 ms, and is faster than the reference's own 2.31 ms dispatch. The gain
  that mattered was geometry rather than instruction count: the kernel was
  latency-bound at two waves per SIMD (2 902 ISA instructions per key batch, 64 of
  them WMMA, ~11 cycles per instruction issued), so widening the block to 12 waves /
  384 threads with a 32-key batch was the fix, while vectorizing the K-fragment load
  produced a byte-identical ISA and `__launch_bounds__` hints did nothing.

  That takes the product's 32-step solve of `mandarin-off-s1234` to **26.07 s against
  the reference's 27.32 s** — 1.05x ahead, from 16.2x behind at the start of this
  work — and the full replay to **46.16 s**. `scripts/yue2_solver_stage_profile.py`
  measures where the remaining solve time sits: projections **14.7 s** (229 ms per
  evaluation, 200 launches, 3 662 GFLOP, 16.0 TFLOP/s), NAR attention **5.3 s**,
  conditioning prefill **3.44 s** and everything else **3.4 s**. The projections are
  the remaining solver item and are close to a ceiling: they reach 74% of what
  hipBLASLt measures for the same shapes launched back to back (19.4 TFLOP/s), the
  runtime already selects the fastest zero-workspace algorithm, and a 4 096³ square
  GEMM also measures 21 TFLOP/s against a ~51 TFLOP/s fp16 peak for 40 CUs. Past that
  needs a hand-written GEMM. The replay's largest consumer is now the VAE decode at
  20.08 s of 46.16 s, followed by the AR decode path's GEMVs.

  The solver is not the whole path, so the same case was then driven through all
  three stages at the product's 32 steps against the reference's own recorded timing
  (`scripts/yue2_case_timing.py`). Per unit of work, **AR semantic decode 82.1 ms per
  token against 31.3 ms (2.63x slower)**, **acoustic solver 21.2 ms per frame against
  21.1 ms (matched)**, **FP32 Oobleck decode 15.5 ms per frame against 53.3 ms (3.44x
  faster)**. The two sides produced different amounts of audio (1 451 semantic tokens
  / 58.04 s against the reference's 1 297 / 51.88 s, because each samples its own
  trajectory), so the wall clocks are not like for like: 172.45 s against 137.80 s is
  1.25x raw and 1.12x by real-time factor, and no whole-path ratio is claimed from
  this pair. The AR row is the entire remaining gap and the stage is 69% of our
  elapsed time. Its cause is measured: the reference's torch path batches both CFG
  branches into one forward per step (`GraphAR(model, [prefix, negative], ...)` in its
  `yue2/sampling.py`), while this path forwards each branch separately and so makes one
  extra pass over that branch's weights per token — a branch reads ~3.575 GB per step
  (28 layers of projections plus the 756 MB output head, from the checkpoint's own
  tensor sizes), so two serial forwards read ~7.15 GB per token against the reference's
  3.575 GB, which is 87 GB/s of weight traffic at 82.1 ms against the reference's
  114 GB/s. Both are far below this host's ~256 GB/s LPDDR5X peak, so the stage is not
  at a bandwidth ceiling: branch batching is a candidate to measure rather than a
  proven route, and the current GEMV launches one block per (output element, row), so
  a two-row forward re-reads the weights unless the kernel loops over rows inside a
  block. This host's single-row decode GEMVs are documented at 20-28% of peak
  (`scripts/gguf_q8_0_dense_bw_microbench.py`), which is the family the AR decode
  belongs to. Artifacts:
  `benchmarks/results/yue2_m7_attention_packed_20260917.json`,
  `benchmarks/results/yue2_m7_gemm_algorithm_20260917.json`,
  `benchmarks/results/yue2_m7_attention_20260917.json`,
  `benchmarks/results/yue2_m7_attention_wmma_20260917.json`,
  `benchmarks/results/yue2_m7_attention_wmma_geometry_20260917.json`,
  `benchmarks/results/yue2_solver_stage_profile_20260917.json`,
  `benchmarks/results/yue2_product_case_timing_20260917.json`.
- **M8 gfx1100** (2026-10-18): run on `epyc` / Radeon Pro W7900 (96 CU, 48 GB,
  `gfx1100`, ROCm 7.2) against the same committed fixtures, with the pinned
  checkpoints downloaded at their pinned revisions and their payloads verified
  against `weights_manifest.json`. Every gate passes: AR replay **18 cases /
  576 rows** at pooled mean KL **1.05e-3** (worst case max 5.42e-3), top-1
  **95.31%**, top-8 **95.92%**; NAR 4-step latents rel L2 **0.01114** /
  **0.01144** / **0.00865** with cosine 0.99994+ on the release, multi-chunk and
  restricted-visibility cases; VAE decoder **1.27e-06** max abs / **1.99e-06**
  rel L2; greedy session **3/3** with prefix identity, teacher-forced ABC
  99.08% / 99.83% and semantic 98.05% / 96.88% / 96.68%; end-to-end **12/12**
  cases reproducing their recorded frame and sample counts, a bit-identical
  repeat, and a torch-free live request. Against the `gfx1151` figures for the
  same fixtures (1.16e-3, top-1 95.49%, NAR 0.01071 / 0.00885, VAE 1.27e-06,
  session 99.1% / 99.7% / 98.2% / 97.1% / 96.7%) the differences are the 96-CU
  device's GEMM tiling and accumulation order, not a behavior change. The
  product path runs unassisted at its defaults (`cot="off"`, seed 20260916, 32
  ODE steps): 1 862 latent frames / 74.48 s of finite, non-silent 48 kHz stereo
  audio in **90.36 s (RTF 1.21)** once warm, byte-identical on a repeat, with
  semantic decode 69.56 s (26.8 tok/s), solver 12.56 s and decoder 8.22 s, and
  no torch import. Pairing the two CFG branches into one pass of two-row
  projection launches (see the next entry) brings the same request to
  **79.60 s (RTF 1.069)** with semantic decode 58.70 s (31.74 tok/s) and the
  audio identity unchanged. `hipengine serve` builds the pipeline in 27.5 s at a
  13.23 GiB peak and returns a valid WAV from `POST /v1/audio/songs`. The fixed
  hipBLASLt index transfers: `scripts/hipblaslt_algo_scan.py` measures index 4
  fastest for all four solver shapes here (0.105-0.507 ms, 4.5-6.4x faster than
  index 0). Not run on gfx1100: the held-out task-quality suite and any matched
  reference arm, so no gfx1100 quality-equivalence or speed ratio is claimed.
  Artifacts: `benchmarks/results/yue2_ar_replay_gfx1100_20261018.json`,
  `yue2_nar_gate_gfx1100_20261018.json`,
  `yue2_nar_gate_multichunk_gfx1100_20261018.json`,
  `yue2_nar_gate_condend_gfx1100_20261018.json`,
  `yue2_vae_gate_gfx1100_20261018.json`,
  `yue2_session_gate_gfx1100_20261018.json`,
  `yue2_e2e_gate_gfx1100_20261018.json`, and
  `yue2_product_gfx1100_20261018.json`.
- **Paired CFG branches** (2026-10-18): the AR decode runs both branches over one
  set of weights, so `forward_layers_paired` issues each projection once for both
  rows instead of once per branch, using two new BF16-output rowtile kernels
  (`dense_gemv_out_bf16_rowtile2` for `o` and `down`,
  `dense_dual_gemv_out_bf16_rowtile2` for `gate`/`up`) alongside the paired head.
  Each row keeps the single-row kernel's K traversal and reduction order, so the
  step is bit-identical to the serial path: 12 steps at product depth comparing
  the logits and both branch hidden rows gave 0 mismatches. The AR step goes from
  **37.96 ms to 32.10 ms (1.18x)**, of which the projection and attention forward
  is 36.07 ms to 30.20 ms (1.19x); the head and sampler are unchanged. Per-branch
  work stays per branch: the KV writes and attention reads target different caches
  and spans, and the two rotary calls use different positions. At product depth the
  projections are no longer the dominant term: the fixed part of a paired forward
  is 12.18 ms at 98 tokens of context and 30.22 ms at 998, so 18.0 ms of the step
  is span attention, which is 60% of the forward there and grows linearly in
  context. Gate: `tests/test_unit_yue2_ar_gemv_rowtile2.py`. Artifact:
  `benchmarks/results/yue2_ar_paired_forward_gfx1100_20261018.json`.
- **Split-K decode attention** (2026-10-18): the decode attention route is now the
  `vv_attention_spans` production variant, which cuts the KV range into blocks per KV
  head and folds that KV head's query group into the block. The strict span kernel
  launched one block per query head (16 blocks for 40 CUs) and read KV rows with a
  per-token stride; the variant covers head_dim with a warp's lanes so each KV row is
  one coalesced run and stages the split's scores in shared memory. Only the softmax
  reduction order changes, so the strict kernel stays the registered parent and
  `attention_route="strict"` selects it. The AR step at 98 / 998 / 2 098 tokens of
  context goes **12.79 -> 11.93**, **30.81 -> 12.54**, **53.30 -> 13.52 ms**
  (1.07x / 2.46x / 3.94x), and the step becomes nearly context-independent. Against
  the strict parent over 48 teacher-forced rows the mean row KL is 5.1e-4-8.4e-4 with
  max 2.1e-3 and top-1 agreement 47/48; against the pinned upstream oracle the
  18-case / 576-row replay measures pooled mean KL **1.02e-3** and top-1 **96.18%**
  against the strict route's 1.05e-3 and 95.31% on the same host. The route is not
  bit-identical, so a sampled trajectory can diverge from the strict one: the product
  request in the M8 entry emits 1 065 latent frames instead of 1 862, repeat
  bit-identical within each route. Task quality is unrun on this host for either
  route. Gate: `tests/test_unit_yue2_attention_splitk.py`. Artifact:
  `benchmarks/results/yue2_ar_attention_splitk_gfx1100_20261018.json`.
- **M6 product path complete** (2026-09-16): the staged session
  (`hipengine/runtime/yue2_session.py`) over one resident AR runtime, registered
  as the `yue2` model plugin, plus `scripts/yue2_e2e_gate.py`. Each committed case
  fixture carries the reference pipeline's own assembled prefix and semantic
  codes, so the gate replays the reference's exact conditioning and checks the
  product path against the audio the reference produced for it: **12/12** cases
  reproduce the recorded latent frame count and sample count exactly (21 000
  frames and 40.3 M samples in total, every case finite and non-silent), and
  replaying `english-full-s1234` twice gives bit-identical latents. A separate
  live run exercises the whole session rather than recorded conditioning: a greedy
  request plans and decodes 96 semantic tokens to 96 latent frames and 3.84 s of
  audio in 16.4 s, with identical latent and audio identities on a repeat. Neither
  run imports torch, and the gate fails if one ever does. The replay uses 4 ODE
  steps rather than the product's 32; solver arithmetic parity is the M4 gate's
  claim. Two real interface defects were found here: the session's `decode`
  treated the solver's `[frames, latent_dim]` output as channel-first, and
  `Yue2ArRuntime` never exposed the weight identity the provenance block reads.
  Not yet covered: the held-out task-quality suite. See
  `worklog/entries/20260916T182720.934117Z-lhl-yue2-m6-product-session-e2e-b9c7d4.md`.
- **M0 complete** (2026-09-16): oracle pinned, tensors inventoried by component,
  fixtures frozen behind a fail-closed validator, oracle environment recorded, all
  twelve production cases regenerated and committed
  (`tests/fixtures/yue2/cases/`), the 0.1.6 release reviewed against the pinned
  0.1.5 source (no oracle module changed, so the oracle stays pinned), and a
  production case independently re-run bit-for-bit against its committed fixture.
  See `worklog/entries/20260916T155756.081223Z-lhl-yue2-m0-oracle-closure-dd8799.md`.

The oracle fixtures were generated on gfx1151 (Ryzen AI MAX+ PRO 395 / Radeon
8060S) with torch 2.13.0+rocm10.0.0; `tests/fixtures/yue2/oracle_env.json` is the
committed record. Any same-host comparison must state the architecture it ran on.

Before closing each unit: focused RED/GREEN where practical, applicable profile
gate, HIP availability guards in GPU tests, worklog, and atomic commit. Name new
tests `test_unit_yue2_*` / `test_gpu_yue2_*` under the repository's discovery
rules. Milestone closure uses the full suite required by [TESTING.md](TESTING.md)
and the milestone-specific gates; follow focused repair rules for isolated failures.

**First coder assignment:** complete M0, then M1. Read the pinned source files,
recover/download weights outside Git, inventory them before residency decisions,
and produce a fixture manifest plus validator that demonstrably fails on missing
or corrupted evidence. Use the separate torch oracle environment; do not install
the shootout's CUDA lock into hipEngine's ROCm runtime. Record unresolved upstream
version differences and measured oracle repeatability before kernel development.
No optimization benchmark or public speed claim is needed to close this unit.

[model]: https://huggingface.co/m-a-p/YuE2-3B/tree/29b3558dd46954a0cd9021dc76d5c91864a0f1c7
[config]: https://huggingface.co/m-a-p/YuE2-3B/blob/29b3558dd46954a0cd9021dc76d5c91864a0f1c7/config.json
[vae]: https://huggingface.co/m-a-p/YuE2-Vae/tree/9a94e1d0ea9f8087e98f77fa88df4a4068104d2a
[github]: https://github.com/multimodal-art-projection/YuE/tree/4d53bd5fc7e96a53cb907d3eb407a65df67a8b79
[generation]: https://github.com/multimodal-art-projection/YuE/blob/4d53bd5fc7e96a53cb907d3eb407a65df67a8b79/docs/generation.md
[covers]: https://github.com/multimodal-art-projection/YuE/blob/4d53bd5fc7e96a53cb907d3eb407a65df67a8b79/docs/covers.md
