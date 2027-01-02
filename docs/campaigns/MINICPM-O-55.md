---
status: current
owns: Proposed MiniCPM-o 5.5 implementation sequence, reference fixtures and desktop integration checks.
---
# MiniCPM-o 5.5 implementation plan

Start two independent experiments on gfx1151: replay a conversation through
OpenBMB's local server and run the same language weights through hipEngine.
The first establishes whether the desktop idea works; the second tells us how
much inference code we need to write. Neither proves native duplex support.
This is a proposal, not a support or performance report.

## First change: reproducible inputs and a compatibility report

- Pin [llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni) and the
  [GGUF bundle](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf/tree/10d718abc4539883118d92889be08c662f84c3de).
  Start with `MiniCPM-o-5_5-Q4_K_M.gguf` (21,166,323,776 bytes), not its
  `LCO-` sibling. Inventory `vision/`, `audio/`, `tts/` and `token2wav-gguf/`;
  record the files the server actually loads, checksums, voice assets, build
  flags and devices. File size excludes runtime buffers and auxiliary models.
- Add a CPU-only inspection test using synthetic metadata, then inspect the real
  file with `hipengine/loading/qwen35_gguf.py:qwen35_gguf_config_from_metadata`.
  Compare tensor names, shapes, quant types, tokenizer, control IDs, template,
  rotary parameters and optional prediction layers. Report the first unsupported
  operation or layout, not just whether the file opens. Keep weights outside git.
- The [config](https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/main/config.json)
  identifies `qwen3_5_moe_text`, 40 layers, hidden width 2048, 8 of 256 experts,
  vocabulary 248168 and canvas positions. The [repository metadata](https://huggingface.co/api/models/openbmb/MiniCPM-o-5_5-gguf)
  reports `qwen35moe`. These are clues for reuse, not per-file verification or
  admission rules. Include an ordinary Qwen regression case and a malformed bundle.

## Reference experiment: local server, no desktop permissions

Build Vulkan/RADV first and HIP separately; use CPU to isolate failures. Verify
build targets, launch flags and sidecar discovery at the pinned revision. Bind
only to loopback. Use the [function-calling client](https://github.com/OpenBMB/llama.cpp-omni/blob/main/tools/omni/test/test_fc_ws.py)
as the protocol specification, not the abbreviated init JSON. Supply a testset
or create synthetic sessions; the client expects recorded inputs for replay.

Replay 16 kHz mono audio in `audio` mode, then audio plus a synthetic terminal
frame in `omni` mode over `/backend`. Test missing video and unexpected video
as errors. On capture revocation, stop sending frames immediately and close the
omni session; start audio-only separately with consent. Never reuse a stale frame.
Check input IDs, increasing unit indices, audible output and sample rate, a mock
tool call with a matching result, unknown IDs, delayed events and clean close.
Record component placement, unsupported operations and any CPU fallback. A health
check or successful text decode does not count as a replay.

### Find the bottleneck before replacing a component

Run matched cases for text → text, audio → text, image → text, text → speech,
audio → speech, audio plus video → speech and duplex with tools. Use a component
harness if the server lacks a mode; label it separately from server results.
Record unsupported cases rather than silently substituting another workload.

For each unit, trace encoding, projected prefill, language decode, speech-token
production, Token2Wav, transfers and queue waits on a common timeline. Count
actual language steps separately from speech tokens and configured step limits.
Report listening, speaking and tool-heavy intervals separately. Overlapping
stages do not add up to wall time. Use the trace to identify what delays the
next decision or audible sample, not Qwen text throughput to predict duplex speed.

## hipEngine milestones and optional hybrid experiment

Follow [Qwen runtime ownership](../reference/QWEN-GGUF-RUNTIME.md) and the
[plugin boundaries](../ARCHITECTURE.md). Keep preprocessing and token semantics
in a model adapter, execution in registered primitives and state in the session.
No Torch dependency, filename routing or silent change of modality.

1. **Text.** Exercise `hipengine.LLM.generate()` on fixed token IDs, then rendered
   English and Japanese prompts. Compare tokenizer round trips, stops, prefill
   logits and multi-step decode against the same GGUF reference. Record actual
   variants and fallback reasons. Fix general loader gaps at their owner. Use
   [model evaluations](../reference/MODEL-EVALS.md) for quality, not token identity.
2. **Projected inputs.** Capture reference embedding rows and canvas positions
   before porting encoders. Feed mixed text and projected rows into the resident
   runner. Keep rotary coordinates separate from `KVLiveSpans` cache positions.
   Compare one-shot and split prefill followed by text decode, including recurrent
   state. Reject mismatched lengths before committing state.

### Decision after projected-input replay

If the reference meets the desktop targets below, keep it for the prototype.
If language execution limits responsiveness, test a backbone swap before porting
other networks. If an encoder or speech stage dominates, investigate that stage
first. Keep text compatibility work independent of the desktop decision.

For the swap, retain OpenBMB's encoders, scheduler, speech pipeline and tool
protocol in an external harness. First prove it can bypass the original language
model. Pass projected rows and positions into hipEngine and return logits and
only the token-aligned hidden rows required by speech synthesis. Verify the
layer, normalization, dtype, layout, buffer lifetime and cancellation boundary
against captured reference data. Keep sampling and control decisions with one
scheduler and attention and recurrent state with one resident session. A chat
endpoint alone cannot carry this exchange.

Start with explicit copies. Measure transfer and synchronization costs even on
shared memory. Compare identical paced replays against the unmodified server,
including interruption, tool correctness, speech quality and queue growth. Keep
the hybrid only if it improves the limiting end-to-end metric without regressions.
If the interface requires duplicating the scheduler or the copies erase the gain,
retain offline fixtures and stop work on the live bridge.

### Native components, ordered by measured impact

- **Perception.** Port MiniCPM-V 4.7 slicing, projection and position mapping,
   then the MiniCPM Whisper encoder, pooling and streaming carry. Compare each
   boundary with reference tensors and test terminal error identification,
   speech-only questions and synchronized speech plus image. Test silence,
   partial final chunks, changed frames and reset between sessions.
- **Speech.** Trace the exact language hidden states and token alignment consumed
   by TTS. Replay captured inputs through speech-token generation and Token2Wav
   separately before connecting live decode. Verify voice initialization, chunk
   continuity, intelligibility, final flush and cancellation without stale audio.
- **Duplex serving.** Expose a session transport through `hipengine serve` and
   replay the reference cases against it. The session owns attention cache,
   recurrent state, encoder carry, speech queues and pending call IDs. Bound
   queues and surface overload. Test concurrent clients, late results, disconnect
   during generation and context rollover against fresh replay. Never evict only
   attention rows while retaining incompatible recurrent state. Reset explicitly
   if safe continuation is impossible.

The [SGLang-Omni cookbook](https://sgl-project.github.io/sglang-omni/cookbook/minicpm_o_5_5.html)
disables radix caching because its cache cannot restore linear-attention state.
This is not evidence of a hipEngine limitation. Test restoration by branching
from a shared prefix, cancelling one branch and comparing the other's continuation
with fresh replay. Include a failure between attention and recurrent-state restore;
discard partial state. The same cookbook limits the published VL-only DSpark
draft to simplex chat. Exclude it from duplex comparisons.

## Desktop prototype outside hipEngine

Once reference replay works, a replaceable Rust client can use either server.
Borrow interruption semantics from [CPM DIVE](https://github.com/yangzhanyu1994/CPM-DIVE),
not its macOS shell. Probe installed [Niri](https://github.com/niri-wm/niri/releases/tag/v26.12)
capabilities. Start with hotkey activation, PipeWire echo cancellation, local
speech detection and one authorized read-only window. Prefer selected terminal
text when available. Keep raw media out of logs. Treat screen text as data,
never permission to execute a tool.

Demo: explain the visible error, interrupt playback locally, then explicitly
approve a read-only Jouzu investigation. Send only approved context. Map call IDs
to durable task IDs, deduplicate retries and inject completion once while a second
conversation continues. Distinguish stopping speech, pausing writes and cancelling
a task. Test with a mock before granting real project access.

Defer desktop writes until a trusted physical-activity signal distinguishes
synthetic events. Window focus alone is insufficient. On takeover invalidate the
action generation, cancel queued writes, release held controls and stay paused
across reconnect. Recheck generation, target, freshness and permissions at dispatch;
block sensitive fields and require confirmation for destructive actions.

## Decision criteria

Proposed targets, not measurements: pace one-second units for 30 minutes. Measure
unit-ready to model decision (mean under 800 ms, p95 under 1 s), queue growth,
drops, underruns, peak UMA use and power. Separately measure speech end to first
audible response (under 1.5 s), local speech detection to silence (under 100 ms)
and physical activity to write inhibition (under 50 ms). Report tails, failures
and sample counts by audio-only, vision, speaking and concurrent task load.

Compare Japanese corrections, acknowledgements versus interruptions, mixed English
identifiers and tool arguments against the existing voice stack. Try Q8_0 on the
same cases if quality is weak. If the reference misses real time, isolate the
slow component before prioritizing native work. If native speech quality remains
poor, keep the desktop client and compare modular recognition, Shisa and synthesis.
Defer expert streaming, speculative decoding and always-on operation until the
resident baseline identifies a need.
