---
status: closed
owns: Research on lunatic-local v0.8.1 speech support and a proposed Strix Halo evaluation.
---
# lunatic-local voice support on AMD: what to test before a HIP port

**2026-12-30 · [LunaRoute v0.8.1](https://github.com/lunaroute/lunatic-local/releases/tag/v0.8.1) (`6604b56`) · Source review only.**

Test lunatic-local as a separate Vulkan speech server alongside hipEngine on
Strix Halo before porting Qwen3-TTS. The upstream Radeon 890M results suggest
that speech synthesis can keep up with playback in isolation. The deciding
question is whether it still does so while hipEngine generates text on the
same GPU, with acceptable Japanese pronunciation and turn latency.

## What the AMD measurements establish

LunaRoute reports the following on a Ryzen AI 9 HX 370 (Radeon 890M, Strix
Point). These are not measurements on our Radeon 8060S (Strix Halo).

| Workload and source | Upstream result | Limit |
| --- | --- | --- |
| [Qwen3-TTS 0.6B CustomVoice](https://github.com/lunaroute/lunatic-local/blob/v0.8.1/recipes/qwen3-tts-12hz/qwen3-tts-12hz-rdna35.md), Q8_0 | 210 ms to first audio, 2.10× real time | Warm cache, three runs of one English sentence, Ryan voice, four-frame chunks |
| Same synthesis recipe, FP16 | 313 ms to first audio, 1.42× real time | No listening comparison between precisions |
| [Nemotron 3.5 Transcribe 30B-A4B](https://github.com/lunaroute/lunatic-local/blob/v0.8.1/docs/SPEECH.md) | 9.6× real time pooled over 28 FLEURS clips | Throughput does not measure live transcript delay |
| [Nemotron 3 Diarization](https://github.com/lunaroute/lunatic-local/blob/v0.8.1/recipes/nemotron-3-diarization/nemotron-3-diarization-rdna35.md) | 120 s in 169.6 ms, warm | Speaker activity only, no transcription |

Our [VibeVoice TTS](../model-cards/MODEL-VIBEVOICE-TTS.md) measurements use a
different model, request and GPU. They cannot rank HIP against Vulkan. Keep
[VibeVoice ASR](../model-cards/MODEL-VIBEVOICE-ASR.md) as a separate option for
long-context structured transcripts.

## Where streaming starts and stops

- **Speech input.** The [speech guide](https://github.com/lunaroute/lunatic-local/blob/v0.8.1/docs/SPEECH.md)
  covers Silero voice activity detection, Cohere Transcribe, Whisper and
  Nemotron. Start with utterance uploads to `/v1/audio/transcriptions`.
  The embedded Rust [streaming recognizer](https://github.com/lunaroute/lunatic-local/blob/v0.8.1/crates/lunatic-asr/src/stream.rs)
  re-decodes a rolling window (20 s by default) every second and commits a
  prefix after two agreeing hypotheses. Measure tentative and committed text
  separately. This library interface is not a bidirectional HTTP session.
- **Speaker labels.** Nemotron diarization processes whole recordings with up
  to eight speakers. Pair it with Cohere or Nemotron ASR, not Whisper.
  [Voice ID](https://github.com/lunaroute/lunatic-local/blob/v0.8.1/recipes/voice-id/README.md)
  matches 192-dimensional SpeechBrain embeddings against caller-supplied
  candidates. The application owns enrollment and storage. Keep this work off
  the live response path unless the response depends on speaker identity.
- **Speech output.** [POST `/v1/audio/speech`](https://github.com/lunaroute/lunatic-local/blob/v0.8.1/crates/cli/src/tts_http.rs)
  accepts text up front. With `stream: true` and `response_format: "pcm"`,
  Qwen3-TTS returns 24 kHz audio in chunks. The application must split incoming
  LLM text into speakable phrases and stop playback on interruption. Caramel-2's
  headline latency is a Metal result, not an AMD baseline.

## What a HIP implementation could reuse

The [Vulkan engine](https://github.com/lunaroute/lunatic-local/blob/v0.8.1/crates/model/src/qwen3_tts_vk.rs)
records all 15 Code Predictor steps in one command buffer per audio frame,
including sampling and embedding accumulation. The AMD recipe reports about
20.6 ms per frame for that stage versus 7.5 ms for Talker decode and 25 ms
**per four-frame chunk** for the vocoder. Profile those stages separately on
Strix Halo before choosing between HIP graph replay and convolution work.
Check the [model implementation](https://github.com/lunaroute/lunatic-local/tree/v0.8.1/crates/model/src/qwen3_tts)
for speaker/language prefix reuse and causal audio history across chunks.

## Proposed ZBook experiment

1. Run `lunatic-local probe --type tts` and `lunatic-local probe --type asr --json`.
   Record the driver, selected backend, model revisions and quantization.
   Reproduce the linked 0.6B recipe first, separating cold startup from warm runs.
2. Repeat the same requests during hipEngine text generation. Record time to
   first audio, playback underruns, memory use and LLM tokens/s against each
   service running alone. Measure end of speech to first audible response
   separately to include transcription, phrase buffering and playback.
3. Compare 0.6B and 1.7B on Japanese and mixed Japanese/English turns. Score
   transcript character errors and listen for names, dates, technical terms,
   phrase-boundary pauses and dropped endings. Test interruption mid-phrase.
4. Keep the external server if playback and quality hold under load. Consider
   a native port if profiling identifies a cost HIP could remove. If the model
   mispronounces the same prompts in isolation, evaluate another checkpoint
   before changing runtimes.
