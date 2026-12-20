# hipEngine

hipEngine is a ROCm-native local inference engine built primarily for AMD
Radeon GPUs. It pairs a small Python host with custom HIP kernels for torch-free
model loading, generation, and OpenAI-compatible serving on supported hardware.

**Current release: v0.10.0.** Run Mistral 5 Nano (NemoChonk) with images and tools on Strix Halo,
use Muse Glimmer 1.5, and process long prompts faster on selected Qwen and Gemma models.
See the [release notes](CHANGELOG.md#v0100---2026-12-20) for scope and limitations.

## Why use hipEngine?

- **Native AMD support.** HIP-first kernels are written from scratch and tuned specifically for
  RDNA 3 (gfx1100) and Strix Halo RDNA 3.5 (gfx1151) instead of being CUDA ports.
- **No PyTorch runtime required.** There is no PyTorch dependency, which keeps
  hipEngine lightweight.
- **Optimized for agents and concurrent requests.** hipEngine is tuned for both
  single-request latency and multiple concurrent requests, with continuous
  batching, prefix caching, and a shared KV pool.
- **Drop-in support for existing clients.** The included OpenAI-compatible server
  supports completion, chat, token-level SSE, logprobs, tools, structured-output
  validation, Qwen thinking controls, logprob-biased effort control, and
  request diagnostics. There is also a simple built-in `chat` interface.
- **Correct output first, then speed.** hipEngine checks optimized kernels
  against reference results and tests model quality when arithmetic changes.
  We keep [unfused kernels](docs/KERNELS.md) as fallbacks and publish
  [experiment results](benchmarks/EXPERIMENTS.md) and [full worklogs](worklog/entries/)
  for our optimizations.

## Supported models

These tables show representative weight formats. See the [model support reference](docs/MODELS.md)
for exact checkpoints, additional quantizations and GPU-specific feature limits.

### Language models

| Model | Weight formats | Hardware |
| --- | --- | --- |
| [Dense Llama](docs/MODELS.md#dense-llama-checkpoints) | BF16 safetensors | `gfx1100`, `gfx1151` (untested) |
| [Gemma 4 26B-A4B](docs/model-cards/MODEL-GEMMA4.md) | GGUF `UD-Q4_K_XL` | `gfx1100`, `gfx1151` |
| [Hy4 Flash](docs/API.md#hy4-flash-text-inference) (requires SSD) | GGUF `Q4_K_M` | `gfx1151` |
| [Inkling 2 Mini](docs/model-cards/MODEL-INKLING2-MINI.md) | GGUF `UD-Q4_K_M` with NVFP4 experts | `gfx1100`, `gfx1151` |
| [Laguna S 2.1](docs/campaigns/LAGUNA.md) | GGUF `Q4_K_M` | `gfx1151` |
| [Maple-Preview 20B-A1B](docs/campaigns/MAPLE.md) | 2-bit MLX | `gfx1100`, `gfx1151`, `sm_120a` |
| [Mistral 5 Nano 95B-A7B](docs/model-cards/MODEL-NEMOCHONK.md) | BF16 + MXFP4 safetensors | `gfx1151` |
| [Muse Glimmer 1.5 30B](docs/API.md#muse-glimmer-15) | GGUF `UD-Q4_K_XL` | `gfx1100`, `gfx1151` |
| [Muse Glimmer 30B](docs/API.md#muse-glimmer-prefix-reuse) | GGUF `Q4_K_M` | `gfx1151` |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | `gfx1100`, `gfx1151` |
| Qwen3.5 0.8B | GGUF `Q4_K_M`, `Q8_0` | `gfx1100`, `gfx1151` |
| Qwen3.6 / 3.8 27B | GGUF `Q4_K_M` | `gfx1100`, `gfx1151` |
| Qwen3.6 35B-A3B | GGUF `Q4_K_M`, `UD-Q4_K_M`; ParoQuant W4 | `gfx1100`, `gfx1151` |
| Qwen3.8 Flash-Next 125B-A6B | GGUF `UD-Q4_K_XL` | `gfx1151` |
| [Qwen4 35B-A3B](docs/model-cards/MODEL-QWEN4-35B-A3B.md) | GGUF `UD-Q4_K_XL` | `gfx1100`, `gfx1151` |

For images, [Gemma 4](docs/reference/GEMMA4-VISION.md) and Muse Glimmer need separate
vision files. [NemoChonk](docs/API.md#nemochonk-on-strix-halo) includes vision weights.
[Flash-Next](docs/API.md#qwen4exp-bounded-multimodal-chat) also accepts short videos.

### Other models

| Model | Task | Weight formats | Hardware |
| --- | --- | --- | --- |
| [EVIE 4.5B / 8B](docs/model-cards/MODEL-EVIE.md) | Document retrieval | FP32, FP16 safetensors | `gfx1151` |
| [Surya OCR 2](docs/model-cards/MODEL-SURYA.md) | Page OCR | BF16 safetensors | `gfx1100`, `gfx1151` |
| [TimesFM 2.5 200M](docs/model-cards/MODEL-TIMESFM.md) | Forecasting | FP32 safetensors | `gfx1151` |
| [TimesFM 3.0 500M](docs/model-cards/MODEL-TIMESFM3.md) | Forecasting | FP16, FP32 safetensors | `gfx1151` |
| [VibeVoice ASR](docs/model-cards/MODEL-VIBEVOICE-ASR.md) | Transcription (early support) | BF16 safetensors, GGUF `Q4_K_M` | `gfx1151` |
| [VibeVoice TTS](docs/model-cards/MODEL-VIBEVOICE-TTS.md) | Speech synthesis (experimental) | BF16 safetensors | `gfx1151` |
| [YuE2](docs/model-cards/MODEL-YUE2.md) | Music generation (early support) | BF16 safetensors | `gfx1100`, `gfx1151` |

### Hardware key

- `gfx1100`: AMD Radeon Pro W7900 and RX 7900 XTX.
- `gfx1151`: AMD Strix Halo (Radeon 8060S).
- `sm_120a`: NVIDIA Blackwell, Maple only. Use the Python API with `backend="cuda_sm120a"`.

### Choosing a checkpoint

For a dense model on either AMD backend, start with Qwen3.8-27B GGUF `Q4_K_M`.

An independent [survey of Qwen3.8-27B implementations on Strix Halo](docs/campaigns/QWEN38-STRIX-HALO-EXTERNAL-SURVEY.md)
compares hipEngine against other engines on a single [Framework Desktop](https://frame.work/desktop) host.

hipEngine includes [DMS](https://arxiv.org/abs/2506.05345) support and training
code, with a published [DMS checkpoint for Qwen3.8-27B Q4_K_M](https://huggingface.co/shisa-ai/Qwen3.8-27B-Q4_K_M-DMS-W8192).
The [DMS analysis](docs/reference/DMS-ANALYSIS.md) has the quality results;
measured capacity is in
[Long context on a 24 GB GPU](#long-context-on-a-24-gb-gpu) below.

Use a GPU for inference. The CPU reference implementations cover selected
models for correctness testing.

Choose the [ParoQuant W4 checkpoint](https://huggingface.co/shisa-ai/Qwen3.6-35B-A3B-PARO-packed)
for the optimized Qwen3.6 35B-A3B path, or [GGUF](docs/reference/GGUF.md) for the
broader model and quantization ecosystem. See the
[quantization comparison](benchmarks/quant/README.md) for quality and speed
trade-offs, including ROCmFP4/ROCmFPX.

## Performance highlights

<!-- BEGIN TOPLINE:README_HIGHLIGHTS -->
Tokens/s on each named host: **prompt processing** is input, **text generation**
is output. **MTP** is speculative decoding. Dashes are unmeasured; **Max
context** is a capacity limit, not a full-length prefill.

### Radeon Pro W7900 — 48 GB (`gfx1100`)

Except for Laguna and Gemma MTP, these runs use 512 input tokens and 128
decode steps.

| Model | Quant | Prompt processing | Text generation | With MTP |
| --- | --- | ---: | ---: | ---: |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | **4027.4** | **55.4** | **120.2** |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | **1500.5** | **53.2** | 46.0 (DSpark) |
| Laguna S 2.1 | GGUF `UD-Q2_K_XL` | **440.9** | — | — |
| Maple-Preview | 2-bit MLX | **1307.7** | **56.2** | — |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | **1157.9** | **35.5** | — |
| Muse Glimmer 1.5 30B | Native INT4 | **964.6** | **25.7** | — |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | **1128.4** | **88.4** | 103.8 |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | **1140.3** | **88.7** | — |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | **1990.2** | **90.5** | — |
| Qwen3.6-35B-A3B | ParoQuant W4 (per-segment attention) | **2461.7** | **100.5** | 115.2 |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | **545.5** | **29.3** | 49.9 |
| Qwen3.8-27B Dense | GGUF `UD-Q4_K_M` | **660.0** | **27.4** | 47.1 |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | **2859.3** | **97.1** | 122.1 |

### Strix Halo / Radeon 8060S — 120 GB (`gfx1151`)

Except for Hy4, Laguna and Maple, these runs use 512 input tokens and 128
decode steps. The MTP column uses separate workloads. Compare decoding modes
using matched runs in the benchmark report, not adjacent columns.

| Model | Quant | Prompt processing | Text generation | With MTP |
| --- | --- | ---: | ---: | ---: |
| Gemma 4 26B-A4B | GGUF `UD-Q4_K_XL` | **1884.1** | **43.0** | **68.7** |
| Hy4 Flash (8K) | GGUF `Q4_K_M` | 233.64 | 15.26 | — |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` | — | — | 34.8 (DSpark) |
| Laguna S 2.1 | GGUF `Q4_K_M` | **654.2** | **23.2** | — |
| Maple-Preview | 2-bit | **754.5** | **153.2** | — |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` | **613.5** | **13.9** | 36.7 (DFlash2) |
| NemoChonk Nano 95B-A7B | W8 + MXFP4 | **897.2** | **27.8** | 32.9 |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | **1990.6** | **68.6** | 61.6 |
| Qwen3.6-35B-A3B | GGUF `Q4_K_M` | **2031.7** | **68.5** | — |
| Qwen3.6-35B-A3B | GGUF `UD-Q4_K_M` | **1818.6** | **60.8** | 68.3 |
| Qwen3.6-35B-A3B | ParoQuant W4 | **1675.7** | **68.8** | **70.7** |
| Qwen3.8 Flash-Next | GGUF `UD-Q4_K_XL` | **1016.4** | **18.9** | **37.5** |
| Qwen3.8-27B Dense | GGUF `Q4_K_M` | **578.5** | **12.2** | **27.0** |
| Qwen4-35B-A3B | GGUF `UD-Q4_K_XL` | **2043.4** | **55.4** | 57.4 |

### NVIDIA RTX PRO 6000 Blackwell — 96 GB (`sm_120a`)

| Model | Quant | Prompt processing | Text generation | With MTP | Max context |
| --- | --- | ---: | ---: | ---: | ---: |
| Maple-Preview | 2-bit | **1917.5** | **402.4** | — | — |

### Long context on a 24 GB GPU

Using a source checkout: [Qwen3.8-27B `Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/65ca473/Qwen3.8-27B-Q4_K_M.gguf)
on RX 7900 XTX, with `--max-active-requests 1`. Add the
[DMS checkpoint](https://huggingface.co/shisa-ai/Qwen3.8-27B-Q4_K_M-DMS-W8192)
for long context. Omit `--max-context-tokens` to let the server calculate the
context from available GPU memory.

| KV configuration | Auto context, MTP on | Auto context, MTP off |
| --- | ---: | ---: |
| BF16 KV | 61,440 | 83,456 |
| INT8 KV | 71,680 | 98,304 |
| DMS INT8 | 262,144 | 262,144 |

### Prefix caching

Multi-turn conversations resend the whole transcript, so hipEngine reuses the
KV pages and hybrid state of any 256-token-aligned prefix a later request
repeats. Radix is the default for both the direct engine and HTTP serving
(`--prefix-cache off` to disable). Qwen3.6-35B-A3B `UD-Q4_K_M` on Strix Halo:

| Lane | Cache off | Cache on | Wall time |
| --- | ---: | ---: | ---: |
| Coding, transcript resent | 10.09 tok/s | **16.49** tok/s | **-38.8%** |
| Coding, transcript rebuilt | 10.13 tok/s | **12.67** tok/s | **-20.0%** |
| Chat (ShareGPT) | 29.50 tok/s | 29.15 tok/s | +1.2% |
| All lanes | 16.93 tok/s | **20.81** tok/s | **-18.6%** |

### Serving several requests at once

Aggregate tokens/s across all active requests, Qwen3.8-27B `Q4_K_M` on the W7900:

| Requests | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hipEngine | **23.6** | **39.1** | **53.1** | **63.9** | **72.8** | **79.5** | **83.2** | **85.9** |
| llama.cpp HIP | 21.0 | 34.4 | 30.6 | 27.7 | 36.7 | 46.4 | 52.1 | 58.4 |
| hipEngine advantage | +12% | +14% | +74% | +130% | +99% | +71% | +60% | **+47%** |
<!-- END TOPLINE:README_HIGHLIGHTS -->

The summary above is synchronized from the [benchmark report](benchmarks/README.md),
which has the full commands, software versions, model hashes, memory use, and
correctness checks.

### Coding-Agent Session Replay

Replaying a recorded coding session shows the benefit of avoiding repeated
prompt processing. Qwen3.6-35B-A3B `UD_Q4_K_M` on Strix Halo (`gfx1151`):

| Prefix cache | End-to-end output | Average turn | Cache hits |
| --- | ---: | ---: | ---: |
| Off | 7.05 tok/s | 18.2 s | 0/32 |
| Radix, default retention | 12.61 tok/s | 10.2 s | 19/32 |
| Radix, 16 retained snapshots | **19.69 tok/s** | **6.5 s** | **30/32** |

**2.79x end-to-end throughput**, with 91% of prompt tokens reused rather than
recomputed. The 16-snapshot setting uses more memory and is opt-in.
[Results and retention guidance](benchmarks/README.md#current-default-notes).

## Limits

- hipEngine uses one GPU per process; multi-GPU inference is not implemented.
- Speculative decoding depends on the model and cache format. Compact DMS
  supports one request at a time. Check [MTP serving](docs/MTP-SERVING.md)
  before enabling it for a batch.
- Concurrent long-context requests on a 24 GB card are untested; keep the
  context limit conservative there.

## Hardware detection

`backend="auto"` recognizes `gfx1100` and `gfx1151`. These cover the tested
Radeon Pro W7900 and Ryzen AI MAX+ 395 / Radeon 8060S systems.
Other AMD architecture numbers are not automatically treated as compatible.

You can force a nearby backend, but do so only after checking output quality and
performance.

## Installation

### Requirements

| Platform | Requirements |
| --- | --- |
| AMD | Linux x86-64, Python 3.11+ and ROCm with `hipcc` and `libamdhip64.so` |
| NVIDIA Blackwell | Linux x86-64, Python 3.11+ and the CUDA toolkit with `nvcc`; Maple only |
| Published wheel | glibc 2.39 or newer, such as Ubuntu 24.04 |

ROCm 7.x or newer is recommended. See the [TheRock setup guide](docs/reference/THEROCK.md)
for ROCm 7.13 and gfx1151 ROCm 10 setup and JIT validation. The first model load
compiles and caches kernels, so it takes longer than later starts.

Install from PyPI:

```bash
pip install hipengine huggingface_hub
```

Or install a source checkout:

```bash
git clone https://github.com/shisa-ai/hipEngine.git
cd hipEngine
git lfs install
git lfs pull
pip install -e .
```

Confirm that the command is available:

```bash
hipengine --help
hipengine serve --help
```

## Start a local server

hipEngine does not download model weights during startup. Download a supported
model first, or use a GGUF file that is already on disk.

For the ParoQuant Qwen checkpoint:

```bash
hf download shisa-ai/Qwen3.6-35B-A3B-PARO-packed

hipengine serve \
  --model shisa-ai/Qwen3.6-35B-A3B-PARO-packed \
  --served-model-name qwen-paro
```

For GGUF, pass the path to the model file:

```bash
hipengine serve \
  --model /path/to/Qwen3.6-35B-A3B-Q4_K_M.gguf \
  --served-model-name qwen
```

The server listens on `http://127.0.0.1:8000` by default. Test it with:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen",
    "messages": [{"role": "user", "content": "Why is the sky blue?"}],
    "max_tokens": 128
  }'
```

Point any client that accepts a custom OpenAI base URL at
`http://127.0.0.1:8000/v1`. See the [server guide](docs/API.md) for API keys,
streaming, tools, structured output, and model capability checks.

## Chat in your terminal

With the server running, open another terminal:

```bash
pip install 'hipengine[chat]'
hipengine chat
```

The client connects to `http://127.0.0.1:8000` and discovers the served model.
No model path is needed, and it does not start another server. For a different
address, use `hipengine chat --server http://127.0.0.1:8001`.

Replies stream as Markdown, with optional reasoning display and per-turn stats
(prompt prefill rate, decode rate, and tokens served from the prefix cache).
Use `/status` for server limits, `/usage` for conversation token counts,
`/bench` for a quick prefill, decode, and prefix-cache measurement of the
running server (with and without speculative MTP), `/think off` to disable
reasoning, `/retry` to regenerate, and `/clear` to start over. `/help` lists all
commands; `/quit`, Ctrl-C, or Ctrl-D exits.
Use `hipengine chat --plain` for plain-text output.

## Use the Python API

```python
from hipengine import LLM, SamplingParams

llm = LLM("shisa-ai/Qwen3.6-35B-A3B-PARO-packed")
outputs = llm.generate(
    ["Hello, hipEngine."],
    SamplingParams(max_tokens=64, temperature=0.0),
)
print(outputs[0])
llm.close()
```

`LLM(...)` detects a supported AMD GPU and chooses the model format
automatically. You can also pass a local GGUF or Maple path. Advanced users can
override the choice with `backend=` and `quant=`. Pass
`execution_profile="strict"` for results that match the reference kernels
exactly, or `"batch_invariant"` for output that does not change with other
concurrent requests. The default is `"production"`, the fastest kernels that
pass hipEngine's correctness checks. If a model has no kernels for the requested
profile, loading fails instead of falling back.

## Documentation

### User guides

| Guide | Contents |
| --- | --- |
| [Server API](docs/API.md) | OpenAI-compatible endpoints, clients, authentication, and limits |
| [Model support](docs/MODELS.md) | Exact model families, formats, checkpoints, and hardware |
| [GGUF models](docs/reference/GGUF.md) | Model files, quantization and optional sidecars |
| [Laguna S 2.1](docs/campaigns/LAGUNA.md) | Hardware, memory, context, and serving limits |
| [Maple-Preview](docs/campaigns/MAPLE.md) | AMD and NVIDIA support, memory use, and current limits |
| [Environment settings](docs/ENVS.md) | Runtime settings and overrides |
| [Changelog](CHANGELOG.md) | User-facing changes by release |

### Development and benchmark details

| Guide | Contents |
| --- | --- |
| [Architecture and roadmap](docs/PLAN.md) | Engine design and planned work |
| [Kernel catalog](docs/KERNELS.md) | Kernel implementations and source history |
| [DMS analysis](docs/reference/DMS-ANALYSIS.md) | DMS quality tests and long-context results |
| [Testing](docs/TESTING.md) | Correctness tests and release checks |
| [Benchmark methods](docs/BENCHMARK.md) | Rules used for performance claims |
| [Benchmark results](benchmarks/README.md) | Full result tables and evidence |
| [Contributor guide](AGENTS.md) | Repository workflow |

## Project lineage

hipEngine is an independent project that builds on ideas and software from
[ROCm](https://github.com/ROCm/rocm),
[HIP](https://github.com/ROCm/rocm-systems/tree/develop/projects/hip),
[Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm),
[ParoQuant](https://github.com/z-lab/paroquant),
[FastDMS](https://github.com/shisa-ai/FastDMS),
[llama.cpp](https://github.com/ggml-org/llama.cpp), and other open-source
projects. See the source and model guides for detailed attribution.

## Thanks

Special thanks to [Framework](https://frame.work/) and [AMD](https://www.amd.com/) for providing Strix Halo test hardware.

## License

hipEngine source code is licensed under **AGPL-3.0-or-later**. Model weights,
checkpoints, and external datasets remain under their own licenses.
