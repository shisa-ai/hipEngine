---
status: current
owns: Model families, formats, hardware coverage, optional sidecars and limits for each public interface.
---
# hipEngine model support

Start with a local checkpoint, then choose the feature you need. Text, image
input, speculative decoding and concurrent serving can have different hardware
or file requirements even for the same model. The tables distinguish hardware
runs from registered implementations. A dash means no coverage listed.

**It is a coverage record, not an admission list.** hipEngine loads any model
its kernels support and runs any feature they can execute. A model, revision,
or quantization missing from this page is not blocked — it loads if its
architecture, geometry, and quantization fit a registered kernel, and fails
with a named capability error if they do not. What absence from this page means
is that we have not measured it, so we publish no performance or quality
numbers for it.

`backend="auto"` detects AMD `gfx1100` (including W7900 and RX 7900 XTX) and
`gfx1151` (Radeon 8060S). To select one explicitly, use `hip_gfx1100` or
`hip_gfx1151`. CPU references, including Inkling's original checkpoint, are
for correctness checks. They are not a general fallback for a missing GPU.

**Choosing files.** Point `LLM` or `hipengine serve --model` at the local GGUF
or the first shard, keeping sibling shards together. For safetensors, use the
checkpoint directory with its configuration and tokenizer. The server does
not download missing files. See [GGUF loading](reference/GGUF.md) and the
[server API](API.md) for setup.

## Language models

| Model family | Tested models and formats | `gfx1100` | `gfx1151` | `sm_120a` | Guide |
| --- | --- | :---: | :---: | :---: | --- |
| Qwen3.x Dense | 0.8B: GGUF `Q4_K_M`, `Q8_0`, `Q4_1`, `UD-Q4_K_XL`<br>27B (Qwen3.6 / Qwen3.8): GGUF [`Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/65ca473/Qwen3.8-27B-Q4_K_M.gguf); Qwen3.8-27B `Q4_K_S` on `gfx1151` | Yes | Yes | — | [GGUF](reference/GGUF.md) |
| Qwen3.8 Dense, dynamic GGUF | 27B: `UD-Q4_K_M`, `UD-Q4_K_S` | RX 7900 XTX tested; W7900 refresh pending | Not covered by the integration packet | — | [Dynamic-GGUF integration](campaigns/UD-MAIN-INTEGRATION.md) |
| Qwen3.6 MoE | 35B-A3B: GGUF `Q4_K_M`, `Q4_K_S`, `UD-Q3_K_M`, `UD-Q4_K_M`<br>For MTP, choose [Unsloth’s `-MTP-GGUF` repository](reference/GGUF.md#qwen36-35b-a3b-with-mtp). The ordinary file has the same name.<br>35B-A3B: [ParoQuant W4](https://huggingface.co/shisa-ai/Qwen3.6-35B-A3B-PARO-packed) | Yes | Yes | — | [GGUF](reference/GGUF.md) |
| Qwen3.8 Flash-Next | 125B-A6B + sparse per-layer embeddings: GGUF `UD-Q4_K_XL`; optional Q8 MTP and BF16 mmproj | — | Text, sparse attention, opt-in MTP, 32K served context, four-request serving, images and videos | — | [Campaign](campaigns/QWEN3.8-FLASH-NEXT.md) |
| Qwen4-35B-A3B | Unsloth GGUF `UD-Q4_K_XL`, two shards; optional Q8 MTP head or DFlash2 GGUF and BF16 mmproj | Text, chat and explicit MTP on W7900; DFlash2 and images registered | Text, chat, images, DFlash2 and MTP | — | [Qwen4](model-cards/MODEL-QWEN4-35B-A3B.md) |
| Hy4 / Hy4.1 Flash | Hy4.1: [native INT4 safetensors](https://huggingface.co/tencent/Hy4.1-flash-INT4) with its DFly drafter and vision weights<br>Hy4: Nace GGUF `Q4_K_M`<br>Both read Engram from SSD | — | Text and tool calls, one prompt at a time, FP32 latent cache; Hy4.1 adds images and default-on drafting | — | [Hy4.1](model-cards/MODEL-HY4.1-FLASH.md), [Hy4 GGUF](API.md#hy4-flash-text-inference) |
| Inkling 2 Mini | GGUF `UD-Q4_K_M` with packed NVFP4 experts | Text on W7900 | Text on Radeon 8060S | — | [Inkling and DSpark](model-cards/MODEL-INKLING2-MINI.md) |
| Muse Glimmer 30B | KQuant 17GB `Q4_K_M` GGUF; optional vision and DFlash files | — | Text, ATEM chat, image input and opt-in DFlash | — | [Generation and drafting](API.md#muse-glimmer-prefix-reuse) |
| Muse Glimmer 1.5 30B | GGUF `UD-Q4_K_XL` or packed INT4; use the matching DFlash2 assistant | Text and opt-in `dflash` on W7900 | GGUF text, images and opt-in `dflash`; packed text path cross-compiled only | — | [Setup](API.md#muse-glimmer-15) |
| Dense Llama | `LlamaForCausalLM` safetensors, BF16 resident weights | Registered | Registered | — | [Checkpoint requirements](#dense-llama-checkpoints) |
| Ornith 1.5 35B-A3B | GGUF `Q4_K_M` | Text generation and MTP | Text generation and HTTP serving | — | [GGUF](reference/GGUF.md) |
| Laguna S 2.1 | [GGUF `Q4_K_M`](https://huggingface.co/poolside/Laguna-S-2.1-GGUF/tree/e08e1fe855) (the upload of July 2026; the current file does not load yet); BF16 DFlash drafter is an explicit opt-in | — | Yes | — | [Laguna](campaigns/LAGUNA.md) |
| Gemma 4 | 26B-A4B: GGUF `UD-Q4_K_XL` | Text/chat and images | Text/chat and images | — | [Gemma 4](model-cards/MODEL-GEMMA4.md) |
| Maple-Preview 20B-A1B | [2-bit MLX](https://huggingface.co/deepgrove/maple-preview-2bit-mlx) | Yes | Yes | Python API only | [Maple](campaigns/MAPLE.md) |
| Mistral Large 5 / NemoChonk | [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), BF16 trunk + MXFP4 expert banks<br>[NemoChonk Flash 422B ternary GGUF](https://huggingface.co/TernaryNet/T-NemoChonk-Flash-422B-A24B-Preview-GGUF) | — | Text/chat, tools and structured output; Nano adds Pixtral images and explicit MTP | — | [Nano](model-cards/MODEL-NEMOCHONK.md), [Flash](model-cards/MODEL-NEMOCHONK-FLASH.md) |

### Reasoning controls

Each model follows its native template or declared scale; with no request
controls the template default applies. Standard `reasoning_effort` names resolve
to the model's native levels, and off exists only where the model supports it.
See [Reasoning controls](reference/REASONING-CONTROLS.md) for the request
contract, resolution and conflict rules, response metadata, and the per-model
matrix.

| Model family | Native reasoning control | Off | Default | Thinking budget |
| --- | --- | :---: | --- | :---: |
| Muse Glimmer 1.5 | `low`/`medium`/`high`/`xhigh` strengths | No (400) | `xhigh` | No |
| Muse Glimmer 1.0 | `low`/`medium`/`high`/`xhigh` (probe pending) | No (400) | `high` | No |
| Qwen4-35B-A3B | `low`/`high`/`xhigh` | Yes | `high` | Yes |
| Qwen3.8-Flash-Next | `low`/`medium`/`xhigh` | Yes | `xhigh` | Yes |
| Qwen3.8-27B | `low`/`medium`/`xhigh` | Yes | `xhigh` | Yes |
| Qwen3.5 / Qwen3.6 | `enable_thinking` | Yes | Template | Yes |
| NemoChonk | `low`/`high`/`max` | No (400) | `high` | No |
| Gemma 4 | `enable_thinking` | Yes | Off | No |
| Laguna S 2.1 | `enable_thinking` | Yes | On | No |
| Hy4 Flash | `high`/`max` | Yes (`no_think`) | `high` | Yes |
| Hy4.1 Flash | `high` | Yes (`no_think`) | `high` | Yes |
| Inkling 2 Mini | numeric effort map | Yes (`none`) | `high` | No |
| Generic Qwen-style / Maple / dense Llama | standard prompt hints | Yes | Artifact/generic | Per generator |

`GET /v1/hipengine/capabilities` reports the loaded model's
`features.reasoning_controls.model` declaration. Engine-level token budgets and
sampling controls are layered on top where the generator supports them; they
do not manufacture an off mode for a model that lacks one.

Dynamic-GGUF coverage is artifact-specific: the integration packet measured
single-request execution on the RX 7900 XTX and records known
speculative-output divergences for `UD-Q4_K_S`. Other `UD-` files and other
backends run on the same kernels; they are simply not covered by that packet's
measurements. Laguna also has a W7900
`UD-Q2_K_XL` prefill measurement, not a published decode result.

Qwen3.8-27B is the dense model to start with: GGUF `Q4_K_M` on both AMD
backends. An independent [survey of Qwen3.8-27B implementations on Strix
Halo](campaigns/QWEN38-STRIX-HALO-EXTERNAL-SURVEY.md) compares hipEngine against other
engines on a single [Framework Desktop](https://frame.work/desktop) host.

### Dense Llama checkpoints

The dense decoder expects full attention, rotary embeddings, bias-free
projections and a gated SiLU feed-forward layer. BF16, F16 and F32 tensors
load as BF16. For `F8_E4M3` weights the loader reads the paired per-channel
`weight_scale` and expands the weights once. Budget memory for BF16, not the
size of the FP8 files. This is a safetensors path, not arbitrary Llama GGUF.

### Optional files and request limits

- **Images:** [NemoChonk](API.md#nemochonk-on-strix-halo) and [Hy4.1 Flash](model-cards/MODEL-HY4.1-FLASH.md) load their
  vision weights from the model directory. For GGUF models, provide the matching projector
  with `vision_model` or `--vision-model`. [Gemma 4](reference/GEMMA4-VISION.md) image tests ran on
  W7900 and, since 2026-12-31, on the 8060S. Qwen4-35B-A3B and Flash-Next each need
  [their own](API.md#images-and-videos-with-qwen4-35b-and-flash-next); that of the other is refused.
- **Drafting:** a model can generate without its optional draft file. See
  [MTP and draft providers](MTP-SERVING.md) for the distinction between a
  native multi-token prediction head and a separately selected drafter.
- **Storage:** Hy4 reads Engram rows from disk as needed. Expert weights still
  need GPU-accessible memory. Muse Glimmer reuses a single resident prefix;
  [images stop prefix reuse](API.md#muse-glimmer-prefix-reuse).
- **Serving:** query `GET /v1/hipengine/capabilities` for the loaded model's
  tool and sampling features. `GET /ready` is not a full-context test.

## Speech, music, OCR, retrieval, and forecasting

| Model family | Checkpoint and format | Hardware | Status | Guide |
| --- | --- | --- | --- | --- |
| Surya OCR 2 | `datalab-to/surya-ocr-2`, BF16 safetensors loaded into the FP32 runtime; GGUF is a cross-check only | `gfx1100`, `gfx1151` | Page OCR | [Surya](model-cards/MODEL-SURYA.md) |
| VibeVoice ASR | `microsoft/VibeVoice-ASR-HF`, bf16 safetensors; standalone [Q4_K_M GGUF](https://huggingface.co/shisa-ai/VibeVoice-ASR-Q4_K_M) | `gfx1151` | Native `LLM.transcribe()`; production measurements incomplete | [VibeVoice ASR](model-cards/MODEL-VIBEVOICE-ASR.md) |
| VibeVoice TTS | `microsoft/VibeVoice-1.5B`, bf16 safetensors | `gfx1151` | Experimental `LLM.synthesize()`; measurements partial | [VibeVoice TTS](model-cards/MODEL-VIBEVOICE-TTS.md) |
| YuE2 | `m-a-p/YuE2-3B` with the `m-a-p/YuE2-Vae` decoder, BF16 safetensors | `gfx1151`, `gfx1100` | Implemented; `LLM.generate_song()` and `POST /v1/audio/songs`, with torch-free AR, acoustic solver, and VAE decode measured end to end | [YuE2](model-cards/MODEL-YUE2.md) |
| EVIE 4.5B / 8B | `tencent/EVIE-4.5B` / `EVIE-8B`, Safetensors `fp32`, `fp16` | `gfx1151` | Complete; multimodal document retrieval encoding | [EVIE](model-cards/MODEL-EVIE.md) |
| TimesFM 2.5 200M | `google/timesfm-2.5-200m-pytorch`, Safetensors `fp32` | `gfx1151` | Complete; GPU decode | [TimesFM 2.5](model-cards/MODEL-TIMESFM.md) |
| TimesFM 3.0 500M | `google/timesfm-3.0-pytorch`, safetensors; `fp16` production / `fp32` strict execution | `gfx1151` | Complete; GPU decode | [TimesFM 3.0](model-cards/MODEL-TIMESFM3.md) |

## In development

These projects do not yet have a public end-to-end interface.

| Model family | Checkpoint | State |
| --- | --- | --- |
| Moonshine ASR | `shisa-ai/shisa-realtime-asr-0.92b`, F32 source with an FP16 deployment artifact | Internal `gfx1151` runtime and benchmark surface; a public audio API surface is planned. See [Moonshine](model-cards/MOONSHINE.md). |
| GLM-OCR | `zai-org/GLM-OCR` | Source reviewed; implementation pending. See [GLM-OCR](model-cards/MODEL-GLM-OCR.md). |
| MinerU 2.5 | `opendatalab/MinerU2.5-2509-1.2B` | Source reviewed; implementation pending. See [MinerU](model-cards/MODEL-MINERU.md). |

## Long-context KV (DMS)

hipEngine includes [DMS](https://arxiv.org/abs/2506.05345) support and training
code, with a published [DMS checkpoint for Qwen3.8-27B
Q4_K_M](https://huggingface.co/shisa-ai/Qwen3.8-27B-Q4_K_M-DMS-W8192).
The [DMS analysis](reference/DMS-ANALYSIS.md) records the quality bar and the 8K–232K
tests. Compact DMS admits one request, including compatible transactional
NextN verification. For INT8 storage and observed compression, see
[DMS serving](reference/DMS-SERVING.md). Measured 24 GB capacity is in the root README's [Long context
on a 24 GB GPU](../README.md#long-context-on-a-24-gb-gpu) section.

## Platform limits

- hipEngine uses one GPU. Multi-GPU inference is not yet implemented.
- NVIDIA support is Maple-Preview only, through `backend="cuda_sm120a"`.
- GPU results are host-specific. See the [benchmark report](../benchmarks/README.md)
  for the exact host and protocol behind every published number.
