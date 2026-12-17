---
status: current
owns: Mistral Large 5 / NemoChonk model support: text runtime, MTP drafter, measured gfx1151 performance, and open limits.
---
# MODEL-NEMOCHONK.md — NemoChonk / Mistral Large 5 on hipEngine

Status: **implemented, text-only, `gfx1151` validated** (2026-12-18).

The pinned checkpoint is `mistralai/NemoChonk-Nano-95B-A7B-Preview`
(snapshot `9cd610c3f4de49ebdaed5ca745acee74757713d6`). hipEngine runs its
text decoder and checkpoint MTP head from the original safetensors layout:
BF16 trunk weights plus MXFP4 routed-expert banks, with no GGUF conversion and
no torch import on the generation path. The vision tower declared by the
checkpoint is not implemented.

## Geometry and model contract

| Component | Pinned checkpoint value |
| --- | --- |
| Decoder blocks / hidden width | 40 / 3072 |
| Mixer pattern | 32 GDP linear-attention blocks + 8 sparse-MQA blocks |
| Sparse MQA | 16 query heads, 1 KV head, head dim 256; indexer 4 heads × 128, top-k 2048 |
| GDP | 24 qk heads × 128, 24 v heads × 64, convolution kernel 4, 3 Householder reflections |
| Wide residuals | 3 residual streams |
| FFN | 28 latent-MoE blocks + 4 dense blocks (width 12288); 8 mixer-only blocks |
| Latent MoE | 512 experts, top-10, expert latent 768, expert hidden 4096, 1 shared expert, routed scale 3.16 |
| Normalization / activation | RMSNorm eps 1e-5; activation clamp scale 16 |
| Vocabulary / head | 262144, untied BF16 LM head |
| Context | checkpoint declares 1,048,576; default resident context is capped at 8192 |
| MTP head | single layer, depth 3, MoE with shortcut, Megatron norm strategy, sparse MQA indexer |
| Vision | declared by checkpoint (`vision_declared=True`); not implemented |

The 40-block `hybrid_layer_pattern` maps each checkpoint sublayer index to one
decoder block; MTP tensors are mapped separately from the `mtp_*` prefix.

## Implementation map

| Owner | Responsibility |
| --- | --- |
| `hipengine/models/nemochonk.py` | spec parsing, sublayer/block mapping, weight-name mapping, model plugin and MTP serving declaration |
| `hipengine/loading/nemochonk.py` | safetensors source planning, BF16 trunk upload, MXFP4 expert-bank packing, MTP tensor planning |
| `hipengine/tokenization/nemochonk.py` | Tekken v15 tokenizer, special tokens, Mistral v15 chat rendering |
| `hipengine/runtime/nemochonk_reference.py` | NumPy reference for GDP, wide residuals, sparse attention, MoE and MTP |
| `hipengine/runtime/nemochonk_device.py` | resident device runner, GDP state/snapshots, sparse MQA/indexer, grouped MoE, dense projections, MTP runner |
| `hipengine/kernels/hip_gfx1151/nemochonk.hip` + `.py` | HIP glue kernels: normalization, wide residuals, GDP convolution/recurrence, sparse MQA/indexer, MXFP4 grouped experts, router top-k |
| `hipengine/kernels/hip_gfx1100/linear/dense_gemv.hip` + `.py` | shared BF16 GEMV, row-tile and WMMA prefill kernels used by NemoChonk |
| `hipengine/generation/nemochonk.py` | generator, chat rendering, AR/MTP loops, sampling, stops, serving-plan resolver |

The device runner keeps all trunk weights, expert banks, KV caches, GDP state
and MTP weights resident. Sparse MQA uses dense attention while the visible
context is within `min(index_topk, 2048)` and the indexer-selected sparse path
afterward. MTP verification batches the root token and up to three drafts in
one target forward using the row-exact GEMV reduction order, with GDP snapshots
for rollback.

## Validation evidence

Run on a Strix Halo `gfx1151` host (125 GiB unified memory, TheRock ROCm
libraries, 2026-12-18) against the pinned snapshot above:

- `pytest tests/test_nemochonk_units.py`: 9 passed (spec, loader, tokenizer,
  reference, MXFP4 decoder, MTP serving-plan capability).
- `pytest tests/test_gpu_nemochonk.py`: 12 passed (tiny checkpoints covering
  GDP, sparse indexer, MXFP4 experts, MTP, exact verification and snapshot
  restore).
- Real-checkpoint greedy generation: prompt `"The capital of France is"`,
  24 tokens, `temperature=0.0`, `top_p=1.0`, `ignore_eos=True` produced
  `" Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The
  capital of Spain is Madrid. The"` on both AR and MTP, with identical token
  ids.
- Real-checkpoint sampled generation (`temperature=0.8`, `top_p=0.95`,
  `seed=123`, 16 tokens) also matched AR and MTP token-for-token.
- Chat rendering exercised with the real tokenizer:
  `<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]...[/INST]`.
  The model produced a sensible `[THINK]` response to a short arithmetic
  prompt.
- Product path exercised through `hipengine.LLM(snapshot,
  max_sequence_length=4096)`: `LLM.generate(...)` returned the continuation
  above and `LLM.generate(..., SamplingParams(..., speculative_mtp=True))`
  took the model-owned MTP route (`nemochonk_device_prefill_then_decode`).

### Measured throughput

All rates below are measured, not projected. They use the resident generator
in a persistent process after load, prompt `"The capital of France is"`,
24 greedy tokens, median of three runs. The host is shared with the loaded
59.8 GB checkpoint and no other GPU workload.

| Path | Time (24 tokens) | Rate |
| --- | ---: | ---: |
| Autoregressive | 1.402 s | 17.1 tok/s |
| Speculative MTP (depth 3) | 1.073 s | 22.35 tok/s |

Supporting measurements from the same host:

| Measurement | Result |
| --- | --- |
| Single-token decode, sum of GPU kernel event spans | 57.9 ms |
| Largest decode stages | `gdp_in_proj` 17.2 ms, BF16 LM head 7.5 ms, grouped MXFP4 expert-down 5.4 ms, shared expert up 4.1 ms, grouped MXFP4 expert-up 3.5 ms, shared expert down 3.6 ms, GDP recurrence 2.7 ms |
| Prompt prefill, 5 / 24 / 64 tokens | 103.7 / 369.8 / 736.2 ms |
| Four-row exact verification batch (all logits, hidden, GDP snapshots) | 80.4 ms |

A single token reads roughly 9 GB of active weights: BF16 GDP projections
(~3.9 GB), BF16 LM head (1.61 GB), shared experts (~1.4 GB), selected MXFP4
experts and scales (~0.94 GB), attention/dense FFN/router (~1.2 GB). The
measured kernel sum is near the host's streaming-bandwidth floor; the main
remaining kernel gaps are the grouped MXFP4 expert kernels and the small
elementwise/normalization glue.

## Open limits

- **Text only.** The checkpoint's Pixtral vision tower is not implemented; no
  image/video input surface exists.
- **Backend coverage.** `gfx1151` is validated. A `gfx1100` generator factory
  is registered, but the path has not been exercised or measured there, and the
  MTP serving declaration admits `gfx1151` only.
- **One resident request.** Batched decode needs paged attention. Prefix cache,
  resident session KV, compact DMS, stream-many, logprobs, grammar/tool
  constraints, multi-token stops, forced-token queues and thinking budgets are
  refused with a named `NotImplementedError` by request validation.
- **Context qualification.** The resident context defaults to
  `min(max_position_embeddings, 8192)` and was exercised at 4096 tokens. The
  sparse attention path beyond the dense threshold is covered by tiny GPU
  fixtures, not by a real-checkpoint long-context quality or speed run.
- **MTP admission.** Explicit requests are admitted by the model capability
  declaration on `gfx1151` (`bf16` KV, one row, depth ≤3, greedy and sampled
  modes). Automatic MTP is off because there are no retained serving-evidence
  rows. MTP is a single-layer sequential drafter; sampled MTP has only short
  real-checkpoint and tiny-fixture coverage.
- **Quality and comparison gates.** No gold-text NLL, task battery, or
  same-host llama.cpp/vLLM/Gufo comparison has been recorded yet. The measured
  numbers above are a bring-up baseline, not a published cross-engine result.
- **HTTP serve qualification.** `LLM.generate()` and the MTP route were
  exercised directly; the OpenAI HTTP server path has not been qualified for
  this model.

## Usage

```python
from hipengine import LLM, SamplingParams

llm = LLM("/path/to/NemoChonk-Nano-95B-A7B-Preview", max_sequence_length=4096)
params = SamplingParams(max_tokens=24, temperature=0.0, top_p=1.0, ignore_eos=True)

text = llm.generate(["The capital of France is"], params)[0]
mtp_text = llm.generate(
    ["The capital of France is"],
    SamplingParams(max_tokens=24, temperature=0.0, top_p=1.0, ignore_eos=True, speculative_mtp=True),
)[0]
```

Model loading is lazy and takes about 58 s for the 59.8 GB checkpoint on the
validated host; the first `LLM.generate()` call pays that cost.
