---
status: current
owns: Qwen4-35B-A3B model support: the GGUF contract, what runs on gfx1151, comparison with llama.cpp, and the open gaps.
---
# Qwen4-35B-A3B on hipEngine

Qwen4-35B-A3B text generation runs through `hipengine.LLM` and `hipengine serve`
on the `hip_gfx1151` backend with strict arithmetic.

Qwen4 shares the `qwen4exp` GGUF architecture with Qwen3.8-Flash-Next at a
second declared geometry (40 layers, hidden size 2048, 256 experts with 8
routed, 32 gated-delta value heads). The loader matches a header against the
declared geometries, and the same residency planner and runner serve both.

## Artifact

Unsloth `UD-Q4_K_XL` from `unsloth/Qwen4-35B-A3B-GGUF` (revision `baa46a43`):

- shard 1: every weight except the n-gram table; merged tensors
  (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`); Q4_K / Q5_K gate and
  up experts, Q6_K / Q5_K down experts, Q8_0 dense weights, IQ4_NL token
  embedding, Q6_K output head
- shard 2: the n-gram table only (`per_layer_token_embd.weight`, IQ4_NL)
- optional: a Q8 MTP head and a BF16 vision encoder

Auto selection resolves this storage layout to the quant key
`gguf_qwen4_35b_a3b_ud_q4_k_xl` from the tensor inventory.

## What was exercised

Measured on an AMD Radeon 8060S (gfx1151, Strix Halo) with 120 GiB of unified
memory.

- `hipengine.LLM(...).generate()`, greedy, 14 raw prompts (prose, code, CJK,
  one 223-token prompt) of 64 tokens each: 896 tokens, identical with no
  profile requested and with `execution_profile="strict"`.
- `hipengine serve`: `/v1/chat/completions` with the artifact's embedded chat
  template, with `reasoning_effort` low, high, and off. Startup took 8.4 s
  (7.1 s of it resident preparation) and the server held 27.4 GiB at a
  4,096-token context.

## Arithmetic

The default is strict. It uses exact grouped Q5_K/Q6_K expert projections,
exact sparse attention on eligible 256-token pages in prefill, and ordered
sparse attention in request-owned single-sequence decode. The shared serving
batch has its own decode attention path.
Naming `production`, `batch_invariant`, or `fast` resolves to strict and reports
`fell_back_to_strict`. The routed F16 production candidate failed the numerical
gate.

Passing `quant="gguf_ud_q4_k_xl"` (the Qwen3.8-Flash-Next layout) for a Qwen4
file is refused: that plan was certified on another geometry's shapes.

## Comparison with llama.cpp

Reference: llama.cpp `59b716523` on CPU, same GGUF shards. Teacher-forced
log-probabilities over each engine's greedy continuation of the same 14
prompts, with Qwen3.8-Flash-Next as the control:

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
| --- | --- | --- |
| Positions | 896 | 869 |
| Top-1 agreement | 95.4% | 96.3% |
| Median / mean abs. log-probability difference | 0.0075 / 0.061 | 0.0018 / 0.043 |
| Positions where llama.cpp's top-1 leads hipEngine's by over 0.3 | 16 (1.8%) | 13 (1.5%) |

The two models show the same profile, so the differences are a property of the
engine pairing rather than of the Qwen4 support. The remaining gap is not
diagnosed. For three chat-formatted prompts (effort low, high, off), the greedy
continuation text is the same in both engines up to the end-of-turn token.

The [Radeon 8060S throughput comparison](../../benchmarks/README.md#qwen4-35b-a3b-ud-q4_k_xl--radeon-8060s-desktop) measures the strict path against llama.cpp HIP on the same shards. The timings are diagnostic; the runs did not establish cross-engine output equivalence.

## Open gaps

- MTP: not ported. The MTP head shipped beside the target is found but not
  attached, because no provider is registered for this layout; plain decoding
  is unaffected and an explicit speculative request fails by name.
- Vision: the mmproj was not exercised.
- `hip_gfx1100`: not exercised.
- No production plan for Qwen4's tensor layout.
