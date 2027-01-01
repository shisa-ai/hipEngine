# Radeon Pro W7900 single-request throughput

[Rates, ranges, commands and token hashes](rates.json) · [Main timing script](w7900.py) · [Additional timing paths](extra.py)

The W7900 on `epyc` ran one request at a time with the prefix cache off and
4,096 tokens of context. Each model tokenized the code, English, Japanese and
mixed Japanese/English material from `benchmarks/prompts/mtpbench-code-general-ja.jsonl`.
Each request used 512 prompt tokens and produced 129 greedy tokens with EOS
ignored. The prompt predicts the first token, leaving 128 decode steps.
After one warmup per category, the scripts rotated through the categories
three times. The table reports the median of the 12 individual rates. The JSON
includes the range and relative standard deviation across those same requests.

`wall_s` measures the public call, excluding tokenization and model loading.
Qwen4 ordinary generation uses request phase telemetry. Muse uses generator
timers. Other rows split host time at the end of prefill or the first token.
These boundaries differ, so the columns are not a paired speedup test.
Draft acceptance varies by prompt. The speculative rows record draft and
accepted token counts per request. Output hashes document repeatability
within each route, not answer quality or equivalence between routes.

PARO required `HIPENGINE_QWEN35_PACKED_PREFILL_FORCE_PER_SEGMENT_FULL_ATTN=1`
for both runs. Default packed prefill failed with `full_attn_prefill() got an
unexpected keyword argument 'rows'`. The MTP directory pairs the same W4
trunk with `mtp-bf16.safetensors`. Qwen4 uses the separate Q8_0 MTP head.
Qwen4 and PARO did not reproduce all ordinary-generation hashes with drafting
on. These are independent throughput measurements, not exact-output speedups.

The older Gemma assistant measurement includes prefill. Laguna was not
available for the refresh. The 8K Inkling HTTP comparison remains separate.

## Qwen3.5 0.8B on W7900

| GGUF quant | Prompt processing (tok/s) | Text generation (tok/s) |
| --- | ---: | ---: |
| `Q4_1` | 2967.2 | 152.1 |
| `Q4_K_M` | 3005.5 | 195.9 |
| `UD-Q4_K_XL` | 2936.7 | 192.1 |
| `Q8_0` | 10228.5 | 201.6 |

## Inkling 2 Mini with DSpark

[DSpark timings and counters](inkling-dspark.json) · [Ordinary generation (`packed`)](rates.json)

| Mode | Prefill (tok/s) | Decode (tok/s) | Median request (s) |
| --- | ---: | ---: | ---: |
| Ordinary | 1502.9 | 53.2 | 2.744 |
| DSpark `Q8_0` | 1402.4 | 46.5 | 3.124 |

The default DSpark route proposed one token at a time. The target accepted
1,488 of 1,536 proposals (96.9%) but still ran a serial target step for each
token. Ordinary generation was faster on these prompts. The runs used the same
prompt IDs, not alternating pairs. DSpark timing splits at the first target
token selection; ordinary timing splits at the end of resident prefill.

The recorded `dspark_speed.py` is the updated `w7900.py`. To reproduce:

```bash
PYTHONPATH=. python3 /tmp/w7900.py packed /models/gguf/Inkling-2-Mini-UD-Q4_K_M.gguf /tmp/inkling-dspark.json --dspark /models/gguf/dspark-Inkling-2-Mini-Q8_0.gguf
```

## Inkling HTTP decode

In the [December 14 comparison](../2026-12-14-w7900-inkling2-long-decode.json)
on `epyc`, hipEngine `425d533a4` decoded faster in all 24 pairs against
llama.cpp HIP `e1d0e16`. Both served the same mainline `UD-Q4_K_M` file.
hipEngine used production auto KV (FP16 prompt tiles on eight banks from 8K,
FP32 elsewhere). llama.cpp used FP16 KV.

| Prompt tokens | hipEngine HTTP (tok/s) | llama.cpp HTTP (tok/s) | Median paired difference |
| ---: | ---: | ---: | ---: |
| 47 | 53.75 | 49.97 | +7.42% |
| 575 | 52.51 | 49.54 | +5.98% |
| 2,057 | 51.88 | 48.77 | +6.39% |
| 8,192 | 50.52 | 47.76 | +5.79% |
| 16,384 | 49.07 | 46.53 | +5.54% |
| 32,768 | 46.50 | 44.20 | +5.33% |

One warmup, then four alternating pairs per depth. Median rates cover 127
intervals after first text, with 128 greedy outputs, no prefix reuse and no
drafting. Each engine reproduced its own IDs. Only the 16,384 row matched
across engines. At 32,768 they differed from the first token.

## Reproduce

Use a clean checkout with ROCm on `gfx1100`. Copy the timing scripts outside
the checkout and run from the repository root with `PYTHONPATH=.`. Use the
arguments in each `command` array with local checkpoint paths and a fresh
output path. Apply any `environment` entries before running. For example:

```bash
PYTHONPATH=. python3 /tmp/w7900.py dense /models/gguf/Qwen3.8-27B-UD-Q4_K_M.gguf /tmp/denseud.json
PYTHONPATH=. python3 /tmp/w7900.py ornith /models/gguf/Ornith-1.5-35B-Q4_K_M.gguf /tmp/ornith-mtp.json --mtp
```

Rows at `34c3a1bfa4` include some measured at `41b3f44672`, which had identical
engine code before a rebase and was never published. `4f09d3ca45` changes the gfx1100 MoE GGUF
prefill policy. All published Qwen3.6 GGUF and Ornith timings use that revision.
Where present, `logits` records an earlier untimed prefill check of the target.
Other rows are throughput measurements only. Peak allocation is the engine
allocator's high-water mark, not total device memory.
