# Qwen4-35B-A3B on gfx1100: UD-IQ3_XXS, drafters and 256Ki context

## Radeon Pro W7900

`scripts/bench_qwen4_drafts.py` at `db41fb64b3`, ROCm 10.2.0, production profile,
4,096 context, BF16 K/V, one request. 512 prompt tokens and 128 decode steps on
four category prompts, one warmup and three runs. Medians in tok/s. Both drafters
are the Q8 files of the model's repository.
[UD-IQ3_XXS](w7900-UD-IQ3_XXS.json) · [UD-Q4_K_XL](w7900-UD-Q4_K_XL.json)

| Quant | Decode mode | Prompt processing | Decode | code | English | Japanese | mixed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `UD-IQ3_XXS` | Plain | 3478.1 | 111.1 | 111.1 | 111.2 | 111.1 | 111.1 |
| `UD-IQ3_XXS` | MTP head | 3209.9 | 142.7 | 142.9 | 143.8 | 137.3 | 154.9 |
| `UD-IQ3_XXS` | DFlash2 | 3377.9 | 143.9 | 137.1 | 157.4 | 140.5 | 147.1 |
| `UD-Q4_K_XL` | Plain | 4083.9 | 102.0 | 102.1 | 102.0 | 102.0 | 102.0 |
| `UD-Q4_K_XL` | MTP head | 3792.0 | 142.7 | 141.3 | 131.2 | 146.6 | 144.2 |
| `UD-Q4_K_XL` | DFlash2 | 4021.7 | 137.6 | 141.8 | 129.6 | 133.3 | 152.2 |

On ten prompts of 16 to 5,664 tokens with 256 outputs, the head was faster
than DFlash2 on nine with `UD-Q4_K_XL`. With `UD-IQ3_XXS` DFlash2 led on short code
and prose, the head on long prose and summaries. The head is the default.

## 262,144 tokens on a 24 GB RX 7900 XTX

Code at `38a8072fc7`, INT8 K/V, one request slot, greedy, 256 outputs. A second
card, so its rates do not compare with those above.

| Prompt tokens | Prefill, plain | Prefill, DFlash2 |
| ---: | ---: | ---: |
| 4K | 4,750 | 4,585 |
| 16K | 4,630 | 4,418 |
| 32K | 4,579 | 4,360 |
| 200K | 4,136 | 3,912 |

After the 200K prompt, decode ran at 102 tok/s plain and 94 with DFlash2, and
1.57 GiB and 0.55 GiB of the card stayed free. A server at this context found
both facts asked for in a 227,704-token document.

Quality of `UD-IQ3_XXS` against the strict profile on the W7900
(`scripts/quality_gate.py --candidate-kv-storage ... --repeats 2`): gold-text loss
changes by −0.0001 (INT8 K/V) and +0.0002 (BF16), and all 16 retrieval questions
are right. The gate decodes without drafts. Through the drafted verify step with
INT8 K/V, checking 5 to 8 tokens at once adds 0.0045 against single steps, close to
the limit of 0.005. BF16 changes by −0.0003.

## Compared with Caldera

Caldera's numbers are the author's own from a Reddit post, for an RX 7900 XTX at
256K context with INT8 K/V and a different quantization. They were not repeated
here. hipEngine ran the prompts of Caldera's benchmark on our RX 7900 XTX, at
262,144 context. Decode in tok/s:

| | hipEngine | Caldera (reported) | hipEngine is behind by |
| --- | ---: | ---: | ---: |
| Plain | 125 | 139 | 10% |
| Conversation, drafted | 170.6 | 208.9 | 18% |
| Structured output, drafted | 381 | 387.0 | 2% |
| Prose, drafted | 141.9 | 179.0 | 21% |
