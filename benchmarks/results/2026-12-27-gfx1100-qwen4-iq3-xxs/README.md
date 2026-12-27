# Qwen4-35B-A3B UD-IQ3_XXS on gfx1100

## Radeon Pro W7900

[Measurements](w7900.json) from `scripts/bench_qwen4_dflash2.py --model /models/gguf/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS --context 4096`
at `2f44c537c`, ROCm 10.2.0, production profile, BF16 K/V, one request. 512 prompt
tokens and 128 decode steps on four category prompts, one warmup and three runs.
Medians in tok/s. The drafter is the Q8 DFlash2 file of the same repository.

| | Prompt processing | Decode | code | English | Japanese | mixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain | 3419.5 | 110.4 | 110.5 | 110.4 | 110.3 | 110.2 |
| DFlash2 | 3358.8 | 143.4 | 136.7 | 157.1 | 140.4 | 146.5 |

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
1.57 GiB and 0.55 GiB of the card stayed free. A server at this context answered
three questions about a 227,704-token document correctly.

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
