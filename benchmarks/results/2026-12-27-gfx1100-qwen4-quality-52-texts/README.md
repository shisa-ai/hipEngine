# Qwen4-35B-A3B quality gate on gfx1100, 52 texts

`scripts/quality_gate.py --candidate-kv-storage ... --repeats 2`, production against
`strict`, at `3d743f17f2`. The upstream row is `1fee1e72d4` without the long texts and
with one repeat. Limit: 0.005 nats/token.

| Model | K/V | Card | Change in loss | Gate |
| --- | --- | --- | ---: | --- |
| `UD-IQ3_XXS` | BF16 | W7900 | +0.0025 ± 0.0036 | pass |
| `UD-IQ3_XXS` | INT8 | RX 7900 XTX | +0.0028 ± 0.0041 | pass |
| `UD-Q4_K_XL` | BF16 | W7900 | +0.0054 ± 0.0040 | **fail** |
| `UD-Q4_K_XL`, upstream | BF16 | W7900 | +0.0014 ± 0.0041 | pass |

All 16 retrieval questions are right in every full run. The upstream code lacks the
FP16 unpacking of dense prefill weights; turning that off in the merged code gives the
same +0.0014. [Six paired runs](dense-unpack-pairs.json) put its cost at
0.0018 ± 0.0017, and a more precise version of it costs the same.
