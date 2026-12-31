# Qwen4 serving load on a Radeon 7900 XTX, 2026-12-31

W7900 (gfx1100), epyc host, TheRock 10.2, `hipengine serve` with
`Qwen4-35B-A3B-GGUF/UD-Q4_K_XL` and the Q8_0 MTP head, measured with
[`scripts/load_bench.py`](../../../scripts/load_bench.py). Each cell is a 2 s
steady window with fresh prompts, at most 128 tokens per answer. `plain` turns
automatic MTP off; `default` is the production route. Values are tok/s in the
window; the second number is the per-request share. Prefix cache was off.

Command:

```sh
python scripts/load_bench.py --pattern steady --requests 1,4,8 \
  --kinds prose,edit,code --seconds 2 --tokens 128 \
  --arm 'plain={"speculative_mtp": false}' --arm 'default={}'
```

`load.json` was recorded at commit `8f19328217` (automatic MTP moves resting
single-request rows to plain AR); `load_2_16.json` covers the other request
counts. `before-load.json` is the pre-change comparison at `2f938f8922`.

| Requests | Kind | Plain | Default | Drafted share |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prose | 92.0 | 83.8 | 27% |
| 1 | Code | 104.0 | 119.9 | 69% |
| 1 | Edit | 82.1 | 157.0 | 90% |
| 2 | Prose | 135.4 | 127.8 | 18% |
| 2 | Code | 127.3 | 131.7 | 49% |
| 2 | Edit | 106.7 | 165.6 | 90% |
| 4 | Prose | 193.2 | 184.0 | 1% |
| 4 | Code | 193.8 | 190.8 | 7% |
| 4 | Edit | 156.4 | 177.6 | 90% |
| 8 | Prose | 252.2 | 239.3 | 1% |
| 8 | Code | 269.0 | 251.3 | 2% |
| 8 | Edit | 218.2 | 236.4 | 89% |
| 16 | Prose | 255.1 | 243.9 | 1% |
| 16 | Code | 269.0 | 255.7 | 2% |
| 16 | Edit | 219.0 | 233.6 | 88% |

Automatic MTP is a clear win for edit-heavy single- and two-request cells and
for single-request code; it is still slightly slower than plain for prose and
for high-concurrency rows where the drafter rests. One run per cell; compare
differences above the load-bench repeat noise. This artifact does not cover
IQ3/IQ4 model files, long documents, multi-turn sessions, or warm prefix-cache
cells.
