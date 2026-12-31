# Qwen4 serving load on a Radeon PRO W7900, 2026-12-31

W7900 (gfx1100), `epyc` host, TheRock 10.2 / ROCm 10.2.0, `hipengine serve` with
`Qwen4-35B-A3B-GGUF/UD-Q4_K_XL` and the Q8_0 MTP head, measured with
[`scripts/load_bench.py`](../../../scripts/load_bench.py). Prefix cache was off,
prompts were fresh, and each answer was capped at 128 tokens. `plain` turns
automatic MTP off; `default` is the production route.

The steady-window argument was `--seconds 2`, but `load_bench.py` enforces a
minimum of 3 s per concurrent request. Effective windows are therefore 3 s at
width 1, 12 s at width 4, and 24 s at width 8. The controlled runs used
`--tokens 128`, `--requests 1,4,8`, and `--kinds prose,code,edit` with the
committed prompt set (`load-v1.json`, SHA-256 `47724ff4…`).

## Controlled plain versus default

`controlled-current-plain-default.json` was measured at commit `2cb0f4e1ac`
with `--repeat 2`: the two repeats alternate arm order (plain→default, then
default→plain). Values are medians of the two runs in tok/s; the range is in
parentheses. The follow-up commits `e1c6becdbb`, `b863188aa8`, and `1cb4bd1801`
change mixed-handoff failure handling, a rollback regression test, and
documentation, not decode throughput.

| Requests | Kind | Plain | Default | Default vs plain |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prose | 91.8 (91.4–92.2) | 83.5 (81.6–85.5) | −9.0% |
| 4 | Prose | 182.7 (180.1–185.3) | 167.9 (163.8–172.1) | −8.1% |
| 8 | Prose | 247.0 (243.1–250.8) | 225.3 (225.3–225.3) | −8.8% |
| 1 | Code | 106.8 (102.5–111.1) | 122.0 (112.2–131.8) | +14.3% |
| 4 | Code | 185.7 (185.6–185.8) | 171.8 (170.8–172.8) | −7.5% |
| 8 | Code | 262.5 (257.1–267.8) | 248.2 (244.8–251.6) | −5.4% |
| 1 | Edit | 81.4 (73.7–89.0) | 141.4 (128.0–154.9) | +73.8% |
| 4 | Edit | 162.5 (149.6–175.4) | 178.0 (170.7–185.4) | +9.6% |
| 8 | Edit | 216.5 (214.0–219.0) | 231.1 (216.2–246.1) | +6.8% |

Automatic MTP is a large win for single-request editing and a smaller win for
multi-request editing. It is slower than plain decoding for prose and for
multi-request code in these two runs.

## Controlled resting-switch comparison

The resting-switch commit `8f19328217` was compared with its parent
`2f938f8922` using the same `--tokens 128`, `--requests 1,4,8`, `--kinds
prose,code,edit`, and effective window rules. Four default-arm runs alternated
commit order (`before-1`, `after-1`, `before-2`, `after-2`); each cell is the
median of its two runs in tok/s, with the range in parentheses.

| Requests | Kind | Before `2f938f8922` | After `8f19328217` | Change |
| ---: | --- | ---: | ---: | ---: |
| 1 | Prose | 73.8 (73.3–74.2) | 83.5 (83.5–83.5) | +13.2% |
| 4 | Prose | 175.8 (174.2–177.4) | 175.0 (170.9–179.2) | −0.4% |
| 8 | Prose | 238.7 (238.6–238.7) | 237.5 (236.4–238.5) | −0.5% |
| 1 | Code | 118.7 (118.5–118.8) | 113.8 (113.3–114.2) | −4.1% |
| 4 | Code | 179.2 (177.7–180.7) | 176.0 (174.9–177.0) | −1.8% |
| 8 | Code | 246.8 (245.1–248.5) | 243.4 (241.5–245.3) | −1.4% |
| 1 | Edit | 128.0 (128.0–128.0) | 128.0 (128.0–128.0) | 0.0% |
| 4 | Edit | 150.7 (149.4–152.1) | 162.6 (158.5–166.6) | +7.9% |
| 8 | Edit | 209.6 (206.7–212.4) | 202.9 (201.4–204.4) | −3.2% |

The resting switch improved single-request prose and four-request editing in
these runs, with small regressions on the other cells. Two runs per cell are a
screen, not a high-confidence comparison.

## Earlier exploratory runs

`before-load.json`, `load.json`, and `load_2_16.json` are retained for history.
They used different protocols (`192` versus `128` output tokens, `4 s` versus
`2 s` requested windows, different kind sets, and width `2`/`16` in the second
file), so they are not a controlled before/after comparison. Use the
`controlled-*.json` files above for the current comparison.

This artifact does not cover IQ3/IQ4 model files, long documents, multi-turn
sessions, or warm prefix-cache cells.
