# Sustained load on a Radeon 8060S, 2026-12-30

Ryzen AI Max+ 395, `gfx1151`, TheRock 10.2, `hipengine serve`, measured with
[`scripts/load_bench.py`](../../../scripts/load_bench.py) and its fresh prompts. Each cell is one window
of 12 s or 3 s per request, whichever is longer, after each of the first requests has had its answer. Greedy, at most
192 tokens per answer. Every pair is tok/s with drafts / without. It counts all tokens that arrive in the
window, while new prompts are read in between.

One run per cell. The eight cells that were run twice differed by up to 7 %, plain ones by up to 4 %. Few
long documents and mixed prompts fit into a window, so differences below about 10 % there say little.

## Qwen4-35B-A3B, UD-Q4_K_XL, DFlash2

Edits have prompts of about 800 tokens, documents of 4,200 to 4,900. Reasoning off.

| Requests | Prose | Code | Edit | Doc | Mixed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 60 / 48 | 83 / 48 | 112 / 46 | 34 / 32 | 56 / 41 |
| 2 |  |  |  |  | 69 / 41 |
| 4 | 95 / 98 | 114 / 99 | 134 / 76 | 38 / 41 | 59 / 53 |
| 8 | 127 / 129 | 127 / 129 | 132 / 104 | 48 / 42 | 81 / 73 |
| 16 |  | 137 / 141 |  |  | 87 / 83 |

The recorded coding session, eight turns with the whole history each time (answers of about 20 tokens, so
this is mostly prompt reading): one session 22.8 / 24.2, four side by side 24.5 / 25.5. In these runs the tools
were declared without arguments, as the recording has them, and the output grammar then allows only empty calls.
Later runs declare the arguments of the recorded calls and cannot be compared with these.

## NemoChonk Nano, MXFP4

Reasoning low. Drafts were asked for at two to six requests of prose and code. The other cells are the default,
which drafts for up to three requests, so five are the same twice.

| Requests | Prose | Code | Edit |
| ---: | ---: | ---: | ---: |
| 1 |  |  | 63 / 44 |
| 2 | 82 / 74 | 81 / 73 |  |
| 3 | 98 / 91 | 93 / 88 | 79 / 69 |
| 4 | 104 / 106 | 96 / 94 |  |
| 5 |  |  | 93 / 91 |
| 6 | 109 / 117 | 102 / 110 |  |

## NemoChonk Flash 422B, ternary

Answers of at most 128 tokens, windows of 20 s, drafts asked for.

| Requests | Prose | Code |
| ---: | ---: | ---: |
| 3 | 38 / 33 | 38 / 32 |
| 4 | 39 / 39 | 38 / 37 |

## Commits

The Qwen4 cells for one and four requests, mixed prompts at two, and the coding session are from `830966f9d`.
Those for eight and sixteen are from `f0fd22df6`, which lets that many requests run at once; the version before
ran four with drafts and eight without. Every cell in the files names its commit. `+changes` stands for the
NemoChonk change that became `7dfa12066`.
