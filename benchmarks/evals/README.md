# Task-eval items

Used by `scripts/model_evals.py`; see [`docs/reference/MODEL-EVALS.md`](../../docs/reference/MODEL-EVALS.md).
Each line is one request with its check. Do not edit a released file: runs with
different items cannot be compared. Add a `-v2` file instead.

| File | Items | Source | Licence | Changes |
| --- | ---: | --- | --- | --- |
| `tools-v3` | 64 | [BFCL v4](https://github.com/ShishirPatil/gorilla), `6ea5797` | [Apache-2.0](licenses/Apache-2.0.txt) | Python rows only; schemas converted to JSON Schema; dots in names became underscores; rows whose schema or answer contradicts itself left out, and since `-v2` rows that expect several calls where one with longer lists says the same, and since `-v3` rows with a wrong key (`BAD_KEYS` in the script) |
| `code-v1` | 40 | [HumanEval](https://github.com/openai/human-eval) with the inputs of [HumanEval+](https://github.com/evalplus/humanevalplus_release) v0.1.10 | [MIT](licenses/MIT-human-eval.txt), [Apache-2.0](licenses/Apache-2.0.txt) | At most 12 inputs per function; added inputs with number text too long for a float left out; functions that return floats left out; prompt reworded |
| `math-v1` | 40 | [GSM8K](https://github.com/openai/grade-school-math) test, `3101c7d` | [MIT](licenses/MIT-gsm8k.txt) | Format request added |
| `instructions-v1` | 40 | [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval), `b58316b` | [Apache-2.0](licenses/Apache-2.0.txt) | Rows that need a language detector or sentence splitter, or more than 300 words, left out |
| `math-fresh-v1` | 32 | Written for this project | Project licence | `scripts/build_fresh_math.py` draws the numbers and computes the answers |
| `vision-v1` | 31 | Drawn for this project | Project licence | `scripts/build_vision_evals.py`; objects are glyphs of the Noto Color Emoji font |
| `tools-followup-v1` | 12 | Written for this project | Project licence | |
| `instructions-ja-v1` | 16 | Written for this project | Project licence | |

GSM-Symbolic, the usual less memorized GSM8K, is CC-BY-NC-ND and cannot be
copied here; `math-fresh` takes its place.

`scripts/build_eval_data.py` rebuilds the first four. It draws the items with a
fixed seed and never looks at a model's answers.
