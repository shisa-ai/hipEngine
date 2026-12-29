---
status: current
owns: The judge-free task evals: what they cover, how to run and compare them, how to read the result, and how to add a task.
---
# Task evals

212 fixed questions with answers a program can check. They show whether a
change to the engine, a quant or a setting costs the model anything it could do
before, and how hipEngine compares with another engine on the same file. No
model judges the answers, and nothing needs installing or downloading.

| Task | Items | What passes |
| --- | ---: | --- |
| `tools` | 76 | The right tools with acceptable arguments: one of several tools, several calls at once, no call when none fits. 12 items continue a conversation that already holds tool results. |
| `code` | 40 | The Python function returns the expected values for up to 12 hidden inputs. Needs `bwrap`. |
| `math` | 40 | The final number is right, however it is formatted. |
| `instructions` | 56 | Every stated constraint holds: length, format, required or forbidden words. 16 items are Japanese or mix Japanese and English. |

## Run

Start one server per arm, then:

```bash
python3 scripts/model_evals.py run --base-url http://127.0.0.1:8000 --model NAME --output ~/eval-runs/strict
python3 scripts/model_evals.py run --base-url http://127.0.0.1:8000 --model NAME --output ~/eval-runs/production
python3 scripts/model_evals.py compare --candidate ~/eval-runs/production --reference ~/eval-runs/strict
```

- `--tasks tools` runs a part. `--limit 4` is a smoke test, not a gate result.
- Reasoning is off by default, which keeps answers short. `--reasoning low`
  (or `medium`, `high`, `default`) raises the cap to 16,384 tokens per answer.
  A model that cannot switch reasoning off refuses to start; use `default`.
- Requests are greedy and name nothing else, so the server's own defaults,
  drafting included, are what gets tested. `--extra-body` adds request fields.
- Qwen4-35B-A3B UD-Q4_K_XL on gfx1151 took 20 minutes on `production` and 27 on
  `strict` with `--concurrency 8`.
- The same command continues an interrupted run and sends failed items again.
  It refuses when the server, the settings or the items have changed.
- llama.cpp and other OpenAI-compatible servers work the same way. Give both
  engines the same file and the same settings.

## Read the result

`compare` fails a task that loses more items than the limit in
[EXECUTION-PROFILES.md](../EXECUTION-PROFILES.md) section 4.2: one item, or 2%
if that is more. Gains offset losses. It refuses runs with different items,
prompts or caps.

- An answer cut off at the cap is a failure (`truncated`). Text that does not
  stop is how broken arithmetic usually shows.
- `unparsed_tool_call` means tool syntax arrived as text: look at the server's
  parser or the chat template before the model.
- `refused` means the server would not serve that request, for example because it
  cannot turn a tool's schema into a grammar. The record holds its message.
- Each failure has a short reason, and `records.jsonl` keeps the full reply.
  After fixing a scorer, `score --output DIR` judges the stored replies again.
- Greedy answers can flip on rounding alone. Read the `lost` items before
  acting on a difference of two or three. `p` is the exact McNemar test over all
  tasks: six losses without a gain are the fewest that reach 0.05.

This is a check for losses, not a leaderboard. The items are subsets, so the
pass rates cannot be set beside published scores.

## Add a task

Commit the items to `benchmarks/evals/`, write one `score(item, reply)`
function, and add a line to `hipengine/benchmark/evals/tasks.py`. The runner and
the report need no change. Sources and licences are in
[`benchmarks/evals/README.md`](../../benchmarks/evals/README.md).
