---
status: current
owns: The judge-free task evals: what they cover, how to run and compare them, how to read the result, and how to add a task.
---
# Task evals

275 fixed questions (244 without pictures) with answers a program can check. They show whether a
change to the engine, a quant or a setting costs the model anything it could do
before, and how hipEngine compares with another engine on the same file. No
model judges the answers, and nothing needs installing or downloading.

| Task | Items | What passes |
| --- | ---: | --- |
| `tools` | 76 | The right tools with acceptable arguments: one of several tools, several calls at once, no call when none fits. 12 items continue a conversation that already holds tool results. |
| `code` | 40 | The Python function returns the expected values for up to 12 hidden inputs. Needs `bwrap`. |
| `math` | 72 | The final number is right, however it is formatted. 40 items are GSM8K, which models may have memorized. 32 are our own (`fresh`), with drawn numbers and computed answers. |
| `instructions` | 56 | Every stated constraint holds: length, format, required or forbidden words. 16 items are Japanese or mix Japanese and English. |
| `vision` | 31 | A color, shape, position, count, object, text or number read from a picture. Left out when the server takes no pictures. |

## Run a comparison, step by step

This is the whole procedure for one model on `production` and `strict`. One arm
takes about 10 to 30 minutes for a 35B MoE.

1. **Check that the GPU is free.** One arm at a time: two servers at once
   distort the speeds and may not fit in memory.

   ```bash
   cat /sys/class/drm/card*/device/gpu_busy_percent; free -g; pgrep -af 'hipengine serve|llama-server'
   ```

   Do not stop a server you did not start. Ask its owner.

2. **Serve the first arm** in a second terminal or in the background, and wait
   until `/health` answers. Use the same options for every arm except the one
   under test.

   ```bash
   uv run hipengine serve --model /models/gguf/DIR --served-model-name NAME \
     --host 127.0.0.1 --port 8123 --max-context-tokens 32768 --execution-profile production
   curl -s http://127.0.0.1:8123/health
   ```

3. **Smoke test, then the full run.** The smoke test takes about a minute. If
   most of a task fails there, fix that first.

   ```bash
   R=~/eval-runs/$(date +%F)-NAME
   uv run python scripts/model_evals.py run --base-url http://127.0.0.1:8123 --model NAME \
     --limit 4 --output $R-smoke
   uv run python scripts/model_evals.py run --base-url http://127.0.0.1:8123 --model NAME \
     --output $R-production
   ```

4. **Stop your server, serve the second arm** with `--execution-profile strict`,
   and repeat the full run with `--output $R-strict`.

5. **Compare.** Check in the first two lines that each arm ran the profile you
   meant.

   ```bash
   uv run python scripts/model_evals.py compare --candidate $R-production --reference $R-strict
   ```

6. **Several models:** repeat for each, then put any number of runs side by side.

   ```bash
   uv run python scripts/model_evals.py show ~/eval-runs/*-production ~/eval-runs/*-strict
   ```

7. **Report** the counts per task, the `compare` verdict, the cost table, the
   lost items you read, the host, and anything else that used the GPU meanwhile.
   Stop your server.

### Different models

- **Reasoning:** some models cannot switch it off, so use `--reasoning low` for
  all of them. A model without a `low` level takes its nearest one. The output
  tokens per passed answer show what the reasoning costs.
- **Slow models:** `--limit 15` asks 15 evenly spaced items per task, always the
  same ones. `show` counts only the items that every run has, so a full run of a
  fast model and a limited run of a slow one can stand side by side.
- **Drafting:** some models draft only on request:
  `--extra-body '{"speculative_mtp": true}'`. The model card says so.
- **Vision:** give each model its vision file if it needs one, or `show` leaves
  the task out for all.
- **No `strict`:** some formats have no `strict` profile. The model card names
  the reference to use.

### Options

- `--tasks tools` runs a part. `--limit 4` is a smoke test, not a gate result.
- Reasoning is off by default, which keeps answers short. `--reasoning low`
  (or `medium`, `high`, `default`) raises the cap to 16,384 tokens per answer.
  A model that cannot switch reasoning off refuses to start; use `default` for
  every arm of that model.
- Requests are greedy and name nothing else, so the server's own defaults,
  drafting included, are what gets tested. `--extra-body` adds request fields.
- The same command continues an interrupted run and sends failed items again.
  It refuses when the server, the settings or the items have changed.
- llama.cpp and other OpenAI-compatible servers work the same way. Give both
  engines the same file and the same settings. For llama.cpp:
  `llama-server -m FILE.gguf --alias NAME --port 8124 -ngl 99 -fa on -c 65536 -np 8 --jinja`.

## Read the result

`compare` reports `pass`, `unclear` or `fail` per task under
[EXECUTION-PROFILES.md](../EXECUTION-PROFILES.md) §4.2. Gains offset losses
within a task. The first net loss above one item or 2%, whichever is larger,
is `unclear` (exit 3), not a failed model and not clearance to promote.
Read the lost and gained replies. For each unclear task freeze one fresh,
representative JSONL file in that task's usual format. Record its source and
hash before scoring. For example, on the corresponding server for each arm:

```bash
uv run python scripts/model_evals.py run --tasks math --items "$EXTRA" --base-url "$URL" --model "$MODEL" --output "$R-more-production"
uv run python scripts/model_evals.py run --tasks math --items "$EXTRA" --base-url "$URL" --model "$MODEL" --output "$R-more-strict"
uv run python scripts/model_evals.py compare --candidate "$R-production" --reference "$R-strict" \
  --retest-candidate "$R-more-production" --retest-reference "$R-more-strict"
```

The two arms need the same items, prompts and caps. The additional items
must have new IDs and requests. The comparison counts both samples. A loss
above the allowance on both sets fails (exit 1); a pooled loss within the
allowance passes (exit 0). Only a pooled miss without replication stays unclear.

For that task only, freeze a third representative JSONL sample with new IDs
and requests. Record its source and hash before scoring either arm. Repeat
the two `run` commands with the final file and new output directories, then:

```bash
uv run python scripts/model_evals.py compare --candidate "$R-production" --reference "$R-strict" \
  --retest-candidate "$R-more-production" --retest-reference "$R-more-strict" \
  --final-candidate "$R-final-production" --final-reference "$R-final-strict"
```

The pooled loss over all three sets decides the task: pass within the pooled
allowance, fail above it. Do not take a fourth sample or reopen a settled task.
Use the per-task results when retesting several tasks separately. An invalid
comparison exits 2. Comparing limited runs gives `screen` (exit 3, `passed: false`)
even with no losses. Limited runs cannot adjudicate a retest.

`run`, `score` and `compare` also print what the run cost: time, input and
output tokens, the share of them that came from the prefix cache and from
drafts, output tokens per second over all requests, latency and GPU energy.
"Per passed answer" sets the cost against the quality.

- The time covers whole requests, so a rate includes reading the prompt.
- One request at a time is the default: it is what a single user gets, and
  hipEngine may not draft for many requests at once. `--concurrency 8` tests a
  shared server instead. Keep it equal in all arms.
- Task columns overlap at their edges when several requests run at once, so
  their times can add up to more than `all`.
- Compare speeds only between runs on an otherwise idle computer. This is a
  mixed workload, not a benchmark: published numbers follow
  [BENCHMARK.md](../BENCHMARK.md).
- Energy is the kernel's power reading for the AMD GPUs of the computer that
  runs the script. It is left out when the server's address is another one, and
  wrong when a tunnel hides that.
- `vision` is a sanity check with drawn pictures, not photographs. Its counts per
  category say where a model stops: `size` needs correct resizing (64x64 up to
  2016x1512 and 1 to 2.8), `fine` needs detail (text of 24 and 14 pixels), which
  models with a small picture budget cannot see. If even `color` fails, suspect
  the picture path and not the model. `input tokens` shows what pictures cost.
- A run says on stderr, and in `run.json` under `skipped`, why it left out
  `vision`. A model that can see needs its `mmproj` file on many servers:
  `hipengine serve --vision-model`, `llama-server --mmproj`. `--tasks vision`
  fails when the server takes no pictures.
- A server that reports no cached or drafted tokens shows 0%.
- An answer cut off at the cap is a failure (`truncated`). Text that does not
  stop is how broken arithmetic usually shows.
- `unparsed_tool_call` means tool syntax arrived as text: look at the server's
  parser or the chat template before the model.
- `refused` means the server would not serve that request, for example because it
  cannot turn a tool's schema into a grammar. The record holds its message.
- Each failure has a short reason, and `records.jsonl` keeps the full reply.
  After fixing a scorer, `score --output DIR` judges the stored replies again.
- `production` against `strict` checks our arithmetic, and `compare` gives the
  verdict. Between different models or engines the limits are only a yardstick:
  use `show`, and treat a gap of a few items as a tie.
- hipEngine repeats itself for the same requests at once. llama.cpp does not: 5
  of 28 tool items changed their verdict with another `--concurrency`.
- `by_category` in `summary.json` splits GSM8K (`arithmetic`) from `fresh`. A
  model that does well only on the first may know it by heart.
- `gsm8k_test_184` and `gsm8k_test_611` are worded ambiguously, so a sensible
  answer can fail there.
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
