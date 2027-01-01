---
status: current
owns: Operational checklist for refreshing published benchmark rows, including gfx1151 release-rate and MTP runs, environment setup, version capture, artifact assembly, registry rollup, and validation.
---
# Benchmark refresh checklist

Use this after a release or a relevant code change when `scripts/bench_status.py`
reports `REFRESH` or `REVIEW` for rows you intend to republish. Policy lives in
[`../BENCHMARK.md`](../BENCHMARK.md); host/harness notes live in
[`BENCHMARK-HARNESS-NOTES.md`](BENCHMARK-HARNESS-NOTES.md).

## 1. Scope and target commit

- [ ] `git status -sb` is clean; sync with `git fetch --tags origin` and
      `git pull --ff-only`.
- [ ] Record the exact target commit (`git rev-parse HEAD`). Verify any commit
      you mean to include is in the history since the last measurement
      (`git log --oneline <last-measured>..HEAD`), including post-tag commits.
- [ ] List affected rows:
      `python3 scripts/bench_status.py --host gfx1151 --details`.
      A post-tag commit gets `release: "unreleased"`; do not rewrite an older
      measurement's commit to look like the new target.
- [ ] If you need to edit docs or scripts while benchmarks run, create a clean
      detached worktree at the target commit and point `REPO_ROOT` there. The
      timing drivers assert `git status --porcelain` is empty; never measure a
      dirty tree.
- [ ] Verify every model and draft path exists before launching. Use the exact
      checkpoint revision from the prior artifact or a freshly recorded model
      identity.

## 2. Host state (gfx1151 / Radeon 8060S)

- [ ] AC online: `cat /sys/class/power_supply/ACAD/online` must be `1`.
- [ ] Activate and verify the power profile:
      `sudo tuned-adm profile accelerator-performance`.
      Check `tuned-adm active` shows
      `Current active profile: accelerator-performance`,
      `cat /sys/firmware/acpi/platform_profile` is `performance`, and all CPU
      governors are `performance`
      (`grep . /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c`).
      GPU DPM policy is `auto`.
      If the `tuned` daemon is inactive, `sudo systemctl start tuned` first.
      An inactive daemon leaves `powersave` governors; that drift shifts
      published rates by 1.5–4.5% (see the 2026-10-03 entry in
      [`../../benchmarks/CHANGELOG.md`](../../benchmarks/CHANGELOG.md)).
- [ ] GPU is idle: `fuser -v /dev/kfd` is empty. Serialize runs with
      `flock`; the wrapper waits 4 s, requires `gpu_busy_percent < 10` before
      start, and aborts above 116 GiB of sampled GTT + VRAM + RSS.
- [ ] Do not run other GPU benchmarks, agents, or tests concurrently.

## 3. TheRock 10.2 environment

- [ ] Use the latest TheRock 10.2 environment:
      `THEROCK_PY=~/miniforge3/envs/therock102/bin/python3`.
      The `therock` env is also 10.2; do not use
      `therock10-staging-20260828` (10.0).
- [ ] Verify the stack before measuring:
      - `"$THEROCK_PY" -m rocm_sdk version` → `10.2.0`
      - `"$THEROCK_PY" -m rocm_sdk targets` includes `gfx1151`
      - `importlib.metadata.version("rocm")` → `10.2.0`
      - `$ROOT/bin/hipcc --version` → `HIP version: 7.17.26434-0000000`,
        AMD clang `24.0.0git`
      - `$ROOT/bin/rocm-smi --showdriverversion` →
        `Driver version: 7.3.8-1-cachyos`
      - `uname -r` → `7.3.8-1-cachyos`
      - `$ROOT/bin/rocminfo` shows `gfx1151` / `AMD Radeon 8060S Graphics`
- [ ] Use the hermetic environment (or `scripts/run_gfx1151_bench.sh`):

      ```bash
      ROOT=$("$THEROCK_PY" -m rocm_sdk path --root)
      env -i HOME="$HOME" USER="$USER" LOGNAME="$USER" SHELL=/bin/bash TERM=xterm \
        PATH="$ROOT/bin:$(dirname "$THEROCK_PY"):/usr/local/bin:/usr/bin:/bin" \
        LD_LIBRARY_PATH="$ROOT/lib:$ROOT/../_rocm_sdk_core/lib:$ROOT/../_rocm_sdk_libraries/lib" \
        HIP_PATH="$ROOT" ROCM_PATH="$ROOT" HIP_LIB_PATH="$ROOT/lib" HIP_INCLUDE_PATH="$ROOT/include" \
        HIPENGINE_HIP_ARCH=gfx1151 HIPENGINE_COMPILER_VERSION_FILE="$LOGDIR/hipcc.txt" \
        PYTHONPATH="$REPO_ROOT" OPENBLAS_NUM_THREADS=1 \
        "$THEROCK_PY" -u "$SCRIPT" "$@"
      ```

- [ ] Capture the environment with
      `scripts/bench_host_env.py --output "$LOGDIR/environment.json"` (the
      wrapper runs this automatically). It records host/kernel, driver,
      ROCm SDK version/targets/root, full `hipcc` version, GPU and memory
      sysfs, power/tuned/governors, Python version/executable, package
      versions, selected environment variables, and repository commit/dirty
      state. Include the manifest or its key fields in the results README.
- [ ] Confirm `PYTHONPATH` selects the checkout, not an installed wheel:
      `python -c 'import hipengine; print(hipengine.__file__)'` must print
      `$REPO_ROOT/hipengine/__init__.py`. The TheRock env may carry an older
      `hipengine` distribution (for example 0.9.1) whose metadata is unrelated
      to the checkout being measured.
- [ ] Record `GPU_MAX_HW_QUEUES` as unset unless deliberately comparing queue
      policies. hipEngine applies `GPU_MAX_HW_QUEUES=2` on gfx1151 before
      loading `libamdhip64` (`hipengine/kernels/backends.py`).

## 4. Run the matrix

- [ ] Plain AR release rates: run the committed release script from the
      latest `benchmarks/results/<date>-gfx1151-release/` artifact (for
      example `2026-12-22-gfx1151-release/halo.py`) for keys
      `q4, moe, ud, paro, dense, flash, gemma, muse, nemo, ornith`, then
      `finite.py` for the independent finite-logits check. Workload: 512
      prompt tokens from the four canonical categories, 129 greedy outputs
      (128 transitions), EOS ignored, 4096 context, capacity 1, prefix cache
      off, MTP off, one warmup plus three measured visits per category.
      Report the median of the 12 measured rates; review any relative stdev
      above 5%.
- [ ] Speculative rows: run the committed drivers from the latest
      `benchmarks/results/<date>-gfx1151-mtp/` artifact (for example
      `2026-12-22-gfx1151-mtp/`):
      - `w7900.py ornith|dense <model> <out> --mtp`
      - `w7900.py ud <Qwen3.6-35B-A3B-UD-Q4_K_M.gguf> <out> --mtp`
      - `w7900.py packed <Inkling-2-Mini-UD-Q4_K_M.gguf> <out> --dspark <dspark-Q8_0.gguf>`
      - `extra.py q4-mtp <Qwen4 dir> <out> <mtp-Qwen4-Q8_0.gguf>`
      - `muse.py muse <Muse model> <out> <dflash-Q4_K_M.gguf>`
        This driver fixes the budget at 4 drafts, which turns off the 16-row tree
        of the default settings. On the zbook that gave 32.6 instead of 48.8 tok/s.
        Decide which one to publish and say so in the results.
      - `gemma.py gemma <Gemma model> <out> <mtp-gemma-Q8_0.gguf>`
      - `flash.py q4-mtp <Flash dir> <out> <mtp-Flash-Next-Q8_0.gguf>`

      Same 512/129 workload, prefix cache off, capacity 1. Verify draft
      proposals and acceptances are positive and repeated output hashes match.
      Speculative rates are independent throughput rows, not paired speedups.
- [ ] NemoChonk's 24-token prefill/MTP bench and quality gate are separate
      artifacts (`scripts/nemochonk_bench.py`,
      `scripts/nemochonk_quality_gate.py`), not part of the 18 release/MTP
      registry rows; run them when the published card numbers need refresh.
- [ ] Use fresh output paths. Drivers assert the destination does not exist;
      run sequentially rather than in parallel.

## 5. Assemble and publish

- [ ] Save artifacts under `benchmarks/results/<date>-gfx1151-release/`
      (`rates.json`, committed drivers, `README.md`) and
      `benchmarks/results/<date>-gfx1151-mtp/` (`rates.json`, committed
      drivers, `README.md`). Include model path/revision/weights, logits
      check, host/environment manifest, commit, `dirty: false`, and exact
      commands. Recorded commands must point at committed repo scripts, not
      `/tmp`.
- [ ] Import measurement records with
      `python3 scripts/bench_registry_import.py --artifact benchmarks/results/<date>-gfx1151-release/rates.json --date <date> --host gfx1151 --write`
      and the same for the MTP artifact. Mark superseded old IDs in
      `benchmarks/registry/benchmarks.json`. Verify with
      `python3 scripts/bench_status.py --host gfx1151 --details`: new rows at
      the measured commit are `MEASURED`; superseded rows are `HISTORICAL`.
- [ ] Regenerate tables:
      `python3 scripts/bench_tables.py --write` and
      `python3 scripts/sync_benchmark_readme.py --write`, then verify both with
      `--check`.
- [ ] Update `benchmarks/README.md` prose/tables (Strix Halo release
      measurements), `benchmarks/CHANGELOG.md` (one dated line per refresh:
      model, quant, workload, old → new, delta, artifact), and any model
      card/API tables that cite the refreshed numbers. Do not edit the root
      `README.md` unless the lead asked (AGENTS.md).
- [ ] Validate:
      `python3 scripts/check_published_command_drift.py --repo .`,
      `python3 scripts/check_artifact_provenance.py --show-warnings`,
      `python3 scripts/check_envs_docs.py`,
      `python3 scripts/docs/check_all.py`,
      `python3 -m compileall -q hipengine tests scripts`,
      `bash -n scripts/run_gfx1151_bench.sh`,
      `uv run pytest -q tests/test_unit_scripts_bench_host_env.py`, and targeted
      integration tests such as
      `uv run pytest tests/test_integration_benchmark_readme_sync.py`.
- [ ] Commit explicit paths (never `git add .`); remove any temporary
      worktree; confirm `git status -sb` is clean.

## Common confusion

- `scripts/run_gfx1151_readme_refresh.sh` is the older comparison-sweep
  wrapper (`therock` env, six context shapes, llama.cpp lanes). It is not the
  512/129 release-rate protocol; use `scripts/run_gfx1151_bench.sh` and the
  committed `halo.py`/MTP drivers for the release rows.
- `hipcc`, `rocminfo`, and `rocm-smi` live under `$ROOT/bin` in TheRock; add
  `$ROOT/bin` to `PATH` or the probes report missing tools.
- The env's installed `hipengine` metadata can differ from the checkout. The
  imported module path (`hipengine.__file__`) is the source of truth.
- `halo.py` and the MTP drivers require a clean worktree and a fresh output
  path. Run them from the repository root with `PYTHONPATH` set to that
  checkout.
