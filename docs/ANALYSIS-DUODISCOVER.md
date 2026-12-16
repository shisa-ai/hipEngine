---
status: current
owns: Research assessment of DuoDiscover for hipEngine, including proxy drift, search costs and limits of the evidence.
---
# Can cheaper benchmarks improve hipEngine's optimization process?

**Test whether a cheap benchmark keeps ranking implementations correctly.**
Our end-to-end check can reject a misleading kernel win, but it comes too late
if the benchmark has already steered us away from better implementations.
The [paired study](campaigns/DUODISCOVER.md) compares the two processes.
The [optimization playbook](OPTIMIZATION.md) defines the adopted method.

## Evidence from the paper

Agarwal et al., [DuoDiscover: Scaling Autonomous Discovery Beyond the Evaluation
Bottleneck](https://arxiv.org/html/2610.17184v1) (12 October 2026, v1), pair
an optimization target with a cheap evaluator they call a *yardstick*. It need
only rank edits correctly, not predict absolute runtime. Workers explore with
it and confirm gains on the full workload. A coordinator reallocates work,
shares findings and tests combinations of confirmed changes.

The authors' component study (§4, Table 4) covers a stratified sample of 20
SWE-fficiency tasks and 50 SOL-Exec kernels. Rows after the baseline are
cumulative. Higher is better in each column.

| Search process | Repository speedup | Kernel score (% of theoretical peak) |
|---|---:|---:|
| Claude Code, four agents | 12.85× | 69.12 |
| Add target selection | 12.71× | 69.68 |
| Add unchecked yardsticks | 10.33× | 66.91 |
| Check ranking fidelity | 13.25× | 72.57 |
| Choose targets and yardsticks together | 13.76× | 74.43 |
| Add coordination | 14.93× | 80.80 |

Unchecked proxies underperformed ordinary search on both measures. On kernels,
the authors report 16 seconds per proxy versus 14 minutes per full evaluation,
81% of candidates screened out before full evaluation, and **45% of validated
proxies later invalidated** (Table 3 and Appendix F). Those figures describe
NVIDIA B200 experiments, not expected gains on gfx1151. We have not replicated
them. If compilation or writing code dominates our elapsed time, even a very
fast proxy may buy little.

The vLLM case illustrates both the risk and the importance of defining the
objective (§3.2, Appendix D.1). Higher load reversed a short sweep's ranking;
the team rebuilt it with two arrival rates. The reported 1.92× is a geometric
mean across latency, power and throughput on eight B200s. Throughput was
unchanged. A prefill campaign must still answer its original prefill question.

## Where hipEngine could benefit

The [Qwen4 retrospective](ANALYSIS-OPTIMIZATION-GAP.md) documents time lost
to small tweaks and misapplied quality rules. It does **not** establish proxy
drift as the cause. The [experiment ledger](../benchmarks/EXPERIMENTS.md)
records a 25% GDN kernel time reduction but only 1.6% less 4K prefill time.
That can simply reflect the stage's small share. A ranking reversal between
two variants would be stronger evidence of a misleading screen.

Keep ranking stages by measured gap. Within a substantial gap, choose a cheap
replay that preserves the suspected bottleneck:

| Target | Preserve in the replay | What could reverse a ranking? |
|---|---|---|
| Dense quantized prefill | Observed projection shapes, frequencies and packing costs | A favorable square matrix hides tails or repacking |
| Routed experts | Real token counts per expert, quant layouts and rotating weights | Uniform routing or repeated cache hits favor the wrong tile |
| Attention or recurrence | Head geometry, context distribution, chunk boundaries and state traffic | Aligned inputs omit boundary work |
| Decode graphs | Whole step with launches and host gaps | Kernel totals omit dispatch savings |

The 32 MiB MALL cache on gfx1151 makes repeated small weights especially
suspect ([hardware ceilings](OPTIMIZATION.md#3-hardware-ceilings)). Reuse a
replay across models only after checking that it still predicts their results.

## How to test fidelity without adding a production gate

Appendix A.1 estimates relative noise from repeated identical snapshots using
the upper 95% confidence bound on pooled log-score standard deviation. Compare
pairs separated by more than twice that noise relative to their mean, with a
1% minimum separation. Exclude proxy ties. Kendall's τ here is concordant
minus discordant pairs divided by their total. The authors require measured
noise, at least six distinct resolved states, τ ≥ 0.5 and a one-sided
permutation test at 0.05. They recheck after every full evaluation.

Use this as a search diagnostic. Few observations mean *untested*, not failed.
Repeated tests on adaptively selected winners cannot establish general validity.
Sample rejected candidates too. When the rankings diverge, rebuild the replay
or use direct evaluations before abandoning the mechanism. Never replace the
[operator or model-quality checks](EXECUTION-PROFILES.md) with a speed proxy.

## What to test first

Measure time spent coding, compiling, screening and confirming. Try bounded
parameter sweeps within a mechanism rather than spending an agent turn on each
tile. Keep one-off scripts local; extract shared replay tools only after reuse
pays for them. Prefer direct evaluation when setup and rechecks cost more than
the full runs they replace.

Defer fleet scheduling. If the pilot shows a benefit, test transferring
confirmed findings across related shapes and combining independent wins on a
freshly profiled baseline. Serialize timings per physical GPU. The paper's
coordination results (Table 5) justify a separate test, not mixing worker count
or cross-branch hints into the first comparison.
