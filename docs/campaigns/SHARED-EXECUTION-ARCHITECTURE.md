---
status: current
owns: W7900 shared execution experiments, integration checks and Strix Halo handoff using Inkling 2 Mini.
---
# Shared execution: Inkling 2 Mini on W7900

Start with mainline UD-Q4_K_M and the Q8_0 DSpark draft in production. Keep the
[Strix Halo comparison](INKLING2-MINI-LOOM-OPTIMIZATION.md) separate. Share
row arithmetic and scheduling where consumers agree. Families own their
state transitions. Independent requests must never share causal history.

Use the [optimization loop](../OPTIMIZATION.md). Record a tested decision
(including a rejected mechanism) with evidence before checking an item.
Mark blockers `[~]` with a reopening condition. A diagnostic window is not
committed generation. Recalculate the budget for a 3% generation win before
using the provisional two-row milestones of 30 and 24 ms.

## A. Establish controls

- [x] Refresh ordinary, speculative, prefill-to-first-token and four-stream [baselines](../../worklog/entries/20261213T121047.336854Z-lhl-inkling2-mini-c19179.md).
- [x] Recalculate the depth-one budget: 26.23 ms to break even, 24.91 ms for 3% more throughput, including state updates.
- [ ] Profile and rank remaining costs by recoverable time.
- [ ] Inventory reusable primitives and their consumers across families.
- [ ] Make small-window timings and parity checks reproducible.

## B. Execute small windows

- [ ] Schedule two to eight rows with reusable scratch.
- [ ] Share quantized dense weights across rows.
- [ ] Project controllers and routers over small windows.
- [ ] Test multi-query attention with causal and independent rows.
- [ ] Integrate with speculative verification.
- [ ] Integrate with concurrent serving.

## C. Reuse expert weights

- [ ] Group routes on device with bounded workspace.
- [ ] Reuse duplicate expert weights across rows.
- [ ] Evaluate small-row NVFP4, Q8_0 and Q5_K execution separately.
- [ ] Fuse gate and up projections with activation.
- [ ] Fuse down projection and weighted accumulation.
- [ ] Compare packed layouts and register reuse.

## D. Reduce kernel boundaries

- [ ] Fuse residual, normalization and controller preparation.
- [ ] Fuse attention preparation, convolution and KV updates.
- [ ] Fuse output projection and downstream preparation.
- [ ] Evaluate persistent kernel groups.
- [ ] Evaluate device-driven execution schedules.
- [ ] Fuse vocabulary projection and token selection.

## E. Commit provisional state

- [ ] Extend existing speculative transaction ownership.
- [ ] Stage provisional KV without full-cache copies.
- [ ] Commit or restore exact convolution history.
- [ ] Track position and acceptance on device.
- [ ] Test rejection, partial acceptance, wrap and cancellation.

## F. Keep DSpark on device

- [ ] Consume resident target features.
- [ ] Mix and normalize features on device.
- [ ] Keep draft attention and residual arithmetic resident.
- [ ] Keep the recurrent head and vocabulary selection resident.
- [ ] Accept and commit on device.
- [ ] Evaluate adaptive depth against observed costs and acceptance.

## G. Improve prefill and concurrent throughput

- [ ] Size matrix tiles to available resources.
- [ ] Evaluate persistent grouped expert execution.
- [ ] Fuse matrix input preparation.
- [ ] Improve long-context attention.
- [ ] Reuse weights across requests.
- [ ] Optimize four-stream throughput and per-request latency.

## H. Validate and hand off

- [ ] Run production operator and model-quality gates.
- [ ] Confirm public generation and serving dispatch.
- [ ] Run regression tests for shared consumers.
- [ ] Update architecture and campaign documentation.
- [ ] Commit validated units and synchronize the branch.
- [ ] Document matched Strix Halo comparisons and hardware-specific work still needed.
