---
status: current
owns: Campaign K sequence, initial evidence and acceptance checks for avoidable linear and superlinear host work.
---
# K. Avoid repeated work as requests grow

**Deferred until all work already scheduled on 25 December 2026 is complete**, including slot construction, G, I and their review fixes. Keep reviewing each intervening stage normally. This plan neither starts optimization work nor asks anyone to leave a known defect unfixed for K.

## First step: review the new main from scratch

Pin the then-current `main`. Before selecting any implementation, trace a fresh request, a long continuation, a cache hit, a burst, cancellation and retirement through the current owners. Start with current profiles and call sites, not the table below. Inspect changes since `43e5d5925` for new repeated work, including validation, telemetry, retries and cleanup added by the refactors. Check sibling routes outside Qwen too.

For each operation ask **what grew, what changed, and how much was revisited?** Count items visited or bytes copied per call and calls per request. Double one dimension at a time: prompt length, output length, queue depth, active rows, retained prefixes or pool pages. Test ordinary sizes as well as long tails. Distinguish a one-time pass over required input from repeatedly walking unchanged data. Include avoidable linear scans even if they happen only once per request. Keep necessary model arithmetic and bounded small scans unless a measured cost justifies a change.

Publish a short review before implementing anything. Mark old examples fixed, still present, no longer reachable or not worth changing. Add new findings. Rank by measured contribution to request latency, throughput or memory, not complexity alone. A review that finds no worthwhile change can close K.

## Baseline examples to recheck, not a work queue

CPU operation counts on `zbook` at `43e5d5925`, no model or GPU. These probes exercise individual methods, not production traffic. They establish scaling, not user-visible slowdowns.

| Operation | Input sizes | Work observed | Question for the fresh review |
| --- | --- | --- | --- |
| `RadixCache.cancel`, one unretained path, 256-token blocks | 4,096 / 8,192 / 16,384 tokens | 34,816 / 135,168 / 532,480 node checks | Does pruning still retrace detached ancestors? Check shared descendants and unrelated borrowers. |
| `RadixCache.stats`, same tree before cancellation | Same lengths | 4,097 / 8,193 / 16,385 node checks per read | How often does serving count the entire tree? Would a live count stay correct across split, retain, release and failed insert? |
| `ResidentBatchScheduler.submit`, distinct IDs, no draining | 256 / 512 / 1,024 requests | 32,640 / 130,816 / 523,776 pending entries visited in total | Are queues this deep in practice? Compare indexed membership with today's duplicate check, preserving order, cancellation and rollback. |
| `Qwen4ExpResidentServingRunner._visible_ids`, called once per growing output | 256 / 512 / 1,024 tokens | 32,896 / 131,328 / 524,800 token references in returned tuples in total | Does publication need the complete immutable history before the final event? Preserve stops, UTF-8, logprobs and already published data. |

Reproduce the counts at the baseline with `uv run python` from the repository root. Adapt the instrumentation to the current owners when K starts.

```python
from collections import deque
from types import SimpleNamespace
from hipengine.generation.batch_scheduler import ResidentBatchScheduler
from hipengine.generation.qwen4_exp_gguf import Qwen4ExpResidentServingRunner
from hipengine.kvcache.radix import RadixCache, _RadixNode

class Queue(deque):
    visits = 0
    def __iter__(self):
        for item in super().__iter__():
            self.visits += 1
            yield item

for n in (256, 512, 1024):
    scheduler = ResidentBatchScheduler(capacity=1)
    scheduler._pending = Queue()
    row = SimpleNamespace(generated_ids=[])
    copies = 0
    for i in range(n):
        scheduler.submit([1], max_new_tokens=1)
        row.generated_ids.append(i)
        copies += len(Qwen4ExpResidentServingRunner._visible_ids(None, row, None))
    print(n, scheduler._pending.visits, copies)

original = _RadixNode.live
for n in (4096, 8192, 16384):
    cache = RadixCache(block_size=256)
    cache.insert(1, range(n), range(n // 256))
    visits = [0]
    def count(node):
        visits[0] += 1
        return original.fget(node)
    _RadixNode.live = property(count)
    try:
        _ = cache.stats
        reads, visits[0] = visits[0], 0
        cache.cancel(1)
        print(n, reads, visits[0])
    finally:
        _RadixNode.live = original
```

Other leads from source only: `kvcache/global_pool.py` sorts free pages for placement and can repeat the search under pressure; `kvcache/radix.py` stores growing block tuples at successive boundaries; `speculative/dflash2_cycle.py` copies output history for each update while `generation/feature_draft.py` consumes a suffix. Check actual call frequency, storage lifetime and whether snapshots escape before replacing a copy with a view.

### From the shared prefix store

Read in `kvcache/prefix_store.py` and its callers after `792b03ee6`; nothing measured. Its stores may stay small enough for these to be fine.

| Operation | Today |
| --- | --- |
| NemoChonk saving checkpoints | Hashes the prompt from its beginning at each 512-token checkpoint, so the work grows with the square of the prompt length |
| `prefix_keys` | Builds the whole token and tag array on each call. Hy4 calls it to look up and again to save |
| `PrefixStore.find` | Scans all entries for candidate lengths |
| `PrefixStore.evict` | Scans all entries for the oldest one that nothing continues |
| `PrefixStore._touch` | Walks the whole parent chain |
| Muse Glimmer's draft restore | Puts each block at the front of a list |

### From Qwen's retention

Read in `kvcache/prefix_store.py` and `generation/qwen35_gguf.py` when campaign L changed them; nothing measured. All of it runs when a prompt ends or when memory runs short.

| Operation | Today |
| --- | --- |
| `eviction_order` | Compares every stored prefix with every stored turn. The last token rules most pairs out, and the rest compare their whole history. The rule needs only the parent of each prefix, which a radix tree or a chain of digests has. A pool short of pages asks for one prompt at a time and computes the order again each time |
| `_trim_prefix_snapshots` and `_settle_stored_state` | Count the owners of all stored state again after each eviction, so dropping many prompts grows with the square of their number |
| `keep_stored_prefixes` | Collects the pages of all stored prompts for each growth decision |

## Acceptance for a retained change

- Reproduce the growth with a deterministic test before the change. Count operations rather than gating on noisy elapsed time. Check small, large and irregular inputs, plus cancellation, failure, reuse and two users of shared state.
- Change one mechanism at its owner. Charge index maintenance, peak memory and invalidation against any saved scans. Keep event ordering, request isolation, admission decisions and numerical schedules intact.
- Follow [Optimization](../../OPTIMIZATION.md) and [Testing](../../TESTING.md). Compare matched runs through `hipengine.LLM.generate()` or `hipengine serve`, verify the selected route and work completed, and record short-request regressions as well as long-request gains. Keep only demonstrated benefits. Document skips and the next check for each unresolved case.
