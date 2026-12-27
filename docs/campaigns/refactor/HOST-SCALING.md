---
status: current
owns: Campaign K sequence, initial evidence and acceptance checks for avoidable linear and superlinear host work.
---
# K. Avoid repeated work as requests grow

**Status, 27 December 2026:** reviewed on `503d2bff3`. One change was worth making, and is [made](#what-was-changed): Qwen 4's draft checks on gfx1151 are replayed, for 9 to 22 % more tokens per second through the server. The host work this campaign was planned for (prefix lookup, eviction, admission, stop rules) costs at most 2 % of any run measured, and stays as it is.

## Review of 27 December 2026

Three servers on `zbook` (gfx1151, 32 threads), nothing else running: Qwen4-35B-A3B UD-Q4_K_XL, NemoChonk Nano and Qwen3.6-35B-A3B UD-Q4_K_M. Each took a fresh prompt of 6,500 tokens, the same prompt again, an answer of 1,024 or 3,072 tokens, 32 different prompts at once, 64 prompts with a common beginning of about 3,000 tokens, and 32 clients that leave after two tokens. A sampler outside the process recorded where the serving thread was, 250 times a second. Single operations were timed on their own, without a model.

**Time in Python isn't lost while the GPU still has work.** With 32 requests at once the driver's counter showed the GPU 89 % busy on Qwen3.6 and 98 % on NemoChonk. Only a host that the GPU waits for can cost speed, so the ranking goes by what a change brought, or could bring at most.

| Rank | Host work | Measured | Decision |
| --- | --- | --- | --- |
| 1 | Qwen 4 on gfx1151 checks its drafts with single launches | 27 of 35 ms per token are launches and Python. With a replayed graph: **+12 to 13 % tokens per second** | Change it now |
| 2 | Qwen 4 without drafts, in a server with several slots, also decodes with single launches or segments | A server with one slot replays the whole step: 32.5 → 35.9 tokens per second (+10 %) | Not in K. A graph holds the addresses of one slot, so this is new work, and the server drafts by default |
| 3 | Qwen3.6 with 32 requests at once | Python and launches 40 % of the time, but the GPU is 89 % busy: at most about 11 % to gain | Not in K |
| 4 | Qwen 4 plans admission again before each step, and compares the waiting prompts each time | 1.25 of 79 s with 64 prompts that share a beginning (1.6 %), 6 ms of 30 s with 32 different ones | Leave. It would go if Qwen 4 used the shared `PromptReuse.later` |
| 5 | Find, name and store the beginnings of a prompt (`PromptReuse.begin`) | 3 to 4 ms per request at about 3,000 tokens, at most 0.4 % of a run | Leave |
| 6 | Choose what to evict | 0.3 ms with 64 stored prompts, 4.6 ms with 256, 18 ms with 512 | Leave. One choice per prompt that has to go, next to seconds of reading a prompt. Not measured in a server with hundreds of stored prompts |
| 7 | Stop sequences, `held_tokens` | Per token: 0.002 ms for 4 of 4 tokens, 0.04 ms for 4 of 64, 1.7 ms for one of 1,024 | Leave |

### 1. Qwen 4 checks its drafts launch by launch

A round drafts four tokens and checks them with the token before, so five rows. The check launches hundreds of kernels (726 for four rows in a trace on the W7900). On gfx1100 they are recorded once and replayed. On gfx1151 the same code never ran, for two reasons that have nothing to do with the GPU: the condition asks for a Q5_K kernel that only the gfx1100 plan selects, and it accepts three or four rows only, as gfx1100 drafts at most three tokens.

Tried in a copy, with both conditions widened:

| | Today | Replayed |
| --- | ---: | ---: |
| Check of 5 rows, at 500 / 1,900 / 2,900 tokens | 70.7 / 69.7 / 71.1 ms | 60.1 / 58.6 / 60.7 ms |
| Answer of 256 tokens, prompt of about 440 tokens | 37.6 tokens/s | 42.1 tokens/s |
| The same, another prompt of that length | 40.1 tokens/s | 45.2 tokens/s |
| The same, prompt of about 2,700 tokens | 54.8 tokens/s | 62.0 tokens/s |

Answers went through the server in the order old, new, new, old, twice each per process. All texts are the same.

**Up to 2,051 tokens the replay is bit for bit what runs today. Beyond, it isn't.** There attention picks blocks of the context by score. Single launches score them with an FP16 kernel, the graph with the FP32 one that FP16 stands in for. Where two blocks score almost the same, another one can be picked, and logits moved by up to 1.8. With the FP32 kernel in the single launches too, both agree bit for bit (2 and 4 rows). So the change needs the quality check for long prompts, not only a comparison of texts.

Recording costs 60 to 140 ms (3 and 4 rows), once per number of rows, attention mode and server process.

### What was changed

- **Every width is replayed on both GPUs**, from two rows on, in the production profile. A graph is recorded with the eighth check of its kind, because recording costs about as much as ten to fifteen replays save. The rare widths at the end of an answer never get there.
- **A check scores blocks like plain decoding**, replayed or not, with the FP32 kernel. So an answer doesn't depend on which graphs a server has recorded.
- **The graph scores as many blocks as the context needs, rounded up to a power of two.** The trial scored the whole capacity. In a server with room for 131,072 tokens, that took 15 of the 19 ms again.
- **FP32 scores for 5 to 15 rows** use the fast kernels, up to four rows at a time. The bits are the same. Twelve layers at 32,768 blocks take 2.2 ms instead of 15.1.

| Through the server, 40,960 tokens of context | Before | Now |
| --- | ---: | ---: |
| 256 tokens after a prompt of 437 | 38.2 to 38.9 tokens/s | 41.8 to 47.3 tokens/s |
| 256 tokens after a prompt of 2,727 | 55.4 to 56.1 tokens/s | 61.9 to 67.6 tokens/s |
| 256 tokens after a prompt of 14,198, another text | 28.7 to 29.0 tokens/s | 34.8 to 36.9 tokens/s |
| First 32 tokens of a new server | 0.96 s | 1.07 to 1.15 s |
| 32 tokens from then on | 0.86 to 0.91 s | 0.69 to 0.79 s |
| One check, 69,000 tokens deep | 73.1 ms | 65.8 ms |

Each speed is the mean of four answers in two processes, in the order old, new, new, old. The ranges are two such runs an hour apart, the faster one still without the last change, which only long contexts use. **The gain depends on the power the machine allows.** Right after the slower run the GPU drew 35 W with the old code and the new, at 1,510 MHz and about 1,200 MHz: it no longer waits for the host.

**Quality.** Over 800 tokens of this repository's documentation, 2,600 to 24,000 tokens deep, the checks' loss is 0.003 nats per token above plain decoding. It was 0.005 with the FP16 scores. The top token agrees with plain decoding in 95.6 % (94.9 %). Of the numbers that the four [long retrieval prompts](../../../benchmarks/prompts/qwen4exp-long-retrieval-v1.jsonl) ask for, 32 of 32 are right with drafts, before and after, with thinking and without.

`tests/test_live_qwen4_verify_replay.py` compares logits, hidden rows, the step after a partial commit and a separate drafter's inputs with single launches, bit for bit: 2 to 8 rows, at 512 to 8,190 tokens.

### The examples from 25 December

| Example | Today |
| --- | --- |
| `RadixCache.cancel` and `.stats` | No longer reachable. Campaign L removed the class |
| `ResidentBatchScheduler.submit` | Still compares with all that wait. 1,024 requests cost 22 ms in total: not worth a change |
| `Qwen4ExpResidentServingRunner._visible_ids` | Fixed. Three calls per answer instead of one per token |
| Sorting free pages in `global_pool.py` | In no sample, also with 64 requests. Looking a page up in the same file takes 0.5 % |
| `prefix_keys`, `find`, `_touch`, `evict` | Still present, see ranks 5 and 6 |

### Outside this campaign

A check of five rows takes 71 ms and one of four 55 ms, because several kernels for few rows end at four. Whether three drafts beat four on the 35B model hasn't been measured on gfx1151. That belongs to [the next optimization campaign](../POST-REFACTOR-OPTIMIZATION.md).

## How the review was to be done

Pin the then-current `main`. Before selecting any implementation, trace a fresh request, a long continuation, a cache hit, a burst, cancellation and retirement through the current owners. Start with current profiles and call sites, not the table below. Inspect changes since `43e5d5925` for new repeated work, including validation, telemetry, retries and cleanup added by the refactors. Check sibling routes outside Qwen too.

For each operation ask **what grew, what changed, and how much was revisited?** Count items visited or bytes copied per call and calls per request. Double one dimension at a time: prompt length, output length, queue depth, active rows, retained prefixes or pool pages. Test ordinary sizes as well as long tails. Distinguish a one-time pass over required input from repeatedly walking unchanged data. Include avoidable linear scans even if they happen only once per request. Keep necessary model arithmetic and bounded small scans unless a measured cost justifies a change.

Publish a short review before implementing anything. Mark old examples fixed, still present, no longer reachable or not worth changing. Add new findings. Rank by measured contribution to request latency, throughput or memory, not complexity alone. A review that finds no worthwhile change can close K.

## Baseline examples of 25 December

What became of them is [above](#the-examples-from-25-december).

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

Read in `kvcache/prefix_store.py` and its callers after `792b03ee6`. Only the eviction was measured. Its stores may stay small enough for these to be fine.

| Operation | Today |
| --- | --- |
| `prefix_keys` | Builds the whole token and tag array on each call. The coordinator calls it once to look up and once to name all beginnings of a prompt |
| `PrefixStore.find` | Scans all entries for candidate lengths |
| `PrefixStore.evict` | Orders all entries that nothing continues, for each one it drops: 0.7 ms with 128 stored prompts and 7 ms with 512, measured on `zbook` |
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
