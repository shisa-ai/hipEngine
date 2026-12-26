---
status: current
owns: Campaign L sequence, inventory of prompt reuse and the tests that close it.
---
# L. Prompt reuse as a property of the engine

**Objective.** A model that uses a supported KV storage strategy inherits safe, enabled prefix reuse without implementing any cache policy. Model code is needed only for state that the shared strategy cannot represent.

The engine decides when a prefix is reused. The storage strategy decides how reusable state is kept. The model describes the extra state its architecture needs.

`792b03ee6` gave Hy4, Muse Glimmer and NemoChonk one store: names by content, longest match, budget and eviction. Each of them still configures, looks up, schedules checkpoints, restores and cleans up on its own. The review of that merge asked for this campaign.

## Stages

| Stage | Work | Stop when |
| --- | --- | --- |
| **P1. Ownership** | [Complete](#what-p1-changed) | A competing restore, clear, eviction or failed save cannot lose ownership |
| **P2. Inventory** | [Complete](#what-exists). Every implementation, over the models and routes | Each difference has a reason in the architecture or is a candidate for extraction |
| **Retention** | [Complete](#retention-follows-memory) for Qwen GGUF. The first part of P3, and now a rule of the coordinator | How many prompts stay depends on memory and reuse, not on request slots |
| **P3. Coordinator** | Complete for the target of every family that stores prompts. One owner for configuration, lookup, checkpoint positions, memory pressure and reporting. [Hy4, Muse Glimmer](#the-first-two-families), [NemoChonk](#nemochonk-and-the-parts-of-a-state), [Qwen GGUF's paged path](#qwen-gguf-on-shared-pages), [Qwen 4](#qwen-4-on-copied-rows), [DMS](#dms-on-the-host) and [DFlash2](#dflash2-with-the-target) use it, and so do [all drafters](#a-drafter-may-be-behind) | Generators no longer implement common policy |
| **P4. Storage strategies** | [Complete](#what-closes-p4). [Shared pages and copied blocks](#nemochonk-and-the-parts-of-a-state), [shared segments and storage on the host](#qwen-4-on-copied-rows), [compact snapshots](#dms-on-the-host) and [sliding windows](#hy4s-sliding-windows) behind one contract, with [one life cycle](#the-life-of-a-stored-state) | The existing strategies work without their own coordination |
| **P5. Drafting providers** | [Complete](#a-drafter-may-be-behind). A drafter may know less of a prompt than its target, and says what it needs to go on. Every drafter that shares its target's session does this: those of Qwen GGUF, DMS, Muse Glimmer, NemoChonk and Qwen 4 | Drafting does not turn off reuse of the target's state |
| **P6. Inheritance** | [Complete](#a-model-without-a-line-about-prefixes). A model states where its K/V cache is and how to read tokens. A shared loop does the rest | An ordinary new model reuses prompts with no prefix code |
| **P7. Qualification** | [Complete](#what-p7-checked) for four models with real weights. Direct, resident, streaming and server routes, under concurrency and memory pressure | Correct output, real reuse, safe eviction and true accounting |

P3 to P5 overlap, and work done in one of them is not repeated in another. What counts is the last column.

Take Hy4 and Muse Glimmer as the first pair. NemoChonk is the counterexample with recurrent state. Qwen's paged and DMS paths check that the contract is not just a wrapper around copied blocks. Do not force one physical representation on all of them.

Every fix or stage lands alone, and the default path keeps working after each.

## What P1 changed

| Finding | Correction |
| --- | --- |
| Turning the cache off in Muse Glimmer or NemoChonk could free blocks that a restore was reading | Configuration, clearing and shutdown take the generator's lock, as in Hy4. NemoChonk's resident steps take it too. Turning the cache off also empties the drafter's store |
| A NemoChonk save that failed late kept its memory and pages, with no entry to evict | Each hold is on the entry as soon as it exists. A failure releases all of them |
| When one release failed, `clear` lost the other entries, and `remove` stopped counting the entry | The store tries every entry. One that fails can no longer be matched, still counts in its bytes and is tried again by the next `clear`. The first error is raised |
| Any `RuntimeError` counted as a lack of memory, also a device fault | `is_out_of_memory` in `core/failure.py` recognizes only a real shortage. Everything else is raised |

`test_unit_prefix_store.py`, `test_unit_nemochonk_prefix.py` and `test_unit_muse_glimmer_prefix_reuse.py` cover each case and fail on the old code. No ordinary server request is known to reach the first one, because the engine loop is the only driver.

The lock is enough while one thread runs a model. The general answer is the lease that the [coordinator](#one-coordinator) uses.

## Retention follows memory

Qwen GGUF kept one finished prompt per request slot. Eight agents that took turns on a default server never found their last turn. A higher count alone did not help: at 64, seven snapshots of 159 MB filled the limit of 1 GiB, and the oldest one, evicted first, was always the next one needed.

| Rule | Where |
| --- | --- |
| The limit is a quarter of the memory that is free once the weights are loaded, from 1 to 32 GiB. An operator can still set a count or a size | `stored_prefix_budget` |
| An earlier turn goes before any conversation's latest turn. A beginning that several conversations share counts as a latest turn | `eviction_order` |
| A pool short of pages grows and keeps stored prompts, while they are within the limit and half of the pool's budget stays for requests. Otherwise one prompt goes, and the pool looks again | `GlobalDeviceKVPool` |
| All state on the device counts in the pool's budget, less what context sizing set aside. Sizing records that amount, and nothing that is stored later changes it. Pages and scratch memory of requests go before stored state | `_settle_stored_state` |
| A long prompt no longer needs its pages in one run | Admission |

The review of this change found that an evicted state stopped counting while its memory waited for the next capture. Now idle memory beyond what sizing set aside goes back to the device first, and memory in quarantine counts until it is free. A scratch allocation that competes for it is the regression test.

A second review found that the amount set aside was worked out from the largest state seen so far. A drafter's checkpoint on the device or the padding of an arena raised it, and memory that sizing had never left out was not charged. It is now the number that sizing used. The live test does not trust that record: it sizes the context once more without the cache and compares.

Four quantities stay apart, in the rules and in the server's report. A strategy may add them up where its hardware allows it, but the shared policy must not:

| Quantity | Report | Limit |
| --- | --- | --- |
| State on the device | `retained_checkpoint_owner_device_bytes`, `idle_state_device_bytes` | A quarter of the free device memory |
| Drafters' copies, and for DMS all stored state, on the host | `retained_host_bytes` | A quarter of the available host memory, from 1 to 8 GiB |
| Pages that stored prompts occupy | `retained_kv_bytes` | With the state on the device |
| Pages that dropping all of them frees now | `reclaimable_kv_bytes` | None. A page that a request uses is not in it |

Measured on gfx1151 (`zbook`), default server with four slots, eight agents in turn, prompts of 2,000 to 3,300 tokens, 24 tokens of output, old and new code back to back:

| Second turn of all eight | Before | After |
| --- | --- | --- |
| Qwen3.8-27B: tokens from the cache, of 20,856 | 0 | 17,664 |
| Time | 109.2 s | 33.5 s |
| Mean time to first token | 11.6 s | 2.1 s |
| Qwen3.6-35B-A3B: tokens from the cache, of 20,520 | 0 | 17,408 |
| Time | 35.9 s | 12.7 s |
| Mean time to first token | 3.5 s | 0.6 s |

All texts of these agents were the same before and after. A cold prompt takes the same time on scattered pages as on one run (for two lengths, 1.8 s and 5.0 s on Qwen3.6-35B-A3B, and 6.3 s and 10.7 s on Qwen3.8-27B), with the same tokens. INT8 storage gives the same tokens too, but has to use a slower route there.

Twelve agents at once on Qwen3.6-35B-A3B, three turns, 37 requests:

| Memory for the pool | Refused before | Refused now | Prompt tokens from the cache |
| --- | --- | --- | --- |
| 1,100 MiB | 4, because no free run was long enough | 0 | 22,784 of 95,608 |
| 2,500 MiB | Not measured | 0 | 54,272 of 95,608 |

With 1,100 MiB 34 of the 37 texts equal those of a server without the cache, and with 2,500 MiB 33. Two servers without it agree on 33, because requests that run at once share batches.

`test_live_gguf_prefix_memory.py` keeps these workloads: eight agents in turn, a conversation that branches, and twelve at once that need more than the budget. At rest it compares the pool's account with the memory that is allocated, and a stored conversation then has to draft as it does on an empty cache.

Not measured: gfx1100. On a card with little free memory the rules fall back to what it did before, but keep more than one prompt per slot if they fit into 1 GiB.

## What exists

Read from the code on 26 December 2026.

| Family | State | Store | Checkpoints | Limit |
| --- | --- | --- | --- | --- |
| Qwen GGUF, paged | Shared pages and a recurrent snapshot | `PromptReuse` | The last multiple of 256 tokens, and where two prompts parted | A quarter of the free memory, from 1 to 32 GiB |
| Qwen GGUF, MTP | Copy of the drafter's K/V, recurrence and hidden row, on the host | `PromptReuse` | With the target | On the host, a quarter of the available memory, from 1 to 8 GiB |
| Qwen GGUF, DFlash2 | Copied rows, recurrent copy and the drafter's window | `PromptReuse` | Where two prompts parted, 32 tokens before the end, end of the reply | As Qwen 4, on the device only |
| Qwen GGUF, DMS from a metadata path | Dense rows, recurrent state and compact rows, all on the host | `PromptReuse` | First stop, quarters, where two prompts parted, end | 4 GiB on the host |
| Qwen GGUF, DMS from a `DMSConfig` | None. It does not start unless the cache is set to `off` | | | |
| Qwen 4 | Shared row segments and a private recurrent copy, on the device or the host | `PromptReuse` | First stop, quarters, where two prompts parted, end | A quarter of the free memory, at most 32 GiB; one full context if that fits in half of it; 8 GiB more on the host |
| Hy4 | Copied blocks | `PromptReuse` | 512 tokens | A quarter of the free memory, at most 32 GiB; one full context if that fits in half of it |
| Muse Glimmer | Live session and copied blocks, with DFlash also the drafter's rows | `PromptReuse` | 1,024 tokens | The same |
| NemoChonk | Recurrent copy and shared pages; for drafts also the drafter's pages and one hidden row | `PromptReuse` | The last multiple of 512 tokens, the one before if the prompt ends just behind it, and where two prompts parted | A quarter of the free memory, at most 32 GiB, and pages on demand from a pool of at least four contexts |
| Laguna | Live session of the last conversation | None | End of the reply | One conversation |
| Gemma 4, Inkling 2, dense Llama, PARO, Maple | None | | | |

Two more indexes, `BackendRadixCache` and `RadixCache`, had no generator that used them. They [are gone](#the-two-old-indexes).

### Differences with a reason in the architecture

| Difference | Reason |
| --- | --- |
| Pages, copied blocks, recurrent copies, a live session | What the kernels read. This is the storage strategy of P4 |
| Hy4 and Muse Glimmer resume at any stored block; Qwen, Qwen 4, NemoChonk and DMS only at a checkpoint | A recurrent state describes one position and cannot go back |
| Block size of 256, 512 or 1,024 tokens | Page size, or the prefill step whose rows one copy holds |
| A drafter needs state of its own | It reads its own K/V, window or features of the target. P5 |

### Candidates for extraction

| Decision | Today | Goes to |
| --- | --- | --- |
| Is the cache on? | The coordinator knows for the families that moved, and Laguna reads the mode too | Done |
| Does this model reuse prompts at all? | Whether it takes the engine's setting. If not, the server's start message says that the cache is not available for this model, and the capability report says `unsupported` | Done |
| What names a prefix? | Token ids and image tags in the coordinator | Done |
| Who may reuse? | Content decides, now in Laguna too. It needed a `resident_session_key`. That key is no condition for reuse any more, and `append_none` still keeps a session from being used again | Done |
| Where to save? | The coordinator: the last steps before the end, a few stops, or where two prompts parted. A family states which positions are possible and what one costs | Done |
| What to drop first? | `eviction_order`: every conversation's latest turn stays longer than its earlier ones | Done |
| How much to keep? | `stored_prefix_budget` or one full context. DMS has 4 GiB on the host, and Laguna one conversation | Done; the drafters in P5 |
| What happens when memory runs out? | The coordinator drops one stored state, then two, then four, until what is loaded fits, and first those that free what is short. Qwen's page pool asks it for pages | Done |
| The same prompt again | The coordinator stores the answer if a family gives it one, as Qwen 4 and DMS do. The others compute the last tokens again | Done |
| Store on the host | The store moves what a family allows. DMS has all of its state there from the start, and so has Qwen's drafter | Done |
| A failed save or restore | [One rule](#what-a-failure-may-cost) for device faults. After other errors the coordinator starts cold, and Qwen GGUF's MTP goes on without drafts | Done |
| What a request reports | `prefix_cache` in all, so the server shows `cached_tokens` for all | Done |

## One coordinator

Decided on 26 December 2026, before any code of P3. There is one coordinator, in `hipengine/kvcache/`, and it owns every decision. What exists now becomes a part of it or goes:

| Today | Becomes |
| --- | --- |
| `PrefixStore` | The coordinator's index of entries. An entry's state stays opaque, so pages, copied blocks and recurrent copies all fit |
| `RadixCache` | Removed. The shared-page strategy needs no index of its own: an entry names its pages |
| `BackendRadixCache` | Removed. Its entries could only be pages of one global pool, so it could not hold the other kinds of state |
| Lookup, budget, checkpoints, eviction and reports in the generators | The coordinator |

Three rules of `BackendRadixCache` carry over:

- **Scope.** `PrefixCompatibilityKey` becomes the scope of every entry: model and weights, KV representation and how it is executed, position encoding, adapter, drafter, and a namespace. Tokens and the content of images name the entry within its scope. These are properties of the state. They are never a list of models that may use the cache.
- **Lease.** A match borrows its entries until the last read from them ends. Eviction, clearing and shutdown leave borrowed entries alone, and the end of the lease releases what was cleared meanwhile.
- **Generation.** An entry from before the pool or the session was rebuilt never matches.

Its page limits per tenant do not carry over: nothing in the server names a tenant. The namespace is where one would go.

Every request goes through the same steps:

1. Resolve the configuration and the scope.
2. Find the longest stored beginning that the family can use, and borrow it.
3. Restore it, or start cold.
4. Read the rest of the prompt.
5. Save checkpoints.
6. End the lease.
7. Keep, evict or release.

A family supplies only what its architecture decides: how large a piece of state is, how to copy it out and back or how to share it, and at which positions that is possible.

The coordinator enforces these results, and its tests are the acceptance criteria of P3:

| Event | Result |
| --- | --- |
| Nothing matches | Cold |
| Not enough memory for something optional | No checkpoint |
| The state cannot be represented | No checkpoint, or another form that is allowed |
| A restore fails and the reset is proven | Cold |
| A restore fails and the state is unknown | The request is contained, or the engine stops |
| A device fault | Raised |
| A copy fails before its entry exists, and releasing the block fails too | As the next two rows. The store owns the block from its allocation on |
| A release fails on the host | The memory stays counted and has an owner, which tries again |
| A release reports a device fault | The memory stays counted, and nobody releases it again. It may be free already, and its address may belong to somebody else |

The order is Hy4 and Muse Glimmer, NemoChonk, Qwen GGUF, Qwen 4 and DMS, then the drafters. The first stage already includes the test of P6 in a small form: a synthetic paged-attention model on an existing backend reuses its prompt without any cache method. If that needs a hook, the contract is wrong, and it is cheaper to learn that before five families use it.

### The first two families

`PromptReuse` in `kvcache/prompt_reuse.py` is the coordinator, and Hy4 and Muse Glimmer have no cache policy of their own any more. A session states five things, and it runs on the first four of them anyway:

| Fact | Used for |
| --- | --- |
| Its K/V arrays: address, bytes per row, rows held, tokens per row | Copying a step out and back. Hy4's sliding rings and pooled groups and Muse Glimmer's plain rows need no code of their own |
| Tokens per prefill step | Where to save, and where a prompt can resume with the arithmetic of a cold one |
| The tokens whose rows it holds | What a prompt can still use of the session itself |
| How to continue after a given beginning | The cursor after a restore, and the reset after a failed one |
| Whether it stays for the next request | A session that ends saves each step. One that stays saves only what another prompt overwrites |

What changed for users of these models: turning the cache off no longer waits for a restore. Memory pressure costs Hy4 a few stored steps and not all of them. In Muse Glimmer stored prompts now make room for the vision tower and the drafter.

`test_unit_prompt_reuse.py` has the small form of the P6 test: a model with one full and one sliding attention layer, which states these facts and reuses prompts, with the logits of a cold run. It found one rule that no family needed so far: a ring that has dropped rows cannot go back, so a session that stays must not offer an earlier beginning. The generator still has to call the coordinator around its prefill loop. Moving that call into shared code is the rest of P6.

Muse Glimmer's drafter kept its own store until [P5](#a-drafter-may-be-behind).

### What the next families have to show

`PromptReuse` was generic for copied rows. It did not follow that it was generic for reuse. So the copying became one storage strategy, and the life of a stored prompt stays above it:

| The coordinator | The strategy |
| --- | --- |
| Whether the cache is on, and what a prompt matches | Which stored states fit the session |
| Which checkpoint to take | Where one is possible |
| Borrowing, retiring, and what gives way when memory runs out | How to copy or share a state, how to release it, and how much memory that frees |
| What a request reports | What really ran |

A recurrent snapshot or a drafter's state is a part that the architecture adds to an entry. If the coordinator has to ask whether a session has recurrent state, shares pages or uses DMS, the split is wrong.

| Before | Required |
| --- | --- |
| NemoChonk is done | [Shown](#nemochonk-and-the-parts-of-a-state). Two running requests borrow prefixes that overlap. One is cancelled, memory runs short, and its slot is used again. The other one's logits are those of a cold run. Hy4 and Muse Glimmer run one prompt at a time, so their tests do not show this |
| `BackendRadixCache` goes | [Shown](#the-two-old-indexes). State never crosses an execution generation, a K/V layout, a model's state, the content of an image or the owner of the storage |
| P6 is done | A model on a supported attention backend does not create a `PromptReuse`, wrap its prefill loop, pass on the configuration or publish the report |

### NemoChonk, and the parts of a state

NemoChonk keeps a recurrent state that cannot go back, shares K/V pages between running requests, and has a drafter with state of its own. It has no cache policy any more either. `kvcache/prompt_parts.py` holds the strategies, one for each kind of state:

| Part | How it is kept | Where it can be saved | Used by |
| --- | --- | --- | --- |
| `CopiedRows` | One block for each prefill step, which needs the steps before it | Until a ring drops the rows | Hy4, Muse Glimmer |
| `SharedPages` | References to pages of a pool. A writer gets its own copy | Any position that was read | NemoChonk, its drafter |
| `CopiedArrays` | One block for one position | Only where the session stands | NemoChonk's recurrent state, the hidden row its drafter reads next |

A session says where its K/V cache is: in arrays of its own (`kv_rows`) or in a pool (`kv_pages`). Only an architecture with more state than that adds `other_state`. `NemochonkSlot` does, in about twenty lines.

The coordinator never asks which parts there are. It asks the state as a whole: can it be had at this position, does a step need the one before it, does this stored one fit, does dropping it free what is short? From the answers follow three things that NemoChonk used to do itself: which calls end where a state is worth storing, an ordinary stored prompt that is replaced when a drafting request brings the drafter's part, and stored prompts that make room for pages.

`test_unit_prompt_reuse.py` now has a second ordinary model, with paged attention. All it says is where its pages are, and its prompts resume with no extra device call.

What changed for users of NemoChonk:

- When memory runs out, the instructions that every prompt starts with count as much as a conversation's latest turn. Before, one long conversation could drop them while its own earlier turns stayed.
- The limit is a quarter of the free memory and not 2 GiB.
- A stored drafting prompt keeps the one hidden row that the drafter reads next, not all of them.
- A direct call with text reuses prompts without a session key. An image can share the text before it with a request that has another image.

Measured on Nano (95B), gfx1151 (`zbook`), 14 prompts of real text from 700 to 9,000 tokens, half of them with drafts, each read cold and then restored:

| Comparison | Result |
| --- | --- |
| Logits for the first output token, restored against cold, in the calls of the library | Same bits, 14 of 14 |
| The same for six of the prompts in the calls of the server | Same bits, 6 of 6 |
| The same logits, this code against `5d1c01481`, also with the server's calls | Same bits, 40 of 40 |
| Time to the first token, 9,000 tokens, cold and restored | 8.02 s and 0.49 s; before 8.07 s and 0.49 s |
| Two running prompts share 1,536 tokens, one is cancelled, a third takes its slot, and three of six stored prompts go for lack of pages | The other two give the same bits as alone, whichever is cancelled |
| One eviction with 128 and with 512 stored prompts, host time | 0.7 ms and 7 ms |
| Default server with four slots, eight agents, 32 requests, before and after | Same texts, 32 of 32. The same 75,776 tokens from the cache. Eight at once: 5.23 s to the first token in both |

Where the calls of a prompt end is now one rule of the coordinator. The old code depended on how much of the prompt had arrived.

**A second state only where it helps.** At first each prompt was stored at its last two steps, for a next prompt that differs shortly before the end. But the second one needs one more call, and helps only if the last step is behind that difference. So it is now stored only if the prompt ends less than 32 tokens behind its last step (`REWRITTEN_TOKENS`). Measured on Nano through the server (`zbook`, gfx1151), 552 requests, each prompt with all three rules in turn:

| Workload | One state | Always two | Now |
| --- | --- | --- | --- |
| Prompts that are used once, 1,980 tokens on average | 1.82 s | 1.97 s | 1.82 s |
| Follow-ups that differ near the end, extend the whole prompt, or branch (54) | 0.46 to 0.51 s | The same | The same |
| Follow-ups to prompts that end 4 to 8 tokens behind a step, and differ before it | 2.36 s | 0.68 s | 0.68 s |
| Ten conversations with room for five states, 30 requests | 55 s, 11,794 tokens read again | 72 s, 25,106 tokens | 55 s, 11,794 tokens |

The texts are the same with each rule. The last row is why more states are not simply better: they take the place of other conversations.

**A shared beginning.** Prompts with the same system text and different questions reused nothing when the question was longer than a step, because the only stored state lay behind the shared part. A prompt is now also stored where it parts from a stored prompt or from one that waits, if that is at least 512 tokens (`Stops.apart`) behind its start. The generator says which prompts wait (`PromptReuse.waiting`), and `PromptReuse.later` says that a prompt should wait while another one is about to store more of it. Both rules are in the coordinator, so Qwen's paged path has the first one too.

Measured on `zbook` (gfx1151), 16 tokens of output, prompts one after another with the same beginning:

| Model and prompts | Before | Now |
| --- | --- | --- |
| NemoChonk Nano, 3,914 tokens, 3,470 of them shared, the first four | 3.50, 3.41, 3.44, 3.41 s | 3.51, 3.64, 1.47, 1.47 s |
| Qwen3.6-35B-A3B, 2,700 to 3,100 tokens, about 2,600 of them shared, from the third on | No tokens from the cache | 2,560 tokens from the cache, 0.6 to 1.1 s and not 3.0 to 3.5 s |

The second prompt pays for the stop. On Nano all 13 texts of the workload, in turn and at once, equal those with the cache off.

Rereading this change showed that the pool checked only whole pages when a prompt was stored. It now refuses to share rows that the slot does not hold, so a drafter that has fallen behind cannot be stored.

Direct drafting calls (`generate_speculative_mtp_detailed` on the generator, which the server and `LLM` do not use) reuse prompts too. The draft head used to read the prompt after the target had read all of it, so there was no position at which both states existed. Now it follows one token behind, with the code of the engine loop. On Nano, a prompt of 4,700 tokens with 32 tokens of output takes 1.07 s when it is repeated, and took 4.57 s. Cold it takes 4.80 s and not 4.62 s, for the two stops. Five of five repeated texts equal the cold ones. With the cache off, 12 of 12 texts and the times are those of the old code. The route shares its draft head with the engine loop, and refuses to start while a request there is drafting.

NemoChonk Flash 422B was not measured. Its state uses the same code, with 59 MB for each stored prompt.

The review of this stage found three errors where eviction meets the pool. All of them were older than the coordinator, and each has a test that fails on the old code:

| Finding | Correction |
| --- | --- |
| A writer that shares a page with a stored prompt was refused when the pool was full. Dropping that prompt had left the page to the writer alone, but the pool still waited for a free one | The writer stops asking once the page is its own. A stored prompt that shares just this page counts as one that helps, so no other conversation goes for it |
| A failed copy of a page lost the new page for good | It goes back to the pool. After a device fault it stays in use, because the device may still write to it. The slot keeps its old page table either way, and a table that an error kept from the device is sent before the next write |
| When several stored prompts failed to release, only the first error was raised, and it could hide a device fault | All of them are raised as one group |

Qwen 4 freed a recurrent copy in its own error handlers, without an owner if that failed. It [has one now](#qwen-4-on-copied-rows).

### Qwen GGUF on shared pages

`generation/qwen35_gguf_prompts.py` states what a slot has: its pages, the recurrent state, and for a drafting request a copy of the drafter's state. The trie, the two kinds of stored state (of running and of finished requests), the search for a usable one, the trimming and the reports are gone from the generator.

Two things in the shared code are new, and neither names Qwen:

- **A copy can be costly.** Copying this recurrent state waits for the device, so a part can say `costly`. Then a prompt is stored once, at its last full page, wherever it ends.
- **What a session generates never pushes out its own prompt.** A state saved while decoding takes the place of the one before it. If only one state fits, the prompt's stays, because more clients send that again.

What changed for users:

| Before | Now |
| --- | --- |
| A stored beginning belonged to its running request and was kept or dropped at the end | It is stored once and stays by the common rules, also if the request is cancelled |
| A drafting request whose longest beginning had no drafter checkpoint started cold | It used the longest beginning that has one. Since [P5](#a-drafter-may-be-behind) it uses the longest beginning |
| An exact repeat of a prompt of `256 n` tokens reported `full_prompt_boundary_requires_suffix` | It reports `miss`, with no matched tokens |
| The report counted `snapshot_promotions` and `partial_block_misses` | Both are gone, because nothing is promoted and a part of a page never matches |

Measured on `zbook` (gfx1151) through the server with four slots, the code before (`c11eace9b`) against this code. 54 requests to each model: conversations of three turns up to 10,000 tokens, exact repeats, a long answer that is sent back, four requests at once that share a beginning, with and without drafts.

| Model | Texts | Tokens from the cache | Time for all |
| --- | --- | --- | --- |
| Qwen3.8-27B Q4_K_M | Same, 54 of 54 | The same 102,144 | 577 s before, 628 s now, 722 s for the old code once more |
| Qwen3.6-35B-A3B Q4_K_M | Same, 54 of 54 | The same 102,144 | 241 s before, 230 s now, 256 s for the old code once more |

The times say little: they move by 6% and by 25% between two runs of the old code. Nine requests to the 27B in turns, old, new, new, old, took 58.3, 60.7, 62.3 and 63.4 s. So the machine gets slower as it warms up, and the code does not.

This comparison found an error that is older than the campaign. A follow-up on Qwen3.6-35B-A3B failed when it resumed from a stored beginning and its next step ended past 8,192 tokens. The check that allows a snapshot inside the prefill looked at the step, and the choice of the kernel at the whole context. Both now ask the same function. Releases 0.11.0 to 0.12.1 have the error.

### Qwen 4 on copied rows

`generation/qwen4_exp_serving_prefix.py` states what a request has: K/V rows with the index over them, the recurrent arrays, the n-gram history on the host, and for a drafting request the draft's rows and the hidden state it reads next. It also says where its prefill can stop. Its own store (1,288 lines) is gone.

The shared code got what that store had alone, and it names no model there:

- **Stops.** Some prefills do not end after each fixed step. A session can say where one may go on (`resumes`) and where a call may stop early (`split`). The coordinator then stores a few positions of a prompt, not every step: the first one, the end, the last one before it, the quarters of a long prompt, and where it parts from another prompt.
- **Rows of any length.** An entry holds the rows since the one before it. If a prompt continues several stored ones, their rows exist once.
- **An entry can give up part of itself.** When others continue its rows, only the state that belongs to its position goes. Then nothing is matched there until a prompt stops at the same place and adds it again.
- **What the device has no room for moves to the host**, if the family allows memory for that. It is read from there and does not move back.
- **The answer to a repeated prompt** is stored with it: the token, and the logits if a sampler needs them. All answers together have 32 MiB.

What changed for users:

| Before | Now |
| --- | --- |
| Half of the free device memory, and at most 64 stored positions | A quarter, or one full context if that fits in half. No limit on the number |
| Whole conversations moved to the host, the least recently used first | One position at a time, earlier turns first, as for every other family |
| A stored prompt came back to the device when it was used | It stays on the host |
| `--prefix-cache` could not change while requests run | It can |
| `draft_state_not_cached`, `prefill_boundary_mismatch` and `exact_payload_unavailable` as reasons for a miss | `no_cached_prefix` |

Measured on `zbook` (gfx1151) with Qwen4-35B-A3B Q4_K_XL through the server, the code before (`c11eace9b`, with the fix for long follow-ups) against this code:

| Check | Result |
| --- | --- |
| 54 requests, as for Qwen GGUF, two runs of each code | 274.0 and 273.7 s before, 279.8 and 276.8 s now |
| The 30 sent one at a time | The same texts and the same reuse in all four runs |
| The 24 sent four at a time | The runs differ in 2 to 8 texts, and in 5 between the two runs of the old code. How the requests meet in a batch is not the same twice |
| 12 follow-ups to six conversations that do not fit, 300 MiB on the device | 11 of them continue from the host. The texts are those of a restore from the device, and those of the old code |

All 12 follow-ups differ from the text without the cache, before as now. That is [rounding](#a-cached-prompt-can-round-differently): the rest of a follow-up is short, and its step is narrower than the one that a cold prompt takes there.

**A drafting prompt is stored where it parts from another one too.** Until now only an ordinary prompt was cut there, so requests that all draft never shared a common beginning that is not a whole prompt: a group of agents with one system prompt, for example. The route test of P7 found it, because the third and fourth chat reused 1,008 tokens without drafts and none with them. Measured on `zbook` (gfx1151), Qwen4-35B-A3B, through the server with drafts:

| | Before | Now |
| --- | --- | --- |
| Six requests behind one system prompt of about 1,900 tokens | 18.6 s | 13.5 s |
| Each of them from the third on | 3.1 s | 1.8 s |
| Three conversations of six turns | 65.8 to 68.6 s, over both versions | Accepted drafts 55.8% in both |

### DMS on the host

DMS throws K/V rows away once a prompt has been read, and which ones depends on the whole prompt. A longer prompt therefore needs what was there before: the dense rows, the predictor's scores and the recurrent state. `generation/qwen35_gguf_dms_prompts.py` describes these as parts, with the compact rows as one more that only a whole prompt has. Eight attributes of the session that carried this through the prefill are now one object, `_dms_prompt`. `DMSPrefixCache` and its two modules are gone.

What the shared code got for it:

- **A plan.** A DMS prompt is read in one call, so its state has to be copied on the way. The coordinator says before the prefill which stops it will store. If not all of them fit, it takes the last one that does.
- **A part can be missing by design.** `exists` says whether there is such a state at a position. A prompt that ends where a longer one only stopped adds its compact rows there.
- **State that is on the host from the start** counts within the family's own budget.
- **From which length more stops pay off.** `long` is 1,024 tokens for DMS and 8,192 elsewhere. A plan also prefers the last stop before the end to one just before it.

| Before | Now |
| --- | --- |
| At most 16 prompts, each with all its rows | No limit on the number within 4 GiB. Rows of a common beginning exist once |
| The least recently used went first | Earlier turns go first, as for every other family |
| A drafter's checkpoint belonged to the request that made it | It belongs to the tokens, so a later request can use it |
| The report gave `cache_off` or `dms_prefix_miss` | Also `restore_failed`: the prompt then starts cold instead of failing |

Measured with 47 requests on Qwen3.8-27B with the W8192 sidecar through the server (`zbook`, gfx1151): greedy and sampled, with and without drafts, up to 6,177 tokens.

| | Old | New |
| --- | --- | --- |
| Same texts | | 46 of 47. The other prompt went on from another stop, see below |
| A prompt of 4,650 tokens that parts late from a stored one | Resumes at 3,328, 7.7 s | Resumes at 4,096, 4.4 s |
| One of 1,488 tokens | Resumes at 1,024, 3.9 s | Resumes at 768, 4.3 s |
| Follow-ups and repeats | | The same reuse and, within the drift of the host, the same times |

The 47th text is a tie, not a wrong state. Where the texts part, `,` and `:` are nearly as likely in the cold run, and where the prompt goes on from decides which one leads:

| Goes on from | Log-probability of `,` | Of `:` |
| --- | --- | --- |
| Cold | -0.6843 | -0.7029 |
| 512 | -0.7076 | -0.6798 |
| 768 | -0.6993 | -0.6879 |
| 1,024 | -0.6735 | -0.7141 |

The drafter's checkpoints share the 4 GiB with the prompts they belong to, and leave with them. A first version gave the drafter what the prompts left over, which is nothing once the budget is full. A repeated prompt of 6,177 tokens then took 1.9 s and not 0.9.

### DFlash2, with the target

A DFlash2 request has three kinds of state: K/V rows of the target, its recurrence, and the drafter's window over the latest 2,048 positions. All three are ordinary parts now, and `DFlash2PrefixCache` is gone. Its K/V rows stayed in the session, so a second conversation overwrote those of the first. It also ignored `--prefix-cache off`.

The coordinator learned three things from it, which the strategy states as facts:

- **A stop has a price.** For DFlash2 it is one more pass, or about 70 tokens. So `apart`, the distance that makes another state worthwhile, is 128 tokens here and 512 elsewhere.
- **The end can be the wrong place.** A chat template ends a prompt with a header that the next turn may render differently. `early` says how far before the end the state is stored instead.
- **A reply can be stored too**, with the rows after its prompt. It goes before its prompt when memory runs out, as it already did for shared pages.

This store is beside the target's own, and can hold more than the four copies of before. So it also gives way when the target's page pool cannot grow for an ordinary request (`with_drafter_room`). One common account of both is [P5](#what-qwen-needs-from-the-contracts).

Measured with 36 requests on Qwen3.8-27B with the z-lab drafter through the server (`zbook`, gfx1151), in the order new, old, new:

| | Old | New |
| --- | --- | --- |
| Same texts | | 36 of 36, in both runs. 35 of 36 are also those without the cache |
| Three conversations that take turns, follow-ups at 1,630 to 1,700 tokens | Read again, 9.6 to 10.0 s | Resume at the last reply, 2.0 to 3.0 s |
| The same prompt with another sampler, 5,306 tokens | Resumes at 5,139, 3.4 s | Resumes at 5,283, 2.3 to 2.5 s |
| Follow-ups of one conversation, and a shared system prompt | | The same reuse and, within the drift of the host, the same times |

### Hy4's sliding windows

Most of Hy4's layers only see the last 512 tokens. Their rows are 70% of a stored step on Hy4.1 Flash, and only the step where a prompt resumes needs them. `WindowRows` is a part that later prompts do not continue. The coordinator keeps it at the first four and the last two steps, and where two prompts part. The other steps have rows that a longer prompt can continue, and nothing can resume from them.

A prefill call can read several steps, and the ring has then dropped the windows between them. `PromptRun.reading` surrounds such a call: it takes memory for the windows that are worth keeping, the session reports each array that it has written up to a step, and the window is copied on the way. A window is stored only when all of its arrays have been reported.

A full cache can hold rows from which nothing resumes any more, up to 0.8 GiB in a simulation with the sizes of Hy4.1 Flash. In its 12 cases, dropping them at once changed no reuse, so there is no rule for them.

### What P3 leaves

No generator decides any more what it stores, finds or drops. The last store beside the coordinator, that of Muse Glimmer's drafter, went in [P5](#a-drafter-may-be-behind).

Laguna keeps its last conversation in the live session and has no store. A session of its own with several conversations would be a new feature.

### The two old indexes

`BackendRadixCache` and `RadixCache` are gone, with 1,150 lines. Before that, tests had to show that their guarantees hold in the coordinator, for sessions that all store the same prompt in one place:

| State never crosses | What prevents it | Test in `test_unit_prompt_reuse.py` |
| --- | --- | --- |
| An execution generation | The scope names the pool. A stored prompt keeps its pool alive, so no later one gets the same id | Twenty pools, each built after the one before was dropped |
| A K/V layout | Row sizes, tokens per row and the prefill step are in the scope | Rows of another type, and steps of another length |
| A model's state | Each kind of state has a name and its sizes in the scope. Each loaded model has a `PromptReuse` of its own | Recurrences with another name or size |
| The content of an image | A tag for each token is part of the name | The same tokens with another image, and without one |
| The owner of the storage | As for the generation. The parts of Qwen and DMS also name their runner | The same twenty pools |

Each test fails when its part of the name is left out. The dense backend still refuses pages of another generation, codec or prompt on its own.

### What Qwen needs from the contracts

**A drafter answers with a position, not with yes or no.** `SessionState.fits` asks whether every part of a session is in the stored state. For NemoChonk that is enough. A Qwen drafter can often go on without having been stored: MTP replays a few tokens of the target, DFlash2 rebuilds its window, and either can sit out the first cycles. So a missing or shorter provider state must not cost the target its match. The coordinator takes the target's longest beginning, and the provider says from where it has to read again, and what that costs.

**Memory is asked for, not added up.** A stored state in Qwen 4 can share its segments with others, hold logits, and move to the host. A strategy therefore reports owners and not views:

- Each physical owner counts once, however many stored states refer to it.
- Device and host memory have a budget each.
- What is idle or in quarantine counts until it is free.
- What dropping a state frees is a question of its own.
- What a session reserves comes from the sizing of its context.

Neither goes into `SessionState` as a field that one family needs. They extend the parts and the store.

### A drafter may be behind

Before, a drafting request on Qwen GGUF could only resume where its drafter had a checkpoint too. A longer beginning that somebody without drafts had stored was of no use to it, and neither was a [shared system text](#a-shared-system-text). So drafting took reuse away from the target.

Now a part of a state can be `late`: it may know less of the prompt than the rest does. The coordinator does this for it, and knows nothing about drafting:

1. It chooses where the session goes on by the other parts alone.
2. It looks for the longest stored copy of the late part up to there, which may belong to a shorter prompt.
3. It tells the part all three: the copy, how much that knows, and where the session goes on.
4. When the part has caught up, its copy joins the prompt that is stored there already.

What to do about the gap is the drafter's own decision:

| Family | The gap | Why |
| --- | --- | --- |
| Qwen GGUF on shared pages | The drafter's K/V has zeros there. It reads the rest of the prompt with the target | The target's hidden rows are gone. To have them, the target would have to read again |
| NemoChonk | The draft head's K/V and the one hidden row it reads next are zero | As for Qwen: the rows of the target are gone |
| Qwen 4 | The same, in arrays of its own | The same |
| DMS | The drafter reads the target's hidden rows for the gap | They are stored with the prompt |
| Muse Glimmer with DFlash | The target reads the drafter's last window again | The drafter reads nothing but that window, and the target's session can go back |

So a late part may also ask the session to read some of the prompt again. The coordinator allows that only if all other parts can go back, and moves the session itself. Muse Glimmer's drafter keeps its own rows while the target answers somebody else, and they are stored only where the target holds the same prompt. An image has the same tokens as any other image, and the drafter reads none, so its rows are never stored with one.

`PrefixCheckpointStore` is gone, with its lookup, budget, eviction and pairing with the target's prompts. So is the `PrefixStore` of Muse Glimmer's drafter, with its limit of 1 GiB: its rows now count in the budget of stored prompts. There are no weights of Muse Glimmer here, so that change ran only in tests with stand-ins for the model. A drafter's copy is on the host and never changes, so it needs no loan and no release of its own. The entry limit `HIPENGINE_MTP2_PREFIX_CHECKPOINT_ENTRIES` went with it.

What a gap costs, on Qwen3.8-27B Q4_K_M through the server (`zbook`, gfx1151), with three prompts of about 1,400 tokens that resume at 1,280, and 64 tokens of output:

| The drafter's K/V for the 1,280 tokens | Texts | Accepted drafts | Six requests |
| --- | --- | --- | --- |
| Restored | | 256 of 354 | 26.4 s |
| Zeros | Same | 222 of 464 | 32.3 s |

So a copy is worth having, and drafts are worth having without one. Old and new code with 13 drafting requests of about 1,900 tokens, 32 tokens of output each:

| Request | Old | New |
| --- | --- | --- |
| Third prompt with the same system text | 8.34 s, nothing reused | 3.58 s, 1,536 tokens |
| A prompt that a request without drafts has stored | 8.51 s, nothing reused | 4.52 s, 1,792 tokens |
| The same again, now with the drafter's copy | 2.89 and 2.96 s | 3.00 and 3.20 s |
| Next turn of a conversation | 3.66 s | 3.61 s |
| Four at once, three with the same system text | 27.4 s | 21.9 s |
| Texts | | Same, 13 of 13 |

On Qwen3.6-35B-A3B Q4_K_M the server does not draft unless a request asks for it. The same 13 requests gave the same texts as the old code, without drafts and with them. With drafts, the third prompt with the same system text took 1.51 s and not 3.04 s, the one that a request without drafts had stored 1.20 s and not 2.94 s, and four at once 8.3 s and not 9.9 s.

With DMS on the 27B, 17 of 17 texts and all reused tokens are the same as before. A drafter without a copy replays 5,162 tokens in 0.75 s, and with one it starts at once. The first version of this change never made that copy, because DMS settles its stops after the drafter's stream is open. No text showed it, only the time of a repeated prompt.

**The gap stays.** On shared pages, a prompt that was stored without a drafter keeps its gap: the turns that follow store the drafter's later rows, and not those. Before, the first drafting request read the whole prompt again and filled it. The review of this step asked what that costs over a longer conversation. Three conversations on Qwen3.8-27B Q4_K_M (`zbook`, gfx1151) through the server, with six turns of 96 tokens each. The first turn runs without drafts and the others with them. The prompts grow from about 1,300 to 2,900 tokens:

| Sum of three conversations | `4445d9d37`, which reads again | `39e55fb78`, with the gap |
| --- | --- | --- |
| Texts | | Same, 18 of 18 |
| Turn 1, without drafts | 50.9 s | 51.8 s |
| Turn 2, the first with drafts | 46.3 s | 31.2 s |
| Turns 3 to 6 | 110.1 s | 112.6 s |
| All turns | 207.3 s | 195.6 s |
| Accepted drafts, turns 2 to 6 | 952 of 1,398 (68%) | 947 of 1,415 (67%) |

The gap saves 5 s for each conversation at the switch. Later turns were 0.2 s slower on average, which is no more than the first turn differs between the two runs, where the code does the same. Even if all of it is real, it takes about 25 more turns to lose what the switch saved. So nothing rebuilds the missing rows. Each version ran once.

The same on NemoChonk Nano and Qwen4-35B-A3B, against `39e55fb78`, where a drafting request read such a prompt again:

| | Nano, before | Nano, now | Qwen 4, before | Qwen 4, now |
| --- | --- | --- | --- | --- |
| Five requests behind a prompt that was stored without drafts | 24.3 s | 15.6 s | 20.4 s | 15.9 s |
| The same with the drafter's copy | 14.2 s | 14.2 s | 12.1 s | 12.1 s |
| Three conversations, turn 2 | 16.5 s | 12.9 s | 12.2 s | 9.8 s |
| Turns 3 to 6 | 41.5 s | 41.2 s | 33.3 s | 34.8 s |
| All turns | 72.3 s | 68.5 s | 57.9 s | 56.9 s |
| Accepted drafts, turns 2 to 6 | 68% | 69% | 87% | 84% |
| Texts | | Same, 18 of 18 | | Same, 8 of 18 |

On Qwen 4 two of the three conversations part at turn 2, and from there on their prompts differ. The old code read that turn from its start and the new code goes on from what is stored. The stored state is right: for 11 prompts of 950 to 6,900 tokens, the target's K/V, index and recurrent state after the resume have the same bits for an ordinary request, a drafting one with the gap and one with the copy, and so has the first token. Only four rows of the last layer's pooled index keys differed, which nobody reads before they are computed again. The texts differ because Qwen 4's production kernels [depend on the steps](#a-cached-prompt-can-round-differently).

The strategies in `prompt_parts.py` know what to do about a gap by themselves: rows that are not stored are zero, and so is what describes one position if it is that of another one. So NemoChonk's and Qwen 4's drafter parts say `late=True`, and no more. Before, their drafter's part was `extra`: a drafting request used the longest beginning that had it, and replaced a prompt that an ordinary request had stored. Both rules are gone from the coordinator.

Qwen GGUF's DFlash2 is the exception, for a reason in its design. It has a session, a target cache and a coordinator of its own, which only drafting requests use. So every stored state has a drafter's part, and there is no gap.

Qwen 4 can draft with DFlash2 too, on the target's ordinary session. When Qwen 4 moved to the coordinator, its description of a draft knew only MTP, so with the cache on every such request failed with an `AttributeError`. v0.12.1 read those prompts cold, and no release has the defect. The drafter's window is a part of its own now, with `late=True`. That is tested on a stand-in for the device with the drafter's own window code; the sidecar is not on `zbook`.

### What closes P4

P4 asked for storage strategies behind one contract. It is closed after a check of each criterion against the code, not after another rewrite:

| Criterion | What was checked | Result |
| --- | --- | --- |
| Every strategy has the same ownership | Each part that keeps something, in `prompt_parts.py` and in the families: rows, windows, pages, arrays, host values, Qwen's recurrent snapshots, its drafter's copy, the three parts of DMS and Muse Glimmer's drafter rows | All take memory only through `StoredState.own` or `StoredState.block`. None releases anything itself |
| Every strategy has the same guarantees after a failure | `test_unit_prompt_ownership.py` lets every single device call of a workload fail once: refused, for lack of memory or for another reason, or done and then reported as a device fault. Then it counts blocks and pages | The shared strategies all pass: rows, windows, arrays, moves to the host, shared pages, and pages with a drafter that may be behind. Each check was seen to fail with a mistake put in on purpose. The parts of Qwen, DMS and Muse Glimmer use the same two calls for ownership and have their own, smaller tests |
| No strategy has cache policy | A search for eviction, budgets and lookups outside `kvcache/` | None in any family. A pool of pages asks the coordinator to make room and never chooses |
| Memory is counted where it is | `StoredState.nbytes` | It counts blocks on the device and on the host. Pages count in their pool, which has a fixed size, so nothing counts twice. A `HostValue` is not counted: it is one hidden row, or a few hash states |

What is still kept in another way, and why:

| Mechanism | Reason |
| --- | --- |
| Qwen's arenas for recurrent snapshots | Kernels write them in the middle of a call, and a failed one stays apart until the device has finished. The coordinator owns each snapshot, and asks the arena through `settle` how much it really holds |
| DMS on the host | Its K/V has a size that depends on the text. The parts are its own, everything else is the coordinator's |
| DFlash2's own coordinator | It has a session and a target cache that only drafting requests use |
| Laguna's live conversation | It keeps one session and stores nothing. More than one conversation would be a new feature |

### The life of a stored state

Three reviews found the same kind of defect in different places: something was taken, and for a moment nobody owned it. So the rule is now in one place. `StoredState` owns whatever is taken for a stored prompt, `PrefixStore` owns every `StoredState`, and a part has no release code of its own.

| The state is | Guarantee | Where |
| --- | --- | --- |
| Acquired | It has an owner before the next call that can fail | `StoredState.own` |
| Being built, also a window that waits for the end of a call | It can be discarded at any point | `PrefixStore.discard` |
| Stored | It is found by name, and its memory is what its parts say, not an estimate | `PrefixStore.add` |
| Read, continued or completed | Nothing that makes room can drop it | `PrefixStore.hold`, the only protection there is |
| Moving to the host | It is read from the host as soon as the copy is complete. What it leaves on the device is released like everything else | `StoredState.move` |
| Dropped | Those before it that were only there for it go too, all in one step | `PrefixStore.remove` |
| Refused by a release that can be tried again | It is counted and has an owner | `PrefixStore.clear` tries again |
| Part of a release with a device fault | It is counted, and nobody reads or releases it again. The other parts of the same state are still released | `StoredState.release` |

The arena for host memory follows the same rule for its slabs.

`test_unit_prompt_ownership.py` runs a mix of prompts with windows, a recurrence, cancelled reads, evictions and moves to the host. It lets each of the 330 memory calls fail once, in two ways: refused, and done but reported as a device fault. After each one it checks that nothing is released twice, read after a fault, lost or miscounted. Of these 660 cases, 83 broke a rule before this change.

### What a failure may cost

The first version of this inventory said that every family raises a device fault. That was wrong. Qwen GGUF's MTP adapter skipped the checkpoint after any error, on save, lookup and restore, and the sink of a streamed prompt had a second handler that did the same. Qwen 4 looked only at explicit causes, so it missed a fault that was raised while another error was handled, or that was in an exception group. It also ignored one while it made room on the host.

The rules are now in `core/failure.py`. A scan of all handlers in the package that drop an error found no other one that saves, looks up or restores a stored prompt for a generator:

| Failure | Result |
| --- | --- |
| A device fault anywhere: the error itself, its causes and contexts, the members of a group | Raised |
| A lack of memory, with no fault behind it | The optional step is skipped |
| Another error during a restore | A cold prompt, only after the reset has succeeded |

Tests put each shape of fault into save, host parking, lookup and restore. Recording a graph ahead of time is optional too and still skips after any error. It touches no stored prompt, so it is not part of this campaign.

## A model without a line about prefixes

The first stages took the cache policy out of the generators. A new model still had to create the coordinator, wrap its prefill loop, pass on `--prefix-cache` and report what was reused. `generation/session_text.py` does that now, with everything else between a request and its text. A model brings:

| What | How |
| --- | --- |
| A tokenizer and its context | Arguments of `SessionTextGenerator` |
| Its K/V cache | `kv_rows()` for arrays, or `kv_pages` for a pool of pages |
| Prefill and decode | `prefill_chunk(ids, logits, check)` and `step(token)`, which return logits |
| More state than that | `other_state()`, only for an architecture that has it |

It gets matching, stored states, restores, eviction, a limit in proportion to free memory, `--prefix-cache off` and the reused tokens in telemetry and in the server's `usage`. It also gets streaming, stop sequences, log-probabilities, the sampler with all its controls, and grammars where the tokenizer allows them.

The acceptance test is `tests/test_integration_session_text.py`. It registers a synthetic model with paged attention, which has 40 lines and no word about prefixes, and runs it through `hipengine.LLM` and the HTTP server: the texts with and without the cache, the calls that were saved, a pool that is too short, streaming, several clients at once and the reported tokens. A second model with one array for its whole life runs the same tests.

Hy4 is the first real one. Its generator lost 200 lines and kept what is its own: loading, vision, and a prefill schedule that reads ahead from the SSD.

Dense Llama is the second. Its generator read every prompt from the start and refused streaming, stop sequences and log-probabilities. It has all of them now, and needed only two things of its own: a prefill that can start behind rows that the cache holds, and the addresses of its arrays. Its cache stays between requests, so a prompt first goes on from what is still there. It was tested on the GPU with a tiny checkpoint, in both profiles. There are no weights of a real dense Llama here.

## A cached prompt can round differently

That costs no quality. NemoChonk stops at 512-token positions to save, so a cached prompt and one without the cache can run in different steps. Measured on Nano, gfx1151 (`zbook`), on prompts of real text and the known text after them:

| Comparison | 16 prompts of 931 to 4,342 tokens | 24 prompts whose last step has 1 to 64 tokens |
| --- | --- | --- |
| Restored against cold, same steps | Same bits, 16 of 16 | Same bits, 24 of 24 |
| Loss with the checkpoint steps, less loss with the original steps | -0.0016 [-0.0066, +0.0019] | -0.0038 [-0.0076, -0.0003] |
| KL divergence to exact arithmetic, checkpoint and original steps | 1.96e-3 and 2.00e-3 | Not run |

The limit for the loss is +0.005. So the restore is correct, and the checkpoint steps are not worse than the original ones. They stay, and on this evidence the coordinator needs no list of allowed step sizes. NemoChonk Flash 422B was not measured. `scripts/nemochonk_quality_gate.py` still reads prompts in fixed 512-token steps, which is neither schedule of the server.

**Qwen 4: the texts differ by rounding.** On Qwen4-35B-A3B, four agents with two turns each, 2 of 9 texts differ with the cache on. The same two differ before and after this campaign's changes, and two servers without the cache agree on all nine. The second turn takes 7.2 s with the cache and 12.7 s without. The same comparison was made on `zbook` (gfx1151), with 32 real next tokens after each prompt from this repository's documents:

| Question | Prompts | Result |
| --- | --- | --- |
| Is a restored state the state of a cold run with the same steps? | 40 | Same bits, 40 of 40 |
| Loss after a restore minus loss of the normal cold run, nats per token | 40 | +0.0041, 95% interval -0.0016 to +0.0095: undecided |
| The same with 120 other prompts of 600 to 7,000 tokens | 120 | -0.00004, 95% interval -0.0044 to +0.0046 |

The 120 prompts were fixed before the run and evaluated once, at the end. Their interval stays below the limit of +0.005, but only just. Both runs together, weighted by prompts, give about +0.001 (-0.003 to +0.005, estimated from the two intervals). The intervals treat prompts as independent, although they come from eight documents. The difference is between two production schedules, not from production to strict. So there is no sign of a wrong restore, and none that the steps after one are worse. Qwen 4 can move to the coordinator with its present steps.

**How far Qwen 4's production kernels are from strict is a question of its own.** Twelve prompts of 1,300 to 3,600 tokens, each read whole and in two parts, and then the same eight tokens, on `zbook` (gfx1151), without a cache and without drafts:

| Comparison | Mean KL divergence, 9 positions | Largest, first token |
| --- | --- | --- |
| Strict, whole against two parts | 0 | 0 |
| Production, whole against two parts | 0.043 | 0.26 |
| Production against strict, whole | 0.062 | 1.84 |
| Production against strict, two parts | 0.070 | 2.94 |

So the model does not depend on the steps, and the production kernels do. NemoChonk's are at 0.002. Both ways of reading are about equally far from strict, so the cache does not make it worse. This was so before this campaign. The divergence from strict is a diagnostic and no gate. The gate is the loss on known text, and Qwen 4 passes it: `scripts/quality_gate.py` on `zbook` at `bb98157ac` gives -0.0013 nats per token for production less strict over 3,358 tokens (95% interval -0.0068 to +0.0039, limit +0.005). The worst category is +0.0015, all 16 retrieval answers are right in both, and three runs are the same.

**A long prompt goes on wherever a short one does.** Qwen 4 reads a cold prompt of more than 4,096 tokens in steps of a fixed grid, and it went on only from positions of that grid. So a conversation that grew past 4,096 tokens read up to 4,096 tokens again at each turn. The rule kept the steps of a cold run (`05744eb36`); no loss of quality was behind it. Without it, on 80 prompts of 4,200 to 8,000 tokens from ten texts (documents, Python code, retrieval prompts in English and Japanese), with 32 real next tokens each, `zbook` (gfx1151), production:

| | Loss after going on, less loss of the cold run, nats per token |
| --- | --- |
| All 80 | -0.0058, 95% interval -0.0115 to -0.0006 |
| The best and the worst text, 8 prompts each | -0.0185 and +0.0071 |

The limit is +0.005, and +0.02 for one category. The old rule would have gone on in none of the 80. What users get, through the server with drafts, one run each:

| | Before | Now |
| --- | --- | --- |
| A conversation of six turns with thinking | 19.7 s | 12.9 s |
| Its turns past 4,100 tokens, each | 5.2 to 5.7 s | 2.1 s |
| Six chats behind a system prompt of about 4,040 tokens | 28.0 s | 22.8 s |

Repeated hashing and scans are in [K](HOST-SCALING.md#from-the-shared-prefix-store).

## What P7 checked

Real weights on `zbook` (gfx1151) through one `LLM` and the server around it: NemoChonk Nano 95B, Qwen3.6-35B-A3B and Qwen3.8-27B (Q4_K_M), and Qwen4-35B-A3B (UD-Q4_K_XL). Not checked for lack of weights or hardware: NemoChonk Flash 422B, Hy4.1 Flash, Laguna, Muse Glimmer, Gemma 4, DFlash2 on Qwen 4, and gfx1100.

### All routes

`tests/test_live_prompt_routes.py` sends four prompts with a common beginning down each route, and starts each route with an empty store: a prompt, two that continue it, and one that leaves it in the middle.

| | Result |
| --- | --- |
| Completions: ordinary, streaming, direct, direct streaming, drafting, drafting streaming, drafts after ordinary, ordinary after drafts | All eight report the same `cached_tokens` for each prompt |
| Chat: ordinary and drafting, each with and without streaming | The same |
| Texts | The same within ordinary and within drafting routes. In the strict profile, which I ran for both Qwen models, the same on all eight |
| A stop sequence, a stop token, the end token | The same end and text from a direct and a streaming call, and equal records: the log-probability of each token, the two likeliest tokens and their bytes |

If the first of two equal prompts asks for no log-probabilities and the second one does, Qwen 4 reads it again. It stores only the token that comes next, unless a request needs more.

On Qwen 4 the second of two chat prompts with one beginning reuses nothing, and the third one does. The template closes the first prompt, so the second does not continue it. A shared beginning is stored only where 512 tokens are left to read, and only once a second prompt has it.

### Clients that leave while memory is short

`tests/test_live_prompt_pressure.py` sends 48 streaming requests from six clients, half with drafts. About a third of them mean to leave in their prompt and a third in their answer. The test records what each one did: an answer that is complete has to say so, and a timeout that was not planned fails the test. Each allocation that may take room from stored prompts fails once first, and there is room for two prompts. Afterwards no prompt is borrowed or counted as being read, the bytes add up, and the same prompts give the same texts and reuse as before.

This found two defects of the limit on the number of prompts. Plain Qwen has that limit, and the test set it for the others too:

- The store could try to drop a prompt that another one continues, and the engine stopped (`0cf0af00e`).
- A model that moves prompts to the host kept more than the limit, because a move counted as making room.

Once, with two servers side by side, both stopped until one was ended. That is a [hang of the GPU](../../reference/DEBUG-GFX1151-SERVING-STALL.md#a-hang-that-a-remap-did-not-free-27-december-2026) and still open. Each model passed on its own.

A conversation of five turns to 12,203 tokens on Qwen3.6, with and without drafts, and DMS with drafts on 5,596 tokens answer normally. Both ended with HTTP 500 in v0.12.1.

## Tests that close it

| Test | State |
| --- | --- |
| The cache is turned off, or the model closed, during a restore | Coordinator, Muse Glimmer; NemoChonk waits for the step, because its pages are only safe with the thread that runs the model |
| Target pages are kept, and keeping the draft pages fails | NemoChonk |
| A device copy fails halfway through a save | NemoChonk |
| One entry fails to release during a full clear | Store |
| A copy fails, and so does the release of its block | Store, coordinator |
| One part of an entry fails to release, on the host or with a device fault | NemoChonk |
| Two running requests borrow overlapping prefixes; one is cancelled, memory runs short and its slot is used again | NemoChonk: on host memory, on the device slot by slot, and through the engine loop with and without drafts |
| A pool is built again while prompts from the old one are stored | NemoChonk |
| An allocation fails for lack of memory; an allocation reports a device fault | Coordinator, NemoChonk |
| Equal token ids, different images | Muse Glimmer, NemoChonk |
| Two requests match one prefix and one is cancelled | Qwen GGUF, live |
| An eviction during another request's restore | Coordinator; open for the families that do not use it |
| Shutdown while a snapshot is being built, or the cache is cleared or turned off then | Coordinator, with copied rows and with pages: it waits for that snapshot, and nothing is stored after it |
| An ordinary and a drafting request share a prefix | Qwen GGUF, live |
| A slot is used again while a prefix outlives it | NemoChonk |
| Streaming and non-streaming report the same reused tokens | [Live](#all-routes): NemoChonk, Qwen3.6, Qwen3.8, Qwen 4 |
| The same prompts on all routes: direct, streaming, completion, chat, drafting | The same four. Hy4, dense Llama and Muse Glimmer by unit and GPU tests with small checkpoints |
| Clients leave in their prompt or answer while memory is short | [Live](#clients-that-leave-while-memory-is-short): the same four |
| **A synthetic paged-attention model with no prefix methods reuses its prompt** | `test_integration_session_text.py`, through `LLM` and the server; small forms in the coordinator's tests |
