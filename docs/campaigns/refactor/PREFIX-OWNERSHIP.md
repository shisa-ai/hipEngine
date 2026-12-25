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
| **P2. Inventory** | Trace every implementation over the models and routes. The [table below](#what-exists) is the start | Each difference has a reason in the architecture or is a candidate for extraction |
| **P3. Coordinator** | One owner for configuration, lookup, checkpoint positions, memory pressure and reporting | Generators no longer implement common policy |
| **P4. Storage strategies** | Shared pages, copied blocks and compact snapshots behind one contract | The existing strategies work without their own coordination |
| **P5. Drafting providers** | A provider reports what it can resume from and what it has to replay | Drafting does not turn off reuse of the target's state |
| **P6. Inheritance** | Capabilities come from the registered backend and model metadata | An ordinary new model reuses prompts with no prefix code |
| **P7. Qualification** | Direct, resident, streaming and server routes, under concurrency and memory pressure | Correct output, real reuse, safe eviction and true accounting |

Take Hy4 and Muse Glimmer as the first pair. NemoChonk is the counterexample with recurrent state. Qwen's paged and DMS paths check that the contract is not just a wrapper around copied blocks. Do not force one physical representation on all of them.

Every fix or stage lands alone, and the default path keeps working after each.

## What P1 changed

| Finding | Correction |
| --- | --- |
| Turning the cache off in Muse Glimmer or NemoChonk could free blocks that a restore was reading | Configuration, clearing and shutdown take the generator's lock, as in Hy4. NemoChonk's resident steps take it too. Turning the cache off also empties the drafter's store |
| A NemoChonk save that failed late kept its memory and pages, with no entry to evict | Each hold is on the entry as soon as it exists. A failure releases all of them |
| When one release failed, `clear` lost the other entries, and `remove` stopped counting the entry | The store tries every entry. One that fails can no longer be matched, still counts in its bytes and is tried again by the next `clear`. The first error is raised |
| Any `RuntimeError` counted as a lack of memory, also a device fault | `is_out_of_memory` in `core/hip.py` recognizes only a real shortage. Everything else is raised |

`test_unit_prefix_store.py`, `test_unit_nemochonk_prefix.py` and `test_unit_muse_glimmer_prefix_reuse.py` cover each case and fail on the old code. No ordinary server request is known to reach the first one, because the engine loop is the only driver.

The lock is enough while one thread runs a model. A **lease** is the general answer: a match borrows its entry until the last read from it ends, and eviction leaves borrowed entries alone. It belongs to P3.

## What exists

Read from the code on 26 December 2026.

| Family | State | Store | Checkpoints | Limit |
| --- | --- | --- | --- | --- |
| Qwen GGUF, paged | Shared pages and a recurrent snapshot | `RadixCache` | 256-token pages | One retained snapshot per request slot, and 1 GiB of snapshots |
| Qwen GGUF, MTP | Drafter checkpoint | `PrefixCheckpointStore` | With the target | By count |
| Qwen GGUF, DFlash2 | Copies of the recurrent state and the drafter's window; the K/V stays in the session | `DFlash2PrefixCache` | End of the prompt and of the reply | Four copies, one session |
| Qwen GGUF, DMS | Compact snapshot, partly on the host | `DMSPrefixCache` | Whole prompt and block boundaries | 16 entries, 4 GiB |
| Qwen 4 | Shared row segments and a private recurrent copy, with host parking | `Qwen4ExpPrefixCache` | Own rules. Segments are shared by origin, not by content | Bytes and entries |
| Hy4 | Copied blocks | `PrefixStore` | 512 tokens | One full context |
| Muse Glimmer | Live session and copied blocks | `PrefixStore`, a second one for DFlash | 1,024 tokens | A quarter of the free memory, with a cap |
| NemoChonk | Recurrent copy and shared pages, target and MTP | `PrefixStore` | 512 tokens | Bytes, and pages on demand |
| Gemma 4, Inkling 2, dense Llama, PARO | None | | | |

## Open points for P2

- **Qwen forgets conversations too early.** It keeps one snapshot per slot. Eight agents that took turns on a four-slot Qwen3.8-27B server got 0 cached tokens in every second turn. `HIPENGINE_GGUF_PREFIX_RETAINED_SNAPSHOTS` raises the limit. The default should follow memory, not slots.
- **A cached prompt can round differently.** NemoChonk stops at 512-token positions to save. A short last step then uses other arithmetic than a long one. On Nano, 6 of 23 texts differed with the cache on; the largest logit difference was 4.1 and the KL divergence between 2e-10 and 4e-4. Restored state is not the cause: eight of eight prompts gave the same bits as a cold prompt computed in the same steps. Which of the two is closer to a reference has not been measured. The coordinator should know which positions and step sizes a profile allows.
- **Session keys.** NemoChonk's direct route reuses text only with a `resident_session_key`, for reading and for saving. The server's route matches by content. A key may be a hint; it should not be a condition.
- **Image tags.** Muse Glimmer's target store has them in its names and its DFlash store does not. No image request reaches that drafter today. Target, drafter and helper state should share one identity.
- **Configuration.** Every family resolves the mode itself. Turning the cache off should cover the target, the drafter, the live session and pending work in one place.

Repeated hashing and scans are in [K](HOST-SCALING.md#from-the-shared-prefix-store).

## Tests that close it

| Test | State |
| --- | --- |
| The cache is turned off, or the model closed, during a restore | Muse Glimmer; NemoChonk waits for the step |
| Target pages are kept, and keeping the draft pages fails | NemoChonk |
| A device copy fails halfway through a save | NemoChonk |
| One entry fails to release during a full clear | Store |
| An allocation fails for lack of memory; an allocation reports a device fault | Store, NemoChonk, Hy4 |
| Equal token ids, different images | Muse Glimmer |
| Two requests match one prefix and one is cancelled | Qwen GGUF, live |
| An eviction during another request's restore | Open |
| Shutdown while a snapshot is being built | Open |
| An ordinary and a drafting request share a prefix | Qwen GGUF, live |
| A slot is used again while a prefix outlives it | Open for the shared store |
| Streaming and non-streaming report the same reused tokens | Open for all families |
| The same prompt twice: direct, resident, streaming, completion, chat, drafting | Open |
| **A synthetic paged-attention model with no prefix methods reuses its prompt** | Open; this is the acceptance test of P6 |
