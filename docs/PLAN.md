---
status: normative
owns: Architecture, plugin boundaries, phase roadmap, LoC budgets, and the invariants that define hipEngine.
---
# hipEngine — Purpose-Built Inference for AMD RDNA3

> **Status:** Design document — architecture and roadmap for a clean-host inference engine built around proven gfx1100 kernels.

Architecture and roadmap are normative. Dated status reports and past campaign
instructions are history. Use [execution profiles](EXECUTION-PROFILES.md) for
admission and promotion and [optimization](OPTIMIZATION.md) for retries.

## What hipEngine Is

hipEngine is a local LLM inference engine designed from the ground up for AMD RDNA3 GPUs (gfx1100, W7900-class). It pairs a minimal, purpose-built Python host with a complete suite of hand-tuned HIP kernels developed through 100+ iterations of profiling and optimization on real W7900 hardware.

The name signals exactly what we optimize for: **HIP** (AMD's GPU compute platform) as a first-class target, not a CUDA port or afterthought.

## Why hipEngine Exists

Existing inference engines fall into two categories that both fail the W7900 user:

1. **CUDA-first engines** (vLLM, ExLlamaV3, TensorRT-LLM) — treat AMD as a second-class port, disable their best features on ROCm, or don't support it at all.
2. **Generic PyTorch engines** (nano-vllm, HF Transformers) — run on ROCm but leave massive performance on the table because they never replace PyTorch's generic kernels with architecture-specific ones.

hipEngine occupies the gap: **a ROCm-native engine where every hot path has been profiled and replaced with a gfx1100-optimized kernel**, while maintaining the API compatibility and server features users expect.

## References & Lineage

hipEngine is informed by a lineage of inference engines with different strengths. We characterize them by **lines of code** as a proxy for complexity — our goal is a host layer orders of magnitude smaller than production engines, paired with a kernel layer that rivals their performance on AMD hardware.

All numbers marked ✓ were measured directly against the checked-out source in this workspace (`wc -l`, with embedded HIP source strings in Python files counted separately). Numbers marked (unverified) are from upstream reports; we have not audited them.

| Engine | Host LoC | Kernel LoC | Total | Language | What We Learned |
|--------|----------|------------|-------|----------|-----------------|
| **nano-vllm** (`rocm` branch) ✓ | 1,629 | ~20 (1 Triton: `store_kvcache_kernel`; paged attn uses torch SDPA) | ~1,650 | Python | Clean scheduler/engine separation; `torch.compile` discipline; pure-PyTorch ROCm compatibility |
| **mini-sglang** (`rocm` branch) ✓ | 9,908 Python (incl. ~1,100 kernel wrappers) | 520 HIP (`hip_expert_smoke.hip`) + 193 Triton (`fused_moe.py`) + ~1,800 C++/CUDA infra (nccl227.h, tensor.h, utils.cuh) | ~12,400 | Python + HIP/C++ | Production server (FastAPI/ZMQ); RadixCache prefix caching; W8A8 dynamic quant; MoE model definitions; overlap scheduling |
| **ds4** (antirez) | ~18,000 (unverified) | ~3,000 Metal + CUDA (unverified) | ~21,000 | C | Single-file C engine; GGUF mmap loading; session-based KV cache with save/restore; MTP speculative decode; "thinking modes" for reasoning; Metal graph capture; minimal host complexity with maximal kernel density |
| **hipfire** | ~6,000 (unverified) | ~4,000 HIP (unverified) | ~10,000 | C++ / HIP | gfx1100 HFQ4 GEMV with `__launch_bounds__(32,16)`; 32-thread workgroups; packed uint32_t nibble loads; fused RMSNorm+MQ+RoPE; attention_flash_asym3_tile; kv_fold_asym3; boundary fusion thinking |
| **llama.cpp** Qwen slice ✓ | ~60k (25k `src/` + 34k `common/`) | ~62k (25k ggml core + 37k ggml-cuda, reused by ggml-hip via hipify) | ~122k | C/C++ | Vulkan beats HIP on W7900 due to workgroup shape (64-thread wave64 vs 256-thread 8-wave32); `sudot4` mixed-signed dot4; coalesced Q8_1_x4 activation loads; graph-level fusion; `-amdgpu-unroll-threshold-local=600` compiler flag |
| **llama.cpp** total ✓ | ~104k (70k `src/` + 34k `common/`) | ~215k (cpu 75k, cuda 37k, vulkan 31k, sycl 31k, metal 20k, hexagon 21k, opencl 15k, others ~25k) | ~320k | C/C++ | (same) |
| **vLLM** | ~50,000 (unverified) | ~15,000 CUDA + Triton (unverified) | ~65,000 | Python/C++ | Continuous batching; PagedAttention; FlashAttention integration; production serving features; **CUDA-only kernel layer** |
| **ExLlamaV3** | ~8,000 (unverified) | ~25,000 CUDA PTX-heavy (unverified) | ~33,000 | Python/C++/CUDA/HIP | EXL3 quantization (QTIP-based); Marlin-inspired GEMM; persistent cooperative-group kernels; **now ships RDNA Wave32 kernels for Linux ROCm** |

### What Each Reference Taught Us

**nano-vllm** — The ~1,600-line host is the right order of magnitude. Its scheduler (prefill/decode alternation), block manager (paged KV), and model runner separation are sound architecture. We keep the *shape* of these components, not the code, because our kernel dispatch model is different.

**mini-sglang** — The FastAPI/ZMQ server is production-ready and directly portable. RadixCache is algorithmically valuable for prefix sharing. W8A8 quantization math is correct. MoE model definitions (Qwen3 MoE, Qwen3.5 MoE, at 530 + 805 lines respectively) save us from writing them. But the ~9,900-line host carries overlap scheduling, pynccl distributed, and CUDA graph assumptions we don't share.

**ds4** (antirez) — The most instructive reference for host design. ~18,000 lines of C for a complete DeepSeek V4 Flash engine with Metal and CUDA backends. Key lessons:
- **Session-based KV cache**: `ds4_session_sync()` reuses prefix state; `ds4_session_save_payload()` / `load_payload()` for disk persistence. This is a richer KV lifecycle than our current paged-only model.
- **MTP speculative decode**: Built-in multi-token prediction with `mtp_draft_tokens` and `mtp_margin`.
- **Thinking modes**: `DS4_THINK_NONE` / `HIGH` / `MAX` with reasoning effort prefixes injected at the prompt level.
- **GGUF mmap loading**: Zero-copy weight loading with kernel page cache.
- **Metal graph capture**: Full model graph capture for zero-launch-overhead inference.
- **Single-file vertical design**: `ds4.c` owns everything — loader, CPU kernels, Metal driver, tokenizer. This density is the opposite of our layered approach; both are valid depending on goals.

**hipfire** — Another gfx1100-focused engine. Corroborates our kernel principles independently:
- 32-thread workgroups with `__launch_bounds__(32, 16)` for GEMV
- Packed `uint32_t` nibble loads for Q4
- Four independent FP32 accumulators for ILP
- Fused `rmsnorm_mq_rotate` at layer boundaries
- `attention_flash_asym3_tile` and `kv_fold_asym3` as future templates for streaming attention / KV quant

**llama.cpp** — The Vulkan vs HIP comparison on W7900 was our most valuable reference analysis:
- Vulkan uses 64-thread wave64 single-row kernels with subgroup reduction
- HIP uses 256-thread 8-wave32 blocks with LDS/barrier reduction
- For small-K expert-down matvecs (ncols=512), the HIP shape wastes most threads
- RADV/ACO schedules shaders better than ROCm LLVM-AMDGPU for this shape
- The `-amdgpu-unroll-threshold-local=600` flag makes HIP prefill much faster
- Graph-level fusion matters: llama.cpp HIP had ~1600 dispatches/token vs Vulkan's fewer

**vLLM** — The feature set is the target (continuous batching, PagedAttention, production serving) but the implementation is CUDA-only and ~65,000 lines. Not directly portable; we match features selectively.

**ExLlamaV3** — EXL3 is no longer CUDA-only (checked 2027-01-02). Upstream has RDNA Wave32 kernels (MIT), and Crucible (Apache-2.0), Kyojin (MIT) and strix-trellis (Apache-2.0) have gfx1151 ones. The earlier 4–8 week estimate and deferral assumed porting the PTX layer. [TRELLIS.md](reference/TRELLIS.md) owns the implementation sequence.

## Multi-GPU Strategy

Our compute kernels operate on local device tensors. The host plan owns
multi-GPU sharding, communication, and state. Local-shape tuning or fused
communication consumers may require registered kernel variants.

The concrete dense TP2 implementation plan is
[`QWEN38-27B-GFX1100-TP2.md`](campaigns/QWEN38-27B-GFX1100-TP2.md): one W7900 plus one
RX 7900 XTX on the same PCIe host, prioritizing single-request latency and
separately qualified MTP gains. This is planned work, not implemented support.
It requires measured communication break-even, hybrid attention/state sharding,
and execution-profile qualification before default promotion.

### Tensor Parallelism (TP) — Default Path

| Aspect | Approach | Rationale |
|--------|----------|-----------|
| Sharding | Column-parallel for QKV/gate_up, row-parallel for o_proj/down | Standard TP, minimizes communication |
| Communication | RCCL via `ctypes` on `librccl.so`; measure peer-copy/local-sum alternatives | Torch-free runtime; no `torch.distributed` on the generate path |
| KV cache | Local head shards, with necessary KV-head replication | Preserve grouped-query mapping and `KVLiveSpans`; recurrent layers shard complete state groups |
| All-reduce points | Inside each layer after attention output and MLP down; shared-expert reduction where applicable | Complete each sum before its dependent residual/next operation |
| Process model | Single-process multi-GPU preferred; multiprocessing fallback | Explicit HIP devices/streams and grouped collective launches |

Reuse local compute kernels where shapes/layouts permit. Validate packed quant
boundaries and row-split arithmetic; sharding is not automatically bit-exact to
the single-GPU reference.

### Pipeline Parallelism (PP) — For Very Large Models

| Aspect | Approach | Rationale |
|--------|----------|-----------|
| Layer sharding | Assign contiguous layer ranges to GPUs | Simpler than interleaved |
| Communication | P2P tensor transfer between stages | `hipIpcMemHandle` + `rccl` point-to-point, or MPI sendrecv |
| Bubble | Micro-batching to hide pipeline bubbles | Standard GPipe/PipeDream approach |
| KV cache | Each GPU holds its layer range's KV | Natural with layer sharding |

**Kernel impact: None.** Kernels run on their assigned layers.

### Expert Parallelism (EP) — For MoE Models

| Aspect | Approach | Rationale |
|--------|----------|-----------|
| Expert sharding | Distribute experts across GPUs | Each GPU holds subset of experts |
| All-to-all | `all_gather` for expert outputs | Needed when experts span GPUs |
| Router | Replicated on all GPUs | Small, router decision is local |
| Shared expert | Replicated or assigned to one GPU | Depends on size |

**Kernel impact: Minimal.** The `w8a16_gate_up_shared_t_decode_v2_kernel` already handles shared+selected experts. EP adds an all-to-all after expert dispatch.

### What We Don't Do (Yet)

| Approach | Why Deferred |
|----------|-------------|
| **ZeRO-style parameter sharding** | Adds complexity for marginal gain on 2-4 GPU consumer setups |
| **Sequence parallelism (SP)** | Not needed until context lengths exceed single-GPU KV capacity |
| **NVLink-optimized collectives** | No NVLink on consumer AMD; PCIe is the bottleneck |
| **pynccl custom communicators** | mini-sglang uses this; hipEngine uses `rccl` via ctypes (torch-free). Adding pynccl would require torch as a hard dep |

### Implementation sequence and scope

1. Measure topology, peer transfers, small-message reductions, and same-host
   single-GPU AR/MTP baselines before predicting a speedup.
2. Establish explicit device ownership and safe grouped collective launches.
3. Build byte-preserving GGUF shard manifests and independent reconstruction
   tests; integrate MLP, full-attention, and recurrent-state sharding in order.
4. Qualify end-to-end AR before graph/transport/local-shape optimization.
5. Add a rank-owned MTP draft and TP2 multi-row target verification with exact
   distributed commit/rollback; measure against true TP2 AR and TP1 MTP.
6. Gate public support on profile, lifecycle, and matched performance evidence.

See the campaign for packet exit criteria and the benchmark matrix. The former
~150–200-line/~2-day TP sketch omitted device ownership, hybrid state, quantized
layouts, and numerical qualification; it is not a validated implementation
budget. Estimate effort after the topology and shard inventory packets. Later
phase budget rows are historical planning placeholders, not an estimate for
this campaign.

MoE TP2/TP4, pipeline parallelism, expert parallelism, and sequence parallelism
remain separate future work. Do not expand the dense TP2 campaign into them.

## Tiered Memory & Offloading

hipEngine treats memory as a hierarchy of tiers with async migration, not a single GPU buffer. This can run models and contexts beyond single-GPU memory without changing request lifecycle or scheduling. Hot/cold codecs may still require registered transform, restore, or attention kernels; “tiering” is not permission to hide format work.

### TieredTensor Abstraction

```python
# hipengine/memory/tiers.py
class MemoryTier(Enum):
    DEVICE = auto()      # GPU VRAM (48 GiB on W7900)
    HOST_PINNED = auto() # CPU pinned memory (fast DMA)
    HOST = auto()        # CPU regular memory
    DISK = auto()       # NVMe/SATA SSD

@dataclass
class TieredTensor:
    """Tensor that may live on any tier, with async migration."""
    shape: tuple
    dtype: DType                                  # hipengine.core.dtype
    tier: MemoryTier
    data: hipengine.Tensor | mmap.mmap | None
    
    def to(self, tier: MemoryTier, stream=None) -> TieredTensor:
        """Async migrate. Returns immediately, copy in background."""
        ...
    
    def ensure_ready(self) -> hipengine.Tensor:
        """Block until data is on DEVICE and ready for kernels."""
        ...
```

### KV Cache: 3-Layer GPU-CPU-Disk (ktransformers-style)

```python
# hipengine/kvcache/tiering.py
class KVColdTier(Protocol):
    """Optional component of one resolved KVCacheBackend."""

    def plan_pools(self, hot_spec: KVBackendSpec) -> KVPoolPlan: ...
    def estimate_store(self, snapshot: StoredState) -> ResourceClaimSet: ...
    def store(self, snapshot: StoredState) -> MaintenanceWork: ...
    def estimate_restore(self, object_id: str) -> ResourceClaimSet: ...
    def restore(self, object_id: str, hot_backend: KVCacheBackend) -> MaintenanceWork: ...
    def evict(self, pressure: ResourceClaimSet) -> list[str]: ...
```

| Tier | Latency | Bandwidth | Use Case |
|------|---------|-----------|----------|
| **Device (VRAM)** | ~1 μs | ~864 GB/s (GDDR6) | Active decode, prefill, hot KV |
| **Host Pinned** | ~10 μs | ~16 GB/s (PCIe4) | Warm KV prefix, prefetch target |
| **Host Regular** | ~100 μs | ~50 GB/s (DRAM) | Cold weights, CPU fallback |
| **Disk (NVMe)** | ~100 μs | ~7 GB/s | Cold KV, session persistence |
| **Disk (SATA)** | ~1 ms | ~500 MB/s | Archive, very cold sessions |

### Weight Offloading: Hot/Cold Layer Assignment

```python
# hipengine/models/tiered_model.py
class TieredModel:
    def __init__(self, spec: ModelSpec, tier_config: TierConfig):
        # Hot layers (early, frequently used) on device
        # Cold layers (late, rarely used) on host
        for i in range(spec.num_layers):
            tier = tier_config.layer_tier(i)
            self.layers.append(TieredLayer(spec, i, tier))
        
        # MoE: hot experts on device, cold on host
        if spec.num_experts:
            self.expert_tiers = ExpertTierManager(
                hot_experts=tier_config.hot_expert_count,
                device=device, host=host,
            )
```

### Session Persistence (ds4-style)

```python
# hipengine/session/persistence.py
class SessionPersistence:
    """Save/restore full inference state including KV cache.
    Enables: resume conversations, server restart recovery,
    multi-session switching without re-computing prefixes."""
    
    def save(self, session, path) -> SessionSnapshot:
        # Serialize: prefix tokens, KV payload, sampling state
        # Compress KV, write atomically
        ...
    
    def load(self, snapshot, engine) -> Session:
        # Restore KV from disk to appropriate tier
        # Fast path: if prefix in cache, skip recompute
        ...
    
    def sync(self, session, prompt_tokens):
        # ds4_session_sync equivalent:
        # Reuse common prefix from checkpoint, only evaluate suffix
        common = longest_common_prefix(session.tokens, prompt_tokens)
        if common > 0:
            session.rewind(common)
            session.extend(prompt_tokens[common:])
        else:
            session.rebuild(prompt_tokens)
```

### MoE Expert Tiering (ktransformers-style)

For 256-expert models where only 6-8 are active per token:

```python
# hipengine/moe/tiered_experts.py
class TieredExpertManager:
    """Hot experts (frequently activated) stay on device.
    Cold experts live on host, fetched on-demand."""
    
    def forward(self, hidden_states, selected_experts):
        device_experts = [e for e in selected_experts 
                         if self.experts[e].tier == DEVICE]
        host_experts = [e for e in selected_experts 
                       if self.experts[e].tier == HOST]
        
        # Device path: native fused kernel
        out_device = native_fused_moe(hidden_states, device_experts)
        
        # Host path: CPU kernel or async prefetch+GPU
        if host_experts:
            out_host = cpu_moe_kernel(hidden_states, host_experts)
            # Or: prefetch then native_fused_moe
        
        return combine(out_device, out_host)
```

### Integration with `KVCacheBackend`

```python
# Registry factories validate complete compositions before engine startup.
backend = KVBackendRegistry.resolve(
    topology="paged_dense", hot_codec="bf16", tier="device_only")
backend = KVBackendRegistry.resolve(
    topology="paged_dense", hot_codec="int8_per_token_head", tier="host_lru")
backend = KVBackendRegistry.resolve(
    topology="dms_compact", hot_codec="fp8", tier="kvtc_cold")
```

One resolved composition owns one global hot pool set plus optional cold pools.
DMS is a retention topology; KVTC is a cold codec. Neither owns a second
scheduler. Device pools with a release provider can retract free trailing growth
units after the configured idle grace period, never below their load-time floor.
Reclamation holds the page-ledger lock through storage changes and ledger
truncation; superseded pointer tables are freed after the ledger adopts their
replacement. Live leases, cache
references, pins and in-flight epochs prevent release. An unrecoverable mapping
restoration fault makes the pool refuse further admission.

### Why No Scheduler Changes

The kernel layer sees raw device pointers through the hot backend's
`KVStorageView`. The common scheduler reserves transfer/restore claims and
schedules maintenance work before a request becomes ready. Lossless byte
migration may reuse the same attention kernels; compression, reconstruction,
or mixed-tier attention requires separately registered codec kernels. Async
prefetch can hide latency, but promotion requires measured TTFT/ITL behavior.

### Offloading Roadmap (LoC)

| Feature | New LoC | What It Does |
|---------|---------|--------------|
| `device_only` default | 0 | Current behavior, everything on GPU |
| Host pinning + prefetch | ~200 | `TieredTensor.to(HOST_PINNED)`, async streams |
| Disk spillover | ~200 | NVMe/SATA KV block storage, mmap |
| DMS per-head/layer | ~300 | Importance scoring, selective eviction |
| Expert CPU offload | ~300 | ktransformers-style hot/cold expert tiers |
| Session save/restore | ~150 | ds4-style full state serialization |
| NVMe direct storage | ~400 | Research: bypass page cache for KV |

## Core Principles

| Principle | Meaning |
|-----------|---------|
| **HIP-first, not CUDA-ported** | Every kernel is written for gfx1100/RDNA3 wave32 defaults, vec8 FMA patterns, and cache hierarchy. No PTX, no `cp.async`, no tensor-core assumptions. |
| **Multi-backend from day one** | The kernel tree is parameterized by target (`hip_gfx1100`, `hip_gfx1151`, `cuda_sm86`, `cpu_reference`). Adding a backend adds a sibling directory and registry entries — no engine rewrites. CUDA, Strix Halo, and future hardware are peers of gfx1100, not ports. |
| **Clean host, proven kernels** | The Python host is ~700 lines of purpose-built scheduling and dispatch. The kernel layer is ~18,600 lines of proven, profiled HIP + C++ bindings (120 `__global__` kernels) from the nano-vllm-amd research lineage. Kernel bodies take raw device pointers — torch-independent — so only the host-side launch wrappers change when retargeting to a new backend. |
| **Torch-free at runtime** | hipEngine does not import `torch` at inference time. We own a thin `hipengine.Tensor` over HIP/CUDA device pointers, call `hipblasLt` / `hipGraph` / loading libs via `ctypes`, and JIT kernels with `hipcc` + `ctypes.CDLL` (no `torch.utils.cpp_extension`). This removes a 1.7 GiB dependency. Optional `hipengine[torch]` extra exposes dlpack interop for users who want to hand in torch tensors. |
| **Fast dispatch, no Python in the hot path** | Decode forward is captured at warmup and replayed with zero Python kernel-dispatch overhead per subsequent step. Native `hipGraph` remains the default; an explicit, architecture-gated in-tree retained-PM4 transport may lower admitted kernel-only graphs to one ROCr submission. Python runs only once per token for sampling. |
| **Fused + unfused kernels coexist** | Every fused composite (`rmsnorm_rotate`, `gate_combine_residual`, etc.) has an unfused chain equivalent. The dispatcher prefers fused when a registered composite matches the upcoming op chain and falls back to unfused primitives when not. Unfused kernels also serve as the correctness baseline. |
| **Explicit execution profiles** | `strict`, `production`, and `batch_invariant` separate reference arithmetic, bounded production implementation drift, and cross-composition reproducibility. Every profile preserves exact request/control ownership; profile selection resolves once to registered variants rather than adding hot-path branches. |
| **Library-first, server-included** | `pip install hipengine` gives you `from hipengine import LLM` plus the `hipengine serve` OpenAI-compatible server CLI. The torch-free inference hot path still does not import FastAPI/Uvicorn. |
| **Extensible by design** | Four orthogonal plugin axes — **backend**, **model**, **quant**, **layer** — not hardcoded branches. See Extensibility Design. |
| **Evidence-backed performance** | Every performance claim comes with a reproducible benchmark command, hardware context, and workload shape. No marketing numbers. |

### Execution-profile architecture

Profiles: `production` (the default, any arithmetic that passes the quality
gate), `strict` (the reference arithmetic, a debugging and bisection oracle),
`batch_invariant` (fixed-seed equality across batch compositions) and `fast`
(opt-in, routes that passed the operator gate but not yet the model gate).
Production quality is decided by an operator gate (each kernel against a
float64 reference within its precision class) plus a model-quality gate
(gold-text NLL and a task battery), not by KL distance from the strict
trajectory. A new geometry in a supported family inherits the family's
production plan where its kernels support the shapes.

Execution profile is orthogonal to weights, quant, KV storage, sampling and
speculative policy. It resolves to an immutable variant manifest over the
`(backend, layer, quant, variant)` registry. It is not a fifth plugin axis and
adds no `if profile` branches to hot paths. Missing benchmark coverage is not an
implementation failure: run implemented paths and fix what fails.

The contract (exact ownership, the quality gate, promotion) is normative in
[`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md). Failure containment and group
eligibility are in
[`reference/EXECUTION-OWNERSHIP.md`](reference/EXECUTION-OWNERSHIP.md). The
owner-binding details of individual GGUF binders (verifier rowtile, recurrent
state storage, GDN capture, router and rowtile selections, F32 residual and R28)
are in this section's Git history before 2026-12-11. The previous profile policy
is [`archive/EXECUTION-PROFILES-2026-12.md`](archive/EXECUTION-PROFILES-2026-12.md).

## Architecture

Start with [Architecture and subsystem boundaries](ARCHITECTURE.md) for the
production ownership map and navigation. The four-axis kernel registry selects
implementations; generation, KV/retention, speculative transactions and resource
lifetime are separate subsystem boundaries. Family runtimes explicitly hold the
JIT shared-library handles they dispatch through; build caching and compilation
remain in `hipengine.core.build`, not a separate registry axis. The
[whole-library ownership boundary](ARCHITECTURE.md#kernel-selection-versus-model-and-subsystem-composition)
also covers EVIE/Surya's specialized HIP builders and injected handles. This plan
remains the source of architectural invariants and roadmap decisions.

Qwen dense KV and both compact-DMS selections share request validation, session
acquisition and lease retirement. Their supported compositions remain distinct;
[KV/DMS integration](reference/KV-DMS-INTEGRATION.md) names the actual production
consumers and the generic backend adapters that are not universal entry points.

OpenAI request models live in `hipengine/server/schemas.py`, independently of
application composition. Schema imports stay free of FastAPI, generation and
runtime imports. The server package lazily resolves its public app exports;
application code, tests and scripts import request models directly from their owner.
Pure JSON Schema subset and value validation lives in
`hipengine/server/json_schema.py`, with only standard-library dependencies.
Request error translation, finish policy and live stream accounting remain in
HTTP composition. Tool and structured result validation lives in
`hipengine/server/chat_result_policy.py`, over explicit normalized policy values
and pure parser results. Application adapters preserve branch order and normalize
only active fields; they retain request errors, finish handling and response shaping.
Pure reasoning-tag splitting, terminal-marker handling and legacy JSON/XML tool-output
parsing live in `hipengine/server/chat_output.py`, with standard-library
imports only. The application owns model-protocol adaptation, request errors
and response shaping. Consumers import pure parser helpers directly from their
owner; the application imports only entry points used by its request handling.
Prometheus counters, metric normalization and text exposition live in
`hipengine/server/metrics.py`, with only standard-library dependencies. The
application collects one live snapshot per scrape, normalizes consumed fields
before freezing them, and supplies an immutable metrics snapshot. Engine/stat
lookup and capability discovery stay in the application. Readiness and health
payload composition lives in `hipengine/server/readiness.py`; the application
collects detached startup, service, queue and resource values, while lifecycle
state and live engine reads remain application-owned.
App-local chat transcripts, creation reservations and continuations live in
`hipengine/server/chat_sessions.py`. The store owns their locks and receives
explicit policy and operation inputs; the application translates typed state
errors and supplies tokenizer metadata at the existing validation point.
`hipengine/server/session_routes.py` owns authenticated list, delete, fork and
rollback routes; `hipengine/server/session_snapshot_routes.py` owns snapshot
export and restore. Pure snapshot construction and compatibility validation live
in `hipengine/server/session_snapshots.py`, with explicit model metadata and
narrow tokenizer operations. Snapshot export holds the session lock through
payload construction. `hipengine/server/chat_validation.py` owns shared role,
tool-call and transcript validation; chat and snapshot callers translate its
typed errors at their respective HTTP and state boundaries.
`hipengine/server/model_lifecycle.py` translates the explicit model-build spec,
attaches the existing breaker and closes the engine after the generation batcher
drains. Application composition keeps the engine reference and startup stages;
the generation service remains the sole device scheduler. Shutdown reads the
engine after draining so a handle created during drain is closed as well.
`hipengine/server/stream_events.py` owns SSE frame projection and explicitly
passed token/timing accounting. It receives prepared finish/error payloads and
stream values, not an engine, request or application state. Live sequencing,
queue backpressure, cancellation, tool parsing and terminal `[DONE]` yields stay
in HTTP composition; the generation service still owns device work.

### Layer Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│  USER INTERFACE                                                  │
│  • hipengine.LLM.generate()           (library API)              │
│  • hipengine serve                    (OpenAI-compatible server) │
│  • hipengine bench                    (benchmark launcher)       │
├─────────────────────────────────────────────────────────────────┤
│  LOADING (~900 lines, torch-free)                                │
│  • safetensors mmap + hipMemcpyAsync to device                   │
│  • HF config + chat template (json + jinja2)                     │
│  • HF tokenizers (Rust via pyo3, no torch)                       │
├─────────────────────────────────────────────────────────────────┤
│  DISPATCH (~700 new + ~10,900 adapted, Python)                   │
│  • Scheduler        — chunked prefill, decode batching           │
│  • KV Pool/Ledger   — backend-declared global pools + claims     │
│  • Prefix Cache     — PromptReuse, one store per loaded model    │
│  • Fusion Planner   — op chain → kernel plan, prefers fused      │
│  • Model Plugin     — Qwen3.5, Gemma 4, sansho, Llama            │
│  • Quant Plugin     — fp16, w8a8, w8a16, w4_paro, gguf           │
│  • Engine Loop      — hipGraph replay after warmup               │
├─────────────────────────────────────────────────────────────────┤
│  CORE (~1,900 lines, torch-free primitives)                      │
│  • hipengine.Tensor  — device ptr + shape/stride/dtype + dlpack  │
│  • device.py         — HIP/CUDA enumeration, multi-GPU context   │
│  • memory.py         — mmap + hipMemcpyAsync, pinned host mem    │
│  • hip.py            — hipGraph capture + replay via ctypes      │
│  • pm4/ (planned)    — exact graph inspection + retained ROCr IB │
│  • blas.py           — hipblasLt / cublasLt bindings (ctypes)    │
│  • build.py          — hipcc/nvcc subprocess + .so cache         │
├─────────────────────────────────────────────────────────────────┤
│  KERNELS (~18,600 HIP + bindings; 120 __global__; backend-keyed) │
│  • kernels/hip_gfx1100/   — W7900/RDNA3, proven kernels          │
│    ├─ attention/    — full_attn_decode, paged_attn_decode        │
│    ├─ linear_attn/  — conv prefill/decode, GDN recurrent         │
│    ├─ moe/          — router, group/scatter, w8a8_grouped, swiglu│
│    ├─ quant/        — w8a8_act, w8a16_linear, w8a16_moe, paro_awq│
│    ├─ wmma/         — i8 tile/GEMM                               │
│    ├─ norm/ rotary/ — rmsnorm, rotary                            │
│    ├─ fused/        — silu_mul, gate_combine, weighted_sum       │
│    └─ common/       — helpers.cuh + extension.cpp aggregator     │
│  • kernels/hip_gfx1151/   — Strix Halo / gfx1151 initial port    │
│  • kernels/cuda_sm86/     — NVIDIA (future)                      │
│  • kernels/cpu_reference/ — torch-free numpy, correctness        │
│  • kernels/registry.py    — (backend, layer, quant, variant)     │
└─────────────────────────────────────────────────────────────────┘
```


### Host Design: Why Clean Instead of Forked

The host is purpose-built because the existing options carry assumptions we don't share:

| Existing | Assumption | Why We Break It |
|----------|-----------|-----------------|
| nano-vllm | Dense models only, FP16/BF16 tensors | We need MoE-first, quantization-native tensors |
| nano-vllm | CUDA graphs, multiprocessing TP | ROCm graphs are weaker; we want single-process with optional gloo/nccl |
| mini-sglang | Overlap scheduling, ZMQ frontend | Adds complexity for throughput we can get from kernel efficiency |
| vLLM | FlashAttention, CUDA-only kernels, torch-bound | FlashAttn doesn't exist on ROCm; we ship our own FA2 prefill kernel; torch is not a runtime dep |
| all of the above | `torch.Tensor` as the universal value type | Our kernels take raw device pointers; torch is optional dlpack interop at the user boundary |

Our host is simpler because **the kernels do the heavy lifting**. The scheduler just needs to:
1. Continuously batch request work into efficient prefill/decode/verify steps
2. Route each step to the right kernel dispatch path
3. Manage KV cache pages with a pluggable policy
4. Commit sampler outputs and completed requests without stalling the active batch

### Concurrent Decode, Continuous Batching, and SpecDec Readiness

The active Generation-2 request-lifecycle, scheduler, global device-KV pool,
prefix-cache, c1-c32, and FastDMS integration design is
[`CONCURRENCY2.md`](reference/CONCURRENCY2.md). The approved continuous speculative
execution campaign is [`SPECDEC2.md`](reference/SPECDEC2.md); S1-S6 are functionally
closed with automatic K0. The stable-gfx1151 activation/hot-cycle follow-up
[`SPECDEC2-PERF.md`](campaigns/SPECDEC2-PERF.md) is closed through P10: retained explicit
production-FP16/strict-fallback mechanics and exact fixed cells remain, but no
automatic product cell promotes because the capacity-1 C1 premise does not
engage on the normal capacity-4 server owner; automatic remains K0. The
independent gfx1100 campaign is closed with retained exact C1 device chains and
automatic K0 under
[`SPECDEC2-PERF-GFX1100.md`](campaigns/SPECDEC2-PERF-GFX1100.md). The W7900 dual-model
promotion campaign completed real Generation-2 automatic MTP keys independently
for Qwen3.6 35B MoE and 27B Dense under the production
numerical/task/serving gates in
[`MTP-CONCURRENCY2-DUAL-PROMOTION.md`](campaigns/MTP-CONCURRENCY2-DUAL-PROMOTION.md);
the prior measured queue remains historical context in
[`MTP-CONCURRENCY2-RECOVERY.md`](campaigns/MTP-CONCURRENCY2-RECOVERY.md). The W7900
Qwen3.8 explicit C8/K3 cross-engine campaign in
[`QWEN38-GFX1100-C8-K3-CAMPAIGN.md`](campaigns/QWEN38-GFX1100-C8-K3-CAMPAIGN.md) is
complete as historical cross-engine evidence. The
[2026-09-06 matched AR/MTP sweep](../worklog/entries/20260906T070547.769218Z-lhl-gfx1100-mtp-ck-sweep-k0-291573.md)
withdraws Qwen3.8 automatic C2/K2 and C8/K3: all 20 measured cells lose to
current AR. Qwen3.8 gfx1100 automatic selects K0; safety-qualified explicit
routes remain available, and Qwen3.6 policies are unchanged. The follow-up
[`QWEN38-27B-GFX1100-CONCURRENCY2-BETTER-MTP.md`](campaigns/QWEN38-27B-GFX1100-CONCURRENCY2-BETTER-MTP.md)
requires native physical C1 on the Generation-2 provider/frontier/transaction
path, not a legacy singleton verifier substitution, plus measured complete-cycle
reductions and width-specific numerical/lifecycle/performance qualification.
The follow-up implements K1-K7 capacity and records a 56-cell diagnostic sweep,
but is not complete. The 2026-09-07 review found that C1 preparation installed
a legacy target verifier: those C1 measurements do not qualify the repaired
packed target, and its public evidence is withdrawn. The repaired C1/K3 target
passes a ten-prompt exact diagnostic at N=1/2/8. Packed C1 target ownership
is now an explicit serving-evidence/static-eligibility field (default false),
not inferred from resident capacity. Explicit C1 ownership can coexist with a
wider static request bound: N2/N8 engine-boundary D8/D24 survivor diagnostics
pass all ten prompts without replacing the packed target with a legacy verifier.
This uses separately resolved, runtime-only C1/C2 diagnostic evidence and does
not qualify HTTP lifecycle or usage. The repaired N1 target now passes three
bit-identical fixed-teacher captures at every K1-K7 depth over 18 prompts and
450 rows per capture. K5/K7 passed the historical 99% overall/97% scoped
and KL checks but missed the conservative scoped screen. Both are diagnostics.
This is target-only numerical evidence, not full provider/task/service
qualification. No public C1 row is added; wider-capacity isolation, lifecycle,
task/context and repeated-economics gates remain. C2/K3 and C8/K3 explicit keys and
qualified kernel improvements stay enabled; automatic Qwen3.8 remains K0.
Deeper public execution and automatic depth selection remain separately gated.
Source audit and rejected alternatives remain in
[`SPECDEC2-RESEARCH.md`](archive/SPECDEC2-RESEARCH.md).
[`CONCURRENCY.md`](archive/CONCURRENCY.md) is the legacy retained c=N kernel/resident-
runner roadmap and evidence history. The batch-shaped, `KVLiveSpans`,
transactional-KV, and plugin invariants below remain binding while Generation-2
host ownership replaces the older implementation sequence.

hipEngine is a better foundation for c>1 than the current `nano-vllm-amd`
native PARO path. The runnable tree now has retained direct c=2/c=4/c=8 PARO
decode where the backend-specific gates pass, an opt-in gfx1151 PARO resident
OpenAI owner, and a guarded GGUF MTP server route, but retained production c>N
throughput still requires the gates below. Treat c>N numbers as diagnostic
unless the benchmark explicitly says retained-ready.

Design rule: **every new runtime, scheduler, KV, and kernel ABI must stay batch-shaped and speculative-verification-safe even when the first implementation only runs `C=1`.** Scalar c=1 entrypoints are allowed as smoke wrappers, not as the canonical internal interface.

#### Terminology

| Term | Meaning |
|---|---|
| Batched prefill | Multiple prompt tokens, usually for one request chunk; shape is token rows, not necessarily concurrent users. |
| c>1 / c=N decode | `C` independent live requests advance one target token each in the same decode step. |
| Continuous batching | Requests are admitted, compacted, finished, and reclaimed while other requests keep decoding. |
| Speculative verify | Draft candidates are flattened into verification rows (`V`) that may share prefixes, form chains, or form trees; `V` is related to but not identical to `C`. |

#### Day-1 invariants

- **Batch-shaped runtime ABI.** Hidden/logit buffers are `[C, hidden]` or `[rows, hidden]`; token ids, positions, context lengths, finish flags, and active masks are `[C]`; per-layer state is indexed by physical batch row plus stable request id. New scalar-only host state is a design bug unless it is explicitly a test wrapper.
- **Stable request identity is separate from physical slots.** The scheduler owns `request_id -> slot` and `slot -> request_id` maps, can compact/reorder slots between graph launches, and passes row maps to kernels whose routed lanes are not simply `row == request`.
- **Continuous batching is the scheduler contract.** Prefill chunks, decode steps, and speculative verification steps are separate work classes sharing the same active-request table, resolved KV-cache backend, sampler, and completion/reclaim path.
- **KV formats do not own concurrency.** Retention topology, hot codec/layout, and cold tiering resolve to a `KVCacheBackend` that supplies pool plans, atomic resource claims/deltas, storage views, and kernel capabilities. BF16, INT8, DMS, and future formats never add request queues or scheduler branches.
- **`KVLiveSpans` is the mandatory attention/KV-write liveness ABI.** Dense paged KV, DMS/H2O/SnapKV, c>1 decode, and speculative verification all pass per-sequence spans rather than scalar `(block_table, context_len)` tuples; a registered `KVStorageView` supplies format planes without leaking codec metadata into the scheduler.
- **KV mutation is transactional.** Canonical KV is changed only through scheduler-owned commit points. Speculative draft/verify writes go to scratch pages or an append journal and are committed by accepted-token count, then rolled back/discarded for rejected candidates.
- **Draft/verify rows are first-class.** MTP, EAGLE3, DFlash, Medusa, and Lookahead all produce `DraftBatch` metadata: `request_id`, candidate token(s), parent position, draft depth, optional tree parent, and active mask. Verification kernels consume that metadata instead of assuming a linear c=1 chain.
- **Graph capture buckets include shape, not just batch size.** Buckets are keyed by active `C`, context/page bucket, prefill/decode/verify mode, draft length or tree shape, active-mask density, top-k/experts, and graph-steps-per-replay.
- **Dispatch remains plugin-based.** c-aware, KV-format-aware, or specdec-aware behavior registers new backend/model/speculative/layer/kernel variants; engine code must not grow `if backend == ...`, `if quant == ...`, `if kv_dtype == ...`, or one-off `if spec_method == ...` hot-path branches.

#### Compact INT8 KV continuous batching

Dense INT8 MTP has implementation-based admission for single-request and packed
multi-request verification, separate from benchmark evidence and approximate-KV
quality decisions. Packed verification requires an admitted uniform retained-INT8
layout and obeys its physical row bound. Effective prepared storage/layout/scales
determine admission; resident capacity alone does not imply verifier width.
Public endpoint, SSE, prefix and lifecycle behavior is tracked in
[INT8 MTP server readiness](reference/INT8-MTP-SERVER-READINESS.md).
Public BF16 compact-DMS AR uses its own single-request contract in
[DMS serving](reference/DMS-SERVING.md).

The historical INT8 KV campaign
[`QWEN38-INT8-KV-CONTINUOUS.md`](campaigns/QWEN38-INT8-KV-CONTINUOUS.md) records
the gfx1100/gfx1151 Qwen3.8 evidence and its original artifact-scoped plan.
Artifact identity is provenance, not current admission policy: runtime selection
uses backend, weight quant, KV layout and scale capabilities. The campaign
planned a temporary no-mirror serial c>N correctness route,
a true row-batched INT8 split-K producer/reducer, shared prefill ownership,
complete admission accounting, and cancellation/grow/shrink/overload gates.

This is a kernel/runtime and resource-accounting campaign, not a scheduler
rewrite. Short mirrored gfx1100 c1->c4 controlled SSE already proves live
admission/reclaim, but it is memory-negative. `IKV-C0` and `IKV-C1` are
complete: runtime admission is artifact/backend/contract scoped, and the exact
gfx1100 artifact now keeps compact no-mirror c2/c4 requests resident while
executing every model transition through an explicit physical-c1 serial
fallback. Shifted token/logit/state/KV exactness, varied-prompt server parity,
zero persistent BF16 bytes, staggered cancellation/survivor continuation, and
zero final ownership pass on RX 7900 XTX. This is not native c>N and carries no
throughput claim. `IKV-C2` row-batched direct INT8 attention is complete and
promoted to physical c4 on the gfx1100 Qwen3.8-27B artifact (2026-09-11): the
primitive gate is bit-exact against the CPU reference and independent c1 at
c1/c2/c4/c8, and a retire/admit transition gate holds a 4 -> 2 -> 4 lane
schedule exact per row at every step. BF16 stays supported/default.

#### Qwen3.8-27B capacity on the 24 GB RX 7900 XTX

[`QWEN38-27B-GFX1100-24GB-CAPACITY.md`](campaigns/QWEN38-27B-GFX1100-24GB-CAPACITY.md)
plans actual-XTX measurements for `Q4_K_M`/`Q4_K_S`, BF16/compact INT8 KV,
FastDMS, AR-only versus optional/active MTP, and separate C1/context and
concurrent limits. Account once for the existing shared pool backing and its
workspace leases; report occupied/free capacity separately from whole-card
residency. Initial declared-context startup probes do not yet establish live
context ceilings or a regression against unmatched historical configurations.
Priorities are optional MTP loading, bounded shared workspaces, smaller weights
and compact KV. FastDMS targets roughly half of eligible history, not half of
model VRAM; protected windows, prefill peaks and pool reuse determine realized
savings. The bounded XTX closeout confirms offline DMS INT8 C1 at 65,536 prompt
tokens plus eight decode appends, exact independent replay, and interleaved C2
cancellation/drain. Compact payload/scales and resident integration are
implemented; this is observed execution fit, not a maximum or general-serving
qualification. Production-profile/task certification, packed/larger-C DMS INT8
and full-session DMS+MTP rollback remain deferred. Coordinate native INT8,
native C1/K4-K7 MTP and DMS integration with their existing campaigns; do not
create another scheduler. See the capacity document's bounded closeout.

#### Current status

September 12, 2026 gfx1151 dense-Q4_K_M correction: the current public
production profile uses FP32 recurrent state and AR-only MTP admission;
historical FP16-production MTP rows below are not current-profile certificates.
The final public packed D128 gate is exact over 8,716 rows, and greedy
blocking/SSE cancellation/refill gates pass. Strict C1/K3 natural25 remains
available with capacity1/4 and context1-67, measured at 20.985 versus 11.150
same-protocol AR tok/s over three category-suite runs. Current production
512/128 is 404.487 prefill / 12.226 decode tok/s. This is bounded model
qualification, not full-repository release signoff.
[Current serving scope](../benchmarks/results/2026-09-12-gfx1151-qwen38-serving-mtp-closure.json)
and [headline measurements](../benchmarks/results/2026-09-12-gfx1151-qwen38-final-headline-refresh.json).

| Question | Answer |
|---|---|
| Can current hipEngine run real c=8 PARO decode? | Yes on gfx1151 for W4/BF16-KV greedy contexts covered by the retained profile. Direct physical c2/c4/c8 are independent-c1 exact at p512/d128, use 40/40 selected-batch layers, and never stack c2 groups. G5 attaches those widths to the shared resident OpenAI loop and makes them the gfx1151 package default: blocking F1 c1/c2/c4/c8 is 47.124/51.962/60.323/61.253 aggregate tok/s, all 68 rows exact, and the complementary SSE/native-plus-serial packet keeps all 100 rows exact. gfx1100 remains retained only at direct c2; sampled-native, context >=1024, other-KV, capture/replay, and gfx1100 owner c4/c8 remain open. |
| Can current hipEngine run native GGUF c>N AR? | Yes through one true physical c8 group on both gfx1100 and gfx1151. Direct eager/graph, ragged, sparse-retirement, cancellation, all-layer hidden, Conv/GDN/live-KV, profiler-family, and repeated same-session scaling gates are retained; F3/F3B's clean gfx1151 direct c1/c2/c4/c8 is 50.335/78.552/108.050/133.852 aggregate tok/s, with c8 at 2.659x c1 and 748 packed-native / zero row-local/copy dispatches. The exact singleton-indexed GDN default improves c2/c4/c8 by 8.71%/5.25%/4.04% while leaving c1 structurally unchanged; F3B then adds an exact physical-C8-only 128-thread qkv+gate pair rowtile for another +0.452%, with 30 expected pair-rowtile launches and lower widths/gfx1100 unchanged. gfx1100 keeps segmented GDN pending independent transfer. Both targets retain honest arbitrary-C/C>8 lowering as multiple declared groups. The shared owner uses dense ephemeral execution rows so live occupancy selects c1/c2/c4/c8 without moving stable scheduler slots, state, or KV; gfx1151 clean F2 server retention preserves all p512/d128 and live-transition outputs with occupancy-one at 95.625% of same-process direct c1. The current optimized corrected-window server path adds true physical C8, resident packed graphs, bounded fair-prefill bursts, resident telemetry reuse, and terminal-state discard: blocking C1/C2/C4/C8 is 44.321/59.783/75.580/86.185 tok/s, exact SSE is 42.147/59.102/73.971/84.196, delayed C8 is 67.788, and all 117 rows are exact; F3B's separate clean C1/C8 packet remains mixed within server noise and makes no additional server-speed claim. gfx1100 transfer remains separate. Neither target claims native c9/c13. gfx1151 additionally retains explicit uniform `int8_per_token_head` c1/c2/c4/c8 continuous serving through rounded context 8192 with bounded BF16 attention mirrors: corrected-window exact SSE is 42.759/55.128/71.284/81.140 tok/s, blocking is 44.225/60.598/74.631/83.408, delayed C8 is 65.034, and all 117 server rows plus the 11-prompt/99-position KL/top-1 gate pass. gfx1100 now independently qualifies the same short mirrored lifecycle at 512/24 through staggered c1->c4 SSE (4/4 exact, occupancy `0->1->4->3->2->1->0`, admitted/reclaimed `4/4`, zero final ownership). The exact gfx1100 Qwen3.8 artifact additionally qualifies compact no-mirror logical c2/c4 through a physical-c1 serial fallback: p512/d24 is independent-c1 exact, shifted logits/state/KV are byte-exact, persistent BF16 bytes are zero, and staggered cancellation drains cleanly. Neither mirrored route is default or memory-saving; row-batched direct INT8 attention, longer compact c>N INT8, and broader quant/sampling remain open. |
| What does the merged UD-Q3_K_M branch add? | A separately gated gfx1100 GPU1 direct path: exact fully-bulk Q3 prefill, native C=2/4/8 decode with exact IDs/full logits and no c>N serial fallback, and a transactional blk.40 NextN diagnostic. The direct C8 rows reach 207.780/211.177 aggregate tok/s at 512/4K; the exact NextN route is economically rejected and remains disabled. |
| Does current hipEngine implement continuous batching? | Partially project-wide; correctness and real server scaling are retained for both gfx11 GGUF OpenAI paths and for gfx1151 PARO W4/BF16-KV greedy c2/c4/c8. Blocking calls and SSE share one model-owning loop that admits during decode, executes bounded prompt chunks, streams row-owned tokens through bounded queues, cancels or retires rows, and drains through runner close. The GGUF owner densifies only execution rows and selects c1/c2/c4/c8 from occupancy while request/session/KV identity stays stable; both gfx11 owners are retained for BF16, and gfx1100 additionally has a measured short mirrored-INT8 staggered c1->c4 lifecycle. PARO uses a fixed-capacity stable-slot session, profile-partitions c3/c5/c6/c7 into certified widths, and defaults native c2/c4/c8 on gfx1151. gfx1100 PARO owner symmetry and broader sampling/KV/context remain open. Explicit short mirrored-INT8 requests preserve policy identity, exact outputs, reclaim, and fail-closed unsupported layouts, but do not broaden the default or prove compact INT8. Direct no-mirror c2/c4 residency now has the `IKV-C1` physical-c1 serial correctness anchor; native row-batched attention is complete and promoted to physical c4 (2026-09-11), leaving the separate `IKV-C3`-`IKV-C7` work. |
| Is exact Qwen3.8 Q4_K_M public MTP wired into generation? | Yes. [`QWEN38-Q4KM-MTP-SERVING.md`](campaigns/QWEN38-Q4KM-MTP-SERVING.md) and the completed [`Dynamic Admission campaign`](campaigns/CONCURRENCY2-GFX1151-MTP-DYNAMIC-ADMISSION.md) remain the serving foundation. Strict/BF16 C1/K3/context1-67 natural25 remains automatic at **18.191 vs 11.062 tok/s (1.6445x)**. The reviewed current-head all-ten explicit K3 matrix is C1-C8 **15.753/28.441/30.541/35.474/27.980/32.807/33.106/35.423 tok/s** versus own AR **11.112/18.090/23.879/30.150/35.778/40.343/43.974/47.194**; all 80 generated-ID/route/budget cells pass. AR leads every external engine C3-C8 and explicit K3 leads MTP C3-C4. NextN draft depth is serial but batch-shaped; C2-C4 and qualified explicit C8 target verification use one flattened packed forward, active C1 uses the request-local transactional verifier, production C5-C7 stays on AR, and qualified C8 uses one physical proposal group with one R32 target group. A reviewed full-width K1 diagnostic finds real row-bucket candidates at C6/R12 (**35.383, +7.85% vs split K3**) and C8/R16 (**39.260, +10.83%**), but both remain below own AR and are not admitted by the profile policy. Exact prompt streaming, proposal-head reuse, and Q4/Q5/Q6 owners remain scoped; width-4 prompt streaming changes acceptance and therefore remains explicit T3 rather than automatic. The retained active-C1 target at `b58a70c82` keeps the wide physical provider but selects the request-local transactional verifier when exactly one request is active: capacity-3 C1 is **19.428 tok/s versus 11.518 AR (1.6868x)** with 10/10 AR equality, while C3 stays packed at **32.919 tok/s** with unchanged acceptance and equality. The profile-owned production policy preserves C1-C4/K1-K3 and admits explicit C8/K3 while C5-C7 stay K0; the current ten-prompt C8 rerun is 52.103 versus 52.025 true-AR tok/s (1.0015x), and its cancellation/refill lifecycle is exact and fully drained. Unqualified context, horizon, and sampling axes remain K0, and strict fallback remains registered. The closed [`scaling campaign`](campaigns/QWEN38-GFX1151-SCALING-CAMPAIGN.md), [C1 retention](../benchmarks/results/2026-09-03-gfx1151-qwen38-c1-singleton-target-retained.json), and [external survey](campaigns/QWEN38-STRIX-HALO-EXTERNAL-SURVEY.md) own the current evidence and remaining C=N/prefill work. |
| Is current SpecDec wired into generation? | Yes. Generation-2 owns proposal, target frontier, transaction, accept/commit, output, cancellation, and K0 policy. On gfx1100, dense C1 K1-K3 remains 1.272x/1.407x/1.439x AR and packed PARO C1 is exact; physical C2 target repair plus the exact R6 projection route reaches 22.393 tok/s (0.7156x AR) at 74.28% acceptance, so physical capability remains false. On gfx1151 Q4_K_S, the fixed capacity-1 production C1/K2 path reaches 1.4087x AR, but normal capacity-4 serving executes zero speculative cycles; best physical C2/C4 remains 0.6975x/0.5843x AR. The generic gfx1100/gfx1151 campaign automatic policies stay K0. The exact Q4_K_M public-serving scope is tracked separately above. The next premises are a materially cheaper physical target dataflow and true singleton staged engagement under a normal wider server owner, not more acceptance tuning. |
| Is the design cleaner for adding c>1 than `nano-vllm-amd`? | Yes. |
| Would just setting `tokens=8` work? | No. |
| Is hipEngine the better place to build c=8+ PARO and SpecDec? | Probably yes. |

Why the design is better positioned:

- `GenerationOutput` carries exact generated token IDs, and non-streaming OpenAI
  completion/chat responses expose validated per-choice and all-choice totals;
  decoded-text re-tokenization is diagnostic only.
- Generation timing is explicitly scoped and owned: choice timing normalizes to
  one row/one owner, packed PARO/GGUF groups share a stable batch ID, and server
  benchmark aggregation counts one timing owner per batch.
- The hot path owns raw HIP pointers and `hipGraph` replay directly instead of depending on torch tensors or PyTorch graph wrappers.
- Many wrappers already expose `tokens`, `rows`, or row-shaped grids, so partial batching can be tested without changing the public API.
- `KVLiveSpans` plus a registered `KVStorageView` represent per-sequence K/V liveness and format planes rather than a single scalar `(block_table, context_len)` pair; `KVCacheBackend.prepare(...)` builds the batch view.
- The kernel registry can add c-specific variants such as `(layer="selected_pack8_gemv", variant="batch8")` or `(layer="paged_attn_decode", variant="gqa_batch")` without engine-wide backend/quant branches.
- Decode graph capture is already framed as shape buckets rather than one global graph.
- Model plugins can advertise optional speculative heads, while speculative methods live under their own plugin boundary instead of forking the engine.

Current blockers that keep project-wide c>N incomplete:

- The gfx1100 and gfx1151 GGUF adapters now use the same persistent real
  model-loop contract, reusable resident-session identities, scheduler-owned
  policy-shaped device KV, and bounded request-owned token streams rather than wrapping
  complete inner generation calls. gfx1100 D4/D5 and gfx1151 E1 pass mid-generation admission,
  bounded mixed prefill/decode, packed-group membership changes, independent-c1
  survivor state/KV, disconnect/reclaim, real SSE, metrics, and final ownership.
  Both are correctness-retained at `continuous_eq_ok`, have retained real server
  throughput/latency, and retain arbitrary-C lowering plus explicit optional-
  compaction correctness. The backend-neutral owner now maps stable scheduler
  slots into occupancy-adaptive dense c1/c2/c4/c8 execution rows without moving
  state or KV; clean gfx1151 hardware is exact and non-regressive, with only the gfx1100
  transfer still open. Automatic ownership compaction,
  broader sampling, and gfx1100 PARO owner c4/c8 coverage remain open.
- PARO has independently retained explicit selected-batch c2 steps on gfx1100
  and gfx1151. gfx1151 additionally retains true physical c4/c8 direct steps,
  all-layer state/KV/NumPy-context, sparse c8->c1 immutability, category/heldout,
  primitive/profiler gates, repeated blocking/SSE p512/d128 server scaling, and
  package-default shared-loop attachment with a no-flag OpenAI confirmation.
  gfx1100 owner c4/c8, longer contexts, sampled native groups, graph replay, and
  non-BF16 KV remain open. GGUF now has
  retained direct native c2/c4/c8 correctness, family profiling, repeated
  scaling, live membership, and arbitrary-C lowering on both gfx11 targets.
  gfx1151 additionally retains exact BF16-KV real-Uvicorn c2 through 64K,
  mixed 1K/4K/32K membership, bounded grow/shrink, retryable pressure rejection,
  and stale-pointer-safe graph regrow. gfx1151 carries short uniform
  `int8_per_token_head` payloads, FP16 scales, and bounded BF16 mirrors through
  continuous ownership at c1/c2/c4/c8 with exact API/quality/reclaim evidence.
  gfx1100 independently passes staggered short mirrored c1->c4 admission/reclaim
  with exact outputs and zero final ownership. Both remain memory-negative;
  longer c>N INT8, tail4, and artifact/backend capability admission are the
  independent `IKV-C3`-`IKV-C7` gates; direct/no-mirror INT8 attention
  (`IKV-C2`) is complete and promoted to physical c4.
- Several decode kernels are row-parallel GEMV rather than true grouped/MMQ/WMMA
  batch kernels. They increase grid size but do not reliably reuse streamed
  weights across requests, which is visible in the weak gfx1151 c=1->c=8 scale
  versus llama.cpp Vulkan.
- GQA split-K and full-attention now have primitive trace/parity plus exact
  per-sequence `KVLiveSpans` server coverage for gfx1151 BF16-KV c2 through 64K.
  Short mirrored uniform INT8 has payload/scale-backed gfx1151 c2/c4/c8 evidence
  and independent gfx1100 staggered c1->c4 admission/reclaim evidence. Longer
  direct/no-mirror INT8 and tail4 still need row-count-specific kernels and
  artifact/backend quality gates. See the
  [gfx1151 mirrored packet](../benchmarks/results/2026-07-19-gfx1151-gguf-mirrored-int8-continuous-concurrency.json),
  [gfx1100 lifecycle/frontier artifact](../benchmarks/results/2026-08-16-qwen38-27b-actual-context-quality-w7900.json),
  and [`IKV-C0`-`IKV-C7` campaign](campaigns/QWEN38-INT8-KV-CONTINUOUS.md).
- Selected MoE decode has row-aware/grouped diagnostic coverage for c<=8, but
  retained performance still needs routed-lane profiling and c-aware thresholds
  for grouped GEMV versus compact/WMMA execution.
- GGUF MTP serving is phase-serial at the slot level: draft, target verify, then
  commit. Target verify is packed up to four slots. The canonical milestone
  glossary, ownership distinctions, and qualified scorecard are in
  [`NATIVE_SPEC_CYCLE.md`](reference/NATIVE_SPEC_CYCLE.md). The provider-neutral
  `NativeSpecCycleLauncher` N0 ABI plus gfx1100 reusable B1/B2 N1 target graphs
  are landed. The exact dense Qwen3.6 native verifier extends N1 VERIFY to an
  independent B3 bucket with dynamic row positions/`KVLiveSpans` and exact
  pre-output-norm trunk-row capture. N2 device accept/commit originally remained
  B1/B2; the 2026-08-06 dense extension now admits B3 and the exact transactional
  verifier selects N2 for eligible full-room, no-logit, session-stream B1/B2/B3
  cycles. Diagnostic logits, caller streams, output-cap tails, and unsupported
  captures retain N1/eager execution. The initial clean exact dense natural25
  graph gate selected B3 at 25.193 tok/s / 1.2362x own AR, with every prompt/
  category/heldout and transaction gate exact. Later arithmetic and submission
  work raises the canonical exact B3 packet to **61.020 tok/s**. N1 remains
  byte-exact across dynamic positions and cached-session resets; the retained
  accuracy-traded llama-compat suite reaches 122.667 tok/s versus llama.cpp's
  115.444 tok/s W7900 floor. N2 device acceptance, selected hidden/Conv/GDN
  commit, cursor update, and bounded summary readback are landed both behind that
  explicit compatibility route and in the exact dense transactional path. N2
  keeps verifier hidden rows graph-owned so prompt-prefill scratch growth cannot
  invalidate a captured pointer; the B3 extension also commits the selected BF16
  trunk row in stable session storage and returns all target top-1 rows through
  the same bounded payload. Its current exact-route screen improves target+
  policy median **42.441009 -> 41.489807 ms/cycle (1.022926x, 17/17 pairs)**;
  capture-normalized complete wall improves **366.417 -> 364.004 ms** and removes
  110 dispatches plus 21 copies. The immediate natural B1/B2/B3 packet is mixed
  at **+0.428%/+0.040%/-0.193%**, so canonical B3 remains 61.020 tok/s while the
  exact physical default is retained. N3 historically
  joins strict device-chained proposal, the N2 target transaction, MTP-KV
  rollback/accepted-row repair, reseed, and cursor/result accounting behind one
  GGUF scheduler-facing call. The public single-request GGUF MTP loop uses that
  adapter when the registered B1/B2 graph admits the shape and preserves the
  exact prior loop otherwise. The clean committed N3 gate matches all 240 IDs /
  96 cycle semantics at 118.592 tok/s / 1.2858x true AR versus clean N2's
  117.557 tok/s (+0.88%, aggregate-neutral); the faster N1 topline remains
  unchanged. The independent gfx1151 transfer registers the same backend-neutral
  B1/B2 target launcher under its peer backend key: N1 reaches **80.132 tok/s**
  and public N3 reaches **80.099 tok/s**, versus a clean same-commit direct-commit
  control at **70.020 tok/s (+14.39%)**. All 240 IDs / 97 cycle semantics match,
  every train/heldout/category row improves, and the real-model hidden/Conv/GDN/
  KV/cursor plus cached-profiler gates pass. N3P additionally replays strict
  B1/B2 NextN proposal through one
  native graph launch and is profiler-proven to replace 542 `hipLaunchKernel`
  plus 80 synchronous `hipMemcpy` host calls over eight matched cycles, while
  remaining aggregate-neutral and diagnostic. N4 has one shared gfx1100
  `w4_paro` target+accept graph adapter used by both PARO MTP and DFlash; its
  base path declares only `VERIFY|ACCEPT`, preserves provider commit and exact
  fallback, and remains default-off globally. Capture-width-zero FP16 PARO
  replays now own selected linear-state `COMMIT|UPDATE_CURSORS` by default inside
  explicit N4 through graph-owned pointer tables; `TARGET_COMMIT=0` is the
  temporary rollback. BF16 DFlash hidden/KV repair remains outside.
  Strict B1/B2/B3 is exact for all 720 canonical IDs,
  but pooled MTP/AR is only 0.5767x/0.4242x/0.3568x. The first B1 on/off/on
  bracket localized a reproducible 0.216-0.447 ms/cycle regression to repeated
  ABI control/marshalling plus one extra stream synchronization, with target and
  proposer kernels unchanged. N4+ now reuses one validated state-bound ctypes
  slab on stable pointer/shape/stream/all-active replays and removes only the
  duplicate post-native sync. The clean merged gate is exact for all 240 B1 IDs,
  every train/heldout/category split, 150/150 native records, and the B2 resident
  Conv/GDN/KV/selected-state/hidden/cursor oracles. Its matched residual is only
  +0.028 to +0.105 ms/cycle (+0.17% to +0.64%), while cached final-child tracing
  is non-regressive at 16.418 ms/pass on versus 16.490 off with identical
  81.6875 API calls, 2 synchronizations, 1 graph launch, and 1248.5 kernels/pass.
  Old N4 was 16.744 ms, 82.6875 calls, and 3 synchronizations. This retains the
  wrapper-overhead improvement but does not promote N4: strict B1 remains far
  below AR and has no advantage over the direct graph. The selected-commit gate
  is cleanly exact for three arms x 240 IDs/214 cycles/16 accepts, every
  train/heldout/category split, 150/150 expanded native records, accepted-row-1
  state plus following-cycle continuity, and B2 state/KV/cursors. Both candidate
  arms improve capture-adjusted wall **14.051 -> 13.983/13.992 ms/cycle** across
  every category. Cached profile wall brackets **16.518/16.322 ms** around the
  **16.413 ms** control (mean +0.007 ms, neutral) while mechanically reducing
  HIP APIs **80.6875 -> 75.6875**, synchronizations **2 -> 1**, host launches
  **36.1875 -> 34.1875**, and kernels **1248.5 -> 1247.5**. This admits selected
  commit inside explicit N4 without a global N4/AR speed claim. The next exact
  kernel gate replaces the one-thread 256-expert router top8 with deterministic
  256-thread reduction: matched micro-rocprof improves **94.516 -> 5.395
  us/call**, while clean full-suite complete wall improves **16.202 ->
  15.919/15.951 ms/cycle**, proposer update **1.222 -> 1.107/1.106**, and MTP
  throughput **65.188 -> 66.303/66.259 tok/s** with three x 240 IDs/214 cycles/16
  accepts unchanged and every category capture-adjusted-positive. Final-child
  tracing confirms router **115.948 -> 10.741 us/call** and proposer host
  **1.465 -> 1.328 ms**. Dynamic context/KV slot metadata and the bounded
  next-token D2H still block a stable reusable graph. The initial model-
  incompatibility diagnosis was also wrong; a wider verifier t-loop had failed
  to forward the exact shared-expert control, and its repair did not change model
  bytes. Complete PARO proposal ownership, DFlash proposal/hidden/KV commit
  ownership, independent gfx1151 N4
  admission, gfx1151 N3P proposal-graph admission, draft-side batching, rows>=16
  verifier tuning, streaming, and exact/default MTP serving remain open.
- The 2026-08-22 [`MTP-FIX`](campaigns/MTP-FIX.md) campaign supersedes the dense-gfx1151
  open-status sentence above without rewriting its historical measurements.
  RF0–RF7 now qualify context containment, eager correctness through 64K, exact
  steady long target graphs, lifecycle/fault ownership, OpenAI API semantics,
  an honest one-target-slot load policy, and zero-scope rollback/restart.
  Canonical short server MTP reaches median 1.925x true AR with deterministic
  repeats, but differs on two strict heldouts; RF1 long-task quality is 4/6 and
  RF2 long graph MTP is 0.7164x AR. No automatic scope is promoted, `auto`
  selects AR, and explicit non-streaming greedy MTP remains diagnostic only.
- Exact all-choice generated-token accounting and batch timing ownership are
  available for non-streaming responses. Benchmark coverage still needs
  aggregate tok/s, per-request tok/s, latency, memory, active occupancy,
  generated-token equality, graph/profiler provenance, and same-quant external
  baselines before promoting c>N claims.

#### Expected c=8 behavior

| Path | Expected aggregate c=8 behavior |
|---|---|
| Current retained hipEngine default | No retained c=8 production claim. |
| Eight serial c=1 sessions sharing weights | About 1× c1 aggregate, worse latency. |
| Current diagnostic row-parallel c=8 | Modest gain from larger grids and lower relative launch cost; weights are still mostly reloaded per row. |
| Proper c=8 batch path | Plausibly 2–4× c1 aggregate for Qwen3.5/PARO decode; not 8×. |
| c>16 | Prefer GEMM/MMQ/WMMA and grouped MoE designs over extending c1 GEMV. |

The key distinction is that many current "batched" kernels are row-parallel GEMV. They increase grid size, but they do not automatically reuse streamed weights across requests the way a true GEMM/MMQ/WMMA or grouped-MoE kernel can.

#### Implementation plan

1. **Request and batch-state containers.** Add `RequestState` plus `ResidentBatchSession` (or equivalent) with `[C, hidden]` buffers, device token ids, per-request positions/context lengths, active masks, finish flags, per-layer linear-attention recurrent/conv state, and per-request/per-layer full-attention KV spans.
2. **Continuous-batching scheduler.** Add admission, chunked prefill, decode-step batching, slot compaction, sampler/output routing, and reclaim around `KVCacheBackend` claims/leases/batch views. The scheduler owns physical slots and stable request IDs; kernels see row and registered storage metadata.
3. **Correctness harness first.** Exact request/slot/token/position/mask/`KVLiveSpans`/state-ownership checks bind in every profile. `strict` and `batch_invariant` retain their declared generated-ID equality gates. For `production`, follow [§4](EXECUTION-PROFILES.md#4-the-production-quality-gate). Across arithmetic variants, strict-relative KL, top-1 and free-running output equality are diagnostic. For fixed prompts and greedy sampling, compare c=2/4/8 batch output against independent c=1 runs and require finite logits plus per-layer state/KV bounds checks before any perf claim.
4. **Transactional KV hooks.** Extend the KV policy contract with scratch/journal allocation and `commit(request_id, accepted_tokens)` / `rollback(request_id)` semantics before speculative verification writes can touch canonical KV.
5. **Attention batch kernels.** Add batched paged GQA decode and KV append variants with a batch grid dimension and per-sequence span metadata. Uniform paged KV is first; DMS/variable spans reuse the same public ABI later.
6. **Linear-attention state kernels.** Make conv/GDN recurrent decode consume `[C, ...]` state and update each sequence independently.
7. **MoE batch kernels.** Replace c1 selected-lane assumptions with token→lane mapping, then add grouped-by-expert and compact/WMMA routes once routed-lane counts justify them. Use routed lanes, not token count alone, for the GEMV-vs-WMMA threshold.
8. **Quantized projection dispatch.** Use c-aware rules: c=1 stays GEMV; c=2/4/8 uses multi-column/MMQ-style kernels where they beat row-GEMV; c>16 moves toward GEMM/WMMA.
9. **SpecDec plugin boundary.** Add `DraftModel`, `DraftBatch`, `Verifier`, and `AcceptResult` interfaces. MTP heads are model-attached draft providers; EAGLE3 and DFlash are draft-model plugins; Lookahead/Medusa are lightweight draft providers. All verify through the same target-model batch runner and transactional KV path.
10. **Graph bucket policy.** Capture/replay by active `C`, context bucket, mode (`prefill`, `decode`, `verify_chain`, `verify_tree`), draft depth/tree shape, top-k/experts, and replay length. Fall back to uncaptured launches for rare shapes.
11. **Benchmark protocol.** Add c=N concurrent rows and SpecDec rows only after the corresponding profile-aware correctness harness is green. Report execution profile and manifest hash, aggregate tok/s, per-request tok/s, p50/p95 latency, SLO goodput, memory, active batch occupancy, graph bucket, acceptance rate, accepted tokens per target pass, and whether generated-token equality versus non-spec c1 is binding or diagnostic for the declared profile.

### Hot-Path Dispatch Strategy

At steady-state decode, a 35B-A3B MoE model launches roughly 1,600 kernels per token. Naive Python dispatch through PyTorch adds ~50–200 µs/token of pure overhead. hipEngine has five compounding levers to move dispatch out of the hot path; we pick the cheapest first and add more only when profiling demands it.

| # | Lever | Removes | Status in hipEngine |
|---|-------|---------|---------------------|
| 1 | **hipGraph capture per shape bucket** | ~100% of Python overhead during decode replay. Python runs once per token (sampling trigger). | **Phase 0 starts with batch-size buckets** patterned on `nano-vllm-amd/nanovllm/engine/model_runner.py:250`; c>1/SpecDec expands the key to `(C, context bucket, mode, draft/tree shape, active mask, experts, replay length)`. |
| 2 | **C++ engine-step extension (pybind11 / nanobind)** | Remaining Python scheduler-loop overhead. Python calls one C++ function per batch step. | Phase 3, conditional on profiling evidence. Natural extraction point for a future standalone binary. |
| 3 | **Per-layer kernel batching inside the graph** | Kernel-launch latency (~3–5 µs each on ROCm) in addition to dispatch cost. | Phase 3+. |
| 4 | **Cython / `mypyc` for non-capturable paths** (prefill, variable-length, prefix lookup) | ~5–10× speedup of pure-Python scheduler loops. | Phase 4+, only if capture doesn't cover. |
| 5 | **GIL-release on kernel submit + overlap scheduling** | Hides remaining Python overhead behind GPU work. | Phase 5, research. |

**Phase-0 commitment:** lever #1 only. The nano-vllm-amd code already demonstrates it works on ROCm via PyTorch's `torch.cuda.CUDAGraph` wrapper; hipEngine's torch-free port calls `hipGraphCreate` / `hipGraphInstantiate` / `hipGraphLaunch` directly through `ctypes` on `libamdhip64.so` (~300 lines).

**In-tree retained-PM4 program:** native HIP graph replay remains the portable
baseline, correctness oracle, and fallback. The gfx1100 path inspects an already
captured kernel-only graph through public HIP APIs, extracts the exact
JIT-embedded HSACO, and lowers it to one retained PM4 indirect buffer submitted
through a session-persistent public-ROCr queue. The canonical
stateful/local-cache encoder is exact across natural, heldout, 4K, rebuild,
cancellation, sparse retirement, shutdown, and memory gates. After removing
full 747/748-record provenance serialization from each packed replay, clean
p512/d128 PM4 beats HIP graph by **7.104%/6.626%/4.126%/2.466%** at physical
c1/c2/c4/c8, with 5/5 wins and non-regressive capture/request wall at every
packed width. The gfx1100 backend package therefore owns a PM4 policy only for
the measured Qwen35-MoE H2048/E256 architecture geometry plus
`MOSTLY_Q4_K_M`, physical c1/c2/c4/c8, one-step graph tapes, and replay windows
of at least **160/64/96/80** steps.
The c1 floor preserves >10% margin above the clean p4096 143-step capture
break-even; packed-width floors retain their independent margins. Shorter
windows, unknown model/quants or widths, unrelated graph families, and
peer backends stay on HIP graph. Logical c3/c5/c6/c7 remain packed
eager and transport-unaffected. The implementation removes the Redline
runtime/interposer dependency and supplies a smaller #6529 isolation surface,
but production retains one queue and does not exercise risky recreate.
Architecture admission, exact ABI checks, conservative ordering, no post-submit
fallback, and promotion gates are specified in [`PM4.md`](reference/PM4.md).

**Priority:** estimate recoverable dispatch time with a trace. Weigh it against implementation cost and other bottlenecks; there is no minimum share of decode time.

September 6, 2026 follow-up: compare Wilkin's gfx1151-qualified experimental
HIP-queue prepared PM4 lists with our existing dedicated-queue gfx1100 design;
this is not new architecture admission or a runtime replacement. First census
Flash-Next graph eligibility/cost, then consider an isolated ordinary-AQL/PM4
runtime A/B. Profiler activity forces that external PM4 path to AQL, so PM4
engagement/timing must additionally be verified unprofiled. See
[pinned review](archive/QWEN4EXP-WILKIN-RUNTIME-REVIEW.md) and campaign WIL-1 through WIL-4
for graph-update, UMA ownership and semantic-safe TOP_K follow-ups.

Qwen4Exp grouped Q8 expert-down prefill now uses exact four-row reuse for
rows>=512 in production, with row1 for smaller chunks and strict selected GEMV
unchanged. Full12-case A/B preserves72 trajectories and improves all prefill/
request walls; PP512/1024/4096 improves0.822%/0.635%/0.705%. No new sidecars.
See `benchmarks/results/2026-09-06-framework-qwen4exp-q8-down-row4-production.json`.

Qwen4Exp Q5_1 pair prefill also promotes exact stride128 register folding and
halved LDS scratch after72 exact canonical trajectories and all12 prefill/
request-wall improvements. PP512/1024/4096 gains0.716%/0.978%/0.915%.
Only existing pair2 rows>=64 changes; strict and decode remain untouched.
See `benchmarks/results/2026-09-06-framework-qwen4exp-q51-fold128-production.json`.

The Q8 down row4 owner now bundles exact row reductions, reducing barrier
traffic with unchanged register/LDS allocation. Full12-case A/B preserves72
trajectories and improves every prefill/request wall; PP512/1024/4096 gains
0.829%/0.671%/0.768%,with tiny decode decreases explicitly retained under
prefill-first policy. Existing rows>=512 scope and strict fallback unchanged.
See `benchmarks/results/2026-09-06-framework-qwen4exp-q8-down-bundle-production.json`.

At K640/rows>=512, compact and mapped Q8 down now reuse five decoded
weights/thread across the expert row loop. Production binds the register
variant; strict and unsupported shapes preserve fallbacks. Current chunk1024
canonical72 trajectories exact, all12 prefill/request averages improve,
PP+0.851%/+0.701%/+0.647%. No causal decode claim; weakest request gain is
only0.004%. See `benchmarks/results/2026-09-07-framework-qwen4exp-q8-down-register-production.json`.

Q5_1 folded pair reductions now run together for production chunks>=512,
within the original unfolded pair2 LDS budget. Full12-case A/B preserves72
trajectories and improves every prefill/request wall;PP512/1024/4096 gains
1.950%/1.543%/1.896%. Sequential fold128 remains for64-511 rows;strict
arithmetic and decode unchanged. Dynamic LDS increase and tiny TG losses are
recorded in `benchmarks/results/2026-09-06-framework-qwen4exp-q51-fold-pair-production.json`.

Qwen4Exp UD-Q4_K_XL production additionally admits the padded F16-input
HC-down dense-wide leaf only for K10240/N320 at 512–4096 rows within the
existing layers 13–47 scope. Backend registry-axis capability metadata bounds
launch-time selection after the caller-owned F16 staging fit check. The
named manifest records the selection and registered raw-F32 strict fallback;
missing registration keeps the F16 parent. Exact 20-case state/KV qualification
and native-binder integration pass. Same-host canonical three-pair prefill
improves 1.036%/0.594%/0.445%, aggregate request wall −0.162%; two request
cases are slower, so no all-case request or decode-speed claim follows.
[Evidence and rollback](../benchmarks/results/2026-10-06-qwen4exp-dense-wide-padded-gate/README.md).

The direct GR norm/down route writes F32 and F16 norm outputs into disjoint
caller-owned buffers and launches its F16 consumer directly. Workspace alias
checks run before route selection; an unsafe workspace is shadowed during the
ordinary norm/down fallback. The obsolete single-consumer publication loan,
backend admission table, manifest scope and diagnostic arm have been removed.
The norm publisher and its strict norm+cast primitive remain registered for
direct launches and parity checks. Activation-pair reuse is a separate contract.
[Historical publication evidence](../benchmarks/results/2026-10-06-qwen4exp-norm-f16-publish/README.md).

#### Fusion Planner

Qwen4Exp K640 Q5_1 grouped down at rows>=512 now publishes folded
partials one row at a time, eliminating36B private scratch while preserving
the register weight cache and exact reduction tree. Full72 trajectories
and state/KV gate pass; all12 prefill/request averages improve.
PP512/1024/4096 gains4.296%/4.732%/4.323%; incidental TG changes
-0.012%/-0.048%/-0.201% retained under prefill-first direction.
Strict and unsupported shapes retain fallbacks.
See `benchmarks/results/2026-09-07-framework-qwen4exp-q51-row-publish-production.json`.

Dispatch converts a layer's op chain into a kernel plan. Fused composites are preferred when a registered kernel matches a contiguous sub-chain; otherwise the planner falls back to unfused primitives. Every fused kernel must have a registered strict unfused chain. Strict composites satisfy their declared exact/parent-parity contract; production composites may reassociate arithmetic only after the profile-wide semantic gate and still fall back to that strict chain.

```python
# hipengine/dispatch/fusion.py
class OpChain:
    ops: list[str]  # e.g. ["rmsnorm", "rotate", "qkv_proj"]

def plan(chain: OpChain, backend: str, quant: str) -> list[Kernel]:
    """Longest-match against the kernel registry. Fused > unfused."""
    plan, i = [], 0
    while i < len(chain.ops):
        for j in range(len(chain.ops), i, -1):
            candidate = "+".join(chain.ops[i:j])
            k = registry.resolve(backend=backend, layer=candidate, quant=quant,
                                 missing="skip")
            if k:
                plan.append(k); i = j; break
        else:
            plan.append(registry.resolve(backend=backend, layer=chain.ops[i], quant=quant))
            i += 1
    return plan
```

Registry keys are `(backend, layer, quant, variant)`. `layer` can be a primitive (`"rmsnorm"`, `"qkv_proj"`) or a fused composite spelled as `"a+b+c"` (`"rmsnorm+rotate+qkv_proj"`). No hardcoded branches; the planner discovers what's available.

### Runtime Without PyTorch

hipEngine does not import `torch` at inference time. This is an architectural commitment, not a Phase-5 cleanup.

#### Why drop torch

Measured from this workspace (`du -sh`):

| Dependency | Disk | Purpose |
|------------|------|---------|
| `torch` (ROCm wheel) | **1.7 GiB** | Tensor library, autograd, dispatcher, compile, SDPA, CUDAGraph, cpp_extension, nn.Module |
| `safetensors` | ~5 MiB | Weight file format |
| `tokenizers` (HF, Rust via pyo3) | ~10 MiB | BPE tokenization |
| `jinja2` | ~1 MiB | Chat templates |
| `numpy` (optional) | ~30 MiB | Convenience, fallback math |
| AOTriton 0.11.2b gfx11xx subset (Git LFS) | ~24 MiB on disk / ~42 MB logical bytes | Baseline full-attention prefill runtime for Qwen3.5/PARO gfx1100 |

A torch-free hipEngine ships as **~125 MiB** including the vendored AOTriton subset vs **~2 GiB** with torch. Faster cold start, cleaner Docker images, no torch GPU-detection surprises, runs in environments where torch is broken (Strix Halo, edge ROCm builds, CUDA-forked environments). AOTriton is a pinned, vendored runtime dependency for the gfx1100 Qwen3.5/PARO path, tracked with Git LFS rather than pulled from PyTorch.

#### Kernel bodies are already torch-free

Auditing `nano-vllm-amd/csrc/amd/qwen35_expert.hip`: `__global__` kernel signatures take **raw device pointers and scalars** (`const uint16_t* __restrict__ key_cache`, `const int32_t* __restrict__ block_table`, …). Zero `torch::Tensor` references inside kernel bodies. The 3,403 `torch::Tensor` references in that file and the 602 in `extension.cpp` are entirely in **host-side launch wrappers** — the surface where we convert torch tensors into raw pointers + shapes. That surface is mechanical to rewrite (~1 day scripted) and gives us native HIP signatures like:

```cpp
void qwen35_paged_full_attn_decode_split_k_warp_launch(
    void* query,          // device ptr, bf16
    void* key_cache,      // device ptr, bf16 or int8
    void* value_cache,    // device ptr, bf16 or int8
    int32_t* block_table, // device ptr
    int64_t* context_len, // device ptr
    int num_heads, int head_dim,
    int num_blocks, int block_size,
    hipStream_t stream);
```

#### Replacement matrix (Python side)

| What torch gives us | Measured usage on native path | Replacement | New LoC |
|---|---|---|---|
| `torch.Tensor` metadata (strides, dtype, device, contig, views) | 1,373 refs in `native/qwen35/*.py` | `hipengine.Tensor` with dlpack export | ~500 |
| `torch.cat` / `torch.stack` / `torch.split` | 67 refs, mostly weight-load time | numpy + `hipMemcpyAsync` for big stacks; pure-Python for small | ~150 |
| `F.scaled_dot_product_attention` (prefill + short decode) | 8 call sites | Pinned AOTriton C++ ABI shim for the default Qwen3.5/PARO path, plus native HIP attention fallback for diagnostics/short prompts | ~200 C++/Python shim + vendored Git-LFS runtime |
| `torch.cuda.CUDAGraph` | 1 site (`model_runner.py:250`) | `hipGraphCreate` / `hipGraphLaunch` via ctypes on `libamdhip64.so` | ~300 |
| `torch.matmul` / `torch.mm` (prefill fallbacks, M≤4) | 10 sites | `hipblasLt` / `rocBLAS` bindings via ctypes on `libhipblaslt.so` | ~400 |
| `torch.utils.cpp_extension.load[_inline]` (JIT dev loop) | 1 loader + 3 `load_inline` | `subprocess.run(['hipcc', …])` + `ctypes.CDLL` + hash cache | ~400 |
| `nn.Module` (state_dict, parameter registration) | Throughout `nanovllm/layers/*` | Plain dataclasses + explicit weight dicts | ~200 |
| `torch.compile` | 5 sites, all on non-native fallback layers | **Drop** — dead weight on our hot path | 0 |
| Triton kernels | 0 call sites in `nano-vllm-amd` native path | **Drop** from runtime deps; keep Triton-as-reference optional | 0 |
| HF `safetensors`, `tokenizers`, `jinja2`, config JSON | Loading glue (~200 LoC) | **Keep** — all already torch-free | ~200 (glue) |

**Total replacement budget:** ~1,950 new Python LoC + the AOTriton C++ shim/vendored runtime + ~200 LoC of loading glue. Against a 1.7 GiB dependency drop and a clear multi-backend story, this is cheap. A native FA2 HIP kernel remains future work only if AOTriton headroom or packaging constraints justify it.

#### Optional torch interop

Users who have torch tensors can still feed them in via dlpack (~50 lines in `hipengine.Tensor.from_dlpack` / `to_dlpack`). Installed as `pip install hipengine[torch]` if the user wants the extra safety of torch-compatible ergonomics; never a runtime dep of hipEngine itself.

### Kernel Port Strategy

All kernels come from the `nano-vllm-amd` research lineage (`gfx1100-qwen3.5` branch). They are **copied and partitioned**, not rewritten: the source today is two monolithic files which we split into family-grouped `.hip` files during the port. The target tree lives under `hipengine/kernels/hip_gfx1100/` — the `hip_gfx1100` prefix makes it a peer of future `hip_gfx1151/` (Strix Halo) and `cuda_sm86/` (NVIDIA) backend trees, not a hardcoded "AMD" directory.

#### Actual Source Inventory (measured ✓)

| Source file | Lines | `__global__` kernels | PyBind exports | Notes |
|---|---|---|---|---|
| `nano-vllm-amd/csrc/amd/qwen35_expert.hip` | 13,769 | **95** | — | All Qwen3.5 attention, paged KV, MoE routing/group/scatter, W8A8 grouped MoE, W8A16 linear + MoE, WMMA i8 GEMM, linear-attn conv, GDN, RMSNorm, rotary |
| `nano-vllm-amd/csrc/amd/extension.cpp` | 1,040 | — | ~94 | `TORCH_LIBRARY` / `PYBIND11_MODULE` bindings for all of the above |
| `nano-vllm-amd/csrc/amd/smoke.hip` | 51 | 1 | — | `smoke_add` |
| `nano-vllm-amd/csrc/amd/qwen35_expert_hip.hip` | 13,769 | — | — | **Near-duplicate** of `qwen35_expert.hip` (only `ATen/cuda/CUDAContext.h` → `ATen/hip/HIPContext.h`). **Dropped on port.** |
| `nano-vllm-amd/nanovllm/native/qwen35/paroquant_kernels.py` | 4,394 Python | **25** | — | Contains one `r'''...'''` block of **3,766 lines** of embedded HIP source compiled via `torch.utils.cpp_extension.load_inline`. Python wrapper ≈ 628 lines. |
| **Total Qwen/PARO HIP source to port** | **~17,535** lines | **120** kernels | | 13,769 + 3,766, excluding the separate `smoke_add` build smoke |
| **C++ bindings to port** | **~1,040** lines | | ~94 exports | |

Pure-Python dispatch under `nano-vllm-amd/nanovllm/native/qwen35/` totals **~10,886 lines** (14,652 total − 3,766 embedded HIP) across `paroquant.py` (4,753), `expert.py` (1,085), `paroquant_weights.py` (854), `wmma.py` (774), `mtp.py` (676), `full_attention.py` (511), `weights.py` (454), `linear_attention.py` (387), `__init__.py` (306), `rmsnorm.py` (155), `linear.py` (138), `spec.py` (115), `router.py` (101), `paroquant_kernels.py` wrapper (628). This is the dispatch layer hipEngine adapts.

#### Split Plan

The monolithic `qwen35_expert.hip` + `paroquant_kernels.py` embedded string are partitioned by family into the target tree below. Kernels are preserved byte-for-byte (modulo `#include` headers); the split is mechanical and must preserve `__launch_bounds__`, template specializations, and compiler flags (`-mllvm -amdgpu-unroll-threshold-local=600` for decode/prefill, plus `-mcumode` for decode).

| Target file (`hipengine/kernels/hip_gfx1100/...`) | Kernels (count) | Source origin | Proven win |
|---|---|---|---|
| `common/helpers.cuh` | — | new, extracted | vec8, warp-reduce, packing helpers shared across families |
| `common/extension.cpp` | — | from `csrc/amd/extension.cpp` | Aggregated PyBind registrations (one entry point) |
| `attention/full_attn_decode.hip` | 2 | `qwen35_expert.hip` | `qwen35_full_attn_decode_kernel`, `_context_tensor_kernel` |
| `attention/paged_attn_decode.hip` | 13 | `qwen35_expert.hip` | `qwen35_paged_full_attn_decode_*` family incl. 4K/8K variants, split-K, context-tensor, warp-cooperative, GQA, int8, and split-K reduce/gate. +12–62% over SDPA at long context; +33% 32K (warp); +20% 128K (V-loop); +11% long-ctx (GQA) |
| `attention/paged_kv_write.hip` | 6 | `qwen35_expert.hip` | `qwen35_write_paged_kv_*` incl. mixed-value, position-tensor, int8 |
| `linear_attn/conv.hip` | 4 | `qwen35_expert.hip` | `qwen35_linear_attn_conv_{prefill,decode}[_lowp,_state]` |
| `linear_attn/gdn.hip` | 6 | `qwen35_expert.hip` | `qwen35_gdn_*` (prefill recurrent k/k2, decode, rmsnorm gate lowp/normal) |
| `moe/router.hip` | 6 | `qwen35_expert.hip` | `qwen35_router_logits`, `_select`, `qwen35_token_rank_count_{partial,finalize}`, `qwen35_token_top2_{partial,finalize}`. 5.7× kernel speedup vs reference topk |
| `moe/group_scatter.hip` | 11 | `qwen35_expert.hip` | `qwen35_moe_group_{count,prefix,scatter,scatter_gather}`, `qwen35_moe_c1_group_metadata*`, `qwen35_moe_gather_*`, `qwen35_moe_combine`, `qwen35_build_lane_to_sorted` |
| `moe/w8a8_grouped.hip` | 10 | `qwen35_expert.hip` | `qwen35_dequantize_w8a8_*` (5) + `qwen35_moe_grouped_*` (5, gate_up / down_flat / accumulate variants) |
| `moe/swiglu.hip` | 2 | `qwen35_expert.hip` | `qwen35_swiglu_packed_gate_up`, `qwen35_dequantize_swiglu_quantize_grouped` |
| `quant/w8a8_activation.hip` | 2 | `qwen35_expert.hip` | `qwen35_quantize_activation_{i8,f32_i8}_per_row` (per-token dynamic int8) |
| `quant/w8a16_linear.hip` | 5 | `qwen35_expert.hip` | `w8a16_linear`, `_batched`, `_f32`, `_batched_f32`, `_lowp_out` |
| `quant/w8a16_moe.hip` | 17 | `qwen35_expert.hip` | `w8a16_gate_up*`, `_down*`, `_shared_*`, `_selected_experts`, `_single_*`, `_shared_gate_up_bulk*`, `_shared_down_bulk_combine*`. +54% decode family |
| `quant/paro_awq_gemv.hip` | 7 | `paroquant_kernels.py` | `gemv_awq_v8`, `_pack8`, `dual_pack8`, `selected_dual_pack8_strided[_rotate_out]`, `selected_pack8`, `dense_gemv_out`. +19% decode, coalesced pack8 layout |
| `quant/paro_awq_dequant.hip` | 2 | `paroquant_kernels.py` | `dequant_awq_pack8`, `_dual` |
| `wmma/wmma_i8_gemm.hip` | 4 | `qwen35_expert.hip` | `qwen35_wmma_i8_{tile,gemm,gemm_a_row_major,gemm_grouped_a_row_major}` |
| `norm/rmsnorm.hip` | 6 | mixed | `qwen35_rmsnorm`, `_add_rmsnorm`, `_add_rmsnorm_f32`, `_head_rmsnorm`, `paro_rmsnorm_out`, `paro_add_rmsnorm_out` |
| `rotary/rotary.hip` | 5 | mixed | `qwen35_partial_rotary`, `qwen35_head_rmsnorm_partial_rotary[_position]`, `paro_rotate2`, `paro_rotate3` |
| `fused/fused_ops.hip` | 12 | `paroquant_kernels.py` | `silu_mul_dual_out`, `_dual_rotate_out`, `_pair_rotate_out`, `full_attn_gate_mul_out`, `shared_gate_combine_{,residual_}out`, `weighted_{index_add_[atomic_float_]out, lanes_{sum,inverse}, sum_out}`, `weighted_sum_shared_gate_combine_residual_out` |
| `smoke/smoke.hip` | 1 | `csrc/amd/smoke.hip` | `smoke_add` (JIT-build smoke) |

**Split totals:** ~14 `.hip` files + 1 shared header + 1 aggregator `.cpp`, preserving all **120 Qwen/PARO kernels** plus the separate `smoke_add` build smoke and ~94 bindings with **no kernel rewrites**. Per-file boilerplate (includes, anonymous namespaces, per-family binding sections) adds **~300 new LoC**; dropping the near-duplicate `qwen35_expert_hip.hip` removes **13,769 LoC** from the tree. Host-side launch wrappers are retyped from `torch::Tensor` to raw pointer + shape/stride/dtype signatures during the same pass (~1 day scripted).

**Correctness gate for the split:** after partitioning, verify (a) every kernel name still resolves via the Python extension module, (b) `rocprofv3 --kernel-trace` reports the same kernel set with matching `DurationNs` distribution on the Qwen3.6-35B-A3B decode smoke, (c) the applicable exact and numerical contracts in [execution profiles](EXECUTION-PROFILES.md) hold on the correctness fixtures.

Build system: **no `torch.utils.cpp_extension`**. hipEngine's own build layer (`hipengine.core.build`) calls `hipcc` (or `nvcc` for CUDA backends) via `subprocess.run`, links with `ctypes.CDLL`, and caches by source+flags hash. Three HIP profiles adopted from `nano-vllm-amd/nanovllm/native/amd/extension.py` — `decode` (`-mllvm -amdgpu-unroll-threshold-local=600` + `-mcumode`, wave32; CU mode is not wave64), `prefill` (`-mllvm -amdgpu-unroll-threshold-local=600`, WGP/wave32), and `baseline` (no flags, wave32). Native HIP target arch (`--offload-arch=gfx1100` / `gfx1151`) is explicit through `target_arch` or `HIPENGINE_HIP_ARCH` and participates in the cache key. The edit→bench loop stays at ~5–10 s per kernel change.

### Reference backend for correctness

`hipengine/kernels/cpu_reference/` holds a torch-free numpy implementation of every `layer` key registered by any hardware backend. This is the correctness oracle: when a new gfx1100 kernel is ported, the test suite runs the same inputs through the CPU reference and checks the operator-gate bound for the kernel's precision class ([`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md) §4.1). The reference backend also lets hipEngine run on machines without a GPU for CI and for architecture bring-up (develop a new model plugin on CPU first, then port its kernels to gfx1100).

### VibeVoice ASR integration (2026-09-14)

The `vibevoice_asr` model/generator plugins expose `LLM.transcribe` for the HF
checkpoint. Model-owned audio preprocessing and causal chunk carry feed the
registered frontend and Qwen2 primitives on both HIP peer backends. Attention
and KV writes consume uniform block-size-one `KVLiveSpans`; the current cache
limit is 16000 tokens. An initialized generator serializes audio requests.
The public path selects strict frontend GEMM and incremental prefill; optimized
variants have no certified production plan yet. See
[MODEL-VIBEVOICE-ASR.md](model-cards/MODEL-VIBEVOICE-ASR.md) for API and qualification status.

The standalone Q4 GGUF path embeds hash-checked tokenizer/configuration assets
and BF16 frontend tensors in the weight file. `VibeVoiceASRQ4Generator` and
`scripts/vibevoice_asr_transcribe.py` load it without an HF checkpoint or network
access, using the existing evaluated WMMA/Q4 arithmetic candidates. This
packaging path does not change the public BF16 default or certify a production
profile. The exporter supports `--repackage` to preserve existing quantized
tensor bytes while embedding all six source assets.


### YuE2 music generation (planned, 2026-09-16)

[MODEL-YUE2.md](model-cards/MODEL-YUE2.md) specifies a torch-free HIP model/generator
plugin for YuE2-3B and its separate FP32 stereo VAE. The planned session owns
symbolic planning, semantic AR generation, cached-conditioning NAR flow matching,
and tiled waveform decoding. The DeepSeek shootout implementation is a source
reference, not a runtime dependency or transferable AMD performance result.
Implementation begins with pinned oracle fixtures and a complete tensor inventory;
production numerical/audio gates and separate gfx1151/gfx1100 qualification precede
completion claims. No YuE2 runtime is implemented by this planning entry.

## Extensibility Design

hipEngine has **four orthogonal plugin axes**. Each axis is a registry of implementations; the engine composes concrete instances at load time from the user's choice.

| Axis | Purpose | Examples |
|------|---------|----------|
| **Backend** | Hardware target (kernel set + primitives) | `hip_gfx1100`, `hip_gfx1151`, `cuda_sm120a`, `cuda_sm86`, `cuda_sm89`, `cpu_reference` |
| **Model** | Architecture-level layer sequence + weight name map + chat template | `qwen3_dense`, `qwen3_5_hybrid` (full+linear+GDN+MoE), `gemma4`, `llama3`, `sansho` |
| **Quant** | Weight layout + packing + activation quant | `fp16`, `bf16`, `w8a8_dyn`, `w8a16`, `w4_paro`, `w4_gguf`, `int4_awq_orig` |
| **Layer** | Per-layer-type compute structure (primitive + fused variants) | `full_attention`, `linear_attention`, `gdn`, `sliding_attention`, `moe_top2`, `dense_mlp` |

Kernels are registered with the tuple `(backend, layer, quant, variant)`. The dispatcher resolves kernels at layer-build time; the fusion planner resolves at op-chain-build time.

Execution profile is a policy selector over the existing `variant` key, not a
fifth axis. At model/session construction, it resolves to an immutable manifest
of selected and strict-fallback variants plus evidence identifiers. Dispatch
and graph capture consume that manifest without backend-, quant-, or profile-
specific branches in engine/model code. See
[`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md).

GGUF invocation contracts are CPU-safe metadata at the production caller
boundary, not another registry axis. `hipengine/loading/qwen35_gguf_consumer_surface.py`
owns linear/embedding/router resolution and the named auxiliary ABIs;
`hipengine/loading/gguf_selected_contract.py` owns selected-expert call interfaces and
caller topology. Admission consumes these owners rather than maintaining a
second dispatch table. Explicit selected-call intents distinguish singleton,
dual, dual-SiLU and weighted-down calls and bind every ordered resident partner.
A load filter cannot turn a model's paired intent into a singleton; standalone
diagnostics must name their own intent. Certificates bind resolved operands,
adapters, state storage, geometry/row domains and backend alongside actual
planned residents, with independent completeness accounting before narrowing.
This is invocation/residency qualification, not numerical-profile permission.
`hipengine/loading/qwen35_gguf_execution.py` adds the selected native route's complete
load dependencies before payload reads/allocation and checks shared residents
once during session construction. Native execution checks route availability,
row bounds and unsupported adapters without rebuilding admission contracts or
scanning allocation graphs. Private layer calls consume session-owned pointers;
weights, buffer views and graph geometry must not be replaced during a session.
Reconfiguration requires a new session. Graphs retain the existing closed-owner,
token and context-bound checks.
The UD campaign is simplifying its admission infrastructure before codec
bring-up. Generic factory qualification, environment transactions and file-race
defenses are not part of the profile API. Existing process-scoped profile
binders are unchanged; initial UD execution uses no named profile in a fresh
process. Shared storage/consumer contracts and artifact identity helpers remain
useful independently of the certificate and physical-authorization layers,
which are being reviewed for removal or simplification. See
[`UD-QUANTS.md`](campaigns/UD-QUANTS.md).

Public APIs and server entry points default to `backend="auto"`. Auto is a selector
resolved before registry lookup, not a registry key: exact `gfx1100`/`gfx1151`
detections map to the matching HIP backend, `HIPENGINE_BACKEND` can force a
backend for nearby targets such as `gfx1101`/`gfx1102`, and unknown/no HIP
detections warn before selecting `cpu_reference` where a CPU implementation exists.
Public APIs and server entry points also default to `quant="auto"`. Model plugins
must declare a concrete `default_quant`; registry lookup receives that resolved
key. Explicit quant strings bypass the plugin default. GGUF text-generator
factories are registered separately for `hip_gfx1100` and `hip_gfx1151`, and the
resolved backend supplies the JIT target architecture.

Gemma 4's pre-converted Q8 T16 half-weight operands are weight-owned sidecars,
counted in resident bytes and freed with the weight. The `t16_f16w` launch ABI
passes both tiles and the half-weight pointer explicitly; a registered
capability rewrite selects it only for a matching owned operand. The original
`t16` ABI remains unchanged for weights without that sidecar. No global
pointer-to-sidecar lookup participates in dispatch.

Gemma attention's decode launch ABI names strict single-kernel, dimension-pass,
and flash routes explicitly. Flash key-slice count is a separate operand, not
a signed route selector; graph workspace reservation uses the same route policy.

### Qwen hybrid GGUF runtime ownership

The `qwen35`/`qwen35moe` architecture family keeps full-stack composition and resident
session orchestration in `hipengine/runtime/qwen35_gguf_runner.py`. Scalar attention,
bulk prefill attention and shared row feed-forward execution live in
`qwen35_gguf_layer_attn.py`, `qwen35_gguf_full_attention_bulk.py`,
`qwen35_gguf_full_attention_decode_batch.py` and `qwen35_gguf_layer_ffn.py` under the
same runtime directory. Their inputs are resolved layer weights, configuration,
geometry, borrowed views and selected operations, not a runner or session. Bulk
prefill owns its output projection; the decode-batch adapter retains output
projection and F32 composition. Both adapters retain the feed-forward call. The
caller owns KV planes, DMS capture, stream bridges and split-buffer growth;
attention reads current split views after allocation or replacement. Registry
policy stays in the runner. `qwen35_gguf_verify_layer_stack.py` owns the packed
target verifier's synchronous layer order, hidden ping-pong and layer-stage marks.
The session supplies per-operation bindings with explicit arguments and retains
embedding, output normalization, sampling, state scatter and transaction ownership.
`qwen35_gguf_verify_single_layer_stack.py` owns the single-session eager verifier's
ordered layer walk, hidden ping-pong, F32 residual-limit transition, layer-stage
marks and boundary/output captures. Its narrow resolvers perform scratch, state,
cache and next-norm lookups at each layer's execution point; the session retains
preflight, policy contexts, graph controls, output processing and transactions.
Physical KV layout, backing, byte accounting and allocation/release live in
`hipengine/runtime/qwen35_gguf_kv.py`, which consumes model configuration rather than an
executor. Shared scratch sizing, resident byte breakdown and capacity search live
in `hipengine/runtime/qwen35_gguf_planning.py`; real allocation and size-only
estimation consume one plan. Prefill sizes, lifetime placement and alias views live
in `hipengine/runtime/qwen35_gguf_prefill_plan.py`; its explicit geometry and
resolved-policy inputs serve both allocation and exact initial workspace pricing.
Session code retains policy, admission and growth publication; serving adapters
resolve session chunk policy before supplying route-specific sizing callbacks.
Canonical root/slot bindings, provisional verifier storage and reusable rollback
buffers live in `hipengine/runtime/qwen35_gguf_state.py`; cache-owned prefix
snapshots and arena copy cleanup live in `hipengine/runtime/qwen35_gguf_prefix_state.py`.
Existing speculative journals retain cycle ordering. Session adapters retain
kernel orchestration, graph synchronization and KV/cursor publication. Decode-graph
handles, KV pins and retained submission-context teardown live in
`hipengine/runtime/qwen35_gguf_graph_lifetime.py`; pin operations receive the current
allocation and pool explicitly, and resident slot views own independent bookkeeping.
Capture, close and enumeration use the lifetime owner's methods; the session exposes no mutable
graph, pin or submission-context containers.
Diagnostic snapshots and host readback live in `qwen35_gguf_capture.py`; timing
resources live in `qwen35_gguf_timing.py`; the standalone projection probe lives in
`qwen35_gguf_probe.py`. Stateful capture setup and profiling interval placement
remain with execution. The shared next-token result lives in `qwen35_gguf_results.py`
independently of the probe; the runner still re-exports the probe for import
compatibility. The
[runtime structure reference](reference/QWEN-GGUF-RUNTIME.md) describes these
boundaries and the orchestration that remains in the runner.

### Hy4 Flash text GGUF runtime ownership

`hipengine/loading/hy4_gguf.py` validates the split inventory and binds tensor
names to shard byte ranges. `hipengine/runtime/hy4_weights.py` owns HIP
allocations for raw quantized linears, while `hipengine/loading/hy4_engram.py`
reads only selected n-gram rows from the original table. The operating system
may cache those pages; no full-table mapping, repack, or upload is needed.
`hipengine/runtime/hy4_runner.py` owns each request's token history, latent
attention cache, and compressed indexer pools. Prompt chunks share layer
projection launches while writing the latent cache and updating the indexer
in token order. Each decode step advances one token. The runner composes
registered linears with host attention. Independent attention and feed-forward
projections that share an input can use a single upload and readback without
changing their kernels. During decode, the routed-down projection and the
shared expert's gate and up projections share staging. Prefill, including a
one-token prompt tail, keeps them separate. On gfx1151, Q8_0 attention head
projections derive head indices from launch geometry and reuse weights across
complete four-token tiles. Partial tiles and singleton decode use the paired
kernel. For complete prefill tiles, the weight owner keeps Q8_0 attention
values on the GPU through FP32 gating and the output projection. The host
still computes the sigmoid. On gfx1151 the resident output projection uses
an eight-row Q8_0 tile for 32-token chunks with 8,192 or 16,384 inputs and
3,072 outputs. Other shapes keep the existing dense selector. Partial tiles
and backends without the required kernels use the separate projections and
host multiply. Q4_K expert
projections can share weight reads between two prompt routes to the same
expert and still write outputs in the original route order. Multi-token
FP32 router projections split independent expert outputs across a weight-owned
CPU worker pool when four CPUs are available; singleton projections stay serial.
Multi-token FP32 expert selection partitions the scores and stably sorts the
leading candidates. Rows with ties across the cutoff use a stable full sort.
Singleton routing keeps the scalar selector.
For multi-token prefill, the session lazily allocates and reuses host scratch
for routed expert activation. The routed tail consumes the activation before
that scratch can be reused. Singleton prompts and decode do not allocate it.
The expert down outputs stay on the GPU through the ordered FP32 reduction and
routed up projection. During decode, the weight owner can reuse the gate/up
route indices for the down projection within the same expert chain. The weight
owner reuses linear scratch for intermediate results and falls back to the host
reduction if the device chain cannot run.

### Hy4 device-resident forward

`hipengine/runtime/hy4_device.py` runs the same layer schedule as the host
runner with every activation in device memory. `Hy4DeviceSession` takes the
runner's arguments and contract; the generator selects it when the weight set
is resident and the kernels cover the request. With 16 index heads of width
128, four-token pools, 2,048 selected positions and a 512+64 latent key,
the device sort covers up to 16,384 positions. Wider histories use
`Hy4Session`. The device indexer masks unselected groups in prompt scores
and gathers selected keys plus the current partial group for decode. A decode step queues the whole forward and
synchronizes once, for the logits. Prompt chunks read the expert route map
back once per mixture layer to pair routes on the host.
`hipengine/runtime/hy4_attention.py` runs the score product, masked sink
softmax and value product for multi-token chunks. Production and fast use
FP16 matrix operands and FP32 accumulation. The value kernel reuses the
session's score scratch. Strict uses FP32 rocBLAS products with strides
that address each head in place.
`hipengine/kernels/hip_gfx1151/hy4_glue.{hip,py}` supplies the FP32 ops
between projections: the hyper-connection gate with its residual add, expert
routing, Engram and indexer updates, the router GEMV, and single-token
attention. Small FP32 tensors and the token embedding table are uploaded once
per weight set. Staging for token IDs and Engram rows uses process-wide pinned
slots; each session owns one device arena for activations, key caches and
indexer pools, released with the session.

### PARO packed-prefill execution boundary

`hipengine/runtime/qwen35_paro_packed_prefill.py` owns the four-operation
linear-attention/MoE packed-prefill schedule over explicit geometry, borrowed
scratch/state views and four separately selected callables. The public
`Qwen35ParoDecodeState.run_linear_attention_moe_packed_prefill_layer_fp16`
method retains token validation and scratch fallback, then delegates without
duplicating the schedule. The state owns rotated-W4/FP16 projections and
kernel selection. The resident runner retains segment/slot geometry, packed
versus per-segment selection, output publication and transaction lifetime.
Those state and session responsibilities are intentional; they do not borrow
a GGUF executor or become a whole-runner proxy.

### Backend Plugin

The gfx1151 backend owns data-only declarations in `policy_laguna.py`,
`policy_gguf.py` and `policy_capability.py` under
`hipengine/kernels/hip_gfx1151/`. They share the geometry types in
`hipengine/kernels/policy.py`. Runtime readers and backend wrappers resolve each
setting from the package override first, then its declared ordered owner modules;
wrapper reads preserve branch short-circuiting. The backend package owns registration
and architecture overrides; `TARGET_ARCH` remains its explicit architecture-identity
binding. Policy values are declared only in their owner modules, not re-exported as
package aliases. Tests and diagnostics can still set an explicit package override.

```python
# hipengine/kernels/registry.py
@dataclass(frozen=True)
class KernelKey:
    backend: str       # "hip_gfx1100", "cuda_sm86", "cpu_reference"
    layer: str         # primitive ("rmsnorm") or fused ("rmsnorm+rotate")
    quant: str         # "fp16", "w8a16", "w4_paro"
    variant: str = ""  # "split_k_warp", "pack8_strided", ""

_KERNELS: dict[KernelKey, Kernel] = {}

def register(key: KernelKey, kernel: Kernel): _KERNELS[key] = kernel

def resolve(*, backend, layer, quant, variant="", missing="error") -> Kernel | None:
    """Narrowest-to-broadest match: variant -> no-variant -> quant:fp16 -> cpu_reference."""
    ...
```

Kernels self-register at module import:

```python
# hipengine/kernels/hip_gfx1100/attention/paged_decode.py
register(
    KernelKey("hip_gfx1100", "paged_attn_decode", "fp16", "split_k_warp"),
    _native.qwen35_paged_full_attn_decode_split_k_ctx_tensor_warp_launch,
)
```

Adding a CUDA backend = a peer `hipengine/kernels/cuda_<arch>/...` tree with the same `layer` / `quant` / `variant` key space. The architecture-qualified `cuda_sm120a` scaffold and first Moonshine FP16 glue family use this boundary; adding Strix Halo similarly uses `hipengine/kernels/hip_gfx1151/...`. The engine, dispatch, model, and quant layers don't change.

### Model Plugin

```python
# hipengine/models/base.py
class ModelPlugin(Protocol):
    arch_names: list[str]               # ["qwen3", "qwen3_moe", "qwen3_5"]
    @classmethod
    def from_hf_config(cls, config) -> "ModelPlugin": ...
    def build_layers(self) -> list[LayerSpec]: ...  # per-layer: type, dims, quant hint
    def weight_name_map(self, hf_name: str) -> str: ...
    def chat_template(self) -> str: ...
    def rope(self) -> RoPEConfig: ...
```

Phase-0 targets (driven by the current research focus):

| Model | Layer mix | Status |
|-------|-----------|--------|
| **Qwen3-0.6B** dense | full_attention + dense_mlp | Phase 0 smoke |
| **Qwen3.5 0.8B** dense | full_attention + dense_mlp | Phase 0 correctness |
| **Qwen3.5 27B** dense | full_attention + dense_mlp | Phase 1 perf target |
| **Qwen3.6 35B-A3B** MoE hybrid | full_attention + linear_attention + gdn + moe_top2 | Phase 2 perf target; the ZBook quant/runtime campaign and quality-only automatic-tool/task [`AGENTIC-QUALITY2`](campaigns/AGENTIC-QUALITY2.md) follow-up are closed, with no quality runtime mechanism retained |
| **Qwen3.8-Flash-Next 125B-A6B + 51B PLE** Qwen4 experimental MoE | QSA + GDN + gated residual + top-10 MoE + sparse host n-gram embedding | gfx1151 `UD-Q4_K_XL` text/QSA/PLE, explicit MTP, bounded multimodal, and a c2 request-owned runner pool exist. MTP is not automatic; target verification batches candidate rows, not concurrent requests. Context admission is no longer capped at 1K/2051, and the [October 18 qualification](QWEN4EXP-PRODUCTION-SERVING.md) closes the October 17 HTTP gaps: a 50-probe grid at 32,768 context and two slots returns 200 on every probe with 24 AR and 24 MTP rows verified by payload, the 29,912-token prompt retrieves its needle on both routes, hard thinking budgets, logprobs, stops, JSON Schema and tools work on both routes, MTP streams committed tokens, two four-wide groups complete with isolated per-request answers, and a three-round mixed-traffic soak passes 35 checks including the retryable `429` path and recovery. The production numerical, isolation and task-quality gates pass on the same packet; MTP stays opt-in, and the measurements cover `UD-Q4_K_XL`, not gfx1100 performance or 128K+/262K inference. Admission depends on capabilities, not file identity. See the [current status](QWEN4EXP-STATUS.md), [HTTP grid](QWEN4EXP-HTTP-COVERAGE.md), and source-pinned benchmark artifacts; historical zbook and Framework rates are independent physical-host lanes. |
| **Moonshine ASR** encoder-decoder | conv encoder + self/cross attention + gated decoder MLP | HIP FP16 graph decoder and selected encoder hybrids promoted internally; `cuda_sm120a` C0-C8 includes a torch-free encoder, static/continuous batching, and device-owned decode but remains outside public model admission; gfx1151 transfer campaign: [`MOONSHINE.md`](model-cards/MOONSHINE.md) |
| **Maple-Preview 20B-A1B** ternary MoE | GQA sliding/global attention + top-8/256 MoE + packed ternary/affine4 | gfx11 public c1/c2/c4/c8 path promoted; `cuda_sm120a` c1 generation, native prefill through p512 performance / 770 state, exact wave32 direct decode, and exact split-K global decode through a full p512 suite are retained on GPU0, while CUDA resident batching/serving remain pending |
| **Gemma 4** | sliding_attention + global_attention + dense_mlp + MoE | GGUF text inference and server chat run on gfx1100/gfx1151 with greedy and sampled decoding. [Image input](reference/GEMMA4-VISION.md) attaches a Gemma 4 vision-sidecar encoder and injects projected embeddings with image-aware sliding attention; audio and image-aware MTP are not implemented. BF16 assistant-head MTP uses the shared resident scheduler with independent request KV/samplers and physically packed C1–C4 target/proposal work; packed verification selects the row-exact target fallback. Production selects strict-order staged attention for head_dim 256/512, with global score workspace and bounded LDS; strict selects plain attention, which keeps a bounded global-score fallback beyond resident LDS capacity. Tool parsing is not implemented. See [Gemma 4](model-cards/MODEL-GEMMA4.md), the [single-request optimization campaign](campaigns/GEMMA4-26B-A4B-OPTIMIZATION.md), and the [staged repair entry](../worklog/entries/20261003T040334.761582Z-lhl-gemma4-staged-exact-repair-c2e87f.md) for validation scope. |
| **Llama 3** | full_attention + dense_mlp | Phase 3 |
| **sansho** (custom) | (your arch; see `~/amd-gpu-tuning/reference/sansho/`) | Phase 3+ |

Inkling 2 Mini: the [Loom optimization campaign](campaigns/INKLING2-MINI-LOOM-OPTIMIZATION.md)
starts with packed GGUF generation on `gfx1151` and a same-host, same-checkpoint
comparison against ordinary Loom on Strix Halo. The original-checkpoint W7900
work and the Gufo/mainline GGUF comparison are separate lanes. The campaign
prioritizes device-resident decode, tiled prefill, and four-stream serving;
speculative decoding has a separate correctness and throughput comparison.

Qwen3.8-Flash-Next Gufo comparison (October 20): the
[optimization campaign](campaigns/QWEN38FN-GUFO-OPTIMIZATION.md) plans a
same-host benchmark refresh, bulk MTP prompt catch-up, cheaper transactional
verification, draft-head reduction, prompt lookup and concurrent speculation.
It reuses the completed F16 prefill ports and serving work, carries forward the
latest numerical/task failures, and separates Gufo's prepared decode rates
from complete-request throughput. This is a plan, not a new performance result
or a change to arithmetic policy.

Qwen3.8-Flash-Next follow-up (October 19–20): the
[serving performance campaign](campaigns/QWEN38FN-SERVING-FOLLOWUP.md) shipped
completed-layer prefill time sharing and packed batch metadata/output-head
capture. Shared physical MTP/AR execution is implemented but opt-in because it
loses to separate execution on the measured workloads; persistent provisional
state, batched state movement and graph replay remain optimization work. The
repository-wide audit/refactor backlog is outside that campaign; existing
serving routes and arithmetic contracts stay in place. The
[main-path architecture cleanup campaign](campaigns/MAIN-PATH-ARCHITECTURE-CLEANUP.md)
closed on October 23 with explicit unpublished-construction ownership,
pre-publication rejection of oversized Qwen GGUF requests, and model-owned
resident MTP uploads. Its [execution record](campaigns/MAIN-PATH-OWNERSHIP-EVIDENCE.md)
contains public LLM/HTTP checks, the milestone result and focused fixture repair.
Candidate-budget ownership is the next bounded follow-up; transport scheduling,
repository-wide debt and arithmetic were not unified or changed by this work.

Qwen3.8-Flash-Next serving status (October 18): the
[production-serving campaign](QWEN4EXP-PRODUCTION-SERVING.md) closed its
capability, numerical, task-quality, isolation, economics and served-surface
gates on the existing Generation-2 lifecycle and scheduler. Automatic MTP stays
unpromoted by design (opt-in only, and a four-wide batch is faster on AR
batching); the remaining open items were measurements on other supported
quants, a pre-existing device-state abort that kept the
local `--suite all` gate from completing, and gfx1100 certification. This plan
does not change arithmetic policy.

Qwen3.8-Flash-Next priority (September 13): follow the
[Strix journey plan and punchlist](QWEN4EXP-STRIX-JOURNEY-CAMPAIGN.md) for the
dated campaign record and the
[optimization ledger](QWEN4EXP-OPTIMIZATION-LEDGER.md) for live open work and
its ranking.
Keep UD-Q4_K_XL, the existing Q8_0 draft and BF16 KV fixed. Compare pwilkin's
integration/transfer sources with halo-box HEAD `65480351` in HIP and Vulkan;
their IQ4_NL/FP16 headlines are not this model configuration. Exclude the
overlapped attempt and keep earlier timing screens provisional. The clean
HIP MTP restart faults in a gather kernel; independent HIP health passes,
while Vulkan MTP is own-AR exact but slower in Japanese despite a positive
overall request-throughput ratio. Neither establishes MTP promotion.
Refresh complete owner costs and incumbent numerical quality before ranking
PLE I/O, GDN instruction selection, quant-aware matrix prefill, remaining
fusions and BF16 QSA. GDN tiling and HC work already exist here and in
halo-box; test implementation deltas instead of repeating completed ports.
MTP must reduce target-body verification work, not optimize its negligible
acceptance bookkeeping. Preserve the older campaign's measured rejections,
strict fallbacks and calibrated gates; no default or numerical-policy change
is made by this planning unit.

Qwen3.8-Flash-Next gap-closure priority (review 2026-09-08): R1-R3 committed-source
QSA provenance and combined-default owner/throughput refresh are retained;
the canonical-sequence drift mechanism remains open. Qualify repair, building
on `62dffb872`, then conditionally screen Q5_1 down and GR. Add a bounded
direct-Q4 IU4 grouped-prefill screen against the current repaired IU8 route,
preserving weights and charging activation precision, corrections and repair.
Next target MoE decode, exact linear/three-plane scheduling, measured
submission/drift costs and secondary QSA/GDN work, reranked after each win.
Existing promotions stay retained; no sidecar, numerical-policy change,
whole-family closure or Vulkan parity is admitted by this plan. See the
[active campaign punchlist](campaigns/QWEN3.8-FLASH-NEXT-PERFORMANCE-CAMPAIGN.md#active-review-punchlist-september-8-2026),
and [ranked experiments](campaigns/QWEN3.8-FLASH-NEXT-PERFORMANCE-CAMPAIGN.md#ranked-targets-and-iu4-experiments-september-8-2026),
which supersede the September 5 halo queue without relaxing profile gates.
September6 owner detour enables admission-aware native context through the public
Qwen4Exp factory and `prepare()`. The immutable QSA2051 dense-equivalence constant
is not runner capacity. Auto resolves artifact/plugin native262144 within memory
and configured c1/c2 residency; explicit limits fail rather than silently clamp.
September15 scratch accounting uses the larger of the existing4GiB per-runner
floor and the mandatory runner/repair-queue footprint for the requested chunk
and context. The separate4GiB reserve is unchanged. A CPU allocation census
checks the sizing equations against the actual allocation routines; optional
MMQ/graph/verification resources still require their own admission evidence.
Framework c2 native-capacity startup, completions/chat8K retrieval, HTTP over-limit
rejection and native-capacity2051/2052/4097 boundary repeats pass.
Full256K-length inference is not newly qualified by this capacity
change; see [context contract](campaigns/QWEN4EXP-CONTEXT-CAPACITY.md).
Qwen4Exp chat now renders its embedded GGUF template and uses a model-owned
XML-parameter parser while preserving generic JSON tool support for other models.
Greedy text grammar requests use request-owned llguidance masks before host
argmax; selected tokens feed the subsequent decode explicitly. Unconstrained
device-token execution is unchanged. See [tools/grammar contract](campaigns/QWEN4EXP-TOOLS-GRAMMAR.md)
for supported schema forms, text-only scope and development benchmark evidence.
The 2026-09-05 owner decision retains exact page256 QSA and bundled-Q4
publication in production despite their measured small hot-decode losses;
strict keeps the previous owners. Separate component prefill gains are
about19-20% for p4096 QSA and 2.45-3.47% for bundled-Q4. Do not add those
ratios or claim a combined rate without measurement. Correctness gates are
unchanged, and decode optimization, D1, and comparator closure remain open.
See the [promotion packet](../benchmarks/results/2026-09-05-framework-qwen4exp-prefill-promotion.json).
The subsequent exact Q5_1 output-pair route is production at rows>=64 after
its full12-case A/B: prefill132.13/130.60/122.82 tok/s at p512/p1024/p4096,
an incremental4.14%/4.17%/3.73% gain with all72 trajectories exact.
Decode remains a noisy, separate optimization target. Short rows keep M1
and strict keeps the original exact down owner.
The GDN tile-16 Hv=48 owner was promoted in `22dc56268` after live-route
one-residency validation. Active execution now uses Framework Desktop host
`gfx1151` (machine ID `55ea6c509d0b49eea8de7094a1023668`) and targets
halo-box Vulkan despite reported screening variance; historical `zbook` rates
are not cross-host deltas. The performance campaign's active contract records
native FP8 as the remote full-model reference and llama.cpp as the same-Q4
implementation reference; production does not require cross-engine generated
output equality.
Exact Q5_K grouped-row4 gate/up is now production after the clean Framework
12-case A/B: p512/p1024/p4096 prefill 122.575/121.472/97.850 tok/s
(+3.07%/+3.19%/+2.55% against its same-residency parent), all 72 trajectories
exact and decode flat. Strict retains selected GEMV. This incremental win
does not close the Vulkan gap; remaining MoE/dense/QSA owners need reranking.
The historical Q8 admission packet's route-coverage finding and subsequent
natural-text failure leave D1 re-qualification/scope/fallback with the owner;
the status row above records historical admission, not resolution of that audit.
This reprioritization changes no architecture, runtime default or quality gate.

Each model plugin owns:
- **Layer sequence**: Qwen3.5 35B-A3B alternates `full_attn` with `linear_attn` and `gdn`; Gemma 4 alternates `sliding` with `global`; dense models are uniform.
- **Weight name map**: HF `model.layers.0.self_attn.q_proj.weight` → our `layers.0.attn.q_proj`.
- **RoPE variant**: standard, partial (Qwen3), YaRN, NTK, Gemma's 10k+ base, sliding-window rotations.
- **Chat template**: jinja2 source loaded from `tokenizer_config.json`.
- **Special tokens**: BOS/EOS/PAD/thinking markers.
- **Optional speculative capability**: MTP layer spec (Qwen3.5 MTP), Medusa heads, EAGLE3 features, and draft-model hookup (sansho's DFlash). The model plugin advertises capabilities; the speculative plugin owns proposal/verification policy.

The model plugin does **not** know about backends or quant. Those are dispatched at layer granularity.
Backend tuning policies identify validated models by immutable architecture
geometry plus quant metadata, never by `general.name` or a model-path string;
renamed exports and finetunes with unchanged execution geometry inherit the
same policy, while geometry drift fails closed to registered fallbacks.

### Quant Plugin

Quantization is **six orthogonal axes**, not one format label. A real quant preset bundles choices across all six. hipEngine exposes them explicitly so new formats slot in by registering new kernels, not by editing dispatch.

| Axis | Examples | Why orthogonal |
|------|----------|----------------|
| **Weight storage** | `fp16`, `bf16`, `int8`, `int4_packed_8`, `int4_packed_paro`, `codebook_exl3_3bit`, `kron_factors` | How weights sit in device memory |
| **Activation preprocessing** | `passthrough`, `per_token_int8`, `per_tensor_fp8`, `hadamard_rotate_paro`, `hadamard_rotate_qtip` | Some quants need input rotation (PARO, QTIP); W8A8/FP8 need activation quant |
| **Compute dtype / accumulator** | `bf16`, `fp16`, `fp32`, `int32` | What the MAC accumulates in |
| **Scale granularity** | `per_tensor`, `per_channel`, `per_group_{32,64,128}` | Affects kernel's scale-load pattern |
| **Calibration artifact** | `none`, `awq_scales`, `gptq_hessian_inverse`, `paro_rotation_matrix`, `qtip_codebook`, `kron_factors` | Loaded alongside weights; may need preprocessing kernel at load time |
| **Kernel family** | `gemm_dequant`, `gemm_intN_actN`, `codebook_lut`, `kronecker`, `fastkron_fused` | Determines kernel shape and dispatch path — different families can't share launch signatures |

```python
# hipengine/quant/base.py
class QuantPlugin(Protocol):
    name: str                       # "w4_paro", "w4_gptq_g128", "w8a8_dyn", "w4_exl3", ...
    # Orthogonal axes (queried by kernel registry, fusion planner, scheduler)
    weight_storage: str
    activation_preprocess: str
    compute_dtype: DType
    scale_granularity: str
    calibration_artifacts: list[str]
    kernel_family: str              # picks which kernel tree handles this preset
    backends_supported: set[str]    # e.g. FP8 weight excludes "hip_gfx1100"

    def prepare_weights(self, raw: dict[str, Tensor]) -> QuantWeights: ...
    def preprocess_activation(self, x: Tensor) -> tuple[Tensor, ActMetadata]: ...
    def layer_key(self) -> str:      # matches KernelKey.quant
        return self.name
```

Quant plugins own layout gymnastics. The ~4,753-line `paroquant.py` collapses into one `W4ParoQuant` class; the dispatch layer doesn't see pack8 nibble math.

#### Quant format roadmap

| Preset | Phase | Kernel family | Backends | Notes |
|--------|-------|---------------|----------|-------|
| `fp16` / `bf16` | 0 | native GEMM / `hipblasLt` | all | Pass-through, correctness baseline |
| `w8a16` | 2 | `gemm_dequant` | hip_gfx1100 | Ported from nano-vllm-amd (+54% decode family) |
| `w8a8_dyn` | 2 | `gemm_intN_actN` | hip_gfx1100 | Per-token dynamic int8 (Quark / SmoothQuant compat) |
| `w4_paro` | 2 | `gemm_dequant` | hip_gfx1100 | PARO pack8 + Hadamard rotation (+19% decode) |
| `w4_gptq` / `w4_gptq_g128` | 3 | `gemm_dequant` | hip_gfx1100 | Reuses PARO kernel tree with different packing; load-time Hessian-based recon artifact |
| `w4_gptaq` / GPT-AQ variants | 3 | `gemm_dequant` | hip_gfx1100 | Adaptive-granularity GPTQ; same kernel family |
| `w4_awq` | 3 | `gemm_dequant` | hip_gfx1100 | AWQ scales; paroquant already lineage-compatible |
| `fp8_e4m3` weight | 5 | `gemm_intN_actN` | `hip_gfx1200`+, `cuda_sm90`+ | **Not on gfx1100** (no HW FP8 matmul); software fallback would be slower than BF16 |
| `w4_exl3` / QTIP trellis | 5+ | `codebook_lut` | all (HIP + CUDA) | New kernel family, with RDNA and gfx1151 HIP sources to port from; size not re-estimated. See [TRELLIS.md](reference/TRELLIS.md) |
| `w4_qtip_yaqa` | 5+ | `codebook_lut` | all | QTIP with YAQA (Yet Another Quantization Algorithm) refinement; same codebook kernel family |
| `fastkron` | Research | `kronecker` | all | Compute is reformulated: `W x = vec(Aᵀ vec(x) B)` — two small matmuls per linear |
| `gguf_q4_k_m` | 5 | `gemm_dequant` | all | llama.cpp-compatible dequant; loader is the hard part |
| `higgs_4bit` | Research | `gemm_dequant` + Hadamard | all | Referenced in `reference/sansho/docs/kvcache-quant.md`; ~50% BF16 speed so deferred |
| `aqua_kv` (KV-side, not weight) | Research | — | — | Additive scalar quantization; see KV Cache Plugin section |

**Kernel family implication:** `gemm_dequant` (the weight-dequant-then-multiply family that covers GPTQ/AWQ/PARO/W8A16) already has a mature tree in hipEngine (6 W8A16 linear kernels + 18 W8A16 MoE kernels + 10 PARO AWQ kernels). Adding GPTQ/AWQ is mostly **weight-preprocessing glue**, not new kernels. Adding EXL3/QTIP adds a **new kernel family** (`codebook_lut`) with its own ~14 kernels to port. FastKron is **a new kernel family with a different compute pattern** (two matmuls instead of one).

### Layer Plugin

Layer plugins describe the *shape* of a layer's compute, not the implementation:

```python
# hipengine/layers/base.py
class LayerPlugin(Protocol):
    layer_type: str  # "full_attention", "linear_attention", "gdn", "moe_top2", ...
    def op_chain(self, spec: LayerSpec, quant: QuantPlugin) -> OpChain: ...
    def forward(self, x: Tensor, weights: QuantWeights, kv: KVState, ctx) -> Tensor: ...
```

Each `forward` is a thin shim that:
1. Calls the fusion planner to turn its op chain into a kernel plan.
2. Launches kernels in order, passing device pointers.
3. Updates KV state.

Because `layer_type` is a first-class key, adding Gemma 4 sliding attention is:
- register `SlidingAttention(LayerPlugin)` with op chain `["rmsnorm", "rotate", "sliding_qk", "sliding_attn_decode", "o_proj", "residual"]`
- register the kernel implementations under `hipengine/kernels/hip_gfx1100/attention/sliding_*.hip`

No engine, dispatch, or quant changes.

### KV Cache Plugin (sub-plugin of engine)

Detailed INT8-KV and FastDMS-derived compact-DMS delivery plan: [docs/reference/KVCACHE.md](reference/KVCACHE.md).

KV cache has **three independently modelled concerns**, plus the standard
block-manager concerns. Designing for all three from day 0 is the specific
lesson from `~/FastDMS` and `~/kvcache-quantization-research/`: integrating DMS
into a fixed-page scheduler is major surgery, while treating every low-bit
layout as one `dtype` toggle fails for multi-plane and cross-layer formats. The
normative scheduler/backend boundary is
[`CONCURRENCY2.md`](reference/CONCURRENCY2.md#swappable-kv-cache-backend-contract).

| Concern | What varies | Examples |
|------|-------------|----------|
| **Retention topology** | How live spans change over time | fixed-page (standard paged KV); sliding-window; attention-sink + sliding (StreamingLLM); DMS per-head learned eviction; H2O heavy-hitter; SnapKV prompt-time pruning |
| **Hot codec/layout pipeline** | How active K/V and its metadata are represented and reconstructed | `bf16`, `fp8_e4m3`, `int8_per_token_head`, `int4_packed`, TurboQuant/HIGGS codebooks, AQUA cross-layer predicted residuals, OSCAR-like BF16+INT2 regions |
| **Tier/cold codec** | How inactive/reusable K/V is offloaded and restored | device-only, host/NVMe tiers, KVTC-style transform/entropy coding |

#### `KVLiveSpans` — the fundamental kernel interface

Every attention / paged-KV-write kernel takes a `KVLiveSpans` instead of the classic `(block_table, context_len)` tuple. Uniform policies fill it the same for every head; DMS varies it. `num_seqs` is intentionally a row count: it can mean active decode requests (`C`), prefill chunks, or speculative verification rows (`V`). Stable request identity remains scheduler metadata, not an implicit row index. `KVBatchView` pairs liveness with a registered `KVStorageView`; quantizer planes and reconstruction rules do not become scheduler fields.

```python
# hipengine/kvcache/spans.py
@dataclass(slots=True)
class KVLiveSpans:
    """Per-(row, layer, head) live K/V token spans.
    The contract between KV storage and every attention / KV-write kernel.
    Dense policies fill this uniformly across heads; DMS and DMS-like
    compaction vary spans per head. Rows can be active requests or
    speculative verification candidates.
    """
    base_offsets:    Tensor          # [num_seqs, num_layers, num_kv_heads] int32
    live_counts:     Tensor          # [num_seqs, num_layers, num_kv_heads] int32
    max_live_count:  int             # max across all (row, layer, head) for grid sizing
    token_positions: Tensor | None   # [num_seqs, total_live] int32 — surviving tok positions
    evict_mask:      Tensor | None   # [num_seqs, max_ctx, num_kv_heads] bool (optional)
    request_ids:     Tensor | None   # [num_seqs] int64 — stable scheduler ids for row ownership
    row_positions:   Tensor | None   # [num_seqs] int32 — decode/verify query or write positions
    span_role:       str             # "prefill", "decode", "verify_chain", "verify_tree"
```

`KVBatchView` pairs this liveness object with the registered `KVStorageView` and
kernel bundle; storage is not embedded into `KVLiveSpans`.

#### `KVCacheBackend` protocol

Generation 2 resolves one validated topology+hot-codec+tier composition per
loaded model replica. The scheduler receives resource claims and storage views;
it never branches on dtype or retention mode.

```python
class KVCacheBackend(Protocol):
    spec: KVBackendSpec

    def plan_pools(self, load_plan: DeviceLoadPlan) -> KVPoolPlan: ...
    def estimate(self, request, prefix, stage) -> ResourceClaimSet: ...
    def reserve(self, claims: ResourceClaimSet) -> KVLease: ...
    def prepare(self, work_item) -> KVBatchView: ...
    def begin_transaction(self, rows, draft) -> KVTransaction: ...
    def commit(self, operation, result) -> ResourceDelta: ...
    def rollback(self, operation) -> ResourceDelta: ...
    def reclaim(self, lease) -> ResourceDelta: ...
    def prefix_lookup(self, tokens) -> PrefixMatch: ...
    def maintenance(self, budget) -> list[MaintenanceWork]: ...
```

`ResourceClaimSet` atomically accounts named persistent planes, resident
metadata, prefill/attention/maintenance workspace, transactions, graph slabs,
and whole-device reserve. `KVBatchView` combines `KVLiveSpans`, a registered
`KVStorageView`, and the matching kernel bundle. `GlobalKVPoolSet`, dense
BF16/qualified INT8, compact-DMS host composition, and optional cold tiering are
implemented; `KVPolicy`/`FixedPagedKVPolicy` remains only a compatibility
adapter for unported packages. Scalar `admission_cap()` is not the scheduler
contract. Product blockers and exact evidence are tracked by the executable
[`CONCURRENCY2` audit](../benchmarks/results/2026-08-17-concurrency2-completion-audit.json).

Example resolved compositions include `paged_dense+bf16`,
`paged_dense+int8_per_token_head`, `sliding_sink+bf16`, `dms_compact+bf16`,
`dms_compact+fp8`, and later `dms_compact+aqua_higgs`. KVTC is a cold tier codec
that restores into one of those hot backends, not an attention dtype. Registry
factories reject unsupported combinations before engine startup.

**Scheduler admission** atomically reserves the backend-produced claim vector.
It does not calculate page bytes, scales, codebooks, protected BF16 windows,
predictor state, compact live-token budgets, or tier-transfer scratch. Commit,
rollback, DMS expiry, mixed-tier demotion, and reclaim return mechanically
conserved resource deltas.

**Attention kernels** are registered under the exact topology/layout/kernel
bundle and consume `KVLiveSpans` plus stable storage-plane views. Execution rows
batch only when their complete compatibility keys match. The kernel registry
naturally routes without engine-wide format branches.

**Native DMS prefix reuse** separates decode snapshots from cold prefill state.
Complete-prompt hits restore independently owned compact KV and recurrence.
Extensions and branches restore host-owned pre-compaction BF16 KV, predictor
scores, and recurrence at a cached boundary; only the suffix runs, and retention
is selected again over the combined prompt. A byte-bounded LRU owns prompt and
selected natural block boundaries without changing target chunk partitioning.
NextN checkpoints follow those boundaries; cached
trunk hidden rows can prime a missing draft checkpoint without target replay.
Cold host cache bytes and provider checkpoint device bytes are reported
separately from live compact target storage. This is private restored ownership,
not mutable cross-request compact-page sharing. See [API.md](API.md) for the
public cache controls and telemetry.

#### Why this shape avoids the vLLM-DMS and v1-INT8 pain

FastDMS identifies memory pool, prefill, decode, attention, admission, prefix,
and continuous-batching changes for a DMS port. The local quantization research
adds multi-plane HIGGS/TurboQuant, heterogeneous cross-layer AQUA, mixed
BF16+INT2 demotion, and cold KVTC requirements. hipEngine pays the host design
cost once through `KVCacheBackend` claims/pools plus `KVLiveSpans` storage views.
Adding a format still requires real allocator, codec, and kernel work, but not a
new queue, scheduler, output path, cancellation path, or resident lifecycle.


## Advanced Features Roadmap

### Speculative Decoding (SpecDec)

SpecDec is planned as a scheduler + plugin feature that reuses the same target-model batch runner, KV-cache backend, and kernel registry described in the c>1 readiness section. Drafting changes the work shape; it must not fork the engine.

| Draft Type | Status | Integration shape |
|------------|--------|-------------------|
| Medusa-style heads | Planned | Model-advertised heads produce shallow candidate rows. |
| Lookahead decoding | Research | The request-local `ngram-mod` composer in dense GGUF MTP2 was retired after strict and production rejections (repetition-heavy strict C2 D80 was 0.9875x true AR; canonical production D24 had zero hits). `hipengine/speculative/ngram_mod.py` remains as a research reference; a revival needs a K>3/long-horizon design that beats true AR. |
| MTP (multi-token pred) | Research | Qwen3.5 MTP layers provide `DraftBatch` chains attached to the target model; detailed native plan: [`docs/reference/MTP.md`](reference/MTP.md). |
| EAGLE3 | Research | Draft-model plugin emits feature-conditioned candidate chains/trees. |
| DFlash (draft model) | Partial | Generic four-axis public-provider registry plus an explicit-only Poolside Laguna B4 library owner; OpenAI routing and broader DFlash/DDTree serving remain. Detailed native plan: [`docs/reference/DFLASH.md`](reference/DFLASH.md). |

Method-specific details live in `docs/reference/MTP.md` and `docs/reference/DFLASH.md`; the shared
contract below remains authoritative for plugin boundaries and scheduler/KV
integration.

`hipengine/speculative/prompt_prime.py` owns the target-hidden chunk sink
contract, split planning and two-phase row accounting shared by dense and MoE
GGUF prompt priming. Sequential append and position-addressed writes keep their
own ordering contracts; providers retain hidden alignment, device launches and
borrowed-buffer lifetime. The PARO adoption and remaining rollback, graph and
candidate-policy work are tracked in the
[shared optimization matrix](reference/SHARED-SPECULATIVE-OPTIMIZATION.md).

Required contract:

- `DraftModel.propose(batch_state) -> DraftBatch` emits candidate tokens plus `request_id`, `draft_depth`, parent position, optional tree parent, and active mask metadata. `DraftBatch` carries candidate rows only; verifier implementations may insert a root/current-token row into an internal verify batch.
- `Verifier.verify(target_state, draft_batch) -> AcceptResult` runs target verification over flattened rows using `KVLiveSpans` in verify mode.
- `AcceptResult` records accepted counts/tokens per request and the replacement token for the first rejection.
- Canonical KV is updated only through transactional commit/rollback hooks; rejected draft writes never leak into committed request state.
- Disabling SpecDec must produce the same deterministic greedy outputs as the non-spec c=1/c=N path on the correctness fixtures.

### KVTC-Style Tiered Offloading

```
Device (24 GiB) → Host (64 GiB) → NVMe/SATA
     ↑                    ↑
   Hot tokens          Warm tokens
   (current context)   (prefix + recent history)
        ↑
     Cold tokens
     (evicted to disk)
```

A KV-cache backend's optional cold-tier capability manages:
- which backend snapshot handles stay device-resident;
- which objects are pinned host-resident for restore;
- which objects are encoded by KVTC or another cold codec;
- restore/prefetch maintenance work and its resource claims.

The common EngineService still schedules requests. Tier code may not own a
parallel request lifecycle or block due decode work.

### Prompt reuse vs. vLLM Prefix Caching

| Feature | vLLM Prefix Caching | hipEngine `PromptReuse` |
|---------|---------------------|-------------------------|
| Structure | Hash-based block matching | A digest of tokens and image content for each stored beginning |
| Granularity | Block | Where the architecture can resume: a page, a prefill step or a recurrent checkpoint |
| Sharing | Copy-on-write blocks | Copy-on-write pages, or copied rows that each beginning shares with the next |
| Eviction | LRU on blocks | Earlier turns of a conversation first, then LRU, within a share of the free memory |
| Other state | None | Recurrent state, compact rows and a drafter's state are parts of the same entry |

Reuse is on by default (`--prefix-cache radix`, a name from the first design). The scope of an entry has its layout, prefill step, pool and architecture-specific state, so state never goes to a session of another kind. [Campaign L](campaigns/refactor/PREFIX-OWNERSHIP.md) has the contract.

### DMS Support Plan (and why it shapes Phase-0 design)

See [docs/reference/KVCACHE.md](reference/KVCACHE.md) for the staged delivery order: finish the artifact-scoped compact c>N dense-INT8 campaign in [`QWEN38-INT8-KV-CONTINUOUS.md`](campaigns/QWEN38-INT8-KV-CONTINUOUS.md), then add FastDMS-derived compact DMS over the same `KVLiveSpans` ABI.

Dynamic Memory Sparsification (DMS) trains per-head learned KV token eviction via logit distillation. Compact DMS saves real allocator memory (5–8× vs BF16 KV at 8K context, up to 49× at max context per `~/FastDMS` benchmarks) while maintaining or improving decode speed. The reference open implementation is `~/FastDMS` (shisa-ai). Validated borrowed-channel checkpoints: `shisa-ai/Llama-3.2-1B-DMS-8x`, `nvidia/Qwen3-8B-DMS-8x`. hipEngine's local schema-v2 exact-Qwen3.8 Q4_K_M route now executes no-shadow c1 decode at 128K/256K, but its 768-token-trained CR2 candidate missed the former integrated 32K drift screen (max KL 6.0177, 62.5% top-1; no-evict max KL 7.76e-7/100%). Check the long-context sidecar against the current model and ownership requirements before changing the default.

#### Why DMS is "major surgery" inside vLLM

From `~/FastDMS/README.md`, a DMS port touches seven vLLM subsystems:

| vLLM subsystem | What DMS needs |
|---|---|
| PagedAttention / KV memory pool | Per-layer, per-head variable token counts with partial block deallocation — not fixed pages |
| Prefill kernel | Stream surviving K/V into compact per-layer storage after DMS extraction, not dense KV pages |
| Decode kernel | Per-head keep/evict + sliding retention window + append to compact storage |
| Attention scoring | Replaced entirely: split-K grouped compact decode over variable-length per-head live spans |
| Scheduler / admission | **Admit on compact KV capacity, not dense full-sequence page count.** The hardest boundary |
| Prefix caching | Per-sequence per-head eviction overlays, or disabled |
| Continuous batching | Memory accounting by actual surviving tokens, not logical sequence length |

#### What hipEngine commits in Phase 0 to make DMS cheap later

| hipEngine design choice | Why it helps DMS |
|---|---|
| `KVLiveSpans` = `(base_offsets, live_counts, token_positions, evict_mask)` as the kernel contract | DMS needs per-(seq, layer, head) variable spans. Dense policies fill uniformly; DMS fills variably. Same kernel ABI. |
| `KVCacheBackend.estimate()` returns atomic `ResourceClaimSet` vectors | Dense, DMS, mixed-tier, and quantized formats claim every payload/metadata/workspace plane without scheduler formulas. |
| Fusion planner with chain-matching (not hardcoded ops) | DMS needs fused `rotate + dms_decide + compact_store + decode` kernels. These register as fused composites for `(quant, layer="rotate+dms+store+attn"`. |
| Retention topology and hot codec/layout are resolved composition keys | DMS + BF16, DMS + FP8, DMS + int4/HIGGS-like, and DMS + AQUA can share topology/lifecycle code while owning different planes and kernels. (`~/kvcache-quantization-research/` showed DMS + AQUA + HIGGS hitting 25.6× at +0.09% PPL.) |
| Model plugin accepts a qualified DMS decision source | Schema-v1 checkpoints carry corrected borrowed-query-channel decisions. Schema-v2 hybrid models may carry an exact-hash external linear sidecar over a declared normalized hidden stage and physical compact-layer map; this source preserves ordinary Q channels. |
| `KVCacheBackend` storage views + registered compact attention/store bundles | A resolved `dms_compact+fp8` or later compressed composition routes without engine-wide branches. |

#### Phase 4 DMS delivery

With the Phase-0/C2 groundwork, adding DMS is:

1. **One DMS topology component and backend composition** — compact
   per-layer/head allocation, live-span bookkeeping, pool plans, claims/deltas,
   storage views, and prefix/transaction capabilities. BF16 is qualified first;
   compressed payload codecs replace only this composition's codec/pools/kernels.
2. **Three new HIP kernel families** ported from `~/FastDMS` Triton reference:
   - `dms_rope_store_compact_decode` (fuses RoPE + eviction decision + compact store at decode)
   - `compact_decode_grouped_splitk` (attention over variable per-head live spans)
   - `streaming_pack_scatter` (prefill surviving-K/V pack)
3. **Model-plugin extension**: `DMSRetrofitConfig` loads either strict schema-v1
   borrowed-channel metadata or strict schema-v2 external-sidecar metadata. The
   latter binds model/sidecar hashes, physical layer IDs, hidden input stage,
   tensor shapes, and training provenance before a plugin can resolve it.
4. **No scheduler subclass or glue branch**: the common scheduler consumes the
   DMS backend's claims, maintenance work, transactions, and resource deltas.

The exact LoC depends on allocator and kernel evidence; the architectural win is
not a small estimate but the absence of a second queue, admission algorithm,
continuous batch, output path, or cancellation lifecycle.

#### What's deferred beyond DMS

| Technique | Blocker |
|---|---|
| AQUA-KV cross-layer residual predictor | Needs per-layer scalar quant codec. Research, ~800 LoC if pursued |
| HIGGS 4-bit KV | ~50% BF16 speed in `kvcache-quantization-research/`; defer until kernel faster |
| H2O / SnapKV heavy-hitter | Research; same `KVLiveSpans` fits; ~300 LoC policy |
| StreamingLLM + attention sinks | Phase 3, ~200 LoC policy; no new kernels |
| TurboQuant 4-bit KV | Add a registered dense topology + TurboQuant codec/layout backend composition and kernel bundle if users need it; no scheduler branch |

## Project Structure

```
hipengine/
├── hipengine/
│   ├── __init__.py              # LLM, SamplingParams exports (no torch import)
│   ├── llm.py                   # Main API: LLM.generate()
│   ├── core/                    # Torch-free primitives
│   │   ├── __init__.py
│   │   ├── tensor.py            # hipengine.Tensor + dlpack import/export
│   │   ├── dtype.py             # DType enum (fp16, bf16, fp32, int8, int4_paro, ...)
│   │   ├── device.py            # HIP/CUDA enumeration, context management
│   │   ├── memory.py            # mmap + hipMemcpyAsync, pinned host mem
│   │   ├── stream.py            # hipStream wrapper via ctypes
│   │   ├── graph.py             # hipGraph capture + replay via ctypes
│   │   ├── blas.py              # hipblasLt / cublasLt bindings (ctypes)
│   │   └── build.py             # hipcc/nvcc subprocess JIT, .so hash cache
│   ├── loading/                 # Torch-free loaders (safetensors + HF glue)
│   │   ├── __init__.py
│   │   ├── safetensors_loader.py
│   │   ├── hf_config.py         # JSON + dataclass translation
│   │   ├── chat_template.py     # jinja2 rendering
│   │   └── tokenizer.py         # thin wrapper over `tokenizers` (Rust via pyo3)
│   ├── dispatch/
│   │   ├── __init__.py
│   │   ├── engine.py            # Forward loop, hipGraph capture+replay
│   │   ├── scheduler.py         # Chunked prefill + decode scheduling
│   │   ├── block_manager.py     # Paged backend compatibility adapter
│   │   └── fusion.py            # Op chain -> kernel plan (longest-match)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py              # ModelPlugin Protocol
│   │   ├── registry.py          # @register_model, HF arch string -> plugin
│   │   ├── qwen3.py             # Qwen3 dense 0.6B / 0.8B / 27B
│   │   ├── qwen3_5.py           # Qwen3.5 hybrid (full + linear_attn + gdn + MoE)
│   │   ├── gemma4.py            # Gemma 4 (sliding + global)
│   │   ├── llama.py             # Llama 3 family
│   │   ├── mistral.py
│   │   └── sansho.py            # Custom arch + DFlash speculative
│   ├── quant/
│   │   ├── __init__.py
│   │   ├── base.py              # QuantPlugin Protocol
│   │   ├── registry.py
│   │   ├── fp16.py / bf16.py
│   │   ├── w8a8.py              # Per-token dynamic int8
│   │   ├── w8a16.py             # Static weight int8
│   │   ├── w4_paro.py           # PARO pack8 + rotation
│   │   └── w4_gguf.py           # Q4_K_M, Q8_0 (future)
│   ├── layers/
│   │   ├── __init__.py
│   │   ├── base.py              # LayerPlugin Protocol
│   │   ├── full_attention.py    # SDPA prefill + paged decode (split-K, warp, int8)
│   │   ├── linear_attention.py  # conv prefill/decode, L2-norm
│   │   ├── gdn.py               # Gated Delta Net (prefill + decode)
│   │   ├── sliding_attention.py # Gemma 4
│   │   ├── moe.py               # Top-K routing + grouped dispatch + experts
│   │   ├── mlp_dense.py         # gate_up + down
│   │   ├── embed_head.py        # embedding + lm_head + sampler
│   │   └── fused_boundary.py    # rmsnorm+rotate, silu_mul_rotate, gate_combine
│   ├── kernels/
│   │   ├── __init__.py
│   │   ├── registry.py          # KernelKey + resolve() + self-register imports
│   │   ├── hip_gfx1100/         # W7900/RDNA3 (Phase 0 primary backend)
│   │   │   ├── common/          # helpers.cuh, extension.cpp aggregator
│   │   │   ├── attention/       # full_attn_decode, paged_attn_decode, paged_kv_write
│   │   │   ├── linear_attn/     # conv, gdn
│   │   │   ├── moe/             # router, group_scatter, w8a8_grouped, swiglu
│   │   │   ├── quant/           # w8a8_activation, w8a16_linear, w8a16_moe, paro_awq_*
│   │   │   ├── wmma/            # wmma_i8_gemm
│   │   │   ├── norm/            # rmsnorm
│   │   │   ├── rotary/          # rotary
│   │   │   ├── fused/           # rmsnorm+rotate, silu_mul_rotate, gate_combine_residual
│   │   │   └── smoke/           # smoke.hip
│   │   ├── hip_gfx1151/         # Strix Halo (future)
│   │   ├── cuda_sm86/           # NVIDIA (future)
│   │   └── cpu_reference/       # torch-free numpy baseline (correctness oracle)
│   ├── kvcache/
│   │   ├── __init__.py
│   │   ├── base.py              # KVCache, BlockRange
│   │   ├── policy.py            # Legacy KVPolicy adapter + backend contracts
│   │   ├── prompt_reuse.py      # When a prompt's state is stored, reused and dropped
│   │   ├── prompt_parts.py      # How each kind of state is kept
│   │   ├── prefix_store.py      # The index: names, budget, eviction
│   │   └── offload.py           # KVTC tiered offloading (device -> host -> disk)
│   ├── distributed/             # Multi-GPU (Phase 3+)
│   │   ├── __init__.py
│   │   ├── tp.py                # Tensor parallelism
│   │   ├── pp.py                # Pipeline parallelism
│   │   └── ep.py                # Expert parallelism
│   ├── speculative/
│   │   ├── __init__.py
│   │   ├── base.py              # DraftModel, DraftBatch, Verifier, AcceptResult
│   │   ├── medusa.py
│   │   ├── lookahead.py
│   │   ├── mtp.py               # Qwen3.5 MTP layers
│   │   ├── eagle3.py            # feature-conditioned draft model
│   │   └── dflash.py            # sansho / FastKMS draft acceptance
│   ├── server/                  # OpenAI-compatible API used by `hipengine serve`
│   │   ├── __init__.py
│   │   ├── api.py               # FastAPI app
│   │   ├── chat.py              # /v1/chat/completions
│   │   └── models.py            # /v1/models
│   └── benchmark/
│       ├── __init__.py
│       ├── suite.py             # Unified harness
│       ├── prefill.py
│       ├── decode.py
│       ├── memory.py
│       └── correctness.py       # KL, top-1, PPL fixtures + cpu_reference oracle
├── tests/
│   ├── test_tensor.py           # hipengine.Tensor round-trip + dlpack
│   ├── test_graph_capture.py    # hipGraph via ctypes
│   ├── test_attention_exactness.py
│   ├── test_moe_correctness.py
│   ├── test_quantization.py
│   ├── test_prefix_cache.py
│   └── test_unit_kernel_registry.py  # All (backend, layer, quant) keys resolve
├── scripts/
│   ├── install_rocm.sh
│   ├── audit_kernels.sh         # rocprofv3 wrapper
│   └── smoke.py
├── docs/
│   ├── PLAN.md                  # This file
│   ├── OPTIMIZE.md              # Current Qwen3.5/PARO perf grind plan
│   ├── BENCHMARK.md             # Evidence policy and benchmark procedures
│   ├── KERNELS.md               # Kernel catalog and port playbook
│   ├── PREFILL.md               # Native bulk prefill plan/evidence
│   ├── LAGUNA-prefill.md        # Active Laguna arithmetic/MMQ prefill attack plan
│   ├── LAGUNA-decode.md         # Active Laguna short/long decode attack plan
│   ├── SAMPLING.md              # Normal sampling parameter support plan
│   ├── ROOFLINE.md
│   ├── LESSONS-LEARNED.md
│   └── API.md
├── benchmarks/
│   └── vllm_bench_adapter.py
├── pyproject.toml               # Deps: safetensors, tokenizers, jinja2, numpy, FastAPI/Uvicorn
│                                # Extras: [torch]=torch (dlpack bridge)
└── README.md
```

## Development Roadmap (LoC Estimates)

### Measured server-test boundary

The server integration tests use behavior-owned `test_integration_server_*`
modules and test-free shared helpers under `tests/support/`. This measurement
is separate from the historical product-code estimates below; test code and
embedded native source are not interchangeable budget categories.

| Area | Physical lines | Test functions | Collected cases |
| --- | ---: | ---: | ---: |
| Behavior-owned modules | 26,065 | 523 | 698 |
| Shared Python support | 1,623 | 0 | 0 |
| Boundary contract | 135 | 5 | 20 |

The target is one owner per behavior, no tests in support modules, no
cross-test imports in the split modules, and no duplicate
collection. There is no arbitrary per-file line ceiling. The pre-split module
had 25,807 physical lines and the same 523 functions / 698 cases; repeated
import headers mean this ownership split does not reduce total lines.

Reproduce the physical-line and function counts from the declared module set:

```bash
python3 - <<'PY'
import ast
from pathlib import Path
contract = Path('tests/test_integration_server_split_contract.py')
tree = ast.parse(contract.read_text())
names = next(ast.literal_eval(node.value) for node in tree.body
             if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'SPLIT_MODULES'
                     for t in node.targets))
groups = {
    'behavior': [Path('tests') / name for name in names],
    'support': sorted(Path('tests/support').glob('*.py')),
    'contract': [contract],
}
for label, paths in groups.items():
    texts = [path.read_text() for path in paths]
    functions = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and n.name.startswith('test_')
                    for text in texts for n in ast.walk(ast.parse(text)))
    print(label, sum(len(text.splitlines()) for text in texts), functions)
PY
```

The boundary contract checks collection uniqueness and non-empty modules;
`tests/support/server_api_split_identities.json` records the parameter-preserving
migration comparison, not a discovery filter.

### Product roadmap estimates

The [historical experiment log](campaigns/PLAN-OPTIMIZATION-HISTORY.md) records
prior results, not restrictions on future work. Packed-dot, layout, repair and
attention routes remain four-axis plugins with strict fallbacks.

| Phase | Scope | New LoC | Adapted LoC | Total |
|-------|-------|---------|-------------|-------|
| **0. Foundation** | Core host (scheduler, block manager, engine loop, model registry, fusion planner) | ~700 | ~0 | **~700** |
| | Torch-free core primitives (`hipengine.core.*`: Tensor, device, memory, graph, blas, build, stream) | ~1,900 | ~0 | **~1,900** |
| | Torch-free loading (safetensors + HF config + chat template + tokenizer glue) | ~900 | ~0 | **~900** |
| | `KVLiveSpans` + `KVStorageView` + `KVCacheBackend` claim/pool contract + per-head-variable-span attention kernel ABI | ~400 | ~0 | **~400** |
| | Port + split nano-vllm-amd HIP kernels into `hipengine/kernels/hip_gfx1100/<family>/` | ~300 (split scaffolding) | **~17,590** (HIP) + **~1,040** (retyped bindings) | **~18,930** |
| | Retype kernel launch wrappers from `torch::Tensor` to raw-pointer signatures | ~200 | ~1,040 | **~1,240** |
| | Port Python dispatch wrappers from `nano-vllm-amd/nanovllm/native/qwen35/` (retyped to `hipengine.Tensor`) | ~500 | **~10,900** | **~11,400** |
| | Own FA2 prefill HIP kernel (replaces `F.scaled_dot_product_attention`) | **~1,500** (HIP) | ~0 | **~1,500** |
| | CPU-reference backend (numpy implementations of all `layer` keys for correctness oracle) | ~800 | ~0 | **~800** |
| | Smoke: Qwen3-0.6B + Qwen3.5 0.8B dense generate text end-to-end | ~20 | ~0 | **~20** |
| **1. Server + Benchmark** | FastAPI server (`hipengine serve`, installed by default) | ~150 | ~200 | **~350** |
| | Benchmark harness (prefill/decode/memory) | ~150 | ~0 | **~150** |
| | Correctness fixtures (KL, top-1, PPL) driven by `cpu_reference` oracle | ~200 | ~0 | **~200** |
| | Qwen3.5 27B dense target benchmark vs `llama.cpp` ROCm baseline | ~50 | ~0 | **~50** |
| **2. Quantization + MoE** | W8A16 native dispatch via `W8A16Quant` plugin | ~150 | ~200 | **~350** |
| | W8A8 dynamic quant via `W8A8Quant` plugin | ~100 | ~100 | **~200** |
| | PARO W4 plugin (collapse `paroquant.py` into `W4ParoQuant`) | ~200 | ~500 | **~700** |
| | GPTQ / GPTAQ / AWQ plugins (all reuse `gemm_dequant` kernel family; new weight-preprocess glue) | ~600 | ~0 | **~600** |
| | Qwen3.5 MoE hybrid model plugin (`full_attention` + `linear_attention` + `gdn` + `moe_top2`) | ~400 | ~100 | **~500** |
| | Qwen3.6 35B-A3B perf target | ~50 | ~0 | **~50** |
| **3. Advanced KV + Prefix + TP + more models** | RadixCache implementation | ~200 | ~0 | **~200** |
| | Sliding-window + attention-sink topology (StreamingLLM) | ~200 | ~0 | **~200** |
| | Paged FP8 codec/backend composition (software FP8 where qualified) | ~250 | ~0 | **~250** |
| | Basic multi-GPU TP (rccl all-reduce via ctypes) | ~150 | ~0 | **~150** |
| | Gemma 4 model plugin + sliding_attention kernels | ~500 | ~0 | **~500** |
| | Llama 3 model plugin | ~200 | ~0 | **~200** |
| | sansho custom arch plugin | ~300 | ~0 | **~300** |
| **4. SpecDec + DMS** | `DraftModel` interface | ~50 | ~0 | **~50** |
| | Medusa / Lookahead / MTP / DFlash paths | ~200 each | ~0 | **~800** |
| | Scheduler speculation awareness | ~100 | ~0 | **~100** |
| | DMS topology/backend component + model-plugin DMS config loader (eviction head weights) | ~500 | ~0 | **~500** |
| | DMS HIP kernels: `dms_rope_store_compact_decode`, `compact_decode_grouped_splitk`, `streaming_pack_scatter` | ~1,500 (HIP) | ~0 | **~1,500** |
| **5. Advanced Features** | C++ engine-step extension (lever #2) if profiling demands | ~1,500 | ~0 | **~1,500** |
| | CUDA backend (`hipengine/kernels/cuda_sm86/`) — reuse kernel tree shape | ~500 scaffolding | **~18,630** (retyped + recompiled per-kernel porting) | **~19,130** |
| | EXL3 / QTIP codebook kernel family (new `codebook_lut` tree, ~14 kernels) | ~300 | ~8,000 (port from ExLlamaV3) | **~8,300** |
| | FastKron `kronecker` kernel family (compute pattern rewrite) | ~1,500 | ~0 | **~1,500** |
| | FP8 weight quant (only on `hip_gfx1200`+ / `cuda_sm90`+; skipped on gfx1100) | ~400 | ~0 | **~400** |
| | H2O / SnapKV topology plugins | ~600 | ~0 | **~600** |
| | AQUA-KV cross-layer predictor (requires per-layer scalar-quant codec) | ~800 | ~0 | **~800** |
| | Tiered offloading (host pinning, disk spill) | ~400 | ~0 | **~400** |
| | Session save/restore (ds4-style) | ~150 | ~0 | **~150** |
| | Expert CPU offload (ktransformers-style) | ~300 | ~0 | **~300** |
| | GGUF Q4_K_M loader | ~500 | ~0 | **~500** |
| | Pipeline Parallelism | ~200 | ~0 | **~200** |
| | Expert Parallelism | ~250 | ~0 | **~250** |

**Cumulative totals:**
- Phase 0 (MVP): ~36,790 lines (~700 host + ~1,900 core + ~900 loading + ~400 KV backend ABI + ~18,930 HIP+bindings + ~1,240 retype + ~11,400 dispatch + ~1,500 FA2 + ~800 cpu_reference + ~20 smoke)
- Phase 1 (server+bench): +750 lines → **~37,540**
- Phase 2 (quant+MoE): +2,400 lines → **~39,940** (adds GPTQ/GPTAQ/AWQ line)
- Phase 3 (KV+prefix+TP+models): +1,950 lines → **~41,890** (adds StreamingLLM, paged_fp8)
- Phase 4 (specdec+DMS): +2,950 lines → **~44,840** (adds DMS topology/backend + kernels)
- Phase 5 (advanced, incl. CUDA backend + codebook + FastKron + H2O/AQUA): +34,130 lines → **~78,970**

> **Note:** LoC is an imperfect proxy for effort. ~17,590 HIP lines + ~1,040 retyped bindings are **copied and repartitioned kernels** (known working; split + retype are mechanical and verified by trace and correctness tests). ~10,900 Python dispatch lines are **adapted** — real porting work because they encode kernel-selection policy and weight layout. The torch-free core (~1,900) and loading (~900) and CPU reference (~800) are **new engineering** but ~80% straightforward and testable against the existing torch-based workspace as oracle. The FA2 prefill kernel (~1,500 HIP) and the DMS compact-decode kernels (~1,500 HIP) are the two hardest new HIP pieces. Phase-5 CUDA backend is the largest single deferred item because each of the 120 kernels needs a CUDA variant (though most are straightforward: wavefront=32, `cub::WarpReduce` instead of AMD shuffle, `wmma` instead of ROCm WMMA). The Phase-4 DMS estimate remains provisional; its architectural advantage is that Phase-0/C2 `KVLiveSpans`, backend pool plans, and atomic resource claims are designed before the topology, so it does not require a second continuous-batching implementation.

## Comparison to Existing Engines

| Feature | vLLM | ExLlamaV3 | llama.cpp | atlas | FastDMS | hipEngine |
|---------|------|-----------|-----------|-------|---------|-----------|
| AMD ROCm support | Partial (no FA) | Missing | Good (HIP/Vulkan) | No | No (CUDA) | **First-class** |
| Custom gfx1100 kernels | No | No | Some | No | No | **Extensive (120 kernels)** |
| W4 quant families | No | EXL3 (codebook) | Q4_K_M (dequant) | NVFP4 | — | **PARO pack8 day-1; GPTQ/AWQ/GPTAQ share same family Phase 2; EXL3/QTIP+YAQA/FastKron Phase 5** |
| FP8 weight | Yes (sm90+) | No | No | Yes (sm90+) | Yes | **Phase 5, backend-gated (not on gfx1100)** |
| FP8 KV | Yes | No | No | — | Yes | **Phase 3 (software, all backends)** |
| MoE native kernels | No | No | No | Some | Dense-focused | **W8A16 fused** |
| Prefix caching | Prefix | No | No | Yes | Disabled in DMS mode | **On by default, also with DMS** |
| OpenAI API | Yes | Via TabbyAPI | No | Yes | Yes | **Built-in (optional)** |
| Library API | No | No | Bindings | No | Yes | **Primary** |
| Benchmark harness | Internal | No | llama-bench | — | Yes | **Built-in, comparable** |
| Speculative decode | Medusa | No | No | Yes | No | **Phase 4 (Medusa, Lookahead, MTP, EAGLE3, DFlash)** |
| KV compression: DMS | Major surgery (per FastDMS README) | No | No | No | Yes (reference impl) | **Phase 4 via DMS topology/backend composition; `KVLiveSpans` and generic claims designed first** |
| KV compression: H2O / SnapKV / sliding | Sliding (via model) | No | No | — | — | **Phase 3 sliding, Phase 5 H2O/SnapKV** |
| KV backend composition | bf16, fp8, TurboQuant-4bit | bf16 | Various | — | bf16, fp8, int4-shadow | **Retention topology + hot codec/layout + cold tier resolve to one backend; no concurrency fork** |
| Torch-free runtime | No | No | Yes | Yes | No | **Yes** (`~100 MiB` vs `~2 GiB`) |
| Multi-backend kernel tree | CUDA-only | CUDA-only | All (per-backend dirs) | CUDA-only | CUDA-only | **HIP + CUDA + CPU reference** |
| Single-binary shipping | No | No | Yes | Yes | No | Via C++ engine-core extract (Phase 3+, optional) |
| Python API | Yes | Yes | Bindings | No | Yes | **Yes, no torch dep** |

## Key Technical Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Host from scratch | ~700 lines new | Fits kernel dispatch model; nano-vllm/mini-sglang carry wrong assumptions |
| Runtime language | Python, torch-free | Keeps HF ecosystem + pip/uv install + notebook workflow; drops 1.7 GiB torch dep |
| Tensor type | `hipengine.Tensor` (thin wrapper over HIP/CUDA ptr + dlpack) | Controls backend dispatch at the type level; torch tensors flow in/out via `[torch]` extra |
| Kernels copied + split | `nano-vllm-amd/csrc/amd/` + `paroquant_kernels.py` embedded HIP | ~17,590 lines HIP + ~1,040 lines retyped bindings, 120 `__global__` kernels across 14 files under `hipengine/kernels/hip_gfx1100/` |
| Kernel launch signatures | Raw pointer + shape/stride/dtype (not `torch::Tensor`) | Kernel bodies already torch-free; wrappers retype in one scripted pass |
| Python dispatch adapted | `nano-vllm-amd/nanovllm/native/qwen35/` | ~10,900 lines of weight-layout / kernel-selection wrappers, retyped to `hipengine.Tensor` |
| Dispatch axes | Backend × Model × Quant × Layer | Orthogonal plugin registries, no hardcoded branches |
| Prefill attention | **Own HIP FA2 prefill kernel** (~1,500 lines) | Replaces `F.scaled_dot_product_attention`; needed anyway for long-context prefill on gfx1100 |
| Graph capture | `hipGraph` via ctypes on `libamdhip64.so` | Phase-0 dispatch lever; zero Python overhead at replay; ROCm-native (no torch) |
| Build | `hipcc` / `nvcc` via `subprocess.run` + `ctypes.CDLL` + hash cache | Drop `torch.utils.cpp_extension`; 3 profiles (decode `-mcumode`, prefill WGP, baseline) |
| Correctness oracle | `hipengine/kernels/cpu_reference/` torch-free numpy | Every `layer` key has a CPU implementation; operator gate by precision class |
| Quantization | Plugin registry with six orthogonal axes (weight storage / activation preprocess / compute dtype / scale granularity / calibration artifact / kernel family) | Lets GPTQ, GPTAQ, AWQ, PARO-W4, W8A16 all share the `gemm_dequant` kernel family. EXL3/QTIP adds `codebook_lut` family (Phase 5). FastKron adds `kronecker` family (research). FP8 weight is backend-gated (not gfx1100). |
| KV cache | `KVCacheBackend` with `KVLiveSpans` + registered `KVStorageView` as the kernel ABI and atomic `ResourceClaimSet`/delta accounting as the scheduler boundary | Makes retention topology, hot codec/layout, and cold tiering replaceable without request-lifecycle forks. Avoids both vLLM-DMS surgery and the current separate-INT8-concurrency trap. Prompt reuse has its own [parts](campaigns/refactor/PREFIX-OWNERSHIP.md) for each kind of state. |
| DMS support | Phase 4 topology/backend composition + compact HIP kernel families + loader | `KVLiveSpans`, global backend pool sets, and generic resource claims are designed before DMS so BF16/FP8/INT8 payload changes do not rewrite concurrency |
| Server | FastAPI installed by default, launched via `hipengine serve` | Most users want the OpenAI-compatible API; server deps remain outside the torch-free inference hot path |
| Wavefront | Wave32 default for gfx1100 HIP device code | `-mcumode` is orthogonal to wavefront size; wave64 is only an isolated experiment with explicit flags/probes/gates |
| Native binary path | Phase 3+ (conditional on profiling) | Extract C++ engine-step extension once dispatch layer is stable; keeps Shape A as Phase 0 |

## RDNA3 Wavefront and Scheduling Caveat

For `hip_gfx1100` / W7900, hipEngine treats HIP device code as **wave32 by default**.
RDNA3 wave64 is architecturally real and LLVM can emit it with `-mwavefrontsize64`, but
it is not a practical project default for the nano-vllm-amd kernel lineage.
`-mcumode` and wavefront size are orthogonal: the decode profile keeps `-mcumode` for
CU scheduling, while still assuming wave32 collectives unless an isolated experiment
explicitly opts into wave64.

Default optimization focus:

1. **Wave32 + enough ILP** — use multiple independent accumulators, unrolled loops, and
   avoid long dependent FMA/VALU chains where possible.
2. **Expose RDNA3 dual-issue / VOPD opportunities** — keep independent VALU ops near each
   other, avoid unnecessary barriers/shared-memory traffic, and watch VGPR/scratch/LDS so
   occupancy does not collapse.
3. **Use wave32-compatible collectives** — `__shfl_down` within 32 lanes, then LDS/shared
   memory exchange for cross-wave/block reductions. Never assume `64 threads == one wave`.
4. **Verify hot kernels with measurements** — use `rocprofv3` time share first, check
   VGPR/scratch/LDS, and inspect generated ISA only for kernels hot enough to justify it.

Wave64 remains available only for isolated experiments with their own build flags,
`warpSize`/shuffle probes, correctness gates, ISA checks, and end-to-end benchmarks. Treat
wave64 as architecturally possible on gfx1100, not as a retained default. This also applies
to gfx1151 / Strix Halo targets: the dual-issue rules remain RDNA3-family, but lower CU
count and cache/LDS differences make wave32 + explicit ILP/VOPD exposure the safer default
for AWQ GEMV and grouped-GEMM hot paths.

## Deferred Engineering Backlog

These items moved here from the refactor ledger on 2026-11-07. They are future
optimization or feature work, not cleanup debt: none has a live defect or a
candidate path waiting for a keep/kill decision. Each one names the owning module.
Git history of `docs/REFACTOR.md` keeps the full original entries and their
completion criteria.

### Optimization follow-ups

Profile first (see `docs/OPTIMIZATION.md`). Each needs its own measured win and
the applicable numerical gate before any default changes.

| Item | Owner | Idea |
|---|---|---|
| GDN register-state decode | `hipengine/runtime/qwen4_exp_runner.py` | Optimize Qwen4Exp decode around the register-state GDN prefill owner, without reopening the prefill-first decision or per-column/every8 barriers. |
| Sparse repair launch grid | `hipengine/runtime/qwen4_exp_runner.py` | The iu8 risk-repair wrapper launches a fixed 1024-block grid; profile actual repair calls with `scripts/qwen4exp_repair_grid_probe.py` before proposing a queue-sized launch policy. The risk multiplier stays owner-bound. |
| VibeVoice exact dual GEMV schedule | `scripts/vibevoice_tts_session_bench.py` | A workgroup schedule or output partition that preserves the per-output reduction tree; the earlier thread-count and shared-memory staging attempts are rejected. |
| Q5 decode-dual re-screen | `hipengine/runtime/gguf_linear.py` | Re-screen a Q5-specific dual against the current two-single-kernel + SiLU decode chain on gfx1151, leaving the working prefill route unchanged. |
| Gemma 4 decode-graph crossover | `hipengine/runtime/gemma4_decode_graph.py` | Reduce capture/replay overhead or remeasure the graph crossover per physical host before changing `_CAPTURE_MAX_KEYS`; keep fallback telemetry until no caller needs it. |
| Device grammar selection | `hipengine/generation/grammar.py` | Optionally replace host grammar mask application/selection with a registered device implementation that preserves request-local matcher state, speculative commit/rollback and streaming. |
| Per-primitive AR width planner (D2) | `hipengine/generation/qwen35_gguf.py` | Consolidate capability maps, sidecar cases and manual ladders through cold registry resolution without flattening per-primitive row limits; optional D2 cost-artifact promotion needs server goodput/TTFT/ITL evidence. |
| Batched Qwen4Exp import copy | `hipengine/generation/qwen4_exp_ar_batch.py` | `import_prefilled` executes its explicit block-table copy plans as host-issued device-to-device copies; profile the import boundary before replacing them with one batched device operation. |
| Dense gfx1151 prefill scratch aliasing | `hipengine/kernels/hip_gfx1100/__init__.py` | Dense gfx1151 has no `GGUF_DENSE_PREFILL_SCRATCH_LIVENESS_POLICIES` entry, so activation and weight tiles are allocated separately; earlier owner-slot and single-arena aliases changed final logits (`worklog/entries/20260816T152449.196381Z-lhl-qwen38-gfx1151-memory-parity-d82d61.md`). Isolate those failures and derive a lifetime plan before aliasing stage-disjoint planes. |

### Feature and architecture work

| Item | Owner | Scope |
|---|---|---|
| DMS interior-expiry layout | `hipengine/kvcache/dms.py` | A prefix-advance fast path with interior compaction, or a split history/window layout, without discarding non-evictable history; covers wrap/rebase and speculative rollback. |
| General compact-DMS undo | `hipengine/runtime/qwen35_gguf_mtp.py` | General eviction/compaction still copies owned extents to host; replace it with a bounded reversible mutation log or a resource-claimed device journal. |
| DMS device ranking | `hipengine/runtime/qwen35_gguf_runner.py` | Deterministic device ranking plus live-count/position/eviction finalization with one owner, behind CPU-oracle mask tests (ties, non-finite, window edges). |
| QSA gather storage | `hipengine/runtime/qwen4_exp_runner.py` | Keep the shared full-context gather or spend per-layer storage to cache F16 K/V across chunks, with admission accounting. |
| Optional-resource admission and sparse device positions | `hipengine/loading/qwen4_exp_context.py` | Compose MMQ sidecar, graph and verification allocations into context admission without double counting; implement native sparse QSA selection beyond the dense-equivalent position limit. |
| Vision capacity and typed media ownership | `hipengine/runtime/qwen4_exp_vision.py` | Larger grids with explicit memory admission; replace the dedicated multimodal chat branch once the normal request owner carries typed media, cancellation and streaming. |
| VibeVoice cross-branch batching | `hipengine/runtime/vibevoice_tts_session.py` | Shared immutable weights plus a per-row KV/negative-position transaction contract before batching conditional and negative branches. |
| Overlapping chunked prompt activation | `hipengine/generation/engine_loop.py` | Co-activate chunked prefill rows while keeping provider-slot ownership and failure isolation; compare tokens and acceptance against single-request runs. |
| Captured-accept logprobs | `hipengine/generation/qwen35_gguf_mtp2.py` | Emit processed logprobs and top-logprobs for every published speculative token from the captured-graph accept path. |
| Device forced-token inputs | `hipengine/generation/qwen35_gguf_mtp2.py` | Carry per-row forced-token overrides and a committed-only queue position into device sampling and accept. |
| Packed-PARO transaction slabs | `hipengine/generation/qwen35_paro_mtp2.py` | Decide whether target result, acceptance, selected-commit and provider-update metadata plus mutable backups share stable claim-backed slabs under the one existing journal; multi-request PARO MTP needs physical proposal/target ownership, not a broader singleton admission. |
| Native MTP embedding/sidecar adapters | `hipengine/runtime/gguf_native_spec_cycle.py` | Represent additional embedding-staging or expert-sidecar routes in the shared native call plan (shape, dtype, operands, lifetime, capture), then remove only that route's refusal; the device-resident embedding fallback stays. |
| VibeVoice prefill orchestration and Q5_K | `hipengine/kernels/hip_gfx1100/vibevoice/q4.py` | Unify `q4_prefill` and `_prefill_batched` through explicit GEMM/staging/scratch dependencies; implement Q5_K batched prefill (currently a named rejection); move `prefill_variant`/`frontend_variant` selection into profile construction; replace encoder host snapshots with device-tail storage. |
| Qwen4Exp prefill staging workspaces | `hipengine/generation/qwen4_exp_gguf.py` | Decide whether prefill and remaining c1/MTP consumers can use smaller dedicated workspaces or shared state storage beside the implemented AR batch, after inventorying reserve/import/demotion/reclaim consumers. |

## Open Research Questions

These are deliberately deferred. Each has a `rocprofv3` or benchmarking prerequisite before committing to an answer.

| Question | Blocker / Prerequisite | Decision deadline |
|---|---|---|
| Should the engine step move to C++ (pybind11) for lever #2 from the dispatch strategy? | Measured dispatch cost after hipGraph capture on Qwen3.6-35B-A3B and a prototype's net end-to-end benefit | End of Phase 2 |
| Ship a standalone `hipengine-cli` binary via the same C++ core? | Lever #2 decision first; then evaluate cold-start + deploy story | Phase 4 |
| Do we maintain a Triton fallback for portability to backends we haven't HIP-ported yet? | Usage evidence from users on non-gfx1100 hardware | Phase 3 |
| `tilelang` for fused prefill attention or for the DMS compact-decode kernels? | Write our FA2 prefill kernel and one DMS kernel as HIP first; compare a tilelang prototype | Phase 4 |
| Share the CPU reference backend with test-time inference (true offline mode)? | Measure cpu_reference perf on Qwen3-0.6B; if within 10× of GPU decode, worth it for CI | Phase 1 |
| EXL3 / QTIP codebook kernel port priority | Matched quality and speed against our GGUF formats, per [TRELLIS.md](reference/TRELLIS.md); HIP sources now exist, so the PTX port cost no longer applies | Phase 5 |
| FastKron for any target layer? | Needs a model / layer where Kronecker decomposition beats W8A16 by enough to justify a new kernel family | Research |
| YAQA refinement on top of QTIP — does it change the codebook kernel shape? | Write QTIP base first; if YAQA only changes calibration, it's free | Phase 5+ |
| AQUA-KV + HIGGS 4-bit KV stack (the 25.6× sansho finding)? | HIGGS is ~50% BF16 speed in `kvcache-quantization-research/`; defer until kernel faster | Research |
| Keep the aspirational GGUF loader, or punt to a llama.cpp FFI shim? | Measure loader complexity for Q4_K_M + Q8_0 | Phase 5 |
| Structural/thinking tokens (ds4-style thinking modes) as first-class sampling options? | User demand; see `docs/STRUCTURED-COT.md` from nano-vllm research | Phase 4 |
| Session save/restore: filesystem layout + compression policy | Decide after Campaign L | Phase 5 |
| NVFP4 / MXFP8 support (atlas-style NVIDIA-only formats) | Only on CUDA backend; not a blocker for gfx1100 | Phase 5+ |
| Multi-tenant server with fair-share scheduling | Only if someone runs hipEngine in production | Research |
| DMS scheduler interaction with prefix overlays | FastDMS disables prefix caching entirely; can we do per-sequence eviction overlays on shared prefix blocks? | Phase 4+ |

## Evidence Policy

Native C1 context support is distinct from public serving admission. On
gfx1100, dense H5120 Q4_K_M with BF16 KV and FP32 recurrent state uses actual
cache capacity rather than the historical 95-position workaround. Native
verification preserves initial Conv/GDN snapshots on scalarized long-context
rows; graph admission checks actual capacity and topology, independently of
bulk-prefill metadata thresholds. Exact target checks cover 4K, 8K and 16K on
RX 7900 XTX. These measured points are regression coverage, not numeric
ceilings; unrelated model/quant/state dispatch and serving keys are unchanged.

For exploratory reports and commits give command, host and model. For published
numbers follow [BENCHMARK.md](BENCHMARK.md). The detailed provenance collector
covers:
- **Model**: exact checkpoint name, immutable revision, and content fingerprint
- **Quantization**: FP16, W8A16, W4, etc.
- **Workload**: prompt/generation length, client concurrency, choices, queue
  grouping, actual backend widths, and verifier rows
- **Hardware**: physical host identity, selected GPU, configured/resolved backend, target arch, ROCm and compiler versions; same-arch results from different hosts are independent and never form an old→new comparison without a declared same-host A/B
- **Source**: hipEngine commit plus separate staged, unstaged, and untracked state
- **Command**: exact benchmark invocation
- **Result**: tok/s prefill, tok/s decode, peak GiB
- **Correctness**: output sanity (finite logits, greedy output reproduced across repeats) and the quality gate in [`EXECUTION-PROFILES.md`](EXECUTION-PROFILES.md) §4 for a changed default

This policy is inherited from the `LESSONS-LEARNED.md` discipline: fast rows are invalid until output sanity proves they are real.

Server, retained PARO, GGUF, and microbenchmark harnesses share the stdlib-only,
torch-free `hipengine_artifact_provenance` v2 collector (with backward-readable
v1) and the formal
`benchmarks/schemas/artifact-provenance.schema.json` contract. It resolves
`backend="auto"` to a concrete backend/target/device, fingerprints model
content, records physical `host_name`, and preserves staged, unstaged, and
untracked dirtiness separately.
Legacy artifact-specific provenance fields remain readable but are not a
substitute for this canonical block on new retained rows.

Non-streaming server evidence also uses `hipengine.generation_shape` v1. It
records the route cap explicitly as a queued-request limit, then records queue
request/prompt grouping, actual backend calls/widths, and speculative target
verifier rows independently. Benchmark consumers validate complete queue groups
and deduplicate the repeated shape by ID, preventing client c8 from being
reported as a width-8 backend or verifier result when the route actually ran
two c4 groups.

Direct and OpenAI completion benchmarks share exact token-ID prompt values at
the `GenerationRequest` boundary. Raw rows bypass model tokenizers in both PARO
and GGUF; server admission/usage uses their supplied lengths and returns
`hipengine.prompt_token_accounting` hashes/counts. The
`hipengine_exact_token_oracle` v1 artifact binds the committed fixture plus all
generated IDs, so HTTP evidence cannot be compared with direct evidence until
the 512/128 parity gate passes.

## License

AGPL-3.0-or-later. hipEngine is intended as copyleft software for local/home users, including the optional hosted/server paths; model weights, checkpoints, and external datasets remain under their own licenses.

## Acknowledgements

hipEngine is built on the research lineage of:
- **nano-vllm** (GeeeekExplorer) — clean engine architecture
- **mini-sglang** — production server and model definitions
- **nano-vllm-amd research** — 100+ iterations of gfx1100 kernel tuning
- **llama.cpp** (ggerganov) — Vulkan/HIP reference paths and quantization thinking
- **PARO** — W4 quantization format and pack8 layout

The engine is not a fork of any single project. It is a new integration that treats AMD RDNA3 as a first-class optimization target from day one.
