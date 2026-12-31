"""gfx1100 / RDNA3 backend capabilities."""

from hipengine.kernels.policy import (
    QWEN35_DENSE_H5120_GEOMETRY,
    QWEN35_MOE_H2048_E256_GEOMETRY,
)

# Muse Glimmer decode grouped-GEMV wave counts per launch group, swept on the
# W7900. Each choice keeps decode logits bit-identical; waves only change how
# output tiles share a block.
MUSE_GLIMMER_DECODE_GEMV_WAVES = {
    "attn_group": 2,
    "attn_output": 8,
    "ffn_group": 2,
    "ffn_down": 8,
}

# Clean W7900 context/category gates retain the exact token4 score-parallel SWA
# decode default. The wider token8 screen failed the every-category h16 gate and
# was removed; other backends retain the separately registered baseline.
LAGUNA_SWA_DECODE_VARIANT = "swa_context_token4_exact_spans"
# WPF-3's exact adjacent-row SWA policy keeps wave32 below the measured
# crossover and selects qrow4 only for complete M128 tiles at position 256+.
# Complete M512 state is KL0 and both 512/1K same-weight gates are positive;
# explicit local128/wave32/qrow2/qrow4 variants remain registered rollbacks.
LAGUNA_SWA_PREFILL_VARIANT = "swa_context_rows_qrow4_m128_c256_exact_spans"
# WPF-H5M promotes exact source-qualified qrow4 loads after KL0 complete state,
# all 72 integrated role calls, and positive clean 512/1K/4K timing. Every
# explicit route plus shape, registration, and backend misses retain WPF-3.
LAGUNA_SWA_PREFILL_ROLE_VARIANTS = {
    "qrow4_m128_c256_exact": (
        "swa_context_rows_qrow4_sourcequal_exact_spans"
    ),
}
# WPF-H6N keeps exact fixed-512 global dense-initial source ownership. WPF-H6W
# promotes only late-start SWA global-score replay after complete state/topology
# and positive fixed/512/1K/4K gates. The promoted source map below selects the
# bounded late-start global score/weight replay. H6A remains explicit complete
# rollback; starts0/128 and shape/metadata/registration/backend misses fail
# closed to it.
LAGUNA_PREFILL_DENSE_INITIAL_PREAPPEND_H6A_ROLE_VARIANTS = {
    "global_m128_c4096_first_fill_exact": (
        "global_context_rows_dense_initial_fixed512_cached_exact_spans"
    ),
    "swa_qrow4_m128_c512_no_wrap_exact": (
        "swa_context_rows_qrow4_dense_initial_cached_exact_spans"
    ),
}
LAGUNA_PREFILL_DENSE_INITIAL_PREAPPEND_H6W_ROLE_VARIANTS = {
    "global_m128_c4096_first_fill_exact": (
        "global_context_rows_dense_initial_fixed512_cached_exact_spans"
    ),
    "swa_qrow4_m128_c512_no_wrap_exact": (
        "swa_context_rows_qrow4_dense_initial_global_score_replay_exact_spans"
    ),
}
LAGUNA_PREFILL_DENSE_INITIAL_PREAPPEND_ROLE_VARIANTS = {
    "global_m128_c4096_first_fill_exact": (
        "global_context_rows_qrow4_dense_initial_global_score_weight_replay_"
        "exact_spans"
    ),
    "swa_qrow4_m128_c512_no_wrap_exact": (
        "swa_context_rows_qrow4_dense_initial_global_score_replay_exact_spans"
    ),
}
# WPF-H5R promotes exact cached-only SWA attention after KL0 complete state,
# all 144 physical append-before-attention calls, and positive default-off clean
# 512/1K/4K timing. The package-only role map restricts schedule reordering to
# complete no-wrap M128 starts; global, partial, wrapped, explicit, missing, and
# unsupported routes retain attend-before-append fallbacks.
LAGUNA_PREFILL_PREAPPEND_ROLE_VARIANTS = {
    "swa_qrow4_m128_c512_no_wrap_exact": (
        "swa_context_rows_qrow4_cached_exact_spans"
    ),
}
LAGUNA_PREFILL_KV_PREAPPEND = True
# Clean W7900 D12 leaf/profile/category evidence admits the exact local32
# two-output Q5 schedules for c=1 attention output and query/gate projection.
# Other backends retain the separately registered pack8 fallbacks.
LAGUNA_Q5_WAVE32X2_OUTPUT = True
LAGUNA_Q5_WAVE32X2_QUERY_GATE = True
# Exact wave-uniform Q5 metadata loads pass first/last actual layers, full state,
# both clean context orders, and both complete 18-prompt category orders.
# Explicit role-scoped disables retain the registered coefficient-publication path.
LAGUNA_Q5_FIXED_METADATA = True
# The exact local32 BF16 pair for shared-Q5 gate/up passes first/last actual
# weights, full state, both clean context orders, and both complete category
# orders. Explicit disable restores the registered local128 pack8 pair.
LAGUNA_Q5_SHARED_FIXED_METADATA = True
# WPF-H8A builds exact F32 tile-K-col planes once for the complete global
# attn_q/attn_output class. Complete-plane/state/topology plus fixed, clean-
# length, and committed-production gates admit source ownership; explicit
# disable retains transient H7G.
LAGUNA_Q5_F32_RESIDENT_GLOBAL_CACHE = True
# WPF-H8B reuses an exact H5Y/H6U activation pack only within one explicit
# immutable projection group. Complete state/topology, fixed/length, and clean
# committed-production gates admit source ownership; explicit disable retains H8A.
LAGUNA_ACTIVATION_PACK_REUSE = True
# Exact mixed Q5/Q6 and corrected Q6/Q8 projection quads pass actual layers,
# full state, both clean context orders, and both complete category orders.
# Explicit disable retains the registered Q5/Q6 pair and Q8 singleton chain.
LAGUNA_MIXED_ATTENTION_PROJECTIONS = True
# Cooperative Q6 metadata publication inside the retained mixed quad is exact,
# improves all clean contexts, and passes both complete category process orders.
# Explicit disable restores the generic-Q6 mixed projection variant.
LAGUNA_MIXED_Q6_FIXED_METADATA = True
# Exact all-local32 Q5/Q6 ownership passes production bits, full state, both
# clean context orders, and both complete category orders. Explicit disable
# restores the retained local128 fixed-Q6 mixed projection; layer 47 stays there.
LAGUNA_MIXED_LOCAL32_FIXED_METADATA = True
# The exact Q4_K c=1 BF16-to-F32 LM-head sibling passes production bits,
# full state, cached one-call tracing, both clean context orders, and both
# complete category process orders. Explicit False restores registered local128.
LAGUNA_Q4_LM_HEAD_LOCAL32_FIXED_METADATA = True
# The registered wave4 producer plus slot-order reducer remains the explicit
# rollback and exact-key-miss fallback for the retained fused schedule below.
# Other backends retain their independently selected schedules.
LAGUNA_IQ3_C1_DOWN_SCHEDULE = "wave4_reduce"
# Exact local320 ten-wave IQ3 producer/reducer fusion passes full-state,
# clean-context, and both complete 18-prompt category orders. Explicit wave4
# or serial requests and exact-key misses retain the registered unfused chain.
LAGUNA_IQ3_WAVE10_FUSED = True
# The exact expanded-magnitude IQ2 grid contracts selector reconstruction and
# passes actual-layer, full-state, clean-context, and complete-category gates.
# Rows>1 and other backends retain the compact-grid tile2 fallback.
LAGUNA_IQ2_GRID64 = True
# Clean P2.1 exact split profiles and the complete category/heldout gate admit
# independent global/SWA crossovers. Registered single-block readers remain the
# below-threshold and explicit-disable fallback on gfx1100; other backends do
# not inherit these architecture-local thresholds.
LAGUNA_GLOBAL_SPLIT_MIN_LIVE = 127
LAGUNA_SWA_SPLIT_MIN_LIVE = 65
# P2's exact post-online refinement reduces the retained SWA score-producer
# sub-window at 257/511/512 without changing dispatches, memory, or arithmetic.
LAGUNA_SWA_SPLIT_TILE16_MIN_LIVE = 257
# P4.1 exact actual-layer screens admit folding the existing softplus gate and
# BF16 store into each retained split reducer. The unfused registered chain is
# the explicit rollback and remains the below-threshold fallback.
LAGUNA_SPLIT_GATE_FUSION = True
# The retained SWA reducer replays exact scalar softmax statistics independently
# in each logical wave. This removes all block barriers/LDS and improves every
# clean context plus the complete two-order category suite.
LAGUNA_SWA_SPLIT_WAVE_LOCAL = True
# Current-P4 first/last-layer, clean context, full-state, and complete two-order
# category evidence admits exact c=1 head RMSNorm+RoPE+BF16 KV append fusion.
# Rows/prefill and other backends retain the registered two-launch fallback.
LAGUNA_HEAD_KV_FUSION = True

# Keep the conservative physical-C4 default that prevents the measured 4K/C8
# resident-session OOM. The independently retained p512/d128 physical-C8 and
# live C8->C13 membership gates admit thirteen logical resident rows, lowered
# through masked physical groups no wider than C8, only within the 768-position
# envelope.
GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS = 4
GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS_BY_MAX_SEQUENCE_LENGTH = {
    768: 13,
}
# gfx1151 F4 retains the scoped fair:256 default and W7900 Qwen3.8-27B
# Q4_K_M/BF16-KV at 16K context measured width-4 packed AR decode under fair
# with the burst-1 window (40 packed width-4 steps, zero serial fallback) while
# the protect_decode default serialized every request's decode before the next
# prefill (zero packed steps at c4/c8 bursts). The env override
# HIPENGINE_PREFILL_DECODE_POLICY remains the explicit pin for configurations
# that must stay on protect_decode (e.g. the A4 frozen UD-Q4_K_M gates).
GGUF_Q4_K_M_PREFILL_DECODE_POLICY = "fair"
GGUF_Q4_K_M_MAX_PREFILL_CHUNK_TOKENS = 256
# One 512-row MoE pass amortizes expert grouping on the W7900. Keep dense
# projections and concurrent fair scheduling on the 256-row default.
GGUF_Q4_K_M_SINGLE_REQUEST_CHUNKS_BY_GEOMETRY = {
    QWEN35_MOE_H2048_E256_GEOMETRY: 512,
}
GGUF_Q4_K_M_FAIR_PREFILL_BURST_CHUNKS = 1
# Clean W7900 SOL-G5 p512/d24 evidence admits the state-bound composite GGUF
# graph when at least 24 decode transitions amortize capture/instantiate/close.
GGUF_DECODE_GRAPH_MIN_REPLAY_STEPS = 24
# Per-KV-policy capture floor, applied on top of the backend floor above. The
# backend floor answers "when does capture amortize"; this table answers the
# narrower question a measured storage policy raises: "from which horizon is
# capture not a regression for this KV policy". The IKV-C2 production layout
# (``int8_per_token_head`` storage, ``uniform`` layout, ``per_token_head``
# scales) captures and replays exactly, but on the dense 27B Q4_K_M artifact it
# lost 1.36%/0.81% at 32/64 decode transitions and gained 0.73% (mean) at 128,
# i.e. the crossover is the pm4 transport threshold below, not the 24-step
# amortization floor. 128 is that threshold for the dense 5120 geometry at one
# physical row; the consistency test pins the two numbers together so a policy
# edit cannot silently re-open the regression zone. BF16 and the
# tail4_hadamard_group32 layout declare nothing and keep the backend floor.
# HIPENGINE_GGUF_DECODE_GRAPH=0 remains the explicit eager rollback.
GGUF_DECODE_GRAPH_MIN_REPLAY_STEPS_BY_KV_STORAGE = {
    ("int8_per_token_head", "uniform", "per_token_head"): 128,
}
# Full PM4 attribution admits only measured model/quant/physical-row horizons.
# The 35B-A3B c1 floor includes >10% margin over its clean p4096 break-even at
# 143 transitions; packed-width floors retain their independent margins. The
# dense 27B private-c1 row is separately qualified at the measured 128-token
# campaign horizon; wider speculative rows are absent on purpose, not for lack
# of measurement. Packed c2/c4/c8 was measured on a W7900 at
# benchmarks/results/2026-08-08-gfx1100-pm4-packed-c2-c4-c8-blocked.json: PM4
# lost the replay wall at every width (+12.55%/+9.20%/+5.69%) with 0/5 paired
# wins, while c1 won 5/5 at -7.10%, which is why only the c1 row exists here.
# The cause is a near-constant 1.77-1.86 ms packed-tape submission/dependency
# penalty rather than model arithmetic scaling, so it does not vary with
# geometry and a dense-only re-measurement is not expected to reverse it.
GGUF_DECODE_GRAPH_SUBMISSION_POLICIES = {
    (QWEN35_MOE_H2048_E256_GEOMETRY, "MOSTLY_Q4_K_M"): {
        "transport": "pm4",
        "min_replay_steps_by_physical_rows": {1: 160, 2: 64, 4: 96, 8: 80},
    },
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
        "transport": "pm4",
        "min_replay_steps_by_physical_rows": {1: 128},
    },
}
# Gemma 4 whole-step decode-graph capture window, in keys; 0 keeps every decode
# step launched. Measured on a W7900 (Gemma 4 26B-A4B UD-Q4_K_XL, production,
# BF16 KV, 128 outputs, scripts/gemma4_campaign_bench.py with
# HIPENGINE_GEMMA4_DECODE_GRAPH=1 against =0 at the default 2176-key window,
# 2026-10-12): replaying the graph is 0.989x launched decode at 256 prompt
# tokens, 1.000x at 512, 0.994x at 1024, 0.934x at 1536 and 0.927x at 2048,
# with equal generated ids. There is no depth where it gains here, so the
# window is empty. To re-measure, raise this value and rerun that A/B.
GEMMA4_DECODE_GRAPH_CAPTURE_MAX_KEYS = 0
# LCP-5A's clean peer-aligned semantic/decode contract and 512/4K floors admit
# the llama.cpp-HIP-shaped normalized-Q/K wave32 recurrence on gfx1100.  The
# compact producer/consumer retains those bits while materializing shared Q/K
# once per K head; cross-board M512/M1024 complete-chain gates admit it.
# Scalar-exact direct LDS32 remains available through the explicit selector.
GGUF_GDN_PREFILL_AUTO_MODE = "chain_compact_peer_wave32"
# No narrower GDN shape overrides are admitted on gfx1100; model families use
# the cross-board compact peer default above.
GGUF_GDN_PREFILL_AUTO_MODES_BY_QUANT_SHAPE: dict[
    tuple[str, int, int, int, int], str
] = {}
# Strict-exact rollback/oracle stays architecture-scoped and does not replace
# the quality-admitted peer-wave production default.
GGUF_GDN_PREFILL_EXACT_MODE = "chain_lds32_direct_nonvolatile"
# The singleton-indexed packed-AR recurrence is retained only on independently
# measured backends. gfx1100 qualified the indexed singleton on the physical
# W7900 (2026-09-05 audit packet A); the arbitrary-segment recurrence stays
# registered as the strict fallback.
GGUF_GDN_INDEXED_SINGLETON_DECODE = True
# Exact Q8T16 row-amortized decode remains explicit on gfx1100 until an
# independent native-AR width gate passes on W7900.
GGUF_Q8_T16_DECODE_ROWTILE_ALL = False
# BF16 singleton projections use the registered row-amortized owner at rows >1.
GGUF_Q8_T16_SINGLE_ROWTILE_VARIANTS_BY_SHAPE = {
    (5120, 1024): "t16_gemv_decode_rowtile4_bf16_bf16_out",
}
# Zero keeps the width-scoped all-projection policy disabled on gfx1100.
GGUF_Q8_T16_DECODE_ROWTILE_MIN_ROWS = 0
# The exact 128-thread c8 pair schedule is admitted only on independently
# measured backends; gfx1100 qualified it at physical c8 on the W7900
# (2026-09-05 audit packet C2: +2.51% native_c8, exact trajectories,
# arm-identical state/lifecycle differentials). Rows below the floor keep
# the per-row dual owner.
GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS = 8
# Qualified SSM alpha/beta wide-block route, not a shared-wrapper default.
GGUF_Q8_T16_DUAL_SPLIT_THREADS_BY_SHAPE = {
    (1, 5120, 48, 48): 256,
    (2, 5120, 48, 48): 256,
    (3, 5120, 48, 48): 256,
    (4, 5120, 48, 48): 256,
}
# The exact c8 selected-expert pair-reuse dual owner is admitted only on
# independently measured backends; gfx1100 qualified it at physical c8 on
# the W7900 (2026-09-05 audit packet D1: +5.0% native_c8, exact
# trajectories, arm-identical state differentials, natural-prompt reuse
# measured). The geometry gate pins the route to x_rows=8/rows=64; all other
# widths keep the per-row dual owner.
GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS = 8
# Qwen Q5T16 tile8 selected-down requires an independent W7900 gate.
GGUF_Q5_T16_SELECTED_QWEN_TILE8 = False
# Q5T16 selected-down pair reuse also requires an independent W7900 gate.
GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS = 0
GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS = 0
# The qualified dense H5120 geometry uses one compact T16 owner for rank-2 Q4 c1,
# verifier rows, and bulk prefill. This removes the prior 13.037 GiB pack8
# payload rather than retaining T16 as a 10.049 GiB sidecar.
GGUF_DENSE_Q4_T16 = True
# Exact resident-to-packed Conv/GDN state gather uses the registered chunked
# pointer-table copy leaf. Per-layer copies remain the strict fallback.
GGUF_FUSED_LINEAR_STATE_TRANSFER = True
GGUF_FUSED_PACKED_VERIFY_INITIAL_STATE_TRANSFER = True
# Packed physical C5-C8 target verification is qualified to index the resident
# multi-slot Conv/GDN slabs directly. Captured candidate rows read initial state
# without mutation and the existing selected-row kernel remains the sole commit
# owner. Incompatible resident layouts retain the packed import route.
GGUF_DIRECT_RESIDENT_VERIFY_LINEAR_STATE_POLICY = {
    "enabled_default": True,
}
# W7900 physical SPECDEC2 R6 reuses retained C1 rowtile arithmetic for five
# standard-Q4 target shapes. One rows6 launch is BF16-bit exact to two
# independent rows3 owners while avoiding the shared-B kernel's padded 256-row
# tile. The dominant gate/up shape must preserve shared-B bits after its rowtile
# caused one heldout strict-ID divergence, so it uses the bit-exact measured
# single-wave sibling instead. Other rows/shapes retain registered shared-B.
GGUF_Q4_T16_PHYSICAL_C1_ROWTILE_ROWS = frozenset({6})
GGUF_Q4_T16_PHYSICAL_C1_ROWTILE_SHAPES = frozenset(
    {
        (5_120, 1_024),
        (5_120, 6_144),
        (5_120, 10_240),
        (5_120, 12_288),
        (17_408, 5_120),
    }
)
GGUF_Q4_T16_PHYSICAL_SINGLE_WAVE_SHAPES = frozenset(
    {
        (5_120, 17_408),
        (5_120, 10_240),
        (5_120, 12_288),
    }
)
# Exact source-grounded two-wave geometry: adjacent wave32 owners share one
# WG64/16-column block without changing per-output K/FMA/reduction order. The
# W7900 actual-weight R6 screen is positive for all five standard-Q4 role
# shapes (1.039x-1.330x, 16-20/20 pair wins). Every row/shape miss retains the
# registered WG32/eight-column parent.
_Q4_T16_ROWTILE16_W2_R6_SHAPES = {
    (5_120, 1_024),
    (5_120, 6_144),
    (5_120, 10_240),
    (5_120, 12_288),
    (5_120, 17_408),
    (6_144, 5_120),
    (17_408, 5_120),
}
GGUF_SPECDEC2_Q4_DUAL_SILU_ROWTILE_POLICY = {
    "enabled_default": True,
    "rows_to_variant": {
        32: "dense_dual_wmma_prefill_row32_bf16_bf16_out",
        36: "dense_dual_wmma_prefill_row48_bf16_bf16_out",
    },
}
GGUF_SPECDEC2_Q4_DUAL_SILU_PRODUCTION_R28_POLICY = {
    "enabled_env": "HIPENGINE_GGUF_Q4_T16_DUAL_SILU_PRODUCTION_R28",
    "enabled_default": False,
    "strict_layer_modulus": 8,
    "strict_layer_remainder": 0,
    "rows_to_variant": {
        28: "dense_dual_wmma_prefill_row32_bf16_bf16_out",
    },
}
GGUF_Q5_T16_GROUPED_ROWS8_C8_POLICY = {
    "enabled_default": True,
    "rows": frozenset({32}),
}
GGUF_T16_NATIVE_ROWTILE_VARIANTS_BY_QUANT = {
    "gguf_q4_k_t16_v1": {
        "canonical": True,
        "enabled_default": True,
        "shapes": {
            shape: "dense_rowtile16_w2_bf16_bf16_out"
            for shape in _Q4_T16_ROWTILE16_W2_R6_SHAPES
        },
        "rows_by_shape": {
            shape: (6,) for shape in _Q4_T16_ROWTILE16_W2_R6_SHAPES
        },
    }
}
# Single-wave Q5T16 verifier rowtile (2026-09-13). The four-wave WG128 owner
# keeps an ordered wave-0..3 sum for parent parity with the one-expert direct
# producer. This geometry is the Q4_K rowtile's instead: one wave32 per block,
# eight columns, each lane owning eight contiguous k inside the 256-element
# block, so the subblock d/dmin/scale/min decode hoists out of the inner loop
# and the block needs no shared-memory cross-wave exchange or __syncthreads().
# Measured on the RX 7900 XTX (gfx1100, physical GPU1) UD-Q4_K_M verifier at
# rows 3, it is 1.05x-1.58x per call on every one of the six Q5_K rowtile
# shapes and takes the kernel from 11.75 to 7.99 ms/step (-32%): ffn_down
# (5120, 17408) 87.1 -> 60.2 us (704 -> 1019 GB/s), ffn_gate/up (17408, 5120)
# 135.1 -> 93.7 us (454 -> 654 GB/s), attn_qkv (10240, 5120) 84.5 -> 57.8 us,
# attn_q (12288, 5120) 100.0 -> 63.1 us, ssm_out (6144, 5120) 53.2 -> 38.2 us,
# attn_k/v (1024, 5120) 20.5 -> 19.5 us. Both section-6.1 gates pass
# (UD-Q4_K_M mean/p95/p99/max 3.51e-05/1.93e-04/2.46e-04/2.52e-04, UD-Q4_K_S
# 2.96e-05/8.75e-05/5.71e-04/5.71e-04, top-1 1.0000, two deterministic
# repeats), and the smoke's generated token sequence is unchanged. The four-wave
# owner stays separately registered for grouped-owner parity comparisons.
GGUF_T16_NATIVE_ROWTILE_SINGLE_WAVE_BY_QUANT = {
    "gguf_q5_k_t16_v1": {
        "variant": "t16_gemv_rowtile_single_wave_bf16_bf16_out",
    }
}
# The physical pair helper owns a distinct split seam from the single-projection
# wrapper. The complete C5-C8 gate retains grouped-grid ownership here while
# repeated R6 primitives remain available for exact comparisons and fallback.
GGUF_Q4_T16_GROUPED_PAIR_ROWS6_POLICY = {
    "enabled_default": True,
    "variant": "dense_rowtile16_w2_grouped_rows6_bf16_bf16_out",
    "shapes": frozenset(_Q4_T16_ROWTILE16_W2_R6_SHAPES),
}
# Physical C5-C6 verifier R24 packets need three exact grouped-R8 weight
# traversals instead of four grouped-R6 traversals.  C7-C8 remain on R6:
# the same sibling regresses their complete-route gate.  The explicit switch
# keeps the exact grouped-R6 chain available for rollback and bisection.
GGUF_Q4_T16_GROUPED_ROWS8_C5C6_POLICY = {
    "enabled_default": True,
    "active_slots": frozenset({5, 6}),
    "rows": frozenset({24}),
    "variant": "dense_rowtile16_w2_grouped_rows8_bf16_bf16_out",
    "fallback_variant": "dense_rowtile16_w2_grouped_rows6_bf16_bf16_out",
}
# Rows for which the single-wave leaf owns a single-wave shape instead of the
# 256-row shared-B tile. The shared-B kernel launches on a
# ``Q4_DENSE_TILE_ROWS = 4*4*16 = 256`` row tile, so small rows pay nearly the
# full 256-row cost; a W7900 row sweep measured single-wave bit-identical and
# faster for rows 2..128 on (5120,17408) and (5120,10240). A repaired
# forward/reverse sweep retained (5120,12288) only through row 112 (1.10x in
# both orders); rows 120/124/128 were 0.994x/0.995x/0.999x in the higher-repeat
# run, so that shape uses the narrower cap below. The shapes it does **not**
# contain are
# measured losses, not unmeasured gaps: single-wave is 0.77x-0.83x at
# (17408, 5120), 0.75x-0.85x at (5120, 6144) and (6144, 5120), and 0.63x-0.92x at
# (5120, 1024). Strict shared-B stays the registered sibling and the fallback.
# Evidence:
# benchmarks/results/2026-08-30-w7900-q4km-t16-single-wave-rows-accepted.json and
# benchmarks/results/2026-08-30-w7900-q4km-t16-single-wave-shapes-accepted.json.
GGUF_Q4_T16_PHYSICAL_SINGLE_WAVE_MAX_ROWS = 128
GGUF_Q4_T16_PHYSICAL_SINGLE_WAVE_MAX_ROWS_BY_SHAPE = {(5_120, 12_288): 112}
# Exact four-wave shared-B sibling with one 16-row tile per wave. On the W7900
# down projection it reduces 256-row padding to 64 rows while retaining the
# parent's 48-column weight-sharing block: 1.10x-1.85x through rows 33-192;
# row 193 adds a fourth row group and falls to 0.90x, setting the boundary.
GGUF_Q4_T16_PHYSICAL_SHARED_B_ROW64_SHAPES = frozenset({(17_408, 5_120)})
GGUF_Q4_T16_PHYSICAL_SHARED_B_ROW64_ROWS = range(33, 193)
# Measured BF16-activation small-block owners for target checks and short prompt
# chunks on the W7900 (2026-12-31, Qwen3.8-27B UD-Q4_K_M real tensors, rows 2
# to 64). Every owner is bit-identical to the ladder's owner and faster at each
# measured row count of its band, by up to 4.6x. Row 6 keeps the existing
# rowtile owner. Rows are (in_features, out_features, min_rows, max_rows, owner).
GGUF_Q4_T16_BF16_MEASURED_OWNERS = frozenset(
    {
        # Row 6 keeps the existing rowtile owner, which is faster there.
        (5_120, 1_024, 2, 5, "shared_b1r1"),
        (5_120, 1_024, 7, 64, "shared_b1r1"),
        (5_120, 10_240, 2, 5, "shared_b1r1"),
        (5_120, 10_240, 7, 16, "shared_b1r1"),
        (5_120, 10_240, 17, 32, "shared_b2r1"),
        (5_120, 10_240, 33, 64, "shared_b_row64"),
        (5_120, 12_288, 2, 5, "shared_b1r1"),
        (5_120, 12_288, 7, 16, "shared_b1r1"),
        (5_120, 12_288, 17, 32, "shared_b2r1"),
        (5_120, 12_288, 33, 64, "shared_b_row64"),
        (5_120, 17_408, 2, 2, "shared_b1r1"),
        (5_120, 17_408, 3, 5, "shared_b2r1"),
        (5_120, 17_408, 7, 11, "shared_b1r1"),
        (5_120, 17_408, 12, 32, "shared_b2r1"),
        (5_120, 17_408, 33, 64, "shared_b_row64"),
        (5_120, 6_144, 2, 5, "shared_b2r1"),
        (5_120, 6_144, 7, 32, "shared_b2r1"),
        (5_120, 6_144, 33, 64, "shared_b_row64"),
        (6_144, 5_120, 2, 5, "shared_b1r1"),
        (6_144, 5_120, 7, 32, "shared_b2r1"),
        (6_144, 5_120, 33, 64, "shared_b_row64"),
        (17_408, 5_120, 2, 5, "shared_b1r1"),
        (17_408, 5_120, 7, 16, "shared_b1r1"),
        (17_408, 5_120, 17, 32, "shared_b2r1"),
        (17_408, 5_120, 33, 64, "shared_b_row64"),
    }
)
# Milliseconds of one shared target check by its total rows, and the drafting
# and commit each request adds. Measured on the W7900 for Qwen3.8-27B Q4_K_M
# with two requests at 69 and 75 tokens of context, bulk attention, WMMA
# prefill and layer taps (2026-12-31); rows 11, 13 and 15 and 17 to 31
# interpolate the measured anchors. Drafting one DFlash2 request measured
# 11.3 ms per cycle and its commit 1.7 ms.
GGUF_SHARED_TARGET_CHECK_COSTS = {
    "rows": {
        1: 140.8, 2: 140.8, 3: 144.4, 4: 105.9, 5: 107.7, 6: 147.9,
        7: 106.4, 8: 107.6, 9: 110.4, 10: 110.6, 11: 113.0, 12: 115.3,
        13: 116.3, 14: 117.3, 15: 118.5, 16: 119.7, 17: 121.0, 18: 122.5,
        19: 124.0, 20: 125.6, 21: 126.4, 22: 127.2, 23: 128.0, 24: 128.8,
        25: 129.8, 26: 130.8, 27: 131.8, 28: 132.8, 29: 133.8, 30: 134.8,
        31: 135.8, 32: 136.9,
    },
    "request": 13.0,
}
# After so many passes without a draft in a row, a lone request that did not ask for drafts goes on without a drafter
# until its end: prose of Qwen4-35B at 90 instead of 87 tok/s on the W7900. On a Radeon 8060S an answer that went from
# prose to code ran at 64 instead of 98 to 129 tok/s with this, so gfx1151 does without.
GGUF_AUTO_MTP_RESTS_BEFORE_PLAIN = 2
# Automatic Qwen4 MTP break-even costs measured on the W7900 (gfx1100) with
# Qwen4-35B-A3B UD-Q4_K_XL and the Q8 MTP head: priming the draft over a prompt
# adds about 23 us per prompt token, while MTP decode saves about 4.5 ms per
# output token. The generation policy reads this capability, not a backend name.
GGUF_AUTO_MTP_DRAFT_COSTS = {
    "prefill_us_per_prompt_token": 23.0,
    "decode_saving_ms_per_output_token": 4.5,
}
GGUF_Q5_T16_BF16_MEASURED_OWNERS = frozenset(
    {
        (5_120, 1_024, 2, 64, "shared2r1n1"),
        (5_120, 10_240, 2, 32, "shared2r1n1"),
        (5_120, 10_240, 33, 64, "shared4r1"),
        (5_120, 12_288, 2, 32, "shared2r1n1"),
        (5_120, 12_288, 33, 64, "shared4r1"),
        (5_120, 17_408, 2, 32, "shared2r1n1"),
        (5_120, 17_408, 33, 64, "shared4r1"),
        (5_120, 6_144, 2, 32, "shared2r1n1"),
        (5_120, 6_144, 33, 64, "shared4r1"),
        (6_144, 5_120, 2, 32, "shared2r1n1"),
        (6_144, 5_120, 33, 64, "shared4r1"),
        (17_408, 5_120, 2, 32, "shared2r1n1"),
        (17_408, 5_120, 33, 64, "shared4r1"),
    }
)
# Measured F16-staged Q4 T16 dense prefill owners for gfx1100. Rows cover
# the staged prefill band 17..1024; each entry is
# (in_features, out_features, min_rows, max_rows, owner). All owners are
# bit-identical to the single-wave F16 sibling; they differ only in block
# shape, wave count, row-tile count, and inactive-wave elision. Shapes and
# rows not listed fall back to the router's row ladder.
GGUF_Q4_T16_F16_MEASURED_OWNERS = frozenset(
    {
        # Muse Glimmer 30B Q4 shapes.
        (6_656, 4_096, 17, 128, "b3w8r1s"),
        (6_656, 4_096, 129, 256, "b3w8r2s"),
        (6_656, 4_096, 257, 384, "b3w8r3s"),
        (6_656, 4_096, 385, 512, "b6w8r2s"),
        (6_656, 4_096, 513, 1024, "b4w8r2s"),
        (6_656, 256, 17, 1024, "b3w8r1s"),
        (4_096, 6_656, 17, 128, "b5w8r1s"),
        (4_096, 6_656, 129, 512, "b5w8r2s"),
        (4_096, 6_656, 513, 1024, "b6w8r2s"),
        (6_656, 19_968, 17, 128, "b5w8r1s"),
        (6_656, 19_968, 129, 256, "b5w8r2s"),
        (6_656, 19_968, 257, 384, "b3w8r3s"),
        (6_656, 19_968, 385, 1024, "b4w8r2s"),
        (19_968, 6_656, 17, 128, "b5w8r1s"),
        (19_968, 6_656, 129, 512, "b5w8r2s"),
        (19_968, 6_656, 513, 1024, "b6w8r2s"),
        # Standard Q4 shapes measured on the same gfx1100 tile geometry.
        (5_120, 1_024, 17, 512, "b3w8r1s"),
        (5_120, 1_024, 513, 1024, "b3w8r2s"),
        (5_120, 6_144, 17, 128, "b4w8r1s"),
        (5_120, 6_144, 129, 1024, "b4w8r2s"),
        (5_120, 10_240, 17, 128, "b4w8r1s"),
        (5_120, 10_240, 129, 1024, "b4w8r2s"),
        (5_120, 12_288, 17, 128, "b4w8r1s"),
        (5_120, 12_288, 129, 1024, "b4w8r2s"),
        (5_120, 17_408, 17, 128, "b4w8r1s"),
        (5_120, 17_408, 129, 1024, "b4w8r2s"),
        (17_408, 5_120, 17, 128, "b4w8r1s"),
        (17_408, 5_120, 129, 512, "b4w8r2s"),
        (17_408, 5_120, 513, 1024, "b5w8r2s"),
        (6_144, 5_120, 17, 128, "b4w8r1s"),
        (6_144, 5_120, 129, 512, "b4w8r2s"),
        (6_144, 5_120, 513, 1024, "b5w8r2s"),
    }
)
# Production C2 reuses C1-equivalent rows6 rowtiles for the remaining Q4
# gate/up and full-attention output shapes. Complete strict-teacher, repeat,
# permutation-isolation, task, and lifecycle packets qualify this arithmetic
# only through the request-local SPECDEC2 scope; strict retains single-wave /
# shared-B siblings.
GGUF_SPECDEC2_PRODUCTION_PHYSICAL_PROMPT_STREAMING = True
GGUF_SPECDEC2_PRODUCTION_PHYSICAL_EXTRA_ROWTILE_SHAPES = frozenset(
    {(5_120, 17_408), (6_144, 5_120)}
)
GGUF_SPECDEC2_PRODUCTION_PHYSICAL_Q5_ROWTILE_ROWS = frozenset({6})
GGUF_SPECDEC2_PRODUCTION_PHYSICAL_Q6_ROWTILE_ROWS = frozenset({6})
# Default-off Q6 launch-composition screen for larger physical target groups.
# Actual Qwen3.8 weights select R24/R30/R36 by default: every recurrent-QKV,
# full-attention-V, and FFN-down leaf is BF16-bit exact and 1.079x-1.234x
# faster. R18 remains repeated R6 after recurrent QKV lost and FFN-down was
# noise-flat. A default-off exact-C7 target policy additionally composes R28;
# that entry is unreachable unless its adapter policy removes inactive padding.
GGUF_SPECDEC2_PRODUCTION_PHYSICAL_Q6_MIXED_ROWTILE_CHUNKS = {
    24: (8, 8, 8),
    28: (8, 8, 8, 4),
    30: (8, 8, 8, 6),
    32: (8, 8, 8, 8),
    36: (8, 8, 8, 6, 6),
}
GGUF_SPECDEC2_PRODUCTION_PHYSICAL_Q6_MIXED_ROWTILE_SHAPES = frozenset(
    {(5_120, 10_240), (5_120, 1_024), (17_408, 5_120)}
)
# Exact C2/K3 R8 is the retained production default. It eliminates the four
# inactive rows required by the rows6-multiple fallback; every Q4/Q5/Q6
# actual-weight leaf is BF16-bit exact to the active rows of R12 and
# 1.31x-1.84x faster. The adapter enables this capability only inside its
# request-local production scope and retains explicit padded-R12 rollback.
GGUF_SPECDEC2_PRODUCTION_PHYSICAL_EXACT_ROWTILE_ROWS = frozenset({8})
# Default-off screen for removing the final two inactive rows at physical C7
# K3. R28 composes an exact grouped prefix plus strict tail. The adapter reads
# this policy without backend branches and leaves padded R30 as rollback. C8
# remains padded R36 because unpadded R32 loses its fused gate/up owner.
GGUF_SPECDEC2_EXACT_C7_TARGET_ROWS_POLICY = {
    "enabled_default": True,
    "rows": frozenset({28}),
}
# Exact C8 R32 is admitted only together with the exact two-active-wave fused
# gate/up owner; the global exact-target-row scope retains padded R36 + row48
# when disabled.
GGUF_SPECDEC2_EXACT_C8_TARGET_ROWS_POLICY = {
    "enabled_default": True,
    "rows": frozenset({32}),
}
# Pad physical SPECDEC2 target verify groups up to the admitted rows6
# production rowtile when the root+candidate total falls below it (K1 R4 and
# ragged 2-5-row cycles otherwise ride the shared-B 256-row padded tile at a
# measured ~5.1x cycle cost on W7900). Pad rows are inactive candidates owned
# by the last request; accept/commit stay driven by active rows only. Strict
# profiles do not read this capability.
GGUF_SPECDEC2_TARGET_VERIFY_PAD_ROW_COUNTS = (6,)
# W7900 retains the expanded-metadata T16 gate/up payload. The qmicro replacement
# is qualified independently for gfx1151 and must fail closed on this backend.
GGUF_DENSE_Q4_QMICRO_T16_GATE_UP = False
# Private-c1 token lookup reads one compressed row from a pinned GGUF mmap.
# The mapping is device-visible but does not create a VRAM weight shadow.
GGUF_MAPPED_HOST_TOKEN_EMBEDDING_C1 = True
# Auto placement must fail closed before deferring unsupported root tables. The
# explicit host override remains strict and reports the unsupported tensor.
GGUF_MAPPED_HOST_TOKEN_EMBEDDING_C1_GGML_TYPES = ("Q4_K",)
# Pack bounded immutable weights into one private-c1 allocation owner only for
# measured geometry/quant identities. Each policy freezes its screened cutoff;
# larger tensors remain dedicated and the planner fails closed before upload.
GGUF_PRIVATE_C1_SMALL_WEIGHT_ARENA_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
        "enabled": True,
        "max_allocation_bytes": 80 * 1024 * 1024,
    },
}
# The dense private-c1 decode workspace exposes 188 logical state/KV/temporary
# views through one physical owner. The environment rollback remains available
# only while the complete four-shape memory/performance gate accumulates evidence.
GGUF_PRIVATE_C1_DECODE_SCRATCH_ARENA_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {"enabled": True},
}
# The sole-Q4T16 dense gate/up owners already expose an exact c1 dual+SiLU
# sibling. The complete Qwen3.8 512/128 and natural25 gates admit it for the
# validated H5120 geometry, removing 128 decode-graph nodes without a sidecar.
# The gfx1100 Qwen3.8 serial full-attention composite is the same exact
# registered kernel admitted on gfx1151 (bit-exact + CPU KL/top-1 gated in
# tests/test_qwen38_full_attn_qk_postprocess.py); the policy admits it for the
# qualified (rows, heads, kv-heads, key-length) geometry so DMS serving and
# dense decode share the fused route. Other shapes stay on the unfused chain.
GGUF_FULL_ATTN_QK_POSTPROCESS_DECODE_POLICIES = {
    (1, 24, 4, 256): "qwen35_position_qk_bf16_f32",
}
GGUF_DENSE_PAIR_SILU_DECODE_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
        (1, 5_120, 17_408): "dense_dual_local32_bf16_bf16_out",
    },
    # 2026-09-10, UD impact-list task 5: the UD artifacts carry Q5_K T16
    # ffn gate/up pairs (9 on K_M, 6 on K_S) that decode through the direct
    # T16 GEMV. The dense pair decode policy never fired for them - the
    # registered raw-abii pack8 pair can't match the T16-only materialization
    # - so every Q5 tensor ran as a single launch (131 on K_M, 15.8 ms/token
    # at 353 GB/s). The q5 dense dual SiLU GEMV is bit-exact with the unfused
    # chain (verified on the real blk.25 pair) and takes the gate/up pairs
    # through one launch; mixed-quant pairs and other roles are unaffected
    # (the dispatch equality declines them).
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M", "gguf_ud_q4_k_m"): {
        (1, 5_120, 17_408): "q5_dense_dual_silu_gemv_decode_bf16_bf16_out",
    },
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S", "gguf_ud_q4_k_s"): {
        (1, 5_120, 17_408): "q5_dense_dual_silu_gemv_decode_bf16_bf16_out",
    },
}
# Rows 1-8 fixed-5120 add+rmsnorm leaf (2026-09-13). The kernel and its
# registry key already existed on this backend but no policy could reach them:
# only the gfx1151 package declared GGUF_NORM_RESIDUAL_DECODE_POLICIES, and it
# admitted rows == 1 alone, so the W7900 verifier at rows 3 fell through to the
# generic local256 owner. That owner reloads x and add for its second pass and
# pays nine tree barriers; the fixed-5120 leaf caches the 20 per-thread values
# in registers, fully unrolls both passes, and reproduces the generic reduction
# tree with two block barriers and five wave exchanges. One block owns one row,
# so each row's output is bit-identical to the rows == 1 launch. Measured on the
# W7900 (2026-09-13, 400-launch batch, real tensors): rows=1 16.9 -> 5.9 us per
# launch. Both the plain and the UD-preset-extended keys are declared, because
# _gguf_policy_identity extends the key for artifacts with a bound UD preset.
GGUF_NORM_RESIDUAL_DECODE_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
        (rows, 5_120): "bf16_out_fixed5120_wave256" for rows in range(1, 9)
    },
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S"): {
        (rows, 5_120): "bf16_out_fixed5120_wave256" for rows in range(1, 9)
    },
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M", "gguf_ud_q4_k_m"): {
        (rows, 5_120): "bf16_out_fixed5120_wave256" for rows in range(1, 9)
    },
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S", "gguf_ud_q4_k_s"): {
        (rows, 5_120): "bf16_out_fixed5120_wave256" for rows in range(1, 9)
    },
}
# Rows 2-8 fixed-5120 rounded add+rmsnorm leaf (2026-09-13). Same shape table as
# the plain layer above, resolved under the "add+rmsnorm" layer. The rounded
# owner is the second-largest norm-family item in the verifier (about 1.05
# ms/step, 79 calls at 13.4 us) and has the same defect as the plain generic
# owner: a runtime-trip-count loop with no register cache, so it reads the
# residual and the addend twice and pays the nine-barrier tree. The fixed-5120
# sibling caches the 20 per-thread rounded values, unrolls both passes, and
# reproduces the generic tree level for level. Rows 1 is excluded because the
# rounded entry point's declared envelope is 2 <= rows <= 8.
GGUF_ROUNDED_NORM_RESIDUAL_DECODE_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
        (rows, 5_120): "rounded_bf16_out_fixed5120_wave256"
        for rows in range(2, 9)
    },
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S"): {
        (rows, 5_120): "rounded_bf16_out_fixed5120_wave256"
        for rows in range(2, 9)
    },
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M", "gguf_ud_q4_k_m"): {
        (rows, 5_120): "rounded_bf16_out_fixed5120_wave256"
        for rows in range(2, 9)
    },
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_S", "gguf_ud_q4_k_s"): {
        (rows, 5_120): "rounded_bf16_out_fixed5120_wave256"
        for rows in range(2, 9)
    },
}
# Production-cache rotation admits sole-resident Q5T16 for the measured dense
# H5120 K6,144/N5,120 recurrent output projections. The materializer remains
# shape/role qualified; peer backends keep dense BF16 until independently gated.
GGUF_DENSE_Q5_T16_SSM_OUT = True
# W7900 port of the gfx1151 UD route-plan item 2 (e35a032bd): compact the
# exact H5120 Q5 FFN-down, recurrent-QKV, and full-attention-V roles through
# the operation-complete direct/rowtile/WMMA T16 family. The UD Qwen3.8-27B
# files carry Q5_K at these roles; without this flag they stay raw and the
# raw-K coltile prefill owner dominates end-to-end prefill (measured 74% of
# the 512-token prefill GPU budget on the W7900, 2026-09-09 census). The
# same role/shape predicates and T16 consumers are shared source lineage
# with the gated gfx1151 declaration.
GGUF_DENSE_Q5_T16_H5120 = True
# Default-on C8 production route: retain a raw sidecar for the measured
# K6144/N5120 recurrent output role so physical R24/R32 verification can use
# operation-complete Q8_1+Q5 MMQ. The env opt-out is resolved by the materializer
# and runner; exact T16 grouped rowtiles remain the strict fallback.
GGUF_C8_Q5_RAW_MMQ_SSM_OUT = True
# Automatic grouped-Q6 target selection uses the physical-C8 owner. The
# planar-Q6 adapter independently checks rows, input geometry and workspace;
# model metadata and aggregate GGUF quant labels do not determine its ABI.
GGUF_Q6_DP4A_GROUPED_TARGET_REQUEST_COUNTS = frozenset({8})
# Q5T16 and planar-qmicro Q6T16 true rowtile primitives were extended and
# validated to rows 5-8 (strict bit-parity vs the per-row producer), so native
# batch decode rewrites rows 2-8 to the true rowtile instead of padded WMMA.
# Other T16 quants retain the generic rows-through-6 behavior unless their
# backend package overrides it.
GGUF_T16_NATIVE_ROWTILE_MAX_ROWS_BY_QUANT = {
    "gguf_q5_k_t16_v1": 8,
    "gguf_q6_k_t16_qmicro_planar_v1": 8,
}
# Exact c1 sibling selection is architecture/shape qualified. W7900 retains
# the established direct owners until an independent device gate admits one.
GGUF_T16_C1_VARIANTS_BY_QUANT_SHAPE = {
    # Q5 dense decode singles route to the local32 owner (decode lever 3,
    # 2026-09-11). The direct GEMV re-decodes the per-column d/dmin and the
    # superblock scale/min bytes inside the K loop - four redundant byte
    # loads plus two fp16 decodes per MAC - which the admission microbench
    # attributes as the 2.3x cost: the local32 owner hoists the unpack per
    # 256-block (one superblock of eight contiguous K per lane) and reads
    # the packed nibbles as one aligned u32 per lane-row, with the fifth
    # (high) bit as one u8. Measured 2.3-2.6x per launch on every production
    # Q5 shape (91.8->39.6 us at 5120x6144, 191.5->77.5 at 17408x5120).
    # Rows>1 keeps the existing direct/rowtile/WMMA family: this table only
    # speaks at rows == 1, and the Q5 gate/up dual condition (which keys on
    # the direct variant) is untouched, so pairs keep their current owner.
    "gguf_q5_k_t16_v1": {
        (5_120, 6_144): "dense_single_local32_bf16_bf16_out",
        (5_120, 17_408): "dense_single_local32_bf16_bf16_out",
        (17_408, 5_120): "dense_single_local32_bf16_bf16_out",
        (6_144, 5_120): "dense_single_local32_bf16_bf16_out",
        (1_024, 5_120): "dense_single_local32_bf16_bf16_out",
        (5_120, 10_240): "dense_single_local32_bf16_bf16_out",
        (5_120, 12_288): "dense_single_local32_bf16_bf16_out",
    },
}
# Selected-expert owners are a separate contract from rank-2 C1 linear owners.
# The key is (in_features, out_features) as the selected launcher names them.
# The Q5 MoE down projection of Qwen3.6-35B-A3B (moe_inter 512 -> hidden 2048)
# is the measured admission, and the MoE decode path materializes those weights
# in the qmicro planar layout, so the qmicro quant key is the one that resolves.
# All other selected rows and shapes retain the exact direct/paired routes.
GGUF_T16_SELECTED_C1_VARIANTS_BY_QUANT_SHAPE = {
    "gguf_q5_k_qmicro_t16_v1": {
        (512, 2_048): "selected_t16_local32_gemv_decode_bf16_bf16_out",
    },
}
# Full-suite row policy for exact FFN-down plus residual composites. Rotating
# row-4 planar-Q6 loses despite positive isolated leaves, while compact Q4 wins;
# rows 2-3 retain both independently qualified owners.
GGUF_LINEAR_RESIDUAL_MAX_ROWS_BY_QUANT = {
    "gguf_q4_k_t16_v1": 4,
    "gguf_q5_k_t16_v1": 1,
    "gguf_q6_k_t16_qmicro_planar_v1": 3,
    # E6c-2: raw dense-IQ residual siblings are rows-1 decode composites
    # only (parents are rows-1 owners; rows 2-4 have no residual variant).
    "gguf_iq4_xs": 1,
    "gguf_iq4_nl": 1,
    "gguf_iq3_s": 1,
    "gguf_q3_k": 1,
    "gguf_iq3_xxs": 1,
    "gguf_iq2_s": 1,
    "gguf_iq2_xs": 1,
}
# Byte-neutral planar qmicro owns the measured dense-H5120 rank-2 Q6 family
# and K5,120/N248,320 root head on W7900. Exact actual-weight c1, rows2-4,
# top-1, and M64/M512 gates improve; peer backends and unmeasured shapes keep
# legacy T16 until independently admitted.
GGUF_DENSE_Q6_T16_QMICRO_PLANAR = True
# Bulk Q4 gate/up+SiLU row48 is qualified on this backend only.
GGUF_Q4_DUAL_SILU_PREFILL_ROW48_MAX_ROWS = 48
# The wide planar-Q6 FFN-down prefill owner uses exact cooperative siblings to
# avoid one-wave underfill on W7900. Rows4-128 use the four-wave row64 sibling
# over one 16-row tile each (bit-exact to the parent at EVERY row 1-36 on all
# three cycle shapes per the 2026-09-06 packet3 full-coverage screen, 108/108
# combos, 1.60-1.89x faster on ffn_down); rows129-511 use the existing
# four-wave 256-row owner. Rows<=3 keep the one-wave parent, and rows>=512
# retain the independently gated source-F16 route. The one-wave parent remains
# a registered strict fallback.
GGUF_Q6_PLANAR_EXACT_PREFILL_VARIANTS = {
    (17_408, 5_120): (
        (4, 128, "t16_wmma_prefill_shared4_row64_bf16_bf16_out"),
        (129, 511, "t16_wmma_prefill_shared4_bf16_bf16_out"),
    ),
    # Packet 4 screen (2026-09-06, real blk.3.attn_v tensors): shared4_row64
    # is bit-exact to the one-wave parent at EVERY screened row 1-128 and
    # faster at every row (1.22-2.64x; cycle frontier rows 4-36 run 1.22-2.0x).
    # Rows >=129 stay on the parent pending a shared4 screen at this shape.
    (5_120, 1_024): (
        (4, 128, "t16_wmma_prefill_shared4_row64_bf16_bf16_out"),
    ),
}
# Production-shape Q4 changed-arithmetic screen admits FFN-down plus
# full-attention K/V/output. All win at M512/1K/4K; only FFN-down can consume its
# dead BF16 activation in place. Gate/up remain exact at the projection boundary
# but bulk rows now use the operation-complete dual-WMMA+SiLU owner; wider input
# projections retain this bounded source-F16 policy and exact fallbacks.
GGUF_Q4_T16_UNEQUAL_PAIR_PREFILL_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): True,
}
GGUF_DENSE_T16_F16_ROCBLAS_PREFILL_POLICIES = {
    QWEN35_DENSE_H5120_GEOMETRY: True,
}
GGUF_Q4_T16_F16_ROCBLAS_PREFILL_POLICIES = {
    (17_408, 5_120): {512: 1_024, 768: 512, 1_024: 512, 4_096: 512},
    (5_120, 1_024): {512: 1_024, 768: 512, 1_024: 512, 1_280: 512, 4_096: 256},
    (6_144, 5_120): {512: 1_024, 768: 1_024, 1_024: 512, 1_280: 512, 4_096: 512},
    (5_120, 12_288): {512: 2_048, 1_024: 512},
}
# Row ceilings prevent nearest-anchor extrapolation through known losing shape
# boundaries. Full-attention Q wins with the pair producer at 512/1K but keeps
# exact Q4T16 at 2K/4K and above.
GGUF_T16_F16_ROCBLAS_MAX_ROWS_BY_QUANT_SHAPE = {
    "gguf_q4_k_t16_v1": {(5_120, 12_288): 2_047},
}
# Ordered pair-only admission lets one otherwise-exact second operand reuse an
# already-admitted first operand's FP16 activation without exposing the second
# shape to singleton or unrelated pair dispatch. Values are inclusive row
# intervals -> (second-operand tile, registered variant, activation-in-place).
GGUF_T16_F16_ROCBLAS_PAIR_ONLY_POLICIES = {
    (
        "gguf_q6_k_t16_qmicro_planar_v1",
        5_120,
        10_240,
        "gguf_q4_k_t16_v1",
        6_144,
    ): {
        (512, 1_023): (2_048, "f16_rocblas_t16_pair_bf16_bf16_out", False),
        (1_024, 2_047): (512, "f16_rocblas_t16_pair_bf16_bf16_out", False),
    },
}
# Registered linear-variant overrides for source-F16 chains. Shape and inclusive
# row intervals are model-scoped by the runner policy; absent intervals retain
# each quant's ordinary registered composite. The disjoint K/V M4096 singleton
# deliberately does not extrapolate through the mixed M1280 boundary.
GGUF_T16_F16_ROCBLAS_VARIANT_POLICIES = {
    "gguf_q4_k_t16_v1": {
        (17_408, 5_120): {
            (512, 4_096): "f16_rocblas_t16_pair_bf16_bf16_out",
        },
        (5_120, 1_024): {
            (512, 1_024): "f16_rocblas_t16_pair_bf16_bf16_out",
            (4_096, 4_096): "f16_rocblas_t16_pair_bf16_bf16_out",
        },
        (6_144, 5_120): {
            (512, 768): "f16_rocblas_t16_pair_bf16_bf16_out",
        },
        (5_120, 12_288): {
            (512, 2_047): "f16_rocblas_t16_pair_bf16_bf16_out",
        },
    },
    "gguf_q5_k_t16_v1": {
        (6_144, 5_120): {
            (512, 4_096): "f16_rocblas_t16_octet_bf16_bf16_out",
        },
    },
}
# Quality-gated Q5T16 recurrent-output policy. The K6,144 activation is cast in
# its dead input, preserving the sole resident T16 payload and bounded workspace.
GGUF_Q5_T16_F16_ROCBLAS_PREFILL_POLICIES = {
    (6_144, 5_120): {512: 1_280, 1_024: 1_280, 4_096: 1_024},
}
# Full-category changed-arithmetic admission for sole-planar Q6 dense prefill.
# Rows below 512 (decode/MTP) and the Q6 lm-head remain on exact owners.
GGUF_Q6_T16_F16_ROCBLAS_PREFILL_POLICIES = {
    (17_408, 5_120): {512: 1_024, 768: 1_024, 1_024: 512, 1_280: 512, 4_096: 512},
    (5_120, 10_240): {512: 2_048, 768: 2_048, 1_024: 512, 1_280: 512, 4_096: 256},
    (5_120, 1_024): {512: 1_024, 768: 1_024, 1_024: 512, 1_280: 512, 4_096: 512},
}
# Actual W7900 Qwen3.8 root F32 logits: native R8 is bit-exact to two R4
# chunks and 1.285x faster (40/40 paired wins). The request-local env remains
# an explicit smaller-chunk rollback.
GGUF_Q6_LM_HEAD_MAX_CHUNK = 8
# Concurrency2 C2-6 W7900 qualification (re-qualified 2026-08-17 after the
# conv_out arena-aliasing fix 422209168 and the state-oracle checkout fix
# 46466a86e). Shared-slot packed AR decode is byte-exact through physical c8:
# steady, masked-lane shrink-sparse, fixed-width graph, and p128/p512
# state-oracle gates all exact on tokens, Conv/GDN state, live KV, and every
# layer hidden versus independent c1, with resolution provenance recorded.
# Promoted 2026-08-20 after direct c3/c5/c6/c7 lifecycle certification (#36).
GGUF_SHARED_SLOT_AR_PHYSICAL_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8)
# Intermediate packed-prefill rounds sample only each slot's final tail. A
# physical W7900 C8 512/384 prefill plans five slot-fair bounded rounds whose
# first three carry no final slot at all, so the mask drops 25 intermediate
# samples and takes output-norm and LM-head sampling from 33 rows to 8. Final
# rows, target-hidden sinks, and every request's ownership are unchanged.
GGUF_PACKED_PREFILL_FINAL_OUTPUT_MASK = True
# Performance policy: which speculative depths are worth offering per physical
# width. This is a tuning surface, not a safety one -- model serving evidence
# (hipengine/models/qwen35.py) independently gates correctness by profile hash,
# capacity, context, horizon, and sampling mode, and an unmatched key always
# falls back to K0. Widths/depths absent here are simply never offered.
#
# The table is backend-wide, so it stays at the union of cells the qualified
# models still use. Per-model depth choices belong in that model's serving
# evidence: Qwen3.8-27B Q4_K_M measured K0 as optimal at every width on this
# backend and its rows are no longer automatic, while the Qwen3.6 C1/C2 cells
# here remain in use and unmeasured by that sweep.
GGUF_SPECDEC2_MTP2_C1 = True
GGUF_SPECDEC2_MTP2_PHYSICAL = True
# Physical C1 routes a rows==1-evidence request through the packed one-row
# provider group + R2/R3/R4 frontier (Packet 2), never the legacy AR-row
# singleton verifier. Public C1 evidence is withdrawn pending packed-target
# qualification. gfx1151 has no flag; Qwen3.6 C1 evidence requires capacity 1.
GGUF_SPECDEC2_MTP2_PHYSICAL_C1 = True
# A confident lone Qwen3.8 chain checks six rows. On the W7900 that check costs
# 17-25% more per cycle than four rows while saving about 10% of the cycles, so
# UD-Q4_K_M MTP decode fell from 47.1 to 44.1 tok/s. Keep the fixed default
# depth; copied drafts still use the free default depth.
GGUF_MTP_CONFIDENT_EXTRA_DRAFTS = 0
# Use the staged row verifier for MoE too: the bulk prefill GDN and batch
# attention arithmetic differ from scalar AR enough to flip greedy tokens at
# short contexts on the W7900, while staged rows match AR exactly.
GGUF_MOE_STAGE_VERIFY_ROWS = True
GGUF_MOE_VERIFY_BULK_ATTENTION = False
GGUF_Q8_T16_VERIFY_ROWTILE8 = {
    (2048, 8192, 4096): "t16_dual_gemv_decode_rowtile8_bf16_bf16_out",
    (2048, 8192, 512, 512): "t16_triple_gemv_decode_rowtile8_bf16_bf16_out",
}
GGUF_SPECDEC2_MTP2_PHYSICAL_WIDTH_DEPTHS: dict[
    str, tuple[tuple[int, int], ...]
] = {
    "production": ((1, 2), (1, 3), (2, 2), (2, 3), (8, 3)),
    "strict": ((2, 2),),
}
# Prompt streaming is a geometry/profile capability; per-tensor consumers
# validate weight layouts independently of the header's quantization label.
GGUF_SPECDEC2_PHYSICAL_PROMPT_STREAMING_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, None, "production"): (1, 2, 8),
    (QWEN35_MOE_H2048_E256_GEOMETRY, None, "production"): (1, 2),
}
# Native target verification uses allocated capacity for the feed-forward
# kinds whose multi-row verify body is implemented. Dense and MoE are both
# admitted: the gfx1100 MoE Phase-B diagnosis (cycle ends 8/96/128, eager and
# graph) shows exact ownership/control with only bounded EXECUTION-PROFILES
# 4.1 arithmetic value drift, so the former p8 full-logit difference is
# production reassociation, not an ownership failure. This is a structural
# capability, never a quant stamp or geometry allowlist.
GGUF_SPECDEC2_NATIVE_TARGET_GRAPH_MAX_CONTEXT = 95
GGUF_SPECDEC2_NATIVE_TARGET_MAX_CONTEXT = 95
GGUF_SPECDEC2_NATIVE_TARGET_CAPACITY_FFN_KINDS = frozenset({"dense", "moe"})
# Packed-PARO S7 starts with the independently-qualified singleton K1/R2
# frontier only. C2/C4 remains absent until physical multi-request kernels pass.
PARO_SPECDEC2_MTP2_C1 = True
PARO_SPECDEC2_MTP2_C4 = False
# Amortize graph inspection and native submission setup over greedy steps.
PARO_GREEDY_GRAPH_MIN_STEPS = 128
# Clean W7900 GPF-3A full-model 512/4K evidence admits byte-exact shared-X
# selected-dual Q4T16 prefill after the predeclared borderline-decode repeat.
GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE = "shared_x"
# Clean W7900 GPF-5A 512/4K transfer evidence admits the exact two-wave dense
# Q8T16 schedule only through the independently measured request scope.
GGUF_Q8_T16_PREFILL_TWO_WAVE = True
GGUF_Q8_T16_PREFILL_TWO_WAVE_MAX_TOKENS = 4096
# WPF-H7U promotes exact stable parallel active-route compaction after full
# standalone, bounded-runtime, fixed, length, and source-trace qualification.
# Explicit serial remains the registered rollback; peer backends stay local.
LAGUNA_MOE_GROUP_COMPACT_MODE = "parallel"
# WPF-2b's exact expert-major IQ2 gate/up route compounds grouped IQ3/IQ4 down
# at M512 with both attention capacities fixed at 128. Complete state is KL0 and
# dirty paired 512/1K admission improves 19.65%/18.01%. Explicit grouped_exact
# gate/up preserves the preceding route-major rollback; direct/M128/M256 remain
# exact fallbacks for unsupported quant/shape keys.
LAGUNA_PREFILL_MATRIX_ROWS = 512
LAGUNA_SELECTED_GATE_UP_MODE = "grouped_pair16"
LAGUNA_SELECTED_DOWN_MODE = "grouped_exact"
# WPF-H6L promotes exact K3072/N1024/E256 rowbatch16 ownership after complete
# default-off state/topology and positive 512/1K/4K gates. Rowbatch8 remains the
# registered same-ABI rollback; shape/registration/backend misses fail closed.
_WPF2B_IQ2_PAIR16_VARIANT = (
    "selected_dual_silu_grouped_prefill_compact_"
    "pair16_rowbatch8_bf16_bf16_out"
)
_H6L_IQ2_PAIR16_ROWBATCH16_VARIANT = (
    "selected_dual_silu_grouped_prefill_compact_"
    "k3072_n1024_e256_pair16_rowbatch16_bf16_bf16_out"
)
LAGUNA_GROUPED_PAIR16_GATE_UP_VARIANTS = {
    "gguf_iq2_xs": _H6L_IQ2_PAIR16_ROWBATCH16_VARIANT
}
LAGUNA_GROUPED_PAIR16_GATE_UP_VARIANT_ABIS = {
    _WPF2B_IQ2_PAIR16_VARIANT: "grouped_raw_iq_dual_silu",
    _H6L_IQ2_PAIR16_ROWBATCH16_VARIANT: "grouped_raw_iq_dual_silu",
}
# WPF-H6C promotes the exact K3072/N1024/E256 fused-SiLU rowbatch4 leaf for
# only the qualified layer-47 IQ3 role after exact state, physical topology,
# clean 512/1K/4K, and matched C4096/M512 wins. An empty role map remains the
# scoped rollback. Wrong role/shape/quant/registration/backend and c=1 retain
# the exact grouped route-major chain, while IQ2 keeps promoted pair16.
_H6C_IQ3_GATE_UP_VARIANT = (
    "selected_dual_silu_grouped_prefill_compact_"
    "k3072_n1024_e256_rowbatch4_bf16_bf16_out"
)
LAGUNA_GROUPED_GATE_UP_ROLE_VARIANTS = {
    "layer47_iq3_k3072_n1024_e256": _H6C_IQ3_GATE_UP_VARIANT
}
LAGUNA_GROUPED_GATE_UP_VARIANT_ABIS = {
    _H6C_IQ3_GATE_UP_VARIANT: "grouped_raw_iq_dual_silu"
}
# WPF-H5Z promotes exact K1024/N3072 activation-resident P256 IQ3 ownership
# after KL0 complete state, exact 45-call integration, and positive selector-
# unset 512/1K/4K timing. H5Q remains registered rollback through the same
# bounded active-expert ABI. H6D retains exact row-interleaved VOPD rollback.
# H6F promotes paired-output ownership through the unchanged ABI after complete
# state, exact topology, and positive short/matched gates. H6I then promotes
# triple-output source ownership through that same raw allocation and library;
# H6F remains the immediate registered rollback and H5J remains unchanged.
# H6P is a qualified default-off same-ABI capability; source stays H6I until
# complete-state, integrated-topology, and clean request gates adjudicate it.
# H6T is the retained source through the same raw allocation and active-expert
# ABI after complete-state, topology, fixed, and 512/1K/4K publication gates.
_H5Q_IQ3_ACTIVE_EXPERT_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "resident_rowbatch8_bf16_bf16_out"
)
_H5Z_IQ3_ACTIVATION_RESIDENT_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "activation_resident_out_p256_rowbatch8_bf16_bf16_out"
)
_H6D_IQ3_ROW_INTERLEAVED_VOPD_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "activation_resident_out_p256_row_interleaved_vopd_rowbatch8_bf16_bf16_out"
)
_H6F_IQ3_PAIRED_OUTPUT_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "activation_resident_out_p256_row_interleaved_vopd_paired_output_"
    "rowbatch8_bf16_bf16_out"
)
_H6I_IQ3_TRIPLE_OUTPUT_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "activation_resident_out_p256_row_interleaved_vopd_triple_output_"
    "rowbatch8_bf16_bf16_out"
)
_H6P_IQ3_STAGED_WAVE_PUBLICATION_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "activation_resident_out_p256_row_interleaved_vopd_"
    "staged_wave_publication_triple_output_rowbatch8_bf16_bf16_out"
)
_H6Q_IQ3_COMPACT_SHUFFLE_LOOP_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "activation_resident_out_p256_row_interleaved_vopd_"
    "staged_wave_publication_compact_shuffle_loop_triple_output_"
    "rowbatch8_bf16_bf16_out"
)
_H6R_IQ3_DPP_PEER_EXCHANGE_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "activation_resident_out_p256_row_interleaved_vopd_"
    "staged_wave_publication_dpp_peer_exchange_triple_output_"
    "rowbatch8_bf16_bf16_out"
)
_H6T_IQ3_FUSED_DPP_ADD_VARIANT = (
    "selected_grouped_prefill_compact_k1024_active_expert_p64_"
    "activation_resident_out_p256_row_interleaved_vopd_staged_wave_"
    "publication_dpp_peer_exchange_fused_add_triple_output_rowbatch8_"
    "bf16_bf16_out"
)
LAGUNA_GROUPED_IQ_DOWN_VARIANTS = {
    "gguf_iq3_xxs": _H6T_IQ3_FUSED_DPP_ADD_VARIANT,
    "gguf_iq4_xs": (
        "selected_grouped_prefill_compact_k1024_wave32_bf16_bf16_out"
    ),
}
_LAGUNA_GROUPED_IQ_ACTIVE_EXPERT_VARIANTS = (
    _H5Q_IQ3_ACTIVE_EXPERT_VARIANT,
    _H5Z_IQ3_ACTIVATION_RESIDENT_VARIANT,
    _H6D_IQ3_ROW_INTERLEAVED_VOPD_VARIANT,
    _H6F_IQ3_PAIRED_OUTPUT_VARIANT,
    _H6I_IQ3_TRIPLE_OUTPUT_VARIANT,
    _H6P_IQ3_STAGED_WAVE_PUBLICATION_VARIANT,
    _H6Q_IQ3_COMPACT_SHUFFLE_LOOP_VARIANT,
    _H6R_IQ3_DPP_PEER_EXCHANGE_VARIANT,
    _H6T_IQ3_FUSED_DPP_ADD_VARIANT,
)
LAGUNA_GROUPED_IQ_DOWN_VARIANT_ABIS = dict.fromkeys(
    _LAGUNA_GROUPED_IQ_ACTIVE_EXPERT_VARIANTS,
    "grouped_raw_iq_active_experts",
)
# WPF-1 established exact Q5/Q6 rowbatch8 after bit-exact full-state and short
# admission. WPF-1W promotes rowbatch32 after clean paired gains at both short
# shapes. WPF-1T's exact constant-accumulator screen admits four adjacent output
# columns for full RB32 slabs, then qualifies `(2,16)` only for four measured
# `(quant, output variant, K, N)` configurations. Explicit rowbatch preserves
# the preceding exact owner; zero/8/32 and unsupported widths remain fallbacks.
GGUF_RAW_K_PREFILL_ROWBATCH_SUPPORTED = True
GGUF_RAW_K_PREFILL_ROWBATCH = 32
GGUF_RAW_K_PREFILL_COLTILE_SUPPORTED = True
GGUF_RAW_K_PREFILL_COLTILE2_SHAPES = frozenset(
    {
        ("gguf_q5_k", "bf16_bf16_out", 3072, 12288),
        ("gguf_q5_k", "bf16_f32_out", 3072, 6144),
        ("gguf_q5_k", "bf16_f32_out", 3072, 9216),
        ("gguf_q6_k", "bf16_f32_out", 3072, 9216),
    }
)
GGUF_RAW_K_PREFILL_VARIANT = "coltile"
# Grouped full-prompt prefill: admit up to eight same-wave rows into one native prefill
# call. Declared for gfx1100 after the W7900 / Qwen3.8-27B Q4_K_M canonical-suite
# measurement that kept every generated id identical (432 cross-packet row comparisons,
# 0 mismatches; 80/80 correctness cells), left physical width 1 unchanged (-0.4% AR,
# acceptance identical), lifted C8 AR 45.68 -> 78.67 tok/s, and removed the width-
# dependent draft-acceptance collapse (0.467-0.614 at C2-C8 -> 0.789 at every width).
# Scoped independently from decode widths; misses fall back before mutation.
GGUF_C2_PACKED_PREFILL_MAX_ROWS = 8
# WPF-H7C is the retained exact raw-Q6 source for only the three physically and
# actually timed M512 roles below. The named empty map remains the explicit
# generic rollback. gguf_linear consumes this package map generically; no
# model/backend/quant branch owns these variants.
GGUF_RAW_K_PREFILL_GENERIC_ROLE_VARIANTS = {}
GGUF_RAW_K_PREFILL_H7C_ROLE_VARIANTS = {
    (
        "gguf_q6_k",
        "bf16_bf16_out",
        512,
        12_288,
        3_072,
    ): "dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out",
    (
        "gguf_q6_k",
        "bf16_f32_out",
        512,
        3_072,
        9_216,
    ): "dpp_wave_reduction_coltile2_rowbatch16_bf16_f32_out",
    (
        "gguf_q6_k",
        "bf16_bf16_out",
        512,
        9_216,
        3_072,
    ): "dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out",
}
# WPF-H7I is a separately qualified, default-off capability for the same exact
# three M512 roles. It removes only H7C's redundant inner live-row predicate;
# the live source map remains H7C until the source-default gate passes.
GGUF_RAW_K_PREFILL_H7I_ROLE_VARIANTS = {
    (
        "gguf_q6_k",
        "bf16_bf16_out",
        512,
        12_288,
        3_072,
    ): (
        "dpp_wave_reduction_full_group_compute_"
        "coltile4_rowbatch8_bf16_bf16_out"
    ),
    (
        "gguf_q6_k",
        "bf16_f32_out",
        512,
        3_072,
        9_216,
    ): (
        "dpp_wave_reduction_full_group_compute_"
        "coltile2_rowbatch16_bf16_f32_out"
    ),
    (
        "gguf_q6_k",
        "bf16_bf16_out",
        512,
        9_216,
        3_072,
    ): (
        "dpp_wave_reduction_full_group_compute_"
        "coltile4_rowbatch8_bf16_bf16_out"
    ),
}
GGUF_RAW_K_PREFILL_ROLE_VARIANTS = dict(GGUF_RAW_K_PREFILL_H7I_ROLE_VARIANTS)
# WPF-H5D promotes the exact H5C producer/ordered-consumer chain after KL0,
# byte-identical complete state, and clean +7.235%/+6.519% M512/M1024 gates.
# H5E doubles output ownership on six role-qualified geometries, reducing the
# producer-inclusive weighted Q5 family another 12.32% by events / 7.52% by
# synchronized wall while remaining byte-exact. H5F's exact 12x4 N48 role saves
# another 4.224/1.989 us per M512 request. H5G's exact constant-80/96 tiles
# improve clean 512/1K/4K another 2.192%/2.055%/1.329% on five roles. H5L's
# exact weight-major traversal cuts the six-role/235-call leaf 44.857%/46.544%
# by event/wall. H5X promotes tile-K-col layout on 151 calls after KL0 complete
# state. H5Y then adds an exact tile-K-row BF16 activation plane on all 188
# ordered-Q5 calls, preserving H5X/H5L weight layouts. H7G promotes exact
# padded-row compute for the four natural-M512 roles with a real padded tail
# after complete-state, integrated-topology, and positive fixed/512/1K/4K
# gates. Divisible r4/r8, N48/N72, and every miss retain H5Y/H5G/raw rollback.
GGUF_Q5_F32_ORDERED_PREFILL = True
GGUF_Q5_F32_ORDERED_PREFILL_H5Y_POLICY = {
    ("bf16", 3072, 1024): (
        "weight_major_tile_k_col_activation_tile_k_row_coltile8_rowbatch4"
    ),
    ("bf16", 3072, 12288): (
        "weight_major_row_major_activation_tile_k_row_coltile8_rowbatch12"
    ),
    ("bf16", 6144, 3072): (
        "weight_major_tile_k_col_activation_tile_k_row_coltile16_rowbatch5"
    ),
    ("bf16", 9216, 3072): (
        "weight_major_row_major_activation_tile_k_row_coltile12_rowbatch8"
    ),
    ("f32", 3072, 48): "coltile12_rowbatch4",
    ("f32", 3072, 72): "coltile8_rowbatch4",
    ("f32", 3072, 6144): (
        "weight_major_tile_k_col_activation_tile_k_row_coltile16_rowbatch5"
    ),
    ("f32", 3072, 9216): (
        "weight_major_tile_k_col_activation_tile_k_row_coltile8_rowbatch10"
    ),
}
# WPF-H7G is the retained Q5 source after complete-state, integrated-topology,
# and selector-unset fixed/512/1K/4K publication; H5Y remains exact rollback.
GGUF_Q5_F32_ORDERED_PREFILL_H7G_POLICY = {
    **GGUF_Q5_F32_ORDERED_PREFILL_H5Y_POLICY,
    ("bf16", 3072, 12288): (
        "weight_major_row_major_activation_tile_k_row_"
        "padded_compute_coltile8_rowbatch12"
    ),
    ("bf16", 6144, 3072): (
        "weight_major_tile_k_col_activation_tile_k_row_"
        "padded_compute_coltile16_rowbatch5"
    ),
    ("f32", 3072, 6144): (
        "weight_major_tile_k_col_activation_tile_k_row_"
        "padded_compute_coltile16_rowbatch5"
    ),
    ("f32", 3072, 9216): (
        "weight_major_tile_k_col_activation_tile_k_row_"
        "padded_compute_coltile8_rowbatch10"
    ),
}
# WPF-H7H is the retained Q5 source for the two divisible natural-M512 roles
# after complete-state, topology, and fixed/512/1K/4K qualification. H7G remains
# the exact complete-map rollback.
GGUF_Q5_F32_ORDERED_PREFILL_H7H_POLICY = {
    **GGUF_Q5_F32_ORDERED_PREFILL_H7G_POLICY,
    ("bf16", 3072, 1024): (
        "weight_major_tile_k_col_activation_tile_k_row_"
        "full_group_compute_coltile8_rowbatch4"
    ),
    ("bf16", 9216, 3072): (
        "weight_major_row_major_activation_tile_k_row_"
        "full_group_compute_coltile12_rowbatch8"
    ),
}
GGUF_Q5_F32_ORDERED_PREFILL_POLICY = dict(
    GGUF_Q5_F32_ORDERED_PREFILL_H7H_POLICY
)
# WPF-H5I introduced the shared serial F32 plane and ordered Q6 consumers.
# WPF-H5W retains exact weight-major rollback. WPF-H6E retains exact generic-
# shuffle activation-row rollback. WPF-H6U promotes DPP wave reduction on
# 142/143 selected calls after KL0 complete state, exact integrated topology,
# and positive one-queue fixed/512/1K/4K gates at unchanged workspace. F32 N72
# and long-K/wide-N misses retain the H5I/raw exact fallbacks.
GGUF_Q6_F32_ORDERED_PREFILL = True
GGUF_Q6_F32_ORDERED_PREFILL_POLICY = {
    ("bf16", 3072, 1024): (
        "weight_major_row_major_activation_tile_k_row_"
        "dpp_wave_reduction_coltile16_rowbatch5"
    ),
    ("bf16", 1024, 3072): (
        "weight_major_row_major_activation_tile_k_row_"
        "dpp_wave_reduction_coltile16_rowbatch4"
    ),
    ("f32", 3072, 72): "coltile8_rowbatch4",
    ("f32", 3072, 1024): (
        "weight_major_row_major_activation_tile_k_row_"
        "dpp_wave_reduction_coltile16_rowbatch5"
    ),
}
GGUF_Q6_F32_ORDERED_PREFILL_H6E_POLICY = {
    ("bf16", 3072, 1024): (
        "weight_major_row_major_activation_tile_k_row_"
        "coltile16_rowbatch5"
    ),
    ("bf16", 1024, 3072): (
        "weight_major_row_major_activation_tile_k_row_"
        "coltile16_rowbatch4"
    ),
    ("f32", 3072, 72): "coltile8_rowbatch4",
    ("f32", 3072, 1024): (
        "weight_major_row_major_activation_tile_k_row_"
        "coltile16_rowbatch5"
    ),
}
# WPF-H6U is the retained Q6 source after complete-state, integrated-topology,
# and selector-unset fixed/512/1K/4K publication; H6E remains exact rollback.
GGUF_Q6_F32_ORDERED_PREFILL_H6U_POLICY = {
    ("bf16", 3072, 1024): (
        "weight_major_row_major_activation_tile_k_row_"
        "dpp_wave_reduction_coltile16_rowbatch5"
    ),
    ("bf16", 1024, 3072): (
        "weight_major_row_major_activation_tile_k_row_"
        "dpp_wave_reduction_coltile16_rowbatch4"
    ),
    ("f32", 3072, 72): "coltile8_rowbatch4",
    ("f32", 3072, 1024): (
        "weight_major_row_major_activation_tile_k_row_"
        "dpp_wave_reduction_coltile16_rowbatch5"
    ),
}
GGUF_F32_ORDERED_PREFILL_QUANTS = frozenset(("gguf_q5_k", "gguf_q6_k"))
GGUF_F32_ORDERED_PREFILL_POLICIES = {
    "gguf_q5_k": GGUF_Q5_F32_ORDERED_PREFILL_POLICY,
    "gguf_q6_k": GGUF_Q6_F32_ORDERED_PREFILL_POLICY,
}
# Dense raw-IQ prefill route selection - the gfx1100 port of the gfx1151
# policy (UD route-plan item F). The W4A16 kernel body is the same
# source-lineage module (hip_gfx1100/quant/gguf_iq_wmma_prefill.hip)
# compiled for this arch, and the accuracy record behind the shipped
# four-quant set is the production-referenced scoring recorded beside the
# gfx1151 declaration: W4A16 passes every threshold in the calibrated
# 6.1 envelope (mean 0.000827, p95 0.004547, p99 0.012475, max 0.023513,
# no row over the 5e-2 ceiling) where the integer-MMQ alternative breaches
# the absolute maximum-row ceiling at 0.170390.
#
# min_rows is the integer route's measured crossover, kept shared so a route
# swap between the two variants carries no second variable; W4A16 has no
# 128-row padding and does not need the floor. On gfx1100 the crossover was
# re-measured with the row-conditional tiles: W4A16 wins at 8 rows on the
# wide shapes (1.10-1.15x) and from 12 on ffn_down/qkv.
#
# Q3_K, IQ2_S and IQ2_XS are routed through the hi+lo split path (2026-09-10
# unblock, gfx1100 lane): the WMMA products of fp16 operands are exact in
# the f32 accumulator, so a second pass over the fp16 rounding residual
# restores the weight to ~22 mantissa bits and the route's intrinsic error
# drops under the bf16 output floor (bf16-ULP flip rate 1.1% vs the unsplit
# 10.4%; the f32 k-chain is what remains). Unsplit, the route breached the
# calibrated mean (zbook: 0.001061, 6.1% over; gfx1100 random-token probe
# 1.05e-3 with one ceiling row). With the split, on natural self-generated
# prompts the delta vs the four-quant incumbent measures mean 4.8-6.7e-5
# and max <= 1.4e-3 (top-1 100%), 20x under the envelope; the split costs
# +7.5% leaf time on the affected quants only (the kernel is decode-bound;
# the originally routed four keep the single-pass path). Enabling Q3_K is
# worth ~+14% prefill on the K_M artifact.
_IQ_DENSE_W4A16_VARIANT = "dense_wmma_w4a16_prefill_bf16_bf16_out"
# Cooperative shared-LDS W4A16 owner (2026-09-10, XTX): one 256-thread
# block owns 32 output columns x 256 rows and decodes the weight slab into
# LDS once per K-block instead of once per 64-row tile, with a fused
# LDS codebook for the IQ4_XS nibble-to-value step. Bit-exact with the
# one-wave owner on every real tensor shape at rows 8..2048 (the
# per-element arithmetic and the K16 WMMA association are unchanged);
# measured 1.5-2.1x the one-wave owner at 128+ rows and 1.0-1.8x at 8-64
# rows on the XTX, ~44 TFLOPS vs the one-wave 28. Routed for IQ4_XS only
# (the census owner of 345.8ms of the 870.7ms K_M prefill wall, 39.7%);
# the other six W4A16 quants keep the one-wave owner pending their own
# fast decode paths (Q3_K/IQ2_S/IQ2_XS would also need the split path
# ported to the cooperative epilogue).
_IQ_DENSE_W4A16_COOP_VARIANT = "dense_wmma_w4a16_prefill_coop_bf16_bf16_out"
# 64-column cooperative owner (2026-09-10 sweep): doubling the columns per
# block halves the redundant activation traffic (every column-block re-reads
# the same x rows) and amortizes each a-fragment load over twice the WMMA
# work. Bit-exact with the one-wave owner and the 32-column cooperative
# owner; measured 1.4-1.6x the 32-column cooperative owner at 512-1024 rows
# (63-69 TFLOPS vs 44) and >= it at every measured row count down to 8
# (worst 0.97x, within noise). IQ4_XS routes here; the split quants cannot
# (two 34.8 KB slabs exceed the 64 KB LDS budget at 64 columns).
_IQ_DENSE_W4A16_COOP64_VARIANT = "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out"
# The admitted IQ4_XS prefill owner the fused pair is authorized to
# replace: an explicit contract, not a live-policy lookup (reading the
# live policy would let a pinned policy - an admission-gate incumbent
# arm - move both sides of the comparison and re-engage the dual in an
# arm that declares one-wave singles). The dual is bit-exact with this
# owner's single path (and, transitively, with the one-wave owner); it
# is NOT authorized to replace the strict GEMV or any other owner.
# Update in lockstep with the cooperative owners.
GGUF_IQ4_XS_ADMITTED_PREFILL_PAIR_VARIANT = (
    "dense_wmma_w4a16_prefill_coop64_bf16_bf16_out")
GGUF_IQ_DENSE_PREFILL_POLICY = {
    quant: {
        "min_rows": 8,
        "max_rows": 131072,
        "variant": _IQ_DENSE_W4A16_VARIANT,
    }
    for quant in ("gguf_iq4_xs", "gguf_iq3_xxs", "gguf_iq3_s", "gguf_iq4_nl",
                 "gguf_q3_k", "gguf_iq2_s", "gguf_iq2_xs")
}
GGUF_IQ_DENSE_PREFILL_POLICY["gguf_iq4_xs"]["variant"] = _IQ_DENSE_W4A16_COOP64_VARIANT
# IQ4_NL joins the 64-column cooperative owner (2026-09-10): an explicit
# fast path (one 18-byte block per 32-element sub-segment, d hoisted, LDS
# codebook) measures 2.0-2.2x the one-wave owner, bit-exact.
GGUF_IQ_DENSE_PREFILL_POLICY["gguf_iq4_nl"]["variant"] = _IQ_DENSE_W4A16_COOP64_VARIANT
# Q3_K and IQ3_S join the 32-column cooperative owner (the hi+lo split path
# needs two slabs and cannot widen to 64 columns): 1.4-1.5x the one-wave
# owner, bit-exact incl. the split arithmetic.
GGUF_IQ_DENSE_PREFILL_POLICY["gguf_q3_k"]["variant"] = _IQ_DENSE_W4A16_COOP_VARIANT
GGUF_IQ_DENSE_PREFILL_POLICY["gguf_iq3_s"]["variant"] = _IQ_DENSE_W4A16_COOP_VARIANT
# Per-artifact Q3_K admission (2026-09-10 review round 4). The Q3_K W4A16
# prefill owner's fp16 hi+lo split accumulates in a different association
# than the strict per-row GEMV: per-element products match, but ~1.2% of
# bf16 layer outputs flip exactly 1 ULP, and through 60 layers of MoE
# routing that class amplifies to a max-row KL of 5.3e-2 vs the incumbent
# on natural tokenized prompts (one position of the 18-prompt category
# suite; top-1 agreement preserved). UD-Q4_K_S measures max 5.1e-3 with the
# same route - its Q3_K tensors are the embedding-class roles - so the split
# is per artifact, not per quant: the K_M stamp excludes the Q3_K entry and
# its Q3_K prefill keeps the strict owner. Everything else in the shipped
# stack is bit-exact vs the incumbent once Q3_K reverts, so K_M qualifies
# with local32 decode and all cooperative owners intact. The next lever is
# a precision-preserving Q3_K owner (strict-association accumulation with
# shared decoded weights, or a higher-precision split representation);
# changing the cooperative geometry alone cannot help - coop32 vs one-wave
# is already bit-exact.
GGUF_IQ_DENSE_PREFILL_STRICT_SLOTS = {
    ("MOSTLY_Q4_K_M", "gguf_ud_q4_k_m"): ("layers.0.ffn_up",),
}
# Decode-side per-slot strict pins (2026-09-11, decode lever 2b): with all
# six dense-IQ quants on the local32 decode owner, UD-Q4_K_M's IQ3_S
# slots compound the family's accumulation-order tail past the 5e-2
# pooled max ceiling on the tokenized category suite - unpinned seed 7
# max 5.19e-2; pinning the three ffn_down slots still left seed 11 at
# 1.785e-1 (mixed_ja_en single-position outlier, p99 3.4e-3), so the
# ffn_gate slot joins the pin and UD-Q4_K_M's whole IQ3_S population
# (0.82 ms/tok, 4 launches) keeps the strict GEMV. UD-Q4_K_S - a
# different artifact identity - keeps the route (its IQ3_S population is
# 3.0 ms/tok, the campaign's largest remaining strict win). Prefill
# routing is a separate table and is unchanged by these pins.
GGUF_IQ_DENSE_DECODE_STRICT_SLOTS = {
    ("MOSTLY_Q4_K_M", "gguf_ud_q4_k_m"): (
        "layers.11.ffn_gate", "layers.14.ffn_down", "layers.15.ffn_down",
        "layers.17.ffn_down"),
}
# Dense raw-IQ decode owner (rows=1): the local32 IQ4_XS GEMV candidate.
# One wave per 8 output columns, each lane owning 8 contiguous K, two u32
# payload loads per column-block and a byte-indexed fused codebook LUT -
# measured 2.5-2.9x the strict GEMV per launch on every real shape of the
# UD-Q4_K_M artifact and 22.76 vs 17.57 tok/s end-to-end decode with the
# route enabled (2026-09-09, W7900).
#
# ROUTED (2026-09-10). The holdout record: the teacher-forced probe
# (scripts/gguf_iq_local32_decode_gate.py, 512-token contexts, 9 forced
# positions each, incumbent = this tree with the route disabled) was run
# with uniform-random token prompts, which the Q3_K unblock
# (20260909T160819Z) showed measure a prompt-sensitivity floor at ~1e-3
# that masks route differences - the random-token breaches (two seed means
# over 1e-3, one 5.85e-2 max row, seed 23 top-1 98.44%) were that floor,
# not route noise. On natural self-generated prompts (the model's own
# greedy output - the distribution the campaign's real prompts approximate)
# the route's delta vs the strict incumbent measures mean KL 1.3-4.0e-5,
# max <= 1.3e-3, and top-1 agreement 100% on all three held-out seeds
# including 23 - 25x under the calibrated mean envelope. The error is pure
# summation-order noise (per-element products are identical to the strict
# owner; only lane grouping differs). The definitive 162-row
# production-referenced gate on the gfx1151 fixture remains owed, same as
# the Q3_K enable. Shapes without a dense-IQ session, non-%8 outputs, and
# rows > 1 keep the strict GEMV.
GGUF_IQ_DENSE_DECODE_POLICY = {
    "gguf_iq4_xs": {"variant": "local32_gemv_bf16_bf16_out"},
    # IQ4_NL joins the local32 decode owner (2026-09-11, decode lever 2):
    # the sibling kernel shares the XS owner's geometry (byte 2+(k&15),
    # nibble (k>>4)&1 - each lane's 8 contiguous k span one nibble half
    # and one 8-byte payload window), so the same accumulation-order class
    # and the same gate obligations apply. Kernel-level agreement with the
    # strict GEMV on the real-tensor fixture matches the XS owner's class
    # (<= 5e-4 relative); the tokenized category suite is the admission
    # evidence (3 seeds, both artifacts).
    "gguf_iq4_nl": {"variant": "local32_gemv_bf16_bf16_out"},
    # The split/scale siblings join the local32 decode owner (2026-09-11,
    # decode lever 2b): IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS share the owner's
    # geometry - each lane's 8 contiguous k map to one 8-element slot (or two
    # 4-element grid slots) of a 32-element group - so the per-lane payload
    # is a handful of metadata bytes per column per 256-block. Grid staging
    # follows the strict kernel's own measurements (iq3_grid and
    # iq3_xxs_grid in LDS; iq2_s_grid stays __constant__). Elementwise
    # agreement with the strict GEMV is bit-exact (one-hot probes, all
    # blocks); the tokenized category suite is the admission evidence
    # (3 seeds, both artifacts).
    "gguf_iq3_s": {"variant": "local32_gemv_bf16_bf16_out"},
    "gguf_iq3_xxs": {"variant": "local32_gemv_bf16_bf16_out"},
    "gguf_iq2_s": {"variant": "local32_gemv_bf16_bf16_out"},
    "gguf_iq2_xs": {"variant": "local32_gemv_bf16_bf16_out"},
}
# Verifier sibling of the decode owner (2026-09-12). The multi-row target
# verifier reaches rows 2-6 for the same raw-IQ tensors; this routes them to
# the local32 geometry with one block owning the block's rows, sharing the
# weight decode. Each row's output is bit-identical to the rows == 1 owner's
# output for that row, so the sibling adds no arithmetic of its own - it is the
# same approximate owner the decode policy already admits, and it keeps the
# same per-slot strict pin below. The strict per-row GEMV stays registered and
# remains the owner for rows 1 and 7+ and wherever this policy is absent.
GGUF_IQ_DENSE_VERIFY_POLICY = {
    quant: {
        "min_rows": 2,
        "max_rows": 6,
        "variant": "local32_rows_gemv_bf16_bf16_out",
    }
    for quant in ("gguf_iq4_xs", "gguf_iq4_nl", "gguf_iq3_s", "gguf_iq3_xxs",
                  "gguf_iq2_s", "gguf_iq2_xs")
}
# Q3_K is W4A16-serviceable but deliberately NOT routed:
# adding all three measured 176.5 tok/s on gfx1151 but moved the mean
# 0.000827 -> 0.001061, 6% over the calibrated 1e-3 limit. See the gfx1151
# declaration and docs/UD-OPTIMIZED-ROUTE-PLAN.md for the unblock paths.
# LCP-2B removes the 512-token compact-MoE scheduler's per-layer scalar D2H
# boundary using a routing-independent tight padded-row upper bound. Larger
# selected-row shapes keep the exact scalar read until independently measured.
GGUF_COMPACT_WMMA_NO_READ_MAX_SELECTED_ROWS = 4096
# Clean W7900 LCP-4A transfer evidence admits the exact 256-thread
# BF16-hidden/F32-weight router-logits geometry for bulk prefill and decode.
GGUF_ROUTER_F32_BF16_HIDDEN_THREADS = 256
# Clean W7900 LCP-4B transfer evidence admits 128 threads for the bulk-prefill
# top-k selector. Decode keeps its independently selected launch geometry.
GGUF_PREFILL_ROUTER_SELECT_THREADS = 128
# Clean W7900 LCP-M2 transfer evidence admits one stream-ordered metadata
# preparation kernel in place of six synchronous H2D copies through 4K.
GGUF_PREFILL_DEVICE_METADATA_MAX_TOKENS = 4096
# Clean W7900 LCP-D2 correctness and 32K/64K/128K graph-decode gates admit the
# split-parallel gated reduction from 32K onward. Shorter contexts retain the
# single-launch serial reducer because the extra prepare launch is neutral/down.
GGUF_PAGED_ATTN_PARALLEL_REDUCE = True
GGUF_PAGED_ATTN_PARALLEL_REDUCE_MIN_CONTEXT = 32768
# LCP-M1 validates an aligned phase-liveness arena for the production Qwen35
# MoE prefill route. Diagnostic/F32 layouts retain dedicated allocations.
GGUF_PREFILL_SCRATCH_LIVENESS_ALIAS = True
# The qualified dense H5120 geometry has no MoE/shared-expert route, so those
# fields are omitted and the remaining phases reuse the proven arena plan.
GGUF_DENSE_PREFILL_SCRATCH_LIVENESS_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
        "min_rows": 1,
        # Short verifier/NextN arenas retain size-first coloring: moving the
        # long-row priority fields there corrupts the second target-logit row.
        "priority_min_rows": 4_096,
        # Long-row bulk layers consume the source hidden plane before writing
        # final FFN output, so one physical plane can serve both roles.
        "hidden_inplace_min_rows": 4_096,
        # Prefix-8 production oracle: duration>=5 reaches 372.375 MiB while
        # preserving root+128 IDs. Moving the next field (attn_out) diverges.
        "priority_min_live_stages": 5,
    },
}
# LCP-1 remains a separately registered diagnostic on gfx1100 because its
# architecture-local full-state and wall gate rejected automatic promotion.
GGUF_LINEAR_ATTN_CONV_PREFILL_AUTO_MODE = "baseline"
# XTX capacity campaign 2026-09-06: the retained >1K auto policy resolves a
# 4096-row full-attn query chunk, so every declared context at or below 4096
# sized the dense bulk-prefill scratch by the full declared context (~1 MiB of
# scratch per declared token measured on the W7900 at BF16 3,328->3,840 while
# the KV payload is 64 KiB/token). Bound session scratch rows to the retained
# 1024-row outer chunk the low-memory (52K+ on 24GB) and gfx1151 8K+ policies
# already use; prompts below 1,024 rows keep today's unchunked scratch. The
# 1,024 threshold also covers the d512 concurrency class (declared 1,280:
# N=4/5 warmup OOMs were unchanged with a 2,048-only threshold). Exactness:
# per-row full attention is independent of query batching and the GDN chunk
# sequence is unchanged (linear chunk already 1024); a 2,650-token greedy
# server request matched the uncapped route token-for-token on the W7900.
GGUF_DENSE_PREFILL_SCRATCH_ROW_CAP_POLICIES = {
    (QWEN35_DENSE_H5120_GEOMETRY, "MOSTLY_Q4_K_M"): {
        "min_capacity": 1_024,
        "max_rows_by_capacity": {
            1_024: 1_024,
        },
    },
}

# Concrete GGUF consumer layers this backend registers (UD-U1 F3 admission
# metadata).  A known target-arch name alone never qualifies an artifact: the
# cold-path admission preflight reads this declaration (bounded AST literal
# reader, no package import) and refuses any GGUF operation whose concrete
# consumer layer is not declared.  Parity-tested against the actual
# registration surface in tests/test_qwen35_gguf_consumer_surface_parity.py:
# every certified consumer key is registered under one of these layers on
# this backend, and every declared layer has real gguf registrations.
GGUF_CONSUMER_LAYERS: frozenset[str] = frozenset(
    {
        "linear",  # layout-aware GGUF linear dispatch (raw/pack8/T16/qmicro)
        "dense_gemv",  # dense bf16/f32 residents, native BF16-pointer owner
        "embedding",  # raw GGUF token-embedding lookup
        "rmsnorm",  # GGUF F32-weight RMSNorm
        "router_logits",  # MoE router F32/BF16-weight logits
        "gdn_recurrent_rmsnorm_gate",  # GDN chain (A_log/dt_bias F32 scalars)
        "gdn_prefill_recurrent",  # BF16-output prefill composite boundary
        "linear_attn_conv_decode",  # ssm_conv1d decode consumer
        "linear_attn_conv_prefill",  # ssm_conv1d prefill consumer
        "moe_linear",  # selected-expert GEMV (raw gguf_q*_k / IQ / T16 / X8)
    }
)

__all__ = [
    "LAGUNA_ACTIVATION_PACK_REUSE",
    "GGUF_CONSUMER_LAYERS",
    "GGUF_IQ_DENSE_PREFILL_POLICY",
    "GGUF_IQ_DENSE_PREFILL_STRICT_SLOTS",
    "GGUF_IQ_DENSE_DECODE_STRICT_SLOTS",
    "GGUF_IQ_DENSE_DECODE_POLICY",
    "GGUF_IQ_DENSE_VERIFY_POLICY",
    "LAGUNA_GLOBAL_SPLIT_MIN_LIVE",
    "LAGUNA_HEAD_KV_FUSION",
    "LAGUNA_GROUPED_GATE_UP_ROLE_VARIANTS",
    "LAGUNA_GROUPED_GATE_UP_VARIANT_ABIS",
    "LAGUNA_GROUPED_PAIR16_GATE_UP_VARIANTS",
    "LAGUNA_GROUPED_PAIR16_GATE_UP_VARIANT_ABIS",
    "LAGUNA_GROUPED_IQ_DOWN_VARIANTS",
    "LAGUNA_GROUPED_IQ_DOWN_VARIANT_ABIS",
    "LAGUNA_IQ2_GRID64",
    "LAGUNA_IQ3_C1_DOWN_SCHEDULE",
    "LAGUNA_IQ3_WAVE10_FUSED",
    "LAGUNA_MIXED_ATTENTION_PROJECTIONS",
    "LAGUNA_MIXED_LOCAL32_FIXED_METADATA",
    "LAGUNA_MIXED_Q6_FIXED_METADATA",
    "LAGUNA_PREFILL_DENSE_INITIAL_PREAPPEND_H6A_ROLE_VARIANTS",
    "LAGUNA_PREFILL_DENSE_INITIAL_PREAPPEND_H6W_ROLE_VARIANTS",
    "LAGUNA_PREFILL_DENSE_INITIAL_PREAPPEND_ROLE_VARIANTS",
    "LAGUNA_PREFILL_KV_PREAPPEND",
    "LAGUNA_PREFILL_MATRIX_ROWS",
    "LAGUNA_PREFILL_PREAPPEND_ROLE_VARIANTS",
    "LAGUNA_Q4_LM_HEAD_LOCAL32_FIXED_METADATA",
    "LAGUNA_Q5_FIXED_METADATA",
    "LAGUNA_Q5_F32_RESIDENT_GLOBAL_CACHE",
    "LAGUNA_Q5_SHARED_FIXED_METADATA",
    "LAGUNA_Q5_WAVE32X2_OUTPUT",
    "LAGUNA_Q5_WAVE32X2_QUERY_GATE",
    "LAGUNA_SELECTED_DOWN_MODE",
    "LAGUNA_SELECTED_GATE_UP_MODE",
    "LAGUNA_SPLIT_GATE_FUSION",
    "LAGUNA_SWA_DECODE_VARIANT",
    "LAGUNA_SWA_PREFILL_ROLE_VARIANTS",
    "LAGUNA_SWA_PREFILL_VARIANT",
    "LAGUNA_SWA_SPLIT_MIN_LIVE",
    "LAGUNA_SWA_SPLIT_TILE16_MIN_LIVE",
    "LAGUNA_SWA_SPLIT_WAVE_LOCAL",
    "GGUF_COMPACT_WMMA_NO_READ_MAX_SELECTED_ROWS",
    "GEMMA4_DECODE_GRAPH_CAPTURE_MAX_KEYS",
    "GGUF_DECODE_GRAPH_MIN_REPLAY_STEPS",
    "GGUF_DECODE_GRAPH_SUBMISSION_POLICIES",
    "GGUF_GDN_INDEXED_SINGLETON_DECODE",
    "GGUF_GDN_PREFILL_AUTO_MODE",
    "GGUF_GDN_PREFILL_AUTO_MODES_BY_QUANT_SHAPE",
    "GGUF_GDN_PREFILL_EXACT_MODE",
    "GGUF_LINEAR_ATTN_CONV_PREFILL_AUTO_MODE",
    "GGUF_PAGED_ATTN_PARALLEL_REDUCE",
    "GGUF_PAGED_ATTN_PARALLEL_REDUCE_MIN_CONTEXT",
    "GGUF_PREFILL_DEVICE_METADATA_MAX_TOKENS",
    "GGUF_PREFILL_ROUTER_SELECT_THREADS",
    "GGUF_PREFILL_SCRATCH_LIVENESS_ALIAS",
    "GGUF_DENSE_PREFILL_SCRATCH_LIVENESS_POLICIES",
    "GGUF_DENSE_PREFILL_SCRATCH_ROW_CAP_POLICIES",
    "GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS",
    "GGUF_Q4_K_M_SERVER_PLAIN_AR_MAX_ACTIVE_REQUESTS_BY_MAX_SEQUENCE_LENGTH",
    "GGUF_Q4_K_M_PREFILL_DECODE_POLICY",
    "GGUF_Q4_K_M_MAX_PREFILL_CHUNK_TOKENS",
    "GGUF_Q4_K_M_SINGLE_REQUEST_CHUNKS_BY_GEOMETRY",
    "GGUF_Q4_K_M_FAIR_PREFILL_BURST_CHUNKS",
    "GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS",
    "GGUF_Q4_T16_SELECTED_PREFILL_AUTO_MODE",
    "GGUF_F32_ORDERED_PREFILL_POLICIES",
    "GGUF_F32_ORDERED_PREFILL_QUANTS",
    "GGUF_Q5_F32_ORDERED_PREFILL",
    "GGUF_Q5_F32_ORDERED_PREFILL_H5Y_POLICY",
    "GGUF_Q5_F32_ORDERED_PREFILL_H7G_POLICY",
    "GGUF_Q5_F32_ORDERED_PREFILL_H7H_POLICY",
    "GGUF_Q5_F32_ORDERED_PREFILL_POLICY",
    "GGUF_Q6_F32_ORDERED_PREFILL",
    "GGUF_Q6_F32_ORDERED_PREFILL_H6E_POLICY",
    "GGUF_Q6_F32_ORDERED_PREFILL_H6U_POLICY",
    "GGUF_Q6_F32_ORDERED_PREFILL_POLICY",
    "GGUF_Q5_T16_GROUPED_ROWS8_C8_POLICY",
    "GGUF_Q5_T16_SELECTED_PAIRREUSE_MIN_ROWS",
    "GGUF_DENSE_Q4_QMICRO_T16_GATE_UP",
    "GGUF_DENSE_Q4_T16",
    "GGUF_Q4_T16_PHYSICAL_C1_ROWTILE_ROWS",
    "GGUF_Q4_T16_PHYSICAL_C1_ROWTILE_SHAPES",
    "GGUF_Q4_T16_PHYSICAL_SINGLE_WAVE_SHAPES",
    "GGUF_T16_NATIVE_ROWTILE_VARIANTS_BY_QUANT",
    "GGUF_T16_NATIVE_ROWTILE_SINGLE_WAVE_BY_QUANT",
    "GGUF_Q4_T16_GROUPED_PAIR_ROWS6_POLICY",
    "GGUF_Q4_T16_GROUPED_ROWS8_C5C6_POLICY",
    "GGUF_Q4_T16_PHYSICAL_SINGLE_WAVE_MAX_ROWS",
    "GGUF_Q4_T16_PHYSICAL_SINGLE_WAVE_MAX_ROWS_BY_SHAPE",
    "GGUF_Q4_T16_PHYSICAL_SHARED_B_ROW64_SHAPES",
    "GGUF_Q4_T16_PHYSICAL_SHARED_B_ROW64_ROWS",
    "GGUF_SHARED_TARGET_CHECK_COSTS",
    "GGUF_Q4_T16_BF16_MEASURED_OWNERS",
    "GGUF_Q5_T16_BF16_MEASURED_OWNERS",
    "GGUF_AUTO_MTP_DRAFT_COSTS",
    "GGUF_AUTO_MTP_RESTS_BEFORE_PLAIN",
    "GGUF_Q4_T16_F16_MEASURED_OWNERS",
    "MUSE_GLIMMER_DECODE_GEMV_WAVES",
    "GGUF_SPECDEC2_PRODUCTION_PHYSICAL_PROMPT_STREAMING",
    "GGUF_SPECDEC2_PRODUCTION_PHYSICAL_EXTRA_ROWTILE_SHAPES",
    "GGUF_SPECDEC2_PRODUCTION_PHYSICAL_Q5_ROWTILE_ROWS",
    "GGUF_SPECDEC2_PRODUCTION_PHYSICAL_Q6_ROWTILE_ROWS",
    "GGUF_SPECDEC2_PRODUCTION_PHYSICAL_Q6_MIXED_ROWTILE_CHUNKS",
    "GGUF_SPECDEC2_PRODUCTION_PHYSICAL_Q6_MIXED_ROWTILE_SHAPES",
    "GGUF_SPECDEC2_PRODUCTION_PHYSICAL_EXACT_ROWTILE_ROWS",
    "GGUF_SPECDEC2_EXACT_C7_TARGET_ROWS_POLICY",
    "GGUF_SPECDEC2_EXACT_C8_TARGET_ROWS_POLICY",
    "GGUF_SPECDEC2_TARGET_VERIFY_PAD_ROW_COUNTS",
    "GGUF_MAPPED_HOST_TOKEN_EMBEDDING_C1",
    "GGUF_MAPPED_HOST_TOKEN_EMBEDDING_C1_GGML_TYPES",
    "GGUF_PRIVATE_C1_SMALL_WEIGHT_ARENA_POLICIES",
    "GGUF_PRIVATE_C1_DECODE_SCRATCH_ARENA_POLICIES",
    "GGUF_DENSE_PAIR_SILU_DECODE_POLICIES",
    "GGUF_FULL_ATTN_QK_POSTPROCESS_DECODE_POLICIES",
    "GGUF_C8_Q5_RAW_MMQ_SSM_OUT",
    "GGUF_Q6_DP4A_GROUPED_TARGET_REQUEST_COUNTS",
    "GGUF_DENSE_Q5_T16_SSM_OUT",
    "GGUF_NORM_RESIDUAL_DECODE_POLICIES",
    "GGUF_ROUNDED_NORM_RESIDUAL_DECODE_POLICIES",
    "GGUF_DENSE_Q5_T16_H5120",
    "GGUF_DENSE_Q6_T16_QMICRO_PLANAR",
    "GGUF_DENSE_T16_F16_ROCBLAS_PREFILL_POLICIES",
    "GGUF_Q4_T16_F16_ROCBLAS_PREFILL_POLICIES",
    "GGUF_Q4_T16_UNEQUAL_PAIR_PREFILL_POLICIES",
    "GGUF_Q5_T16_F16_ROCBLAS_PREFILL_POLICIES",
    "GGUF_Q6_PLANAR_EXACT_PREFILL_VARIANTS",
    "GGUF_Q6_T16_F16_ROCBLAS_PREFILL_POLICIES",
    "GGUF_T16_F16_ROCBLAS_MAX_ROWS_BY_QUANT_SHAPE",
    "GGUF_T16_F16_ROCBLAS_PAIR_ONLY_POLICIES",
    "GGUF_T16_F16_ROCBLAS_VARIANT_POLICIES",
    "GGUF_T16_NATIVE_ROWTILE_MAX_ROWS_BY_QUANT",
    "GGUF_T16_C1_VARIANTS_BY_QUANT_SHAPE",
    "GGUF_T16_SELECTED_C1_VARIANTS_BY_QUANT_SHAPE",
    "GGUF_LINEAR_RESIDUAL_MAX_ROWS_BY_QUANT",
    "GGUF_Q5_T16_SELECTED_QWEN_TILE8",
    "GGUF_Q6_T16_SELECTED_PAIRREUSE_MIN_ROWS",
    "GGUF_Q6_LM_HEAD_MAX_CHUNK",
    "GGUF_SHARED_SLOT_AR_PHYSICAL_WIDTHS",
    "GGUF_PACKED_PREFILL_FINAL_OUTPUT_MASK",
    "GGUF_SPECDEC2_MTP2_C1",
    "GGUF_SPECDEC2_MTP2_PHYSICAL",
    "GGUF_SPECDEC2_MTP2_PHYSICAL_C1",
    "GGUF_MTP_CONFIDENT_EXTRA_DRAFTS",
    "GGUF_MOE_STAGE_VERIFY_ROWS",
    "GGUF_MOE_VERIFY_BULK_ATTENTION",
    "GGUF_Q8_T16_VERIFY_ROWTILE8",
    "GGUF_Q4_DUAL_SILU_PREFILL_ROW48_MAX_ROWS",
    "GGUF_SPECDEC2_MTP2_PHYSICAL_WIDTH_DEPTHS",
    "GGUF_SPECDEC2_PHYSICAL_PROMPT_STREAMING_POLICIES",
    "GGUF_SPECDEC2_NATIVE_TARGET_GRAPH_MAX_CONTEXT",
    "GGUF_SPECDEC2_NATIVE_TARGET_MAX_CONTEXT",
    "GGUF_SPECDEC2_NATIVE_TARGET_CAPACITY_FFN_KINDS",
    "PARO_SPECDEC2_MTP2_C1",
    "PARO_SPECDEC2_MTP2_C4",
    "PARO_GREEDY_GRAPH_MIN_STEPS",
    "GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS",
    "GGUF_Q8_T16_DUAL_SPLIT_THREADS_BY_SHAPE",
    "GGUF_Q8_T16_DECODE_ROWTILE_ALL",
    "GGUF_Q8_T16_DECODE_ROWTILE_MIN_ROWS",
    "GGUF_Q8_T16_PREFILL_TWO_WAVE",
    "GGUF_Q8_T16_PREFILL_TWO_WAVE_MAX_TOKENS",
    "GGUF_RAW_K_PREFILL_COLTILE2_SHAPES",
    "GGUF_RAW_K_PREFILL_COLTILE_SUPPORTED",
    "GGUF_RAW_K_PREFILL_GENERIC_ROLE_VARIANTS",
    "GGUF_RAW_K_PREFILL_H7C_ROLE_VARIANTS",
    "GGUF_RAW_K_PREFILL_H7I_ROLE_VARIANTS",
    "GGUF_RAW_K_PREFILL_ROLE_VARIANTS",
    "GGUF_RAW_K_PREFILL_ROWBATCH",
    "GGUF_RAW_K_PREFILL_ROWBATCH_SUPPORTED",
    "GGUF_RAW_K_PREFILL_VARIANT",
    "GGUF_C2_PACKED_PREFILL_MAX_ROWS",
    "GGUF_ROUTER_F32_BF16_HIDDEN_THREADS",
]


def register_vibevoice_kernels():
    from hipengine.kernels.hip_gfx1100.vibevoice.registered import register_vibevoice_kernels as register_shared
    register_shared('hip_gfx1100')


def register_vibevoice_q4_kernels():
    from hipengine.kernels.hip_gfx1100.vibevoice.q4 import register_vibevoice_q4_kernels as register_q4
    register_q4('hip_gfx1100')


def register_timesfm_kernels():
    from hipengine.kernels.hip_gfx1100.timesfm.registered import register_timesfm_kernels as register_shared
    register_shared("hip_gfx1100")


register_timesfm_kernels()
register_vibevoice_kernels()
