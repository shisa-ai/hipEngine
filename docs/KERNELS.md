---
status: current
owns: Kernel source catalog, model/quant and registry mappings, arithmetic variants, and fused fallback map.
---
# Kernel catalog

Kernel families, source locations, and what they do. Keep each description to
one short sentence. Implementation history, measurements, tuning decisions,
and work-in-progress notes belong in `worklog/entries/` or `benchmarks/results/`,
not here. General porting/runtime guidance lives in
[LESSONS-LEARNED.md](LESSONS-LEARNED.md); architecture-specific guidance lives in
[RDNA3-TUNING-GUIDE.md](RDNA3-TUNING-GUIDE.md). Validation rules live in
[OPTIMIZATION.md](OPTIMIZATION.md).

Paths are relative to the backend directory shown in each section. Device
sources generally have same-name Python build and launch wrappers. Exact
variants and backend availability are defined by the kernel registry and
backend packages, not this catalog.

The gfx1151 Flash-Next UD-Q4_K_XL production profile selects guarded Q8
block-scale WMMA, exact QSA-prefill grouping and verified ordered QSA decode
through `hipengine/generation/qwen4_exp_profiles.py`. Exact grouped/risk-repair owners,
register-state GDN and mapping-only PLE advice remain active. Legacy FP16 Q8
selected-WMMA, dense MMQ/iu8, GR iu8, tiled GDN and DP4A remain registered
but are not defaults for this profile.
Q4_K_M profile selection is unchanged; raw-pointer and KVLiveSpans ABIs are
unchanged.

Dense gfx1151 Q4T16 gate/up prefill selects the existing fused row48 owner
at rows33-48 (`GGUF_Q4_DUAL_SILU_PREFILL_ROW48_MAX_ROWS=48`), row64/row128
above that band, and the registered unfused chain as fallback. The
Qwen3.8-27B Q4_K_M qualification is in
`benchmarks/results/2026-09-12-gfx1151-qwen38-row48-prefill-retained.json`.

## Backend and source map

```text
hipengine/kernels/
├── registry.py                 # (backend, layer, quant, variant)
├── backends.py                 # Backend package loading and selection
├── cpu_reference/              # NumPy oracles
├── hip_gfx1100/                # HIP device sources and Python wrappers
│   ├── attention/              # Attention and key/value cache operations
│   ├── convert/                # Casts and row gathers
│   ├── dispatch/               # Native launch dispatch
│   ├── fused/                  # Composite and elementwise operations
│   ├── gemma4/                 # Gemma 4 layers, attention, rotary, router, experts
│   ├── linear/                 # Dense projections and output heads
│   ├── linear_attn/            # Convolution and gated delta recurrence
│   ├── moe/                    # Routing, grouping, and expert combination
│   ├── norm/                   # Normalization
│   ├── quant/                  # Quantized projections and format conversion
│   ├── rotary/                 # Rotary transforms
│   ├── runtime/                # Device state and launch batching
│   ├── sampling/               # Token sampling
│   ├── speculative/            # Drafting, acceptance, and state commit
│   ├── evie/, surya/, vision/  # Vision and OCR
│   ├── vibevoice/              # Speech encoders, decoders, and diffusion
│   ├── yue2/                   # Music-generation attention, solver, and audio decoder
│   ├── timesfm/, timesfm3/     # Forecasting
│   ├── wmma/                   # Matrix-tiled PARO projections
│   └── smoke/                  # Build/runtime probes
├── hip_gfx1151/                # Peer registrations for shared gfx11 sources
├── host_x86/                   # AVX2 kernels that work beside a GPU backend
├── cuda_sm120a/                # Independent CUDA sources and wrappers
│   ├── attention/, encoder/   # Maple/Moonshine attention and speech encoder
│   ├── fused/, linear/, norm/ # Decoder operations
│   ├── moe/, quant/           # Expert operations and packed projections
│   └── smoke/                 # Build/runtime probes
└── cuda_sm86/                  # Scaffold
```

| Backend | Source ownership | Model/family coverage |
| --- | --- | --- |
| `cpu_reference` | Python/NumPy oracles | Shared primitives and model references |
| `hip_gfx1100` | Native HIP sources | Qwen/PARO/GGUF, Laguna, Maple, Moonshine, speech, vision, forecasting, speculation |
| `hip_gfx1151` | Shared HIP sources, peer registrations | Supported subsets of the gfx11 families |
| `cuda_sm120a` | Native CUDA sources | Maple, Moonshine, and shared helpers |
| `cuda_sm86` | Package scaffold | No device kernels |

## Registry-layer map

Keys are `(backend, layer, quant, variant)`. This table groups layer names;
individual variants and storage formats remain defined in their wrappers.
Paths below refer to the HIP source families unless a backend is named.

| Layer family | Source family | Operation |
| --- | --- | --- |
| `cast_*`, `gather_f32_rows_by_i32id` | `convert/` | Convert or gather rows. |
| `rmsnorm`, `add_rmsnorm`, `head_rmsnorm` | `norm/rmsnorm`, `fused/gguf_ops` | Normalize activations. |
| `paro_rotate1/2/3`, `partial_rotary`, `split_qgate` | `rotary/` | Rotate activations and split query/gate planes. |
| `dense_gemv`, `linear`, `linear_pair/triple/quad` | `linear/`, `quant/` | Project dense or quantized weights. |
| `pack8_gemv`, `selected_*pack8_gemv`, `pack8_gemm` | `quant/paro_awq_gemv` | Project PARO packed weights. |
| `lm_head`, `lm_head_argmax`, `argmax`, `topk` | `linear/lm_head` | Project or select output tokens. |
| `router_select+cast` | `moe/router` | `fp32` composite with fused `default` and `strict_unfused` variants sharing the pointer ABI; the strict chain runs router selection followed by BF16 conversion. |
| `router_logits`, `router_select`, `router_topk_*` | `moe/router` | Select experts and route weights. |
| `moe_group_*`, `moe_gather_packed_hidden`, `moe_*tile_map` | `moe/group_scatter` | Group and pack expert work. |
| `moe_linear`, `moe_linear+weighted_sum` | `quant/gguf_*` | Project selected experts and combine outputs. |
| `moe_ffn_selected` | `quant/paro_moe_ffn_fused`, `quant/gguf_q4_k_moe_ffn_fused` | Execute a fused expert feed-forward chain. |
| `weighted_sum`, `shared_gate_combine` | `fused/paro_combine` | Combine expert outputs. |
| `embedding` | `quant/gguf_q6_k_embedding`, `quant/gguf_iq_dense` | Look up quantized token rows. |
| `activation_quant`, `weight_pack` | `quant/gguf_*` | Prepare packed projection operands. |
| `paged_kv_write`, `paged_kv_copy` | `attention/paged_kv_write` | Update paged caches. |
| `full_attn_*`, `paged_attn_*` | `attention/paged_attn_decode` | Compute attention. PARO's `bf16_context_batch_c1_exact_paro_spans` selects the c1-exact body on both HIP backends; the shared `bf16_context_batch_c1_exact_spans` selects c1-exact on gfx1100 and fixed256 on gfx1151 for GGUF. |
| `full_attn_prefill` / `gguf_qwen35` / `flash_prefill_wmma_bf16_head_major` | `attention/flash_prefill_wmma` | 16 Q / 2 KV head, D256 causal prefill on gfx11 WMMA. Four wave pairs pack two query tokens and all eight GQA heads into 16 rows; each pair splits D256 into two 128-dim waves that exchange QK partials in LDS, run online softmax in FP32 and accumulate FP32 PV output. Reads the contiguous head-major BF16 KV scratch and serves both long chunks and short prompt-tail rows. |
| `dms_*` | `attention/dms_compact*` | Maintain and attend over compact caches. |
| `linear_attn_*conv_*`, `gdn_*recurrent*` | `linear_attn/` | Update convolutional and recurrent state. |
| `qsa_*` | `attention/qwen4_exp_qsa` | Select blocks and compute sparse attention. |
| `sampler`, `mtp_draft_topk` | `sampling/sampler` | Sample tokens or select draft candidates. |
| `dflash_*`, `speculative_accept_commit`, `mtp_nextn_*` | `speculative/` | Propose, verify, and commit draft tokens. |

## CPU reference

Source: `hipengine/kernels/cpu_reference/`. These are NumPy reference operations.

| Source | Purpose |
| --- | --- |
| `ops.py` | Shared projection, normalization, rotary, attention, quantization, recurrent-state, and expert operations. |
| `dflash2.py` | Dynamic convolution, candidate selection, attention, and rotary operations for DFlash2. |
| `dms.py` | Compact key/value cache packing, eviction, and attention. |
| `evie.py` | Evie vision and language operations. |
| `laguna.py` | Laguna attention, routing, feed-forward, and draft-model operations. |
| `maple.py` | Ternary/affine4 projections, attention, and expert operations. |
| `moonshine.py` | Moonshine decoder projections, normalization, attention, and cache operations. |
| `moonshine_encoder.py` | Moonshine encoder convolution, normalization, and attention. |
| `muse_glimmer.py` | Muse Glimmer sandwich-norm decoder: QK-norm, interleaved RoPE/NoPE, sigmoid gate, SwiGLU, scale+softcap head. |
| `muse_glimmer_vision.py` | Muse Glimmer ViT: patchify, bilinear position resize, window permutations, LayerNorm, 2D interleaved RoPE, masked attention, pixel-shuffle, erf-GELU projector. |
| `qwen2.py` | Qwen2 decoder operations. |
| `qwen4_exp.py` | Qwen4Exp branch mixing, positional embeddings, sparse attention, recurrence, and experts. |
| `gemma4_vision.py` | Gemma 4 image encoder, spatial pooling, standardization and text projection. |
| `surya.py` | Surya OCR vision and text operations. |
| `timesfm.py` | TimesFM 2.5 normalization, attention, patch processing, and forecasting. |
| `timesfm3.py` | TimesFM 3.0 sequence/variate attention and multivariate forecasting. |
| `vibevoice_asr.py` | VibeVoice speech-recognition operations. |
| `vibevoice_tts.py` | VibeVoice speech-generation operations. |
| `vibevoice_tts_diffusion.py` | VibeVoice diffusion-head operations. |
| `yue2.py` | YuE2 normalization, rotary, attention, solver, and audio-decoder reference operations. |

## HIP gfx11

Device sources: `hipengine/kernels/hip_gfx1100/`.
`hipengine/kernels/hip_gfx1151/` registers supported shared sources for native
gfx1151 compilation; it does not enable every gfx1100 variant.

| Functional family | Source / wrapper | Principal registry layers and quants | Stable notes |
| --- | --- | --- | --- |
| Cast and gather | `convert/cast.{hip,py}`, `convert/gather.{hip,py}` | `cast_*` (`bf16`, `fp16`, `fp32`, scaled rows); `gather_f32_rows_by_i32id` | Explicit low-precision boundaries and row gathers; no framework tensors in device ABI. `bf16_copy_strided_rows` interleaves row blocks for NextN embedding/hidden fusion. |
| RMSNorm | `norm/rmsnorm.{hip,py}`, `fused/gguf_ops.{hip,py}` | `rmsnorm`, `add_rmsnorm`, `add_rmsnorm_f32`, `head_rmsnorm` (`bf16`, `w4_paro`, `gguf_f32_weight`) | Qwen weights use delta semantics; PARO out variants use direct norm weights; GGUF F32-weight variants retain exact generic fallbacks. |
| Rotary/prelude | `rotary/paro_rotate.{hip,py}`, `rotary/qwen35_rotary.{hip,py}` | `paro_rotate1/2/3`, `paro_rmsnorm_rotate2`, `partial_rotary`, `head_rmsnorm+partial_rotary`, `split_qgate` | BF16/FP16 PARO rotation and Qwen partial-RoPE/head-normalization families. |
| Dense projection and head | `linear/dense_gemv.{hip,py}`, `linear/dense_small_n.{hip,py}`, `linear/lm_head.{hip,py}` | `dense_gemv`, `dense_dual_gemv`, `linear_pair`, `linear+residual`; `router_logits`; `lm_head`, `lm_head_argmax`, `argmax`, `topk` | Dense fallback/auxiliary projection plus deterministic final reductions. BF16 hidden/weight GEMV has both BF16 and unrounded F32 outputs, including the strict full-logit BF16-GGUF head route. The 2-8 row BF16 WMMA owner splits K across eight warps for `out`, `f32_out`, and `f32_hidden_f32_out` projections and the BF16-weight router adapter. |
| PARO AWQ projection | `quant/paro_awq_gemv.{hip,py}` | `pack8_gemv`, `dual_pack8_gemv`, `selected_*pack8_gemv`, `pack8_gemm`, rotate/SiLU composites (`w4_paro`) | Strided/transposed, BF16/FP16, selected-expert, fused-W4 prefill, and small-row routes. |
| PARO Marlin-K | `quant/paro_marlin_k.{hip,py}` | `marlin_k_gemv` (`w4_paro`) | c=1 replacement layout; pack8 alias remains available to prefill/fused projections. |
| PARO compact WMMA | `wmma/paro_awq_wmma.{hip,py}` | `awq_wmma` (`w4_paro`, `bf16`) | Compact/non-compact selected gate/up and down prefill; exact GEMV routes remain fallback. |
| W8A16 projection/shared expert | `quant/w8a16_linear.{hip,py}` | `w8a16_linear` (`w8a16`, `w4_paro`) | Single/multi-row lowp projection and shared-expert helper variants. |
| Router/select | `moe/router.{hip,py}` | `router_logits`, `router_select`, `router_topk_shared`, `router_topk_split_shared` | BF16/FP16/F32 hidden/weight combinations; deterministic top-k and shared-gate routes. The BF16-hidden/F32-weight binding uses `qwen35_router_logits_bf16_f32w` with 256 threads by default; direct 512-thread comparisons pass `threads=512`. The Qwen4Exp multirow F32 owner preserves dense FMA/reduction order while reusing each weight across four rows: rows508 primitive wall is 3.767→1.911 ms and clean p508 is 89.689→91.121 tok/s with exact logits/state/tasks; c1 and the registered `f32_hidden` route remain fallback. Library handle is hoisted into a module cache (`_router_library()`) so per-launch host cost stays a plain ctypes call (~15 us) instead of re-running `build_qwen35_router(load=True)` (~34 us/call with a pinned session compiler version). |
| MoE grouping and packing | `moe/group_scatter.{hip,py}` | `moe_group_count/prefix/scatter`, `moe_group_compact`, `moe_gather_packed_hidden`, `moe_wmma_tile_map`, `moe_mmq_tile_map` | Stable count/prefix/scatter and compact tile metadata; generic and `w4_paro`. |
| MoE prefill orchestration leaf | `moe/prefill.py` | `moe_prefill` (`w4_paro`) | Registered wrapper composition for selected-expert prefill. |
| Whole selected-expert FFN | `quant/paro_moe_ffn_fused.{hip,py}` | `moe_ffn_selected` (`w4_paro`) | Rotate → gate/up → SiLU → down-rotate → down projection megakernel; primitive chain remains fallback. |
| c1 native dispatcher | `dispatch/moe_c1_dispatch.{hip,py}` | C function-table dispatcher (not a registry layer) | Contracts Python launch overhead while invoking registered/raw function pointers; does not replace component kernels. |
| SiLU/rotation primitives | `fused/paro_silu.{hip,py}` | `silu_mul_dual`, `silu_mul_separate`, `silu_mul_dual_rotate`, `silu_mul_pair_rotate` | Primitive and fused activation/down-rotation boundaries coexist; separate BF16 SiLU permits exact in-place replacement of its gate plane. |
| MoE combine/tail | `fused/paro_combine.{hip,py}` | `weighted_lanes_sum`, `weighted_sum`, `shared_gate_combine`, residual/RMSNorm composites | BF16/FP16/F32 values with FP32 route weights/gates; explicit primitive fallbacks are registered. Qwen4Exp prefill uses exact token-local BF16 batch siblings for compact top-10 weighted sum and shared-gate combine (gfx1151 reduced three-row traces: 1,963/1,403 ns); c1 primitives remain unchanged. |
| Hy4 checked dense prefill (gfx1151) | `quant/gguf_k_gemv.{hip,py}` | `linear` / `gguf_q8_0` / `coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out` | Uses 32-bit offsets for complete four-row tiles whose offsets fit signed 32-bit bounds. Incomplete tiles and larger offsets use the generic tiled kernel; single-token projections keep the pack8 kernel. |
| Hy4 resident attention output (gfx1151) | `quant/gguf_k_gemv.{hip,py}` | `linear` / `gguf_q8_0` / `coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out` | Reuses weights across eight rows for complete 32-token attention output chunks at the supported projection widths; other shapes keep the dense selector. |
| Hy4 implicit attention heads (gfx1151) | `quant/gguf_k_gemv.{hip,py}` | `linear` / `gguf_q8_0` / `head_fourrows_f32`, `head_pairrows_f32` | Reuses decoded weights across complete four-token tiles. Singleton and incomplete tiles use the paired kernel; unsupported geometry uses selected Q8_0. Preserves FP32 reduction order and token-major output. |
| Hy4 prefill attention output (gfx1151) | `speculative/mtp_nextn.{hip,py}` | `elementwise` / `fp32` / `mul` | Reuses the FP32 multiply between Q8_0 value and output projections. The host supplies sigmoid factors. Incomplete tiles and unsupported geometry use the host multiply. |
| Hy4 paired expert routes (gfx1151) | `quant/gguf_q4_k_gemv.{hip,py}` | `linear` / `gguf_q4_k` / `selected_wavecol_pairrows_f32` | Shares Q4_K weight reads and dequantization across two prefill routes to the same expert. Uses scalar header loads from a base computed once per wave32, lane-shift reduction, and separate loops for routes with and without a partner for aligned K=1536 projections with power-of-two route fanout. Other aligned inputs use vector header loads and shuffle reduction; unaligned inputs use byte loads. Aligned power-of-two fanout uses shifts rather than division. Writes results in the original route order; the single-route wave-column kernel is the fallback. |
| Hy4 single-route expert decode (gfx1151) | `quant/gguf_q4_k_gemv.{hip,py}` | `linear` / `gguf_q4_k` / `selected_wavecol_uniform_fixed_gemv_f32_f32_out` | Uses scalar loads for aligned headers on wave32 and fully unrolls the six-block loop at K=1536. Other aligned widths keep the dynamic loop; unaligned weights and singleton prefill use byte loads. |
| Hy4 routed Q4_K decode (gfx1151) | `hip_gfx1151/hy4_expert_i8.{hip,py}` | `linear` / `gguf_q4_k` / `selected_dot4_decode_f32` | Production and fast use signed integer dot products for 1,536-input expert projections. Each 32-input group has an FP32 activation scale. Gate and up projections share one activation conversion and apply SwiGLU before storing the result. Strict uses separate FP32-input projections. |
| Hy4 dense Q8 decode (gfx1151) | `hip_gfx1151/hy4_expert_i8.{hip,py}` | `linear` / `gguf_q8_0` / `dense_panel_dot4_group16_decode_f32` | Production and fast quantize each 16-input group once and compute signed integer dot products with FP32 scales and accumulation. Compatible query/gate and feed-forward gate/up pairs share one input conversion and projection grid. Strict and projections without panels use raw weights. |
| Hy4 packed dense Q8 prefill (gfx1151) | `hip_gfx1151/hy4_expert_i8.{hip,py}` | `linear` / `gguf_q8_0` / `dense_panel_i8_wmma_prefill_f32_f32`, `dense_panel_single_i8_wmma_prefill_f32_f32` | Strict uses three activation planes. Production and fast use one signed int8 plane with an FP32 scale per 32 inputs. Each 16-column Q8_0 panel stores all 512-byte code blocks followed by their FP16 scales in input order. |
| Hy4 routed sum (gfx1151) | `hip_gfx1151/hy4_routed_sum.{hip,py}` | `moe_weighted_sum` / `fp32` / `ordered` | Reduces token-major expert outputs in route order, with separate FP32 multiply and add. Feeds the routed up projection without a host copy; NumPy is the fallback. |
| GGUF 256-tile dense prefill (gfx1151) | `hip_gfx1151/gguf_tile256_prefill.{hip,py}` | `linear` / `gguf_iq4_xs`, `gguf_iq4_nl`, `gguf_q4_k_t16_v1`, `gguf_q5_k_t16_v1` / `dense_tile256_prefill_fp16_in_bf16_out`; `linear_pair_silu` / `<gate>+<up>` / same variant | One 1024-thread group stages 256 output columns and 256 FP16 activation rows in LDS and multiplies them with 32 waves; the pair form alternates gate and up columns and stores the SiLU product. Adapted from gufo (MIT). Bit-identical to the FP16-input T16 and cooperative IQ owners, which remain the fallback below `GGUF_TILE256_PREFILL_MIN_ROWS` and at other shapes. |
| Hy4 grouped expert and per-head prefill (gfx1151) | `hip_gfx1151/hy4_expert_i8.{hip,py}` | `linear` / `gguf_q4_k` / `grouped_i8_wmma_prefill_f32_f32`, `linear` / `gguf_q8_0` / `grouped_i8_wmma_prefill_f32_f32`; direct launcher: `hy4_expert_stage_i8` | Projects expert routes and per-head Q8_0 key and value projections on the wave32 int8 WMMA unit in tiles of 16 rows of one expert or head, two tiles per wavefront. Q4_K nibbles and Q8_0 codes are the exact int8 weights; activations are split into three int8 planes per 32-element block (residual about 127^-3 of the block maximum), and each sub-block's scale and minimum are applied in FP32. `hipengine/runtime/hy4_expert_plan.py` builds expert tiles on the host from the route ids a chunk already reads back; the per-head plan is regular and needs no per-layer host work. The grouped int8 kernel remains the Q4_K fallback. For packed Q8_0 key and value weights, `head_panel_i8_wmma_prefill_f32_f32` uses three planes and `head_panel_single_i8_wmma_prefill_f32_f32` uses one in `production` and `fast`. The grouped kernel reads raw weights when panels are unavailable. Decode and small chunks retain their existing paths. |
| Hy4 grouped Q4_K expert prefill (gfx1151) | `hip_gfx1151/hy4_expert_super.{hip,py}` | `linear` / `gguf_q4_k` / `grouped_superblock_wmma_prefill_f32_f32`; direct launcher: `hy4_expert_stage_super` | Strict multiplies two FP16 activation parts by exact scaled weight codes. Production and fast use one part for `single_part_superblock_f32` and `single_part_swiglu_f32`. Both accumulate in FP32 over each 256-value superblock and apply the full minimum correction. Uses raw GGUF weights and a 16-row tile plan. Tiles with up to eight live rows omit the upper row group; empty tiles do no work. Full 512-row chunks use `moe_gate_up` / `gguf_q4_k` / `grouped_superblock_swiglu_f32` to share activation reads across gate and up, writing clamped SwiGLU directly. In the down projection, one wave shares decoded weights across adjacent even/odd tiles when the first is full, the second is nonempty and both are contiguous rows of the same expert. Other chunks use separate gate/up projections and activation, with one down tile per wave. |
| Shared-row verify projections (gfx1151) | `hip_gfx1151/hy4_expert_i8.{hip,py}`, `hip_gfx1151/hy4_glue.{hip,py}` | `linear` / `gguf_q8_0` / `dense_panel_dot4_rows_decode_f32`, `head_panel_dot4_rows_decode_f32` (per head, 1 to 8 rows); `linear` / `bf16` / `dense_shared_rows_f32` | Project 2 to 8 rows with one read of each weight, for the verify pass of speculative decoding. Q8_0 rows are bit-identical to the one-row panel kernel; BF16 rows accumulate in FP32. |
| INT4 group-128 routed experts (gfx1151) | `hip_gfx1151/int4_g128_expert.{hip,py}` | `linear` / `int4_g128` / `selected_gemv_f32_f32_out`, `selected_dot4_decode_f32`, `selected_dot4_shared_rows_f32` (up to 8 tokens, one read per distinct expert), `grouped_fp16_wmma_prefill_f32`; `moe_gate_up` / `int4_g128` / `grouped_fp16_wmma_swiglu_f32`; direct launchers: `int4_g128_stage`, `int4_g128_gather`, `int4_g128_route_tiles`, `int4_g128_weighted_sum` | Reads the checkpoint's symmetric INT4 codes without requantization: `[n][k/2]` code bytes, then `[n][k/128]` BF16 scales per expert. There is no zero point, so no sum correction. Prefill stages FP16 activations with one power-of-two scale per 256 values and runs 16-row expert tiles on the FP16 matrix unit. Each row is staged once, not once per route: up to 1,024 rows the gate/up kernel picks its rows from that copy, larger chunks gather them into expert order first. All rows of an expert take the same columns together, so weights are read once. Gate and up can write the packed input of the down projection, which can write FP16 for the weighted sum over a token's routes. Decode quantizes each 32-input group to int8 once and uses signed dot products, with optional fused gate/up SwiGLU. The FP32-activation projection is the strict variant. |
| Ternary GGUF products (gfx1151) | `hip_gfx1151/ternary_g128.{hip,py}` | `linear` / `gguf_u27_1`, `gguf_t3_2`, `gguf_u9_2` / `selected_gemv_i8_f32`, `dense_rows_i8_f32`, `dense_i8_wmma_prefill_f32`, `grouped_i8_wmma_prefill_f32`, `expand_bf16_panel`; direct launchers: `ternary_stage`, `ternary_rotate_panel` | Reads TernaryNet's packed balanced-ternary weights without requantization. Rows are rotated (signs, then a normalized Hadamard transform per 512 or 1024 values) and quantized to int8 with one FP32 scale per 128 values. Decode uses unsigned dot products with a sum correction, and shares a wave between 4 or 8 rows for the two expert formats; prefill unpacks weights to int8 for the matrix unit in tiles of 128 rows by 128 columns, and in tiles of up to 128 sorted rows of one expert. Integer sums are exact within a 128-weight group and accumulate in FP32. `expand_bf16_panel` unpacks a matrix for `nemochonk_bf16_tile_product_packed`, which dense products use from 1024 rows. |
| Hy4 prefill scores (gfx1151) | `hipengine/kernels/hip_gfx1151/attention/hy4_value.{hip,py}` | `attention_score` / `fp32` / `strided_fp32`, `strided_fp16_acc32`, `wmma_score_fp16_acc32` | Strict reads FP32. Production and fast pack FP16 operands once per chunk for matrix instructions, using rocBLAS for unsupported layouts. All paths accumulate and store FP32 scores and leave cached keys unchanged. |
| Hy4 tiled value product (gfx1151) | `hipengine/kernels/hip_gfx1151/attention/hy4_value.{hip,py}` | `attention_value` / `fp32` / `wmma_fp16_acc32` | Production and fast prefill pack probabilities and latent values into FP16 tiles in session scratch. Keys that no query sees are packed as zeros, because they would change how neighbouring products round. Matrix instructions accumulate in FP32. The cache stays FP32. |
| Hy4.1 vision tower, also NemoChonk's and Gemma 4's packed products (gfx1151 and gfx1100) | `hipengine/kernels/hip_gfx1151/vision/hy4_vision.{hip,py}` | `vision_pack`, `vision_linear`, `vision_product`, `vision_gated`, `vision_attention`, `vision_norm`, `vision_add`, `vision_merge` / `fp16` / `wmma_fp16_acc32` | Matrix operands are FP16, accumulation and stored activations FP32. Attention computes scores twice instead of storing them: a sampled sweep sets each query's softmax origin, the full sweep applies it, and a group repeats when a peak lies above FP16 headroom. It takes heads of 65 to 80 and 113 to 128 channels; the NemoChonk and Gemma 4 towers use it too, and `vision_gated` computes either SiLU or exact tanh GELU. Strict encodes with the FP32 reference in `cpu_reference/hy4_vision.py`. |
| NemoChonk first expert matrix, up to 64 rows (gfx1151 and gfx1100) | `hipengine/kernels/hip_gfx1151/nemochonk.hip` | direct launcher: `NemochonkGlue.mxfp4_grouped_relu2` | A lane computes a whole output row, in groups of 128 rows. The inputs, which all rows share, lie in scalar registers, so the waves load only weights, four strips of 32 columns at once. In passes of up to 128 routes, up to four rows with the same expert share the loads. |
| NemoChonk second expert matrix, up to 64 rows (gfx1151 and gfx1100) | `hipengine/kernels/hip_gfx1151/nemochonk.hip` | direct launcher: `NemochonkGlue.mxfp4_grouped_accum` | The activation leaves about one hidden value in seven, and the kernel loads only the columns of those. The matrices lie by column in tiles of 256 rows and 32 columns (`kNemoTileRows`), in VRAM and in RAM. Each of a product's four chains lists its columns, then loads 16 at a time. In passes of 2 to 8 rows, two rows with the same expert share the loads. Same bits as a product over all columns. |
| NemoChonk experts on the CPU (any GPU with experts in RAM) | `hipengine/kernels/host_x86/mxfp4_experts.{cpp,py}` | direct launcher: `HostExperts` | AVX2 twin of the small-row MXFP4 expert kernels, bit for bit. It reads the same layout and also skips the columns of zero activations. For up to eight tokens, requests and sums pass through a mailbox in coherent host memory (`nemo_split_routes`, `nemo_join_experts` in `hip_gfx1151/nemochonk.hip`). In larger batches the host reads each block's routes, gives the CPU the experts with few rows, and `nemo_place_sums` puts their sums beside the GPU's. Without AVX2, FMA and F16C the GPU copies missing experts into its pool first. |
| Hy4 full FP32 value product (gfx1151) | `hipengine/kernels/hip_gfx1151/attention/hy4_value.py` | `attention_value` / `fp32` / `full_strided_solution` | Selects a rocBLAS strided GEMM for 512 queries and keys, latent width 512, key width 576 and 32 or 64 heads. Other layouts, library builds and unsupported solutions use ordinary FP32 strided GEMM. |
| Hy4 masked sink softmax (gfx1151) | `hip_gfx1151/attention/hy4_sink_softmax.{hip,py}` | direct launcher: `hy4_sink_softmax` | One block per (head, token) row over absolute sequence positions: scale, causal/sliding-window mask, sink-aware max/sum, in-place normalize. Consumes rocBLAS strided-batched scores for multi-token chunks of the device-resident forward; single-token decode uses `hy4_decode_attention`, and NumPy `mla_attend` remains the host-session path. |
| Hy4 one-pass prefill attention (gfx1151) | `hip_gfx1151/attention/hy4_fused.{hip,py}` | `attention_prefill` / `fp32` / `shared_history_fused_fp16_acc32`; direct launchers: `fused_attention`, `fused_selected_attention`, `index_history`, `rope_queries` | Production and fast prefill of 32 or more rows with 576-wide keys, and of any number with INT4 experts. Scores, sink softmax and values run in one pass over FP16 tiles with FP32 accumulation, without a stored score matrix. Part of a packed batch keeps the row pitch of the batch. Past 2,048 tokens each query reads its own selected groups, ranked by `index_history` with FP16 products. Up to 4,096 groups it reads each row of scores once to find the 511 best; longer rows sample a lower bound first, and ties fall back to a full search. The packed history is kept between the 512-token pieces of a chunk, and a short tail packs only the groups it selects. Other shapes use the score, softmax and value kernels. |
| Hy4 dense FP16 prefill (gfx1151) | `hip_gfx1151/hy4_dense_fp16.{hip,py}` | `linear` / `gguf_q8_0` / `panel_fp16_wmma_prefill_f32`; direct launchers: `dense_stage`, `dense_packed` | Production and fast prefill of 32 or more rows, and of any number with INT4 experts, so that the last tokens of a prompt can join the chunk before them. Q8_0 codes go into FP16 mantissas by byte permutes and multiply packed FP16 activations with one power-of-two scale per row. Outputs can stay packed for the next kernel. FP32 weights (the router) are converted to FP16 before a product of more than 32 rows. Smaller chunks and projections without panels use the int8 kernels. |
| Hy4 sparse history (gfx1151) | `hip_gfx1151/hy4_glue.{hip,py}` | direct launchers: `hy4_sparse_history`, `hy4_sparse_mask`, `hy4_sparse_gather` | Rank completed four-token groups by weighted positive query scores, breaking ties by earlier position. Keep 511 groups and the current tail. Prefill masks scores; decode gathers keys. |
| Hy4 device-resident glue (gfx1151) | `hip_gfx1151/hy4_glue.{hip,py}` | direct launchers: `hy4_hc_gate`, `hy4_rms_rows`, `hy4_build_query`, `hy4_write_keys`, `hy4_decode_query_key` (combines both for singleton decode), `hy4_swiglu`, `hy4_muladd`, `hy4_argmax_sum`, `hy4_router_topk`, `hy4_engram_delta`, `hy4_indexer_project`, `hy4_indexer_pool`, `hy4_sink_softmax_rows`, `hy4_embed_q8_0`, `hy4_gate_mul`, `hy4_copy_rows`, `hy4_add`, `hy4_f32_gemv`, `hy4_decode_attention` | FP32 ops that keep activations on the device between projections in `hipengine/runtime/hy4_device.py`: the hyper-connection gate fused with its residual add (in prefill it can add two residuals, keep the streams in FP16 and pack its result for the next product), stable expert routing, Engram and indexer updates, an FP32 router GEMV, and single-token sink attention. Per-element expressions reproduce the NumPy reference order; block reductions reorder FP32 sums. |
| Paged KV write/copy | `attention/paged_kv_write.{hip,py}` | `paged_kv_write`, `paged_kv_copy` (`bf16`, PARO/GGUF, INT8 layouts) | All attention-visible writes consume complete `KVLiveSpans`; includes BF16 and supported INT8 storage formats. The FP32→BF16 family includes shared-cache prompt rows with one explicit logical position/table per row for Qwen4Exp prefill; a reversed-page gfx1151 fixture traces at 8,376 ns. |
| Gemma BF16 attention | `gemma4/gemma4_attention.{hip,py}` | masked ungated prefill/decode, strict class, owned global-score class, and key-sliced flash decode | Head dimensions 256/512 move logits to stream-owned global scratch when the resident row exceeds 64 KiB. Query batches of at most four bound per-layer global scratch; the existing 256-lane denominator and ordered V chains are unchanged. The strict class/block routes remain the short-context arithmetic oracle. Flash decode splits the key range into per-slice `(m, l, o)` partials and combines them; the slice count is the smallest one whose per-block LDS logits fit 64 KiB, raised to the occupancy target when that already fits. A one-token decode takes flash from 1024 keys, and from 256 keys when the plan selects the `gemma4_flash` decode variant. The `gemma4_flash_long` variant raises the count to one slice per 128 keys (at most 1024) past 8192 keys and equals `gemma4_flash` below. Under either flash variant a 2-16 row verify block is one flash launch over the block's key range, each row bounded by its own mask row; outside a graph capture a group kernel serves up to 16 query rows per block (eight sliding or two global tokens) sharing each slice's K and V loads, with one thread per query-key dot product (production arithmetic). Other head geometries keep their resident LDS capability bound. |
| Muse Glimmer attention | `attention/muse_glimmer_decode_attention.{hip,py}`, `attention/muse_glimmer_flash_prefill.{hip,py}` | direct launchers (not registry layers): `muse_glimmer_decode_attention_shared`, `muse_glimmer_decode_attention`, `muse_glimmer_qk_norm_rope_kv_append`, `muse_glimmer_add_rmsnorm_rmsnorm`, `muse_glimmer_flash_prefill` | 32Q/2KV/D128 contiguous BF16 KV. AR decode and the exact DFlash verify block share `muse_glimmer_decode_attention_shared`: one wave per query token packs the KV head's 16 Q heads into the WMMA row dimension, every staged 16-key K/V tile serves all heads and rows, and keys are cut into absolute 64-key splits owned round-robin by 64 blocks per KV head, then merged by the (optionally sigmoid-gated) combine. Absolute splits make a verify row bit-identical to the decode step at its position. `muse_glimmer_decode_attention` is the earlier scalar key-split kernel (4 Q heads per block, per-row K/V reads); no runtime path uses it. Flash prefill is WMMA GQA-packed (eight query tokens per tile) with whole-range tiles, a different association from decode. |
| Muse Glimmer DFlash draft attention | `attention/muse_glimmer_draft_attention.{hip,py}` | direct launcher: `muse_glimmer_draft_flash_attention` | 32Q/8KV/D128 (4:1 GQA) non-causal windowed WMMA block-flash for the drafter's block rows over the injected-context window. Each staged 16-key K/V tile is shared across the block's query rows; the WMMA row dimension packs the GQA Q heads. Mask is `key > position - window` with no causal upper bound (block rows attend later block rows, per DFlash non-causal token mode). A production flash route (online softmax), not bit-exact; the exact target verify keeps DFlash IDs == true AR. Replaces the scalar Gemma4 block kernel, whose window>0 path causal-trimmed the block. |
| Full/paged attention | `attention/paged_attn_decode.{hip,py}` | `full_attn_decode/prefill`, `paged_attn_decode/prefill`, `full_attn_gate_mul` | Contiguous and paged, batched, GQA, split-K, gated reduce, and supported INT8 KV variants. Dense gfx1151 short-c1 profiles bind the registered fixed256 reference or `bf16_context_batch_threads1024_spans` production variant. Per-token/head INT8 includes a row-batched 24Q/4KV/D256 split-K producer plus explicitly strided BF16 gated reducer; the c1 leaf remains registered as its numerical fallback, and the gfx1100 Qwen3.8-27B artifact qualifies the batch variant to physical c4 with the c1 leaf as the registered fallback above that width. gfx1151 Qwen3.5-0.8B rows1/8Q/2KV/D256 selects generic split-K3+fused BF16 gate at cap514-641. The private-c1 exact leaf is the fixed256 body at 256 threads (strict exact default) with a parameterized `fixed256_threads_spans` probe at runtime block width; gfx1151 promotes 1024 threads (T2 non-exact, execution-profile gate-passed) via `GGUF_SHORT_C1_BATCH_ATTN_THREADS`. Dense H5120/L64/24Q/4KV/D256 selects the BF16 grouped-GQA split producer from context 4096; shorter contexts and unsupported shapes/backends retain the generic producer. INT8 per-token/head decode registers `wmma_i8_gqa_splitk_spans` and the BF16/FP16 gated `wmma_i8_gqa_splitk_gate_{bf16,fp16}_spans` variants; the scalar `gqa_splitk_*` leaves remain the strict fallback. | Native BF16-gated prefill uses owned global score scratch when its context-sized shared allocation would exceed 64 KiB; bounded query batches reuse the split partial-output arena without changing the parent reduction order. The explicit `causal_gqa_gate_bf16_global_scores` variant also permits parent-parity checks at short contexts. INT8 per-token/head includes a row-batched 24Q/4KV/D256 split-K producer with an explicitly strided BF16 gated reducer; the c1 leaf remains its registered numerical fallback. |
| AOTriton adapter | `attention/aotriton_wrap.py`, `attention/aotriton.py` | `full_attn_prefill` (`w4_paro`, `gguf_qwen35`) | Optional library adapter; native raw-pointer paths remain available. |
| Linear-attention Conv | `linear_attn/conv.{hip,py}` | `linear_attn_*conv_decode/prefill`, chain/tree and snapshot composites | Decode, segmented prefill, verifier tree/chain, and state-snapshot variants. |
| Linear-attention GDN | `linear_attn/gdn.{hip,py}` | `linear_attn_prefill_prepare`, `gdn_*recurrent*`, RMSNorm/gate/rotate/cast/snapshot composites | Exact schedules retain FP32 recurrent state; segmented, chain/tree, snapshot, and decode-order writers cover prefill, verifier, and multi-request selected commit, with optional FP32 state-row journals, direct BF16 handoffs, and an exact FP32 output tap. FP16-state (FP32 accumulation) and gfx1151 cluster/chunked compact-peer variants are explicit opt-ins or capability selections that always retain an FP32 fallback. |
| Runtime state | `runtime/state.{hip,py}` | token embedding, positions/metadata, graph record/commit, scalar state, profiling wall-clock marker, `mtp_draft_token_index/w4_paro/remap_prefix_tail_i64` | Device-side graph/verify bookkeeping, indexed row state, token publication, and profiling-only steady-clock boundaries. The int64 draft-index map keeps prefix IDs and maps compact extra rows to global IDs in place; invalid indices become −1. |
| Sampling | `sampling/sampler.{hip,py}` | `sampler`, `mtp_draft_topk` | Greedy/temperature/top-k helpers and bounded draft top-k. Full-vocabulary `sorted_rows_i32` uses 256-key tile sorting, parallel merging and FP64 scans of FP32 weights; the original temperature/top-p variants remain registered strict fallbacks. Caller-owned scratch is `rows * (24*vocab + 8*ceil(vocab/256))` bytes. gfx1151 correctness and trace evidence are in `tests/test_gpu_sampler_full_vocab.py` and the fast-sampling worklog; gfx1100 hardware transfer is unverified. |

### Conversion, normalization, and rotary

| Source | Purpose |
| --- | --- |
| `convert/cast.hip` | Convert floating-point storage formats and scale rows. |
| `convert/gather.hip` | Gather rows by integer index. |
| `norm/rmsnorm.hip` | Root-mean-square normalization and residual/head variants. |
| `norm/inkling2_controller.hip` | Inkling loop-controller input (`input`: RMS and concatenate) and gated blend with RMS normalization (`blend_norm`). GGUF `fast` and `production` use both for multi-row controller merges; `input_direct` and `blend_norm_direct` are the same kernels over input, message and weight rows that stay where they are; `project_direct` takes the projections of one decode row for `fast` and `production`, the input norms and the down, forget and gain products of up to three controllers in two launches, whose sums follow the block trees where the unfused chain follows rocBLAS. Rows of several sessions share its weight reads and keep their bits; `host_blend_norm` is the host expression that `strict` keeps. |
| `norm/inkling2_residual.hip` | Inkling residual-stack steps: `row_rms`, `row_norm_mul`, `row_add` and the depth read `residual_read`. GGUF `fast` and `production` use the fused `residual_update` (add, stack row and read in one launch) and `row_norm_mul_group` (one or three input norms in one launch), each with the separate kernels' arithmetic. |
| `norm/inkling2_attention_prepare.hip` | Inkling attention input preparation: per-head L2 clip with an optional scale and log position factor (`clip`) and per-head RMS normalization (`rms`). GGUF `fast` and `production` use `group` for resident block attention, one launch holding the query clip, key clip, value normalization and relative clip of a row with the separate kernels' arithmetic; `host_clip` is the host expression that `strict` keeps. |
| `rotary/paro_rotate.hip` | PARO rotations and fused normalization/rotation. |
| `rotary/qwen35_rotary.hip` | Qwen partial rotary embeddings and query/gate splitting. |
| `fused/gguf_ops.hip` | GGUF normalization, head rotary, and attention-gate composites. |

### Dense projections and expert operations

| Source | Purpose |
| --- | --- |
| `linear/dense_gemv.hip` | Dense matrix-vector projections and paired/residual variants. On gfx1151, `dense_gemv / bf16 / k2048_rowtile8_col2_f32_hidden_f32_out` reuses weights across eight prompt rows and FP32 activations across two output columns. It loads eight BF16 weights at a time when aligned to 16 bytes and uses scalar loads otherwise. Both cases preserve the logical 256-thread reduction. The fallback is `k2048_rowtile8_f32_hidden_f32_out` when the two-column variant is unavailable. |
| `linear/dense_small_n.hip` | 2-8 row BF16 projections through RDNA3.5 BF16 WMMA. Each 256-thread CTA owns a 16-column output tile; eight warps split K in coalesced 128-byte weight chunks, stage the activation tile once per chunk in shared memory, and reduce their WMMA partial tiles in shared memory without atomics. Registers `small_n_w8_bf16_bf16_out`, `small_n_w8_bf16_f32_out`, and `small_n_w8_f32_bf16w_f32_out` under `dense_gemv/bf16`, plus `small_n_w8_bf16_hidden` under `router_logits/bf16`. |
| `linear/lm_head.hip` | Vocabulary projection, argmax, and top-k reductions. |
| `quant/paro_awq_gemv.hip` | PARO packed 4-bit projections and selected-expert variants. |
| `quant/paro_marlin_k.hip` | PARO decode projection using the Marlin-K layout. |
| `wmma/paro_awq_wmma.hip` | Matrix-tiled PARO prefill projections. |
| `quant/w8a16_linear.hip` | 8-bit-weight, 16-bit-activation projections and shared-expert helpers. |
| `quant/paro_moe_ffn_fused.hip` | Fused PARO selected-expert feed-forward chain. |
| `moe/router.hip` | Expert router logits, top-k selection, and shared gates. |
| `moe/group_scatter.hip` | Group expert assignments and pack rows and tile metadata. |
| `moe/prefill.py` | Compose selected-expert prefill operations. |
| `dispatch/moe_c1_dispatch.hip` | Dispatch single-token expert operations through native function pointers. |
| `fused/paro_silu.hip` | SiLU activation/product and fused down-projection rotation. |
| `fused/paro_combine.hip` | Combine routed/shared experts with residual and normalization variants. |

### Attention and state

| Source | Purpose |
| --- | --- |
| `attention/paged_kv_write.hip` | Write and copy paged key/value caches. |
| `attention/paged_attn_decode.hip` | Dense/paged attention for decode and prefill, including quantized caches. |
| `attention/inkling2_target_attention.hip` | Inkling FP32 attention and ring commits over explicit live spans. GGUF `fast` and `production` use `block_sigmoid` to evaluate the raw gate in committed projected prefill, `block_table_sigmoid` to also read the relative bias from device-resident score rows and a lag table, and `block_table_waves`, which gives one 32-lane group to each (row, KV head) with the same results up to rounding and sends other shapes to `block_table_sigmoid`; `block` takes a host-computed gain. `block_table_wmma` shares 16 KV rows across 32 prompt rows for aligned D128, relative width 16, up to four query heads per KV head and capacity ≥16. It uses FP16 matrix operands, FP32 accumulation, bias and cache storage. Shorter blocks and other shapes fall back through `block_table_waves`. |
| `attention/inkling2_split_attention.hip` | Inkling FP32 decode attention over explicit live spans. The `split` variant accumulates values in slot order; GGUF `fast` uses `split_chunked` for at least 513 live slots, with the same score kernel and a parallel value pass; `production` keeps `split` there. `decode_table_sigmoid` serves one resident row in slot order, bit-exact with `block_table_sigmoid` at one row. At 513 or more live slots on capture or eager execution, `production` uses `decode_table_chunked` for shapes outside the fused route. |
| `attention/inkling2_flash_decode.hip` | `decode_table_flash` computes lag bias, scores and weighted values for 64 slots per block without a global score matrix. The merge includes the sink once and applies the sigmoid gate. Production uses it at 513 or more live slots with 128-wide heads, 16 relative channels and aligned query and key buffers. Above 1,024 slots of capacity, a block shares each key and value across three query heads for 3:1 grouped attention with 16-byte-aligned values. Four waves reduce 16 values each, then combine their sums in shared memory. Other layouts schedule adjacent blocks by head. Both schedules require the split count to fit the grid’s Y dimension; otherwise the grid runs by split. For ordinary production graph decode with auto KV and at least 8,192 prompt rows, `pack_prefix` converts complete 64-row tiles of eligible dense 3:1 banks to FP16 after prefill. Separate grids read the immutable prefix and FP32 tail into the same FP32 partials. Local rings stay FP32. Packing reuses the original allocation and temporarily needs one half-width array. |
| `attention/aotriton.py`, `attention/aotriton_wrap.py` | Adapt the optional AOTriton attention library. |
| `attention/dms_compact.hip` | Select, pack, append, and attend over compact key/value caches. BF16 split attention uses the generic grouped producer on gfx1151 and the wave-group6 producer on gfx1100 at supported geometry. |
| `attention/dms_compact_int8.hip` | Pack, append, and attend over compact INT8 key/value caches. |
| `linear_attn/conv.hip` | Causal convolution with prefill, decode, and state snapshots. |
| `linear_attn/gdn.hip` | Gated delta recurrence, output normalization, and state snapshots. |
| `runtime/state.hip` | Device token, position, graph, and commit bookkeeping. |
| `sampling/sampler.hip` | Greedy and probabilistic token sampling and draft top-k selection. |
| `sampling/shortlist.hip` | The tokens near the best score of each row and the weight of the whole row, for draws on the host. |
| `smoke/smoke_add.hip` | Vector addition for build/runtime smoke tests. |

### GGUF projections and quantization

| Source | Purpose |
| --- | --- |
| `quant/gguf_k_gemv.hip` | Raw Q5_K, Q6_K, and Q8_0 projections, including `linear / selected_grouped_row4_gemv_bf16_bf16_out` for grouped Q5_K/Q6_K expert rows, `linear / selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out` for four-column K512 expert down on gfx1151, with ordered DPP wave reductions (falls back to the four-column shuffle kernel, then to the one-column reuse kernel), `linear / selected_k512_block_t32_decode_bf16_bf16_out` for exact singleton Qwen4 Q5_K/Q6_K expert down on gfx1151 (K512/N2048, eight routes, 256 experts; falls back to `selected_pack8_gemv_bf16_bf16_out`), `linear / selected_k2048_block_t32_decode_bf16_bf16_out` for exact Q5_K singleton gate/up on gfx1151 (one wave per output, K2048/N512, eight routes, 256 experts; falls back to `selected_k2048_dpp_decode_bf16_bf16_out`), and `linear / vocab_pack8_gemv_f32_f32_out` for the exact single-row Q6_K vocabulary projection. `linear / gguf_q8_0 / group_pack8_rows_f32_f32_out` runs one to five projections of 2 to 8 FP32 rows in one launch, each row with the bits of `pack8_gemv`; Inkling 2 uses it for the steps of several requests. |
| `quant/gguf_k_gemv.hip` | On gfx1151, `linear / gguf_q6_k / selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out` uses four-row, eight-column tiles for grouped K512/N2048 expert down with 256 experts. The `selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out` variant assigns adjacent output columns to adjacent lanes for stores. For sorted rows it checks complete tiles once and loads each row's four BF16 values before accumulation; it checks the last partial tile separately. Mapped rows retain per-row checks. If the coalesced variant is unavailable, dispatch falls back to the original eight-column variant. Both keep the ordered FP32 reduction and BF16 output. |
| `quant/gguf_k_gemv.hip` | On gfx1151, `linear / gguf_q5_k / selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out` alternates shared-memory buffers for sorted K512/N2048 expert-down prefill with 256 experts and at least 8,192 routed rows. It handles complete eight-row tiles with a single bounds check and uses adjacent lanes to store adjacent columns. It keeps the ordered FP32 reduction and falls back to `selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out`. |
| `quant/gguf_k_gemv.hip` | FP32 selected Q8_0 slices and their eight-column tile. Q5_K and Q8_0 expose individual-route and four-route expert tiles under `moe_linear`. Both tiles can read one activation row per token and reuse activation loads across two outputs for wide, even dimensions. |
| `quant/gguf_nvfp4_gemv.hip` | Raw GGUF NVFP4 FP32 projections with post-dot scaling. The `moe_linear/gguf_nvfp4` selected variants use individual routes (including a register-based FP4 table) or four routes of the same expert, writing in route order. The shared-input tile reads one activation row per token for gate/up prefill. Both tiled variants skip trailing padded routes and reuse activation loads across two or four output rows for wide, aligned matrices. For wide widths divisible by 32, the repeated-input tile uses eight output rows. `linear/gguf_nvfp4/gemv_f32_f32_out` addresses one matrix. Device-routed Inkling decode uses `selected_shared_situ_f32_f32_out` for single-token NVFP4 gate/up: one wave computes both halves of a column, applies the per-route scale, and writes the activated row. The unfused chain uses `selected_shared_register_fp4_f32_f32_out` followed by `split_activation_device`. The down projection still uses the per-route selected variant. |
| `quant/gguf_nvfp4_q8_dot.hip` | Blockwise Q8 activation packing and signed integer dot products for raw NVFP4 experts. Inkling GGUF `fast` packs one shared input row for supported single-token, eight-route gate/up projections and fuses split activation into packing for the 1152-to-2304 down projection. The counted variants share packed gate/up and down weights across two to four independent decode rows while keeping the single-row Q8 arithmetic. The FP32 projection remains the strict fallback; the device-routed Inkling path uses the FP32 selected variants instead of this chain, and `production` does not select this chain. |
| `quant/gguf_nvfp4_selected_wmma.hip` | Grouped WMMA projection of raw NVFP4 experts for Inkling prompt blocks of 192 or more rows. Routes arrive grouped by expert; a block of eight wave32 covers 256 output columns by 64 grouped rows around one activation tile in shared memory, each wave its own 32 columns, NVFP4 is dequantized to FP16 in registers, activations are FP16 in one value or a high plus a residual part, accumulation is FP32, and the expert's outer scale is applied on store. The grouped schedule comes from the host or, when the block's routes are selected on the device, from `route_schedule_kernel` in the same file. The same kernel reads Q5_K and Q8_0 banks, with each weight in a high and a residual FP16 part and a third product for the activation high by the weight residual. Inkling GGUF `fast` and `production` select it for prompt blocks of 192 or more rows on NVFP4, Q5_K and Q8_0 banks; the FP32 tiles remain the strict selection. |
| `quant/inkling2_short_conv.hip` | Inkling visit-local short convolution. `projected_dynamic` consumes per-head tap projections in place; the scalar and block variants accept expanded taps and cover provisional updates. A block of several rows gives one thread to each (row, channel) and commits the history from the untouched input afterwards, so it writes into an output of its own; one row runs the serial kernel, which may write over the input. The two sum in the same order and are bit for bit equal. The one-row `residual` variant adds the residual that follows the convolution in the same launch, bit for bit with the convolution and then `inkling2_row_add`; GGUF `fast` and `production` use it for the FFN output convolution of a decode row. |
| `quant/inkling2_experts.hip` | Inkling packed expert projections and pointwise operations. GGUF uses `ordered_mix_exact` for separately rounded FP32 multiply/add in route order. The unfused `fast` and `production` chains apply `split_activation_device` between the selected gate/up and down projections without transferring intermediates; `strict` uses `split_activation_host`. `replicate_row` writes one FP32 activation row once per route for a selected projection that has no shared-input variant. |
| `quant/gguf_q3_k_gemv.hip` | Raw Q3_K selected-expert projections. |
| `quant/gguf_q4_k_gemv.hip` | Raw Q4_K projections, including FP32 selected slices, eight-column tiles, wave-per-column tiles, and paired, activation, and residual composites. On gfx1151, `linear / selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out` uses one wave per output for singleton gate/up with eight selected routes, 256 experts, K2048 and N512. It keeps the logical-128 reduction and BF16 rounding of the two-wave fallback. |
| `quant/gguf_q4_k_moe_ffn_fused.hip` | Fused Q4_K selected-expert feed-forward chain. |
| `quant/gguf_q4_k_prefill.hip` | Matrix-tiled Q4_K/Q6_K prefill projections. |
| `quant/gguf_q4_k_selected_prefill.hip` | Q4_K selected-expert prefill projections. |
| `quant/gguf_k_selected_prefill.hip` | Raw Q5_K/Q6_K selected-expert prefill projections. |
| `quant/gguf_q8_0_prefill.hip` | Grouped Q8_0 expert-down prefill projections. |
| `quant/gguf_expert_pack8_gemv.hip` | Packed selected-expert projections. |
| `quant/gguf_k_selected_pack8_gemv.hip` | Packed Q5_K/Q6_K selected-expert projections. |
| `quant/gguf_q4_k_selected_pack8_gemv.hip` | Packed Q4_K selected-expert projections. |
| `quant/gguf_q4_k_pack8_gemv.hip` | Packed Q4_K matrix-vector projections. |
| `quant/gguf_q6_k_pack8_gemv.hip` | Packed Q6_K matrix-vector projections. |
| `quant/gguf_q8_0_pack8_gemv.hip` | Packed Q8_0 matrix-vector projections. |
| `quant/gguf_q6_k_t16_gemv.hip` | T16/qmicro Q6_K projections and head/residual composites. |
| `quant/gguf_t16_selected_gemv.hip` | T16 selected-expert projections and weighted/residual composites; `selected_chunk8_gemv` is the Q4T16 production sibling (eight-k runs per thread, one wave per tile). |
| `quant/gguf_k_t16_selected_prefill.hip` | T16 selected-expert and dense prefill. The gfx1151 dense Q5_K FP16-input owner loads the two packed weight planes once per adjacent column pair for its full 256-row geometry. Other row counts retain single-column loading. The 64-row-tile selected down owner stages Q4/Q6 weights from vectorized T16 metadata/q loads in LDS. |
| `quant/gguf_q4_k_t16_selected_prefill.hip` | T16 Q4_K selected-expert prefill, including an LDS-transposed fused expert-major gate/up consumer and the gfx1151 64-row-tile fused gate+up+SiLU owner with vectorized metadata/q staging. |
| `quant/gguf_q5_k_qmicro_planar_gemv.hip` | Planar qmicro Q5_K selected-expert projections. |
| `quant/gguf_q8_0_t16_gemv.hip` | T16 Q8_0 decode projections. |
| `quant/gguf_q8_0_t16_small_batch.hip` | T16 Q8_0 4-8 row small-batch projections through RDNA3.5 iu8 WMMA with three-plane activation quantization; single, split-output dual, concatenated dual, and split-output triple. |
| `quant/gguf_q8_0_t16_prefill.hip` | T16 Q8_0 prefill projections with FP32 repair of non-finite WMMA accumulators. The two-wave and four-wave launches also have an `f16w` form that loads a pre-converted half weight operand instead of decoding it, bit-identical to the decoding form; `q8_0_t16_tiles_to_f16w_kernel` writes that operand from the T16 tiles. Outputs narrower than 64 or not a multiple of 32 take 16-wide column tiles; tile geometry does not change the result. |
| `quant/gguf_q8_0_raw_to_t16.hip` | Repack raw Q8_0 weights into T16 storage. |
| `quant/gguf_iq_dense.hip` | Raw IQ/Q3 dense projections (IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, Q3_K) and Q3_K/IQ3_XXS/IQ2_XXS/IQ1_M embedding lookup. IQ4_XS local32 uses eight output columns per block for a scalar projection and four for rows 2–6, except that gfx1151 native single-request verification uses two columns for four rows at K5120/N17408 and K17408/N5120. The gfx1151 scalar gate/up pair uses four columns at K5120/N17408 and eight elsewhere. Tile width does not change the per-column reduction or rounding. The strict 256-element owner on gfx1151 loads each k step's payload bytes before decoding any column; the per-element rounding sequence is unchanged. |
| `quant/gguf_iq_gemv.hip` | Raw IQ selected-expert projections. |
| `quant/gguf_iq_window.h` | The decoder that `gguf_iq_expert_decode` and `gguf_iq_routed_gemm` share. It unpacks eight values of an IQ4_XS, IQ3_S, IQ3_XXS, Q4_K, Q5_K or Q6_K block from whole words. |
| `quant/gguf_iq_expert_decode.hip` | Decode. Selected experts in IQ4_XS, IQ3_S, IQ3_XXS and Q4_K (gate/up with SiLU, and down) for any row count, and dense Q5_K/Q6_K projections for one to eight rows. |
| `quant/gguf_iq_routed_gemm.hip` | Prefill. Routed experts in IQ4_XS, IQ3_S and IQ3_XXS on FP16 WMMA, with the tile map and variants of `qwen4_exp_routed_f16`. |
| `quant/qwen4_exp_shared_experts.hip` | Decode. Selected experts in Q4_K, Q5_K and Q6_K for 2 to 56 rows, each expert in use read once. |
| `quant/gguf_screened_head.hip` | Decode. The likeliest token of each row, or all likely ones with the weight of the others, from a sketch of a Q6_K, Q8_0 or BF16 output head, 16 rows at a time, with exact products of the few tokens that matter. |
| `quant/gguf_k_wave.h` | Block layouts and small helpers that `qwen4_exp_shared_experts` and `gguf_screened_head` share, and the head's decoder: one Q4_K, Q5_K, Q6_K or Q8_0 row per wave, with the bits of the one-row kernels. |
| `quant/gguf_q8_0_wave_rows.hip` | Decode. Raw Q8_0 matrices times one to eight rows, one output per wave: one matrix (drafters), or up to four that read the same rows in one launch (Qwen4Exp, and Qwen3.6's dense products on gfx1151). |
| `quant/gguf_q8_0_register_tiles.hip` | Prompts on gfx1151, from 96 rows on. FP16 rows times raw Q8_0 matrices to FP32 in tiles of 128 rows by 256 outputs (from Gufo): weight fragments in registers up to K 2,560, both operands in LDS above; a second form runs each output through a four-tap convolution in the same launch. |
| `quant/gguf_dense_unpack.hip` | Prefill. Unpacks one Q4_K, Q5_K, Q6_K or Q8_0 matrix to FP16 in storage the runner lends, then multiplies with `linear/dense_f16_gemm`. |
| `quant/gguf_iq_selected_prefill.hip` | IQ selected-expert prefill projections. |
| `quant/gguf_iq_wmma_prefill.hip` | Matrix-tiled raw IQ dense prefill, including the IQ2_XXS/IQ1_M codecs. On gfx1151, bulk IQ3_S, IQ4_NL, and Q3_K shapes can share weight expansion across waves. Qualified IQ4_XS projections use the same cooperative kernel with activations cast once into resident FP16 scratch; inline conversion and per-slot strict routes remain available. On gfx1151, IQ4_XS projections of 8 to 64 rows run the one-row-tile variant of that kernel (`coop64_r1`), which does not change the per-output arithmetic. |
| `quant/gguf_k_mmq_prefill.hip` | Activation quantization and integer Q5_K/Q6_K prefill projections. |
| `quant/gguf_iq_source_mmq_prefill.hip` | Integer IQ selected-expert prefill projections. |
| `quant/gguf_iq2_xs_mmq_prefill.hip` | Integer IQ2_XS prefill projections. |
| `quant/gguf_q4_k_q8_1_mmq_prefill.hip` | Diagnostic integer Q4_K prefill projections. |
| `quant/gguf_q4_k_q8_1_dp4a_vdr_gemv.hip` | Diagnostic Q4_K decode projections using packed integer dot products. |
| `quant/gguf_q4_k_q8_1_selected_prefill.hip` | Q8_1 activation packing and integer Q4_K/Q6_K projections. |
| `quant/gguf_q4_k_qmicro_dp4a_grouped.hip` | Grouped qmicro Q4_K projections using packed integer dot products. |
| `quant/gguf_q5_1_mmq_selected_prefill.hip` | Integer Q5_1 selected-expert prefill projections. |
| `quant/gguf_q5_k_q8_1_selected_prefill.hip` | Integer Q5_K selected-expert gate/up prefill with sparse strict-order repair. On gfx1151, `selected_dual_wmma_iu8_risk_token_packed_bf16` shares activation packing across top-8 routed experts for K2048, two 512-column projections, and 256 experts. It borrows gate scratch and unpacks aligned weights by word, loading the fifth-bit plane once per block and reusing the low-nibble words across adjacent subblocks. Unaligned weights use byte loads; other shapes use the checked compact-row kernel. `selected_dual_sparse_exact_repair_k2048_dpp_bf16` specializes the same projection geometry for up to 32,768 compact rows. One physical wave reconstructs the original four logical wave sums for each correction; the generic repair remains available for other shapes. |
| `quant/gguf_q8_0_mmq_prefill.hip` | Integer Q8_0 prefill projections and weight packing. |
| `quant/gguf_k_gemv.hip` | Qwen4-35B gfx1151 dense Q8_0 prefill also registers `coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out` for K512 or K4096, N2048, and complete eight-row tiles in the range 512–4096. The K512 kernel schedules independent columns first on gfx1151. The `coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out` variant groups four row tiles per output-column tile for K2048/N8192 and complete eight-row tiles in 2048–4096 rows. The `coltile8_rowbatch8_dpp_block_stage4_f32_f32_out` variant stages aligned Q8 codes and FP32 scales directly from an eight-column GGUF tile and shares them across six eight-row groups for K2048, N4096 or N8192, and row counts from 1024 to 4096 divisible by 32. The last 48-row tile suppresses stores for padded rows. On gfx1151 it loads activations using scalar row bases and one byte offset per lane, with one memory wait for two consecutive K steps. It schedules arithmetic across pairs of independent rows. It uses the grouped or checked path for unaligned weights. All three variants preserve the checked parent's FP32 operation order. |
| `quant/gguf_k_gemv.hip` | On gfx1151, `gr_decode / gguf_q8_0` uses `gr_down_k256_col2_dpp_decode` and `gr_up_mean_k256_dpp_decode` for singleton gated-residual reads with four 2,048-wide branches and rank 256. The down projection and inject logits share one launch. Both projections preserve the pack8 reduction order; other shapes use pack8. |
| `quant/gguf_q8_0_dp4a_gemv.hip` | Q8_0 projections using packed integer dot products. |
| `quant/gguf_q5_k_f32_rocblas_prefill.hip` | Expand quantized weights to FP32 for prefill consumers. |
| `quant/gguf_q6_k_f16_rocblas_prefill.hip` | Dequantize bounded Q4/Q5/Q6 tiles to F16; T16 consumers accumulate in K16 WMMA order and publish BF16 directly. Raw-Q6 diagnostics retain rocBLAS. |
| `quant/gguf_q6_k_embedding.hip` | Raw GGUF embedding lookup. |
| `quant/gguf_x8_selected_gemv.hip` | X8 packed selected-expert projections and head helpers. |
| `fused/gguf_q6_q4_pair.hip` | Paired Q6_K/Q4_K projections. |

### Qwen4Exp

| Source | Purpose |
| --- | --- |
| `fused/qwen4_exp_gr.hip` | Gated branch reads, writes, and mixing. |
| `fused/qwen4_exp_mixer.hip` | Decode. The residual write, norm, projections and gated mean of one mixer for one to eight rows in one launch. |
| `moe/qwen4_exp_router.hip` | Decode. The router of one to eight rows in one launch: products, choice of experts and BF16 rows. |
| `fused/qwen4_exp_ple.hip` | Positional-embedding gating, convolution, and addition. |
| `linear_attn/qwen4_exp_gdn.hip` | Gated delta recurrence with sigmoid output gating; on gfx1151 the D128, 16-key/32-value-head prefill variant reuses normalized queries and keys, with the ordered narrow kernel as fallback. |
| `linear_attn/qwen4_exp_gdn_heads.hip` | Prompts on gfx1151. The recurrence of 128x128 heads with its norms, gates and output stage in one launch, a group per value head (from Gufo). Any number of rows; the same bits in pieces. |
| `attention/qwen4_exp_qsa.hip` | Sparse-attention rotary transforms, block pooling/scoring/selection, and attention. |
| `attention/qwen4_exp_qsa_flash.hip` | Flash-style dense prefill attention. |
| `quant/qwen4_exp_q5_1.hip` | Raw Q5_1 selected-expert projections; `selected_pack8_chunk8_gemv` is the pack8 production sibling (eight-input runs per thread, one wave per pack). |
| `vision/qwen4_exp_vision.hip` | Vision normalization, activation, residual, and attention operations. |

| Quant/layout family | Source / wrapper | Principal registry layers | Stable notes |
| --- | --- | --- | --- |
| Q4_K selected prefill | `quant/gguf_q4_k_selected_prefill.{hip,py}`, `quant/gguf_k_token_activation.h` | `moe_linear` (`gguf_q4_k`) | Paired gate/up with three-plane iu8 risk collection and sparse strict-order repair. The gfx1151 token-packed variant shares activation packing across top-8 experts for K2048, two 512-column projections, and 256 experts. It unpacks word-aligned weight nibbles directly into matrix operands, reusing packed words across adjacent subblocks. Unaligned weights use byte loads. Other shapes use the compact-row path. For the same projection geometry and up to 32,768 compact rows, `selected_dual_sparse_exact_repair_k2048_wave32_bf16` reconstructs the four logical wave sums in one physical wave. The generic repair remains the fallback. The checked-index narrow sibling remains diagnostic. |
| Q4_K/Q5_1 repair diagnostics | `quant/gguf_q4_k_selected_prefill.{hip,py}`, `quant/qwen4_exp_q5_1.{hip,py}` | `moe_linear` | Explicit diagnostic interfaces: Q4 row-bitmap repair and Q4/Q5_1 j32 iu8-risk tiles. Keep their strict repair/parity tests and script consumers; no production selector chooses them. |
| Q4_K selected FFN megakernel | `quant/gguf_q4_k_moe_ffn_fused.{hip,py}` | `moe_ffn_selected` (`gguf_q4_k`) | Whole selected gate/up → SiLU → down projection; primitive selected projections remain fallback. |
| Qwen4Exp GR/PLE/GDN | `fused/qwen4_exp_gr.{hip,py}`, `fused/qwen4_exp_ple.{hip,py}`, `linear_attn/qwen4_exp_gdn.{hip,py}` | grouped GR read/write, sparse PLE gate/Conv/add, `gdn_recurrence_norm_gate` (`f32_state`) | Strict raw-pointer primitives for four authoritative BF16 branches, FP32 PLE history/compute, and FP32 recurrent state with sigmoid output gate. Grouped norm registers `f32_f16_publish` and strict `f32_f16_publish_unfused` variants: the publisher emits the same F32 norm and existing-cast F16 bytes into disjoint caller-owned buffers on one stream. Direct GR launches use the publisher without a publication loan; the strict norm+cast primitive remains the parity oracle. The retained `gr_gated_mean_sigmoid` owner preserves both materialized F32 gate and mixed output bit-for-bit and removes one launch through rows<=256, with registered `strict_unfused` fallback. For rows>256, the retained raw-Q8 up composite preserves each coltile8 reduction while grouping two hidden columns across four branches and emits both gate and mean: clean p508 is 91.158→91.600 tok/s and code-p1024 is 88.754→89.239 tok/s with 450/450 logits and 18/18 state/tasks exact. The primitive coltile plus GR epilogue remains fallback. GDN has c1 decode plus a row-bulk sibling that is bit-exact to serial recurrence. The GDN family also registers a T0 tile-16 raw-Q/K staging sibling for Hk16/Hv32-or-48/D128 prefill; the columnwarp parent and serial strict route remain registered fallbacks. Qwen4Exp K4 Conv now has a separately registered bulk prefill owner that emits the same contraction sequence as serial decode per row; output/state are F32-bit exact, p508 Conv compute launches fall 18,432→72 (plus 72 final-state launches), and the serial owner remains fallback. The gfx1151 recurrence trace records the bulk symbol at 17,474 ns for a five-row reduced fixture. The registered `qwen4exp_sigmoid_peer_prefill` host composite chains Qwen4Exp prepare, compact peer-wave32 recurrence, and sigmoid gate. All-layer arithmetic fails the full numerical envelope, but the named gfx1151 production profile certifies global layers 35–47 (actual GDN layers 36/37/38/40/41/42/44/45/46): the complete stack passes 448/450 top-1 with no scope failures. At p508 it replaces nine exact fused launches with 26.77 ms total peer work, reducing the traced GDN family 992.16→750.68 ms; `qwen4exp_sigmoid_strict_prefill` and c1 remain fallbacks/oracles. |
| Qwen4Exp QSA | `attention/qwen4_exp_qsa.{hip,py}` | `qsa_split_norm_rope`, `qsa_norm_rope`, `qsa_pool_norm_rope`, `qsa_index_score`, `qsa_select_blocks`, `qsa_sparse_attention` | Split-half partial RoPE, FP32 raw-key complete-block pooling, deterministic lower-start tie break, and sparse original-BF16-K/V GQA. Prefill QSA index scoring has an FP16-WMMA rows variant (`wmma_f16_rows`: 32 queries x 4 heads per CTA sharing a 16-block key tile in LDS, FP32 accumulation, per-head ReLU, head-tree sum and `rsqrt(128)` scale); the exact FP32 rows kernel remains the parity/fallback owner and decode/batch per-row scoring use the exact FP32 register-resident 1-4-query rows kernel with the parent as fallback. The exact c1 index append has a registered device-position sibling for graph-owned decode control; scalar/row append remains fallback. c1 plus explicit-position row-bulk Q/K/gate and index-query transforms are registered; reduced gfx1151 three-row traces are 2,204/2,124 ns and bit-exact to c1. Variable-selection sparse rows consume complete paged spans and trace at 7,213 ns on a reversed-page fixture; non-flash multirow dense rows use the exact fixed256/precomputed-offset/vector2 owner (real primitive 6.846→2.485 ms, clean p508 91.529→92.442 tok/s, code-p1024 89.150→90.634 tok/s), with generic FP32 batch context fallback. A bounded prompt-chunk mixer composes bulk quant projections, exact row transforms, shared K/V writes, dense batch context, and variable-selection sparse context. Its block-table-aware raw index-key scatter replaces p508's 6,096 per-row D2D copies with 24 chunk kernels and cuts p512 trace launches 11,053→4,933 with bit-exact logits; c1 append remains fallback. Its reduced six-row dense→sparse boundary matches independent c1 output/state and traces the dense/sparse leaves at 3,927/6,132 ns on gfx1151. The corrected exact chunk path uses chunk-batched PLE staging, batched projections, decode-order-exact bulk causal Conv, and exact grouped Q5_1 down pass all 687 teacher-forced rows bit-for-bit and improve the natural suite 5.265→12.117 tok/s (2.301x); warm p512 is 16.555 tok/s. The former size-2 smoke remains historical (`KL_teacher=0.00510`, `KL_serial=0.00410`), while approximate size 9 is rejected (`KL_serial=0.09754`; artifact: `benchmarks/results/2026-08-27-gfx1151-qwen38-flash-next-chunked-prefill-smoke.json`). The first real sparse row at token 2,052 also passes; promoted chunk64 is bit-exact to serial, both have teacher KL `7.65e-5` and top-1 264, teardown is clean, and prefill improves 370.565→136.129 s (2.722x), as does a repeated-token structural 4K checkpoint (`KL_teacher→serial=4.40e-5`, `KL_teacher→chunk=4.78e-5`, diagnostic 854.982→574.759 s). A chunk-only repeated-token 16K checkpoint further passes teacher KL `7.55e-5`, top-1 264 exact, and clean teardown in 2,434.172 s; strict remains measured through 4K. A chunk-only repeated-token 64K checkpoint also passes teacher KL `5.74e-6`, top-1 264 exact, and clean teardown in 10,336.580 s. Real full-capacity ownership allocates and tears down at 262,144 tokens (91,126,119,496 tracked bytes, 38,915,162,112 physical bytes still free, zero tracked bytes after close), but this is not a 262K inference result. Natural 4K retrieval and Transformers index-reference control pass exactly. Persistent compressed-key preparation reduces pool launches 24,540→384 and block work 18,849,792→12,288; exact device radix top-512 removes 24,540 score D2H synchronizations and 403.341 MB metadata H2D, reducing natural 4K 303.528→294.434 s with unchanged output/control. Production wave32 H128 sparse attention improves its real 2,048-token primitive 1,982→1,796 us and paired natural 4K 298.078→290.941 s; four sparse categories have bit-exact final logits/control and strict spans remain fallback. Exact chunk-batched score/top-k reduces launches 49,080→768 and paired natural 4K 295.706→290.971 s; exact grouped rowbatch8 Q4_K gate/up then gives 291.624→231.798 s, and output4 scheduling cuts full-shape CTAs 75% plus paired wall 235.774→228.569 s, all with bit-exact logits/control. The exact owner now also covers Q8_0-down layers, removing 64 direct gate/up launches and improving paired p508 12.021→11.189 s (45.404 tok/s). Its current sibling predecodes exact `d*scale`/`dmin*min` metadata once into 2 KiB LDS; with chunk256 this reaches 51.220 tok/s first-run / 58.466 tok/s steady p508 and 55.046 tok/s p1006, all bit-exact. Natural 16K/64K now pass at 17.301/17.099 tok/s with retrieval/control/CPU-oracle/lifecycle exact; 262K execution and broader lifecycle gates remain open (`benchmarks/results/2026-08-27-gfx1151-qwen38-flash-next-qsa-2052-transition.json`, `benchmarks/results/2026-08-27-gfx1151-qwen38-flash-next-qsa-4k.json`, `benchmarks/results/2026-08-27-gfx1151-qwen38-flash-next-qsa-16k.json`, `benchmarks/results/2026-08-27-gfx1151-qwen38-flash-next-qsa-64k.json`, `benchmarks/results/2026-08-27-gfx1151-qwen38-flash-next-262k-capacity.json`). The complete runner mirrors paged K/V physical ownership, uses dense equivalence through 2,051 tokens, then runs native projections/pool/score/sparse attention with device radix top-k selection and expansion; the CPU reference preserves lexicographic tie ordering, and the single-thread device selector is a reduced-fixture oracle rather than the long-context route. For gfx1151 c1 H256 indexed-sparse decode, production selects an exact ordered three-pass owner: parallel QK scores preserve the strict reduction tree, one global selected-order recurrence emits online-softmax coefficients, and output-column recurrences consume them in the same order. The serialized strict owner remains the registered fallback; the promoted ordered-v2 rewrite (`strict_ordered_three_pass_v2_spans`) preserves that arithmetic and operand order while de-latencying each pass: warp-tree scores on an eight-token grid reproduce the strict reduction tree, an exact `fmaxf` block scan supplies the coefficient max trajectory with pointwise `expf` off the critical path and a prefetched serial denominator, and staged-tile values use clamped unconditional loads after a per-load select was shown to defeat memory-level parallelism (406 versus 122us). Named kernel medians at clean source, cache-only build: scores 33.5us, coefficients 14.3us, values 100.7us (VGPR 32/40/96, scratch 0) versus parent 399.7/176.1/533.0us; leaf route 1.154->0.179ms/layer, 6.45x, bit-exact; six-case off/on/off full logits/4-step/state/full-KV gate passes at committed source; canonical A/B 72 trajectories exact with p4096 weighted TG +14.705% (arithmetic-mean-rate ratio +16.516%). Evidence: `2026-09-08-framework-qwen4exp-qsa-ordered-v2-kernels.json`. |
| Qwen4Exp INT8 K/V | `attention/qwen4_exp_qsa_int8.{hip,py}` | `paged_kv_write`, `paged_kv_gather`, `qsa_sparse_attention` (`int8_kv`) | Each head of a token is 256 INT8 codes and one inline FP32 scale, 260 bytes against 512 for BF16. The attention kernel reads dense and selected positions; the gather writes FP16 for the WMMA prefill kernels. |
| Qwen4Exp vision | `vision/qwen4_exp_vision.{hip,py}` | `vision_layernorm`, `vision_add_bias_residual`, `vision_gelu`, `vision_attention`, `vision_rotate`; `qwen4_exp_vision_pack_bf16`, `qwen4_exp_vision_position_bias_f32` | Qwen3-VL-compatible images/videos: merge-compatible RGB grids, 2×2 block-major order, align-corners learned-position interpolation, frame-pair attention isolation, multiple images, odd-frame duplication, and typed placeholders. Patch embedding, the position table and BF16 weight packing run on the device; LayerNorm is one warp per row, residual add and GELU are vectorized, and the rotation kernel computes each pair's angle once across all heads. Full 32×64 encoder matches Transformers at relative L2 1.48e-6/cosine 1.0; text QSA's registered MRoPE sibling applies interleaved T/H/W `[11,11,10]` and traces at 12,143 ns. Bounded PNG data URLs work through non-streaming chat; remote URLs/SSE/>1K remain open. |
| Qwen4Exp raw Q5_1 experts | `quant/qwen4_exp_q5_1.{hip,py}` | selected `linear`/`moe_linear` (`gguf_q5_1`) | Strict selected-expert consumer plus exact grouped rowbatch8 and grouped-WMMA down projections for the pinned Unsloth UD-Q4_K_XL mixed quant. Exact output8 scheduling cuts full-shape grouped-down CTAs 1,310,720→163,840 and paired natural 4K 237.131→222.228 s with exact logits/control; output1 remains fallback. The current short-prefill owner iterates 512 experts through 64 worker CTAs and uses 128 physical threads to materialize the same 256 logical partials before the original reduction tree; its p512 bucket is 3.470→2.534 s with exact bits. Q5_1 grouped WMMA is not the strict owner; explicit gfx1151 Qwen4Exp `production` selects it with cooperative Q4 gate/up on the definitive maximal suffix layers 27–47. Every layer 0–26 fails final-prompt mean or p95; the 27–47 450-row/three-repeat manifest passes at mean/p95/p99/max KL 1.05e-4/3.81e-4/1.52e-3/5.59e-3 and 99.556% top-1, improving the MoE-only p508/p1012 59.401→67.243 / 58.723→66.268 tok/s. The same explicit profile adds dense-Q8 WMMA on certified layers 32–47; the combined 450-row gate passes mean/p95/p99/max KL 1.20e-4/4.93e-4/1.72e-3/8.69e-3 and 99.778% top-1, reaching 73.361/71.834 tok/s. Exact grouped/coltile fallbacks remain registered. The strict selected decode default now uses 64 physical threads to materialize the same 256 logical partials before reconstructing the original shared strides 128/64/32 and wave32 tail. The first exact t128 contraction cuts Q5 cycle-wall 692.930→410.364 ms and graph decode 11.380→12.140 tok/s; t64 is BF16-bit exact to both registered t128/t256 fallbacks, cuts its matched Q5 trace 444.699→362.525 ms, and improves graph decode 13.077→13.302 tok/s (+1.69%). The c1 default also fuses selected down with routed weighted sum: one CTA per H=2560 output preserves every route BF16 result and the original ordered `fmaf`, removes 1,806 traced launches, contracts target cycle-wall 369.241→313.535 ms, and improves 13.379→13.523 tok/s (+1.06%); the separate exact chain remains fallback. A default-off 64-thread sibling improves warm decode further but is rejected for production mean/p95 KL (`0.002565/0.007202`). |
| Raw Q5_K/Q6_K/Q8_0 | `quant/gguf_k_gemv.{hip,py}` | `linear`, `linear_pair`, `attention_projection_quad` | Decode/prefill, BF16/F32 output, pair/quad launch contractions, rowbatch/coltile variants. The gfx1151 Qwen4Exp exact Q8/F32 owner first cut p508 26.264→14.718 s with coltile4/rowbatch8, then promotes coltile8/rowbatch4 alongside exact expert scheduling to reach 42.376 tok/s; p512 Q8 kernel wall falls 3.121→2.482 s with bit-exact full logits. Its c1 F32/F32 output-pack8 sibling reuses each activation across eight columns without changing per-output arithmetic, cuts the traced Q8 bucket 2.620→1.171 s and paired decode 5.698→6.305 tok/s; registered scalar raw Q8 remains fallback. The registered `coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out` specialization narrows the pipelined DPP leaf's offsets to int32 and drops per-row control for complete four-row groups after signed-int32 byte-range and grid admission. Exact raw dispatch selects it for admitted dense shapes; other shapes and missing registrations retain the generic DPP parent. gfx1151 Q5/Q6 W7900 policies remain disabled. |
| Raw Q6_K vocabulary decode | `quant/gguf_k_gemv.{hip,py}` | `linear`, `vocab_pack8_k2048_pair_dpp_f32_f32_out` | gfx1151 Qwen4 single-row K2048/N248320 projection. Paired K128 steps reuse the block scale and preserve the generic pack8 reduction order. Generic pack8 remains the fallback. |
| Raw Q8_0 fixed-K decode | `quant/gguf_k_gemv.{hip,py}` | `linear`, `pack8_gemv_fixed_dpp_f32_f32_out` | gfx1151 single-row F32 projection for the five supported K/N/thread tuples. Fixed strides and wave-local reduction preserve the original pack8 sum order. K512/N2048 and K2048/N512 use one publishing lane per output. Other shapes or thread counts use generic pack8. |
| Q5_K/Q6_K selected prefill WMMA | `quant/gguf_k_selected_prefill.{hip,py}` | `moe_linear` | Raw-byte compact selected-MoE f16-WMMA consumers with strict raw selected-gemv fallbacks. The gfx1151 Qwen4Exp layer-2 Q5_K/Q5_K trial cut p508 gate/up from 279.86 to 16.66 ms and won 20/20 category-balanced p512 pairs by about 5%. The 450-row comparison missed the former prefill-last mean KL limit (0.001179 vs 0.001). Retest against today's selected route under [§4](EXECUTION-PROFILES.md#4-the-production-quality-gate). The older metadata-hoist variant is a separate experiment. |
| Raw Q3_K selected | `quant/gguf_q3_k_gemv.{hip,py}` | `moe_linear` | Q3 selected-expert projection family. |
| Q4_K pack8/raw | `quant/gguf_q4_k_gemv.{hip,py}` | `linear`, `linear_pair`, `linear_pair_silu`, `linear+residual` | Raw GGUF math and lossless pack8 layouts; pair/SiLU and exact rounded-BF16 residual composites where registered. Qwen4Exp c1 now resolves raw selected dual gate/up by registry capability, halves Q4 launches 94→47/token, and improves paired decode 6.065→6.223 tok/s. Its operation-complete sibling preserves both BF16 projection boundaries and the standalone SiLU/product bits, removes another 47 launches/token, and improves 6.400→6.420 tok/s. The selected default now maps logical lanes `tid`/`tid+64` onto 64 physical threads while publishing the same four strict wave sums; it contracts Q4 cycle-wall 1,076.767→814.906 ms across 1,974 launches and improves counterbalanced graph decode 12.003→13.167 tok/s (+8.84%). IDs/full logits are exact and the physical128 dual/singleton chains remain fallbacks. Above these kernels, gfx1151 now captures each complete stateless Qwen4Exp MoE chain in one self-validating request-owned graph: 48 captures/zero rejects, 192 full-logit rows exact, eager 6.511→11.515 tok/s, then exact Q5/Q4/Q5 contractions and Q5 down+weighted fusion reach 12.140/13.167/13.302/13.523 tok/s; c2 is exact and stateful GDN/QSA remain outside replay. Earlier gfx1151 production measurements used one-plane Q8_1 DP4A Q4 dual+SiLU on static layers `0,2,5,6,8,9,10,11,13–47`; measured-failing layers `1,3,4,7,12` remain exact. The physical64 owner preserves the candidate's 128 logical partials and BF16 boundaries; combined production passes 447/450 top-1 with mean/p95/p99/max KL 2.72e-4/1.40e-3/4.00e-3/5.77e-3, improves decode 13.880→15.543 tok/s, and contracts Q4 target cycle-wall 825.340→397.755 ms. Direct suffix13→calibrated43 is +0.37%. Suffix12 and all-layer DP4A are rejected at 445/450; UD-Q4_K_XL production and fast now select strict logical128/t64; the one-plane DP4A variants remain registered diagnostics (`benchmarks/results/20261022-qwen38fn-q4-decode-repair.json`). A Qwen4Exp one-layout expert replacement is rejected and removed: sampled layer-0 bits are exact and micro speed is 4.47x, but uncached load is 979 s and full-model mean/p95 KL fail at 0.002089/0.006529. Primitive projection+add fallbacks remain available. |
| Q4_K/Q6_K prefill WMMA | `quant/gguf_q4_k_prefill.{hip,py}` | `linear` | Resident pack8/raw prefill consumers; exact scalar/pack8 routes remain fallbacks. The p512 pack8-Q4 rounded-residual output-store sibling is rejected (0.958x core / 0.952x public complete-model prefill) and is not registered. |
| Q4_K and Q5_K T16 shared-weight BF16-input prefill, small blocks | `quant/gguf_k_t16_selected_prefill.{hip,py}` | `linear` | The same kernels in blocks of 16 to 64 rows and 16 to 48 columns, for matrices with few outputs and for the 9 to 128 rows of target checks and short prompt chunks. The gfx1151 BF16 routers take `shared_b1r1`, `shared_b2r1` and `shared_b_row64` (Q4_K) and `shared2r1n1` and `shared4r1` (Q5_K) from measured shape-and-row tables. Bit-identical to the row ladder's kernels. |
| Q4_K and Q5_K T16 shared-weight F16-input prefill | `quant/gguf_k_t16_selected_prefill.{hip,py}` | `linear` | One workgroup decodes an output slab into LDS and its eight waves consume the row tiles. On gfx1151 the F16-input Q4_K and Q5_K routers take their owner from a measured shape-and-row table inside the measured bands and from the row ladder elsewhere: Q4_K from `shared_b2t2`, `shared_b2r1`, `shared_b2w2`, `lowvgpr48` and `shared_b`; Q5_K from the one-row-tile pair `shared8r1_pair` (45 to 255 rows on the large shapes, 17 to 255 on the 1,024-output shape) and `lowvgpr48`. Tile geometry does not change the per-output arithmetic. |
| Q8_0 T16 prefill | `quant/gguf_q8_0_t16_prefill.{hip,py}` | `linear`, `linear_pair` | WMMA/T16 Q8 prefill and architecture-specific wave schedules. gfx1151 rows512/K1024/N16+N16 alpha/beta uses the exact two-wave dual owner; singleton WMMA remains the fallback. |
| Q8_0 block-scale selected prefill | `quant/gguf_q8_0_prefill.{hip,py}` | `linear` | gfx1151 UD-Q4_K_XL selects `selected_grouped_blockscale_guarded_prefill_bf16_bf16_out`: raw Q8 codes and BF16 activations feed BF16 WMMA, followed by FP32 block scaling and sparse strict-order correction of rounding-risk outputs. Uses compact/tile-expert maps and request-owned full-capacity risk buffers; grouped GEMV remains the strict fallback. Unguarded block scaling is diagnostic only. |
| Q8_0 wide-row dense prefill | `quant/gguf_q8_0_dense_wide.{hip,py}` | `linear` | F16-operand/F32-accumulator raw-Q8 tile family (`dense_wide256`, `dense_wide64x256`, `dense_wide128x128`, `dense_wide64x128`) with F32 or preconverted F16 activation ABI. Both operands are staged in padded LDS; the 128-column x 256-row tile uses 55,296 bytes. Source lineage: comparator `mmb_dense_kernel<128,256,64,64,1>` in `ggml/mmb.cu` at `c4aa3022`. Registered under gfx1100 and independently aliased to gfx1151; model-plan layer scopes select production use. Exact raw-F32 coltile remains the strict fallback. Inkling GGUF selects a wide tile for the Q8_0 projections of prompt blocks: `fast` `dense_wide64x128` from 64 rows for 1,024 or more outputs and from 384 for fewer, `production` `dense_wide64x128_residual`, which stages a high and a residual F16 part of each operand and adds the two residual products once, from 192 and 512 rows; the exact coltile remains the strict selection. The `_residual_w_` export issues only the weight-residual product; it is registered for measurement and no profile selects it. The diagnostic `dense_split64x128_f32_f32_out` sibling splits F32 activations and dequantized F32 weights into F16 high/scaled-low planes, averages opposite-sign high-high WMMA dots and uses compensated F32 summation, storing TwoSum corrections in the scaled cross accumulator. Both cross products start from zero WMMA accumulators and sum in F32. Its doubled operand LDS is 55,296 bytes plus a range flag (55,808 allocated); it omits the low-low term and recomputes any block with an out-of-range operand through the strict F32 in-kernel fallback. The failed model composition's runtime selector and full-model gate modes are removed. The leaf remains independently registered for operation/F64 and natural-input diagnostics, with no generator binding; its numerical RED coverage and failure packets are preserved. The identical-product `dense_wide256_split3` export is a timing-only probe, not a numerical split. The `dense_wide256_padded` F32/F16-input siblings compute all zero-padded WMMA row fragments inside the K loop while preserving bounded publication and valid-row accumulation; full tiles keep the tail-free parent. Only the F16-input leaf has production admission: gfx1151 Qwen4Exp UD-Q4_K_XL, existing dense-wide layers13–47, K10240/N320 and rows512–4096, after successful caller-owned F16 staging. Backend registry-axis capability metadata bounds the rewrite; missing registration keeps the F16 parent, while strict keeps raw-F32 coltile. The named profile manifests the bounded selection and `HIPENGINE_QWEN4_EXP_DENSE_WIDE_TAIL_VARIANT` parent rollback. Natural owner,20-case full-state/KV and clean12-case engine A/B evidence: `benchmarks/results/2026-10-06-qwen4exp-dense-wide-padded-gate/`. F32-input padded and other shapes remain diagnostic. The 128x128 F16-input family also exports a two-kernel stream-K sibling (`hipengine_gguf_q8_0_dense_wide128x128_streamk_f16in_f32_f32_out`): a 40-CTA flat-unit partial kernel writes two slot segments per CTA and a fixed-order reduce kernel runs the ordinary epilogue, with no inter-CTA spin wait or epoch flags. The wrapper admits it only for rows 128-1024, K>=4096 and total_tiles<=32 when the caller supplies the disjoint slot workspace; Qwen4Exp GR-down direct staging supplies it from the wide F16 activation buffer tail, and ineligible shapes keep the exact baseline. |
| Q8_0 T16 decode | `quant/gguf_q8_0_t16_gemv.{hip,py}` | `linear`, `linear_pair`, `linear_triple` | Qwen3.5-family attention projections. Packed decode can use the 128-thread col8 pair at `GGUF_Q8_T16_DECODE_PAIR_ROWTILE_MIN_ROWS`. For eight verification rows on gfx1151, `GGUF_Q8_T16_VERIFY_ROWTILE8` selects QKV + gate (2048 → 8192 + 4096) or Q/K/V (2048 → 8192 + 512 + 512). Each block reads the weights once for eight rows and sums in the single-row decode order. Four-row tiles and per-row kernels remain available. |
| Q8_0 T16 small batch | `quant/gguf_q8_0_t16_small_batch.{hip,py}` | `linear`, `linear_pair`, `linear_triple` | Rows 4-8 short-batch/verify projections for resident T16 Q8_0 weights: 8-warp split-K iu8 WMMA with three int8 activation planes, single/dual/concat-dual/triple outputs. Rows 2-3 keep the faster T16 GEMV; rows >8 and unregistered shapes keep the existing WMMA/GEMV fallback. On gfx1151, single-request MoE verification with BF16 KV, FP32 recurrent state and WMMA prefill off uses decode reductions at rows 4-8 for both attention and shared experts. Prompt prefill is unchanged. |
| Q4/Q5/Q6 T16 selected | `quant/gguf_t16_selected_gemv.{hip,py}`, `quant/gguf_k_t16_selected_prefill.{hip,py}` | `linear`, `linear_pair_silu`, `moe_linear`, `moe_linear+weighted_sum`, `linear+residual` | c=1 and selected-prefill T16/qmicro/interleaved consumers, including weighted/residual composites. Exact one-wave/shared-B WMMA rowtile owners cover physical shapes, with grouped-grid siblings, fused dual+SiLU prefill owners, and input-F16 activation siblings (`*_fp16_in_bf16_out`) registered per backend; every shape/row miss and env-disabled path retains the strict one-wave/shared-B or primitive fallback, and current per-shape ownership is backend-package capability data. gfx1100/W7900 additionally retains the exact c8 Q4 selected gate/up pair-reuse dual owner through the package floor `GGUF_Q4_T16_SELECTED_PAIRREUSE_MIN_ROWS` (2026-09-05 audit packet D1: native-c8 +4.97% with exact repeatable trajectories, arm-identical state differentials on steady c2/c4/c8 and c8 shrink-sparse, natural-prompt duplicate-lane fraction 0.616 versus the direct-fixture 0.5, and a c8 census showing `q4_k_t16_selected_dual_pairreuse_direct_gemv_kernel` x80 with zero scalar fallbacks); the route's geometry gate pins it to x_rows=8/rows=64, lower widths and env-0 keep the per-row dual owner, and the selected-down/Q6-down pair-reuse packets stay unqualified on gfx1100 (floors 0). |
| Fused Q5_K T16 gate/up prefill | `quant/gguf_k_t16_selected_prefill.{hip,py}` | `linear_pair_silu` (`gguf_q5_k_t16_v1`) | gfx1151 uses the 256-row tile at K5120/N17408 for 129–256 input rows, staging both weight slabs once. Other backends and shapes keep the generic row ladder. Below 32 rows, the separate projections and SiLU remain the fallback. |
| IQ4_XS/Q4_K mixed gate/up | `fused/gguf_iq4_q4_pair.{hip,py}` | `linear_pair_silu` (`gguf_iq4_xs+gguf_q4_k_t16_v1` and reverse) | Independent grid rows preserve scalar projection reductions, BF16 rounding and SiLU. On gfx1151, native single-request verification shares decoded weights across two or four rows at K5120/N17408 in either gate/up orientation. Other shapes and routes keep the independent-row kernel; the separate scalar projection/SiLU chain remains the numerical reference. |
| IQ4_NL gate/up | `fused/gguf_iq4_q4_pair.{hip,py}` | `linear_pair_silu` (`gguf_iq4_nl+gguf_iq4_nl`) | Independent grid rows preserve the scalar fused arithmetic. The gfx1151 long-context dense full-attention verifier can select the grid for two to four rows; other batched shapes retain separate projections and SiLU. |
| Q6/Q4 mixed and narrow K/V grids | `fused/gguf_q6_q4_pair.{hip,py}` | `linear_pair` (standard-Q6+Q4, Q4, Q4+planar-Q6) | Exact block-parallel rows1 pairs; gfx1151 qualifies Qwen3.8 recurrent K5120/N10240+N6144 and full-attention K/V K5120/N1024+N1024 while primitive projections remain fallbacks. |
| Dense Q6_K T16/qmicro | `quant/gguf_q6_k_t16_gemv.{hip,py}` | `linear`, `linear+argmax`, `linear+residual` | Exact dense Q6 decode/prefill/root families. gfx1100 planar row8 uses the exact DPP reduction (VGPR136→112, bpermute320→0), admitted on all 55 actual-operation rows and retained by a 1.634% complete-owner wall win; rows1-7 keep the generic reduction. gfx1151 rows>=512 uses 128-thread/four-wave shared-weight WMMA for standard K5120/N10240 QKV (2.96-3.55x) and planar K17408/N5120 FFN-down (1.42-1.50x); both use 24 KiB LDS / 248 VGPR. Rows<512, narrow V, root, shape misses, and peer backends retain exact one-wave/16x16 primitives. On gfx1151, F16 staging (dequantize plus hipBLASLt) is skipped for planar Q6 at 17–256 rows on K17408/N5120, K5120/N17408, K6144/N5120 and K5120/N1024; the BF16 WMMA owners serve those rows, shared4r3 through 192 rows and shared4r4 from 193 to 256 for the three large shapes. |
| Dense planar-Q6 grouped DP4A | `quant/gguf_q6_k_t16_gemv.{hip,py}` | `linear_q8_1 / t16_q8_1_dp4a_gemv_grouped_bf16_bf16_out` | BF16-to-Q8_1 packing plus integer grouped decode for planar-qmicro weights, rows8-64 divisible by eight and input width divisible by256. gfx1100 declares automatic physical-C8 target selection through `GGUF_Q6_DP4A_GROUPED_TARGET_REQUEST_COUNTS`; explicit session scopes lend bounded workspace. Strict BF16 decode remains registered. |
| Dense planar-Q6 integer MMQ | `quant/gguf_q4_k_q8_1_selected_prefill.{hip,py}` | `activation_quant`, `linear` | gfx1151 production-profile T2 composite for rows17-48 on sole-resident planar K17408/N5120 down and K5120/N1024 narrow-V: session-owned BF16-to-Q8_1 packing feeding the integer `mmq64x64` consumer; exact A owners remain registered for strict/profile fallback. |
| Dense Q4 q8_1-dp4a VDR screen | `quant/gguf_q4_k_q8_1_dp4a_vdr_gemv.{hip,py}` | `linear` (leaf screen, not dispatched) | nasone32 k-quant load-reuse port (efa4e8641): subblock-hoisted metadata with activation packs reused across 8 columns, plus an unamortized control with identical thread mapping and f32 order (bit-exact RED contract). 2026-09-09 four-arm leaf on both gfx1100 cards: -50..-76% vs the control inside the dp4a class, but 1.11-1.44x slower than the retained T16 rows=1 owners at every production shape (T16 sits at the DRAM floor), so rejected as a decode replacement; retained as evidence for future integer decode routes. |
| Dense Q4 int-MMQ prefill screen | `quant/gguf_q4_k_q8_1_mmq_prefill.{hip,py}` | `linear` (leaf screen, not dispatched) | Raw-Q4_K x DS4-Q8_1 bulk-prefill integer MMQ (PP8192-attribution candidate): staged-dp4a 32x32-tile and direct-global iu8-WMMA 32x16-tile consumers, each with bit-exact ctl/vdr siblings (block-header/subblock-metadata hoisting) and a DS4 CPU oracle. 2026-09-09 W7900 six-arm leaf on real Qwen3.8-27B Q4_K_M weights, rows 512/1024/4096: best integer totals (pack + consumes) reach only 0.205-0.542x the retained float T16 prefill owners (9/9 case-rows), load-reuse deltas within +-3%, pack negligible — rejected as a bulk-prefill replacement; retained as leaf evidence for future integer prefill routes. |

### Q5 T16 rowtile references

`linear/gguf_q5_k_t16_v1/t16_gemv_rowtile_bf16_bf16_out` keeps the four-wave
WG128 implementation separately registered from
`t16_gemv_rowtile_single_wave_bf16_bf16_out`. Grouped/direct parity comparisons
use the four-wave reference. On gfx1151, the rowtile wrapper keeps its
shape-based col4/col8 selection and can use wave-uniform metadata or packed
quant loads for two- and four-row native single-request verification. For
four rows at K6144/N5120, the packed variant assigns one output per lane in
the first wave for the final sum and store. Other calls use their respective
incumbent. All four-wave variants preserve accumulation and reduction order;
the separate single-wave capability does not rebind this reference.

### Laguna

| Source | Purpose |
| --- | --- |
| `linear/laguna_f16_projection.hip` | FP16-weight projections and fused residual/normalization. |
| `moe/laguna_router.hip` | Expert routing and weighted route combination. |
| `attention/laguna_kv_attention.hip` | Key/value writes, rotary transforms, and global/sliding-window attention. |
| `attention/laguna_flash_attention_prefill.hip` | Matrix-tiled prefill attention. |
| `fused/laguna_attention.hip` | Softplus/sigmoid attention output gating. |
| `runtime/laguna_launch_batch.hip` | Batch projection and expert-tail launches in native code. |

### Maple

| Source | Purpose |
| --- | --- |
| `quant/maple_ternary.hip` | Ternary projections and affine4 embedding/head operations. |
| `attention/maple_attention.hip` | Query/key normalization, rotary transforms, cache writes, and attention. |
| `moe/maple_moe.hip` | Expert selection, clamped SwiGLU, and weighted residuals. |

### Moonshine

| Source | Purpose |
| --- | --- |
| `linear/moonshine_projection.hip` | FP16 decoder projections and fused projection boundaries. |
| `linear/moonshine_w8a16.hip` | 8-bit-weight decoder projections. |
| `norm/moonshine_layernorm.hip` | Layer normalization and residual/normalization. |
| `fused/moonshine_glue.hip` | Embedding, residual, rotary, cache, and argmax operations. |
| `fused/moonshine_mlp.hip` | Gated SiLU activation. |
| `attention/moonshine_attention.hip` | Decoder self-attention and cross-attention. |

### Speech, vision, OCR, and forecasting

| Source | Purpose |
| --- | --- |
| `vibevoice/encoder.hip` | Speech encoders/connectors and Qwen2 attention/cache operations. Its `vv_attention_spans` is the strict span-attention parent. |
| `vibevoice/attention_spans_splitk.hip` | Split-K decode span attention: the production sibling of `vv_attention_spans`, one block per (KV head, KV split) with the query group folded in. |
| `vibevoice/decoder.hip` | Streaming speech-decoder convolutions and upsampling. |
| `vibevoice/diffusion.hip` | Diffusion-head normalization, modulation, and solver steps. |
| `evie/evie_ops.hip` | Vision patch embedding, normalization, attention, and merger operations. |
| `vision/gemma4_vision.{hip,py}` | FP32 Gemma 4 image RMSNorm, elementwise stages (including fused GELU*up), X/Y rotary head layouts, softmax and spatial pooling; `vision_*` / `fp32` / `gemma4` registrations share gfx11 sources. The runtime composes these primitives with the packed FP16 products and attention of the Hy4 vision kernels, or with rocBLAS linear and attention contractions on backends without them. |
| `surya/surya_ops.hip` | Surya normalization, query/gate splitting, span-aware cache writes, fused attention and strict unfused QK/softmax/AV fallback. |
| `timesfm/timesfm.hip` | TimesFM normalization, rotary transforms, attention, and layout operations. |
| `timesfm3/timesfm3.hip` | TimesFM 3.0 variate attention, query/key normalization, and ReLU. |

TimesFM registrations live in `timesfm/registered.py` for both `hip_gfx1100`
and `hip_gfx1151`. Layer keys are wrapper names without `_f16`/`_f32` suffixes,
with `fp16` or `fp32` quant and the empty variant. Both decoders bind exact
keys through `hipengine/dispatch/timesfm.py`; dtype or CPU fallback is not valid for
resident device buffers. FP16 uses fused QKV normalization/scatter and flash
attention. The registered FP32 RoPE, head normalization, scaling, scatter and
scalar attention primitives form the strict unfused chain; TimesFM 3.0 also
uses separate variate Q/K normalization and `timesfm3_sgemm_f64acc` in FP32.

### YuE2 music generation

| Source / shared family | Purpose |
| --- | --- |
| `yue2/nar.hip` | Non-autoregressive attention, rotary transforms, cache gathering, step embeddings, and midpoint solver updates. |
| `yue2/nar_wmma.hip` | Matrix-tiled non-autoregressive attention with changed arithmetic. |
| `yue2/vae.hip` | FP32 audio-decoder convolutions, transposed convolutions, Snake activation, and residuals. |
| `vibevoice/encoder.hip` | Shared normalization, rotary, span-cache writes, attention, and residual operations. |
| `vibevoice/attention_spans_splitk.hip` | Decode span attention split over the KV range; the `production` variant of `vv_attention_spans`. The host plan sizes the split count from the context and the device compute-unit count. |
| `linear/dense_gemv.hip` | Shared autoregressive projections and output head, including exact paired-branch row tiles and phase-windowed output. |
| `rotary/qwen35_rotary.hip`, `fused/paro_silu.hip` | Shared decode rotary and gated activation operations. |

### Speculative decoding

| Source | Purpose |
| --- | --- |
| `speculative/dflash_drafter.hip` | DFlash draft-model projections, normalization, attention, and metadata. `dflash_gqa_attention` / `f32_bf16_staged` splits exact score, softmax and value passes using caller-owned FP32 scores; `f32_bf16` is the monolithic parent. |
| `speculative/dflash2.hip` | DFlash2 dynamic convolution, top-k, and candidate selection. |
| `speculative/solospec.hip` | SoloSpec LoRA deltas for the mask rows of a packed INT8 check, and masking of one logit. `solospec_lora_down` reads the shared INT8 workspace, `solospec_lora_up` adds to one or three BF16 outputs in place. |
| `speculative/dflash_accept.hip` | Draft-chain acceptance and commit summaries, plus the greedy-chain EOS budget bound applied before accept. |
| `speculative/dflash_commit.hip` | Commit selected recurrent states and cursors. `linear_state_pair_copy/f32/chunked_i32` copies rollback snapshots through device pointer tables on gfx1100 and gfx1151; per-state copies remain the fallback for unsupported layouts. |
| `speculative/mtp.hip` | Multi-token prediction proposal, routing, and acceptance helpers. |
| `speculative/mtp_nextn.hip` | NextN draft-layer projections, attention, and expert operations. |
| `speculative/sampled_accept.hip` | Probabilistic draft-chain acceptance and residual sampling. |

## Exact and production implementation map

`strict` names an exact or parent-parity contract; `production` is a selection
profile, not a synonym for approximate math. Production can select exact
kernels too. The profile manifest identifies each selected variant and its
strict fallback; backend packages supply shape-specific choices. See
[EXECUTION-PROFILES.md](EXECUTION-PROFILES.md) for the numerical contracts.

| Model / quant family | Strict or unfused implementation | Alternate / production implementation | Source family |
| --- | --- | --- | --- |
| Qwen/PARO `w4_paro` | Pack8 projections, separate rotation/SiLU/combine | Fused rotation/projection and selected feed-forward chains; matrix-tiled prefill | `quant/paro_awq_gemv`, `quant/paro_moe_ffn_fused`, `wmma/paro_awq_wmma` |
| GGUF Q4/Q5/Q6 T16 | Scalar/row-tiled projections and primitive residual/weighted sums | Matrix-tiled prefill, dual+SiLU, weighted-down and residual composites | `quant/gguf_t16_selected_gemv`, `quant/gguf_k_t16_selected_prefill`, `quant/gguf_q4_k_t16_selected_prefill` |
| GGUF Q4 T16 fused expert slab | Registered selected-row projection primitives and split-parent WMMA | `moe_linear` / `gguf_q4_k_t16_v1` / `selected_dual_wmma_prefill_fused_bf16_bf16_out`: one expert-major gate/up slab, explicit full expert stride, transient LDS transpose with split-parent arithmetic | `quant/gguf_q4_k_t16_selected_prefill` |
| GGUF Q4/Q5/Q6 library routes | Exact raw/T16 projections | Dequantized FP16 rocBLAS and activation-quantized integer prefill | `quant/gguf_q6_k_f16_rocblas_prefill`, `quant/gguf_k_mmq_prefill`, `quant/gguf_q4_k_q8_1_selected_prefill` |
| GGUF Q8_0 | Raw/T16 GEMV and exact row-batched variants | Matrix-tiled and integer prefill; packed-integer verifier projections | `quant/gguf_k_gemv`, `quant/gguf_q8_0_t16_*`, `quant/gguf_q8_0_mmq_prefill`, `quant/gguf_q8_0_dp4a_gemv` |
| Qwen4Exp Q5_1 experts | Selected GEMV and exact grouped projections | `selected_grouped_wmma_prefill_compact_bf16_bf16_out` | `quant/qwen4_exp_q5_1` |
| Qwen4Exp branch mixing | `strict_unfused` | Fused gated branch mean | `fused/qwen4_exp_gr` |
| Qwen4Exp recurrent attention | `qwen4exp_sigmoid_strict_prefill` | `qwen4exp_sigmoid_peer_prefill` | `linear_attn/qwen4_exp_gdn` |
| Qwen4Exp sparse attention | `strict_rows_spans`, exact ordered decode variants | `production_wave32_h128_spans`, `production_rows_wave32_h128_spans` | `attention/qwen4_exp_qsa` |
| Laguna FP16 | Scalar/tiled projections and strict attention | Matrix-tiled projections, flash prefill, and fused attention/output gate | `linear/laguna_f16_projection`, `attention/laguna_kv_attention`, `attention/laguna_flash_attention_prefill` |
| Muse Glimmer GGUF `gguf_q4_k_m` | Eager resident chain: raw-layout GGUF linear, gemma4 plain-weight norms, fused QK-norm+NEOX rotary (load-time NORM->NEOX row permutation), keep-mask SWA / NoPE-full attention, sigmoid gate mul, SiLU-mul | Performance-phase owners pending (campaign P4); contiguous BF16 KV bring-up cache | `hipengine/runtime/muse_glimmer.py`, `gemma4/gemma4_norm`, `gemma4/gemma4_attention`, `fused/gguf_ops`, `fused/paro_silu` |
| Muse Glimmer vision mmproj | F32-dequantized weights, rocBLAS sgemm contractions, registered FP32 primitives (layernorm, 2D rope, masked softmax, shuffle) | Performance-phase owners pending; grid-aligned inputs (Lanczos resize pending) | `vision/muse_glimmer_vision`, `hipengine/runtime/muse_glimmer_vision.py` |
| Moonshine FP16 | Separate projection, activation, residual, and norm | Fused MLP/residual/norm; optional CUDA CUTLASS attention | `linear/moonshine_projection`, `fused/moonshine_*`, `norm/moonshine_layernorm`, CUDA `attention/moonshine_attention_cutlass` |
| Gemma 4 GGUF `gguf_q4_k_m` prefill attention | `gemma4_plain`: scalar strict attention with an exact decode twin | `gemma4_staged`: strict-order FP32 score, softmax and P*V stages with global score workspace and bounded LDS, the exact-chain variant for head_dim 256/512 and the rollback lever for the decode scope. `gemma4_flash`: key-sliced flash decode with per-slice partials and a combine. It serves one-token decode wherever the shape is admitted and the split policy asks for more than one slice (from about 1,024 keys), with no plan selection needed, and the production plan selects it explicitly for the untrimmed global step (head_dim 512, GQA ratio 8) past the resident LDS bound, where the launcher's flash request is honoured ahead of that bound and the native path would otherwise use its owned-global-logits class kernel. Below the bound the resident logits row still fits and the native path stays available. The slice count is the larger of the occupancy target and the smallest count whose per-block LDS logits fit. `gemma4_flash_long` is the same kernel with one slice per 128 keys past 8192 keys (at most 1024 slices); the gfx1100 production plan selects it. Staged score CTAs group up to eight query heads per KV head with exact-row variants, and the singleton PV is pipelined. `gemma4_wmma_flash` (sliding) and `gemma4_wmma_flash_full` (head_dim 512) are the production multi-row prefill defaults under the section 2.11 envelope (EXECUTION-PROFILES); strict `gemma4_plain` remains the registered fallback | `gemma4/gemma4_attention`, `gemma4/gemma4_attention_staged`, `gemma4/gemma4_attention_prefill_wmma`, `gemma4/gemma4_attention_prefill_wmma_full` |
| VibeVoice BF16 | `strict` primitives and incremental prefill | Fused depthwise convolution, matrix-tiled frontend, and library prefill | `vibevoice/encoder`, `vibevoice/registered.py` |
| TimesFM | FP32 attention | FP16 matrix-tiled flash attention | `timesfm/timesfm` |
| YuE2 autoregressive BF16 | Row-by-row dense GEMV prefill; `vv_attention_spans` decode attention | FP16-converted hipBLASLt batched prefill; paired two-row projection row tiles; `vv_attention_spans` `production` variant, split over the KV range | Shared `linear/dense_gemv`, `vibevoice/encoder`, `vibevoice/attention_spans_splitk`, `hipengine/runtime/yue2_ar.py` |
| YuE2 non-autoregressive attention | `nar_attention_f32` | `nar_attention_wmma` with changed arithmetic | `yue2/nar`, `yue2/nar_wmma` |

These rows identify related implementations, not blanket profile assignments:
exactness, supported inputs, and selection scope belong to each variant.

### CUDA shared support

`smoke/smoke_add.{cu,py}` validates the CUDA build/runtime path. There is no CUDA PARO or general GGUF/Laguna catalog yet; adding one requires peer `.cu` implementations or an explicit architecture-qualified library integration, not a backend branch in engine code.

## Device translation-unit inventory

This is the mechanical inventory of every in-tree HIP/CUDA device translation unit. The semantic catalogs above are the primary organization; this tree is the completeness check. A translation unit may implement many registry keys and template instantiations.

```text
hipengine/kernels/hip_gfx1100/
├── attention/
│   ├── dms_compact.hip
│   ├── laguna_flash_attention_prefill.hip
│   ├── laguna_kv_attention.hip
│   ├── maple_attention.hip
│   ├── moonshine_attention.hip
│   ├── paged_attn_decode.hip
│   ├── paged_kv_write.hip
│   ├── qwen4_exp_qsa.hip
│   ├── qwen4_exp_qsa_int8.hip
│   └── qwen4_exp_qsa_wmma.hip
├── convert/
│   ├── cast.hip
│   └── gather.hip
├── dispatch/
│   └── moe_c1_dispatch.hip
├── fused/
│   ├── gguf_ops.hip
│   ├── laguna_attention.hip
│   ├── moonshine_glue.hip
│   ├── moonshine_mlp.hip
│   ├── paro_combine.hip
│   ├── paro_silu.hip
│   ├── qwen4_exp_gr.hip
│   ├── qwen4_exp_mixer.hip
│   └── qwen4_exp_ple.hip
├── linear/
│   ├── dense_f16_gemm.hip
│   ├── dense_gemv.hip
│   ├── dense_small_n.hip
│   ├── laguna_f16_projection.hip
│   ├── lm_head.hip
│   ├── moonshine_projection.hip
│   ├── moonshine_w8a16.hip
│   └── narrow_f32_gemm.hip
├── linear_attn/
│   ├── conv.hip
│   ├── gdn.hip
│   ├── qwen4_exp_gdn.hip
│   └── qwen4_exp_gdn_heads.hip
├── moe/
│   ├── group_scatter.hip
│   ├── laguna_router.hip
│   ├── maple_moe.hip
│   ├── qwen4_exp_router.hip
│   └── router.hip
├── norm/
│   ├── inkling2_attention_prepare.hip
│   ├── inkling2_controller.hip
│   ├── inkling2_residual.hip
│   ├── moonshine_layernorm.hip
│   └── rmsnorm.hip
├── quant/
│   ├── gguf_expert_pack8_gemv.hip
│   ├── gguf_iq2_xs_mmq_prefill.hip
│   ├── gguf_dense_unpack.hip
│   ├── gguf_iq_expert_decode.hip
│   ├── gguf_iq_gemv.hip
│   ├── gguf_iq_routed_gemm.hip
│   ├── gguf_iq_window.h
│   ├── qwen4_exp_q5_1.hip
│   ├── qwen4_exp_routed_f16.hip
│   ├── qwen4_exp_shared_experts.hip
│   ├── gguf_iq_selected_prefill.hip
│   ├── gguf_iq_source_mmq_prefill.hip
│   ├── gguf_k_gemv.hip
│   ├── gguf_k_mmq_prefill.hip
│   ├── gguf_k_wave.h
│   ├── gguf_screened_head.hip
│   ├── gguf_k_selected_pack8_gemv.hip
│   ├── gguf_k_selected_prefill.hip
│   ├── gguf_k_t16_selected_prefill.hip
│   ├── gguf_nvfp4_gemv.hip
│   ├── gguf_q3_k_gemv.hip
│   ├── gguf_q4_k_gemv.hip
│   ├── gguf_q4_k_moe_ffn_fused.hip
│   ├── gguf_q4_k_pack8_gemv.hip
│   ├── gguf_q4_k_prefill.hip
│   ├── gguf_q4_k_q8_1_mmq_prefill.hip
│   ├── gguf_q4_k_q8_1_selected_prefill.hip
│   ├── gguf_q4_k_selected_pack8_gemv.hip
│   ├── gguf_q4_k_selected_prefill.hip
│   ├── gguf_q4_k_t16_selected_prefill.hip
│   ├── gguf_q5_k_f32_rocblas_prefill.hip
│   ├── gguf_q6_k_embedding.hip
│   ├── gguf_q6_k_f16_rocblas_prefill.hip
│   ├── gguf_q6_k_pack8_gemv.hip
│   ├── gguf_q6_k_t16_gemv.hip
│   ├── gguf_q8_0_dense_wide.hip
│   ├── gguf_q8_0_register_tiles.hip
│   ├── gguf_q8_0_dp4a_gemv.hip
│   ├── gguf_q8_0_mmq_prefill.hip
│   ├── gguf_q8_0_pack8_gemv.hip
│   ├── gguf_q8_0_prefill.hip
│   ├── gguf_q8_0_raw_to_t16.hip
│   ├── gguf_q8_0_t16_gemv.hip
│   ├── gguf_q8_0_t16_prefill.hip
│   ├── gguf_q8_0_t16_small_batch.hip
│   ├── gguf_t16_selected_gemv.hip
│   ├── gguf_x8_selected_gemv.hip
│   ├── maple_ternary.hip
│   ├── paro_awq_gemv.hip
│   ├── paro_marlin_k.hip
│   ├── paro_moe_ffn_fused.hip
│   └── w8a16_linear.hip
├── rotary/
│   ├── paro_rotate.hip
│   └── qwen35_rotary.hip
├── runtime/
│   ├── laguna_launch_batch.hip
│   └── state.hip
├── sampling/
│   ├── sampler.hip
│   └── shortlist.hip
├── smoke/
│   └── smoke_add.hip
├── speculative/
│   ├── dflash2.hip
│   ├── dflash_accept.hip
│   ├── dflash_commit.hip
│   ├── dflash_drafter.hip
│   ├── mtp.hip
│   └── mtp_nextn.hip
└── wmma/
    └── paro_awq_wmma.hip

hipengine/kernels/cuda_sm120a/
├── attention/
│   ├── maple_attention.cu
│   ├── moonshine_attention.cu
│   └── moonshine_attention_cutlass.cu
├── encoder/
│   ├── moonshine_encoder.cu
│   ├── moonshine_encoder_cudnn.cu
│   └── moonshine_encoder_lt.cu
├── fused/
│   ├── moonshine_glue.cu
│   └── moonshine_mlp.cu
├── linear/
│   ├── lm_head.cu
│   ├── maple_lm_head.cu
│   └── moonshine_projection.cu
├── moe/
│   ├── group_scatter.cu
│   └── maple_moe.cu
├── norm/
│   ├── maple_rmsnorm.cu
│   └── moonshine_layernorm.cu
├── quant/
│   └── maple_ternary.cu
└── smoke/
    └── smoke_add.cu
```

`hipengine/kernels/cpu_reference/` is cataloged separately above because it contains Python/NumPy oracles rather than device translation units. `hipengine/kernels/cuda_sm86/` is an empty backend scaffold.

## Fused and composite fallback map

Each fused composite has a registered strict unfused chain. Exact variants and
rounding boundaries are defined in the wrappers and execution profiles.

| Composite family | Paths | Unfused chain |
| --- | --- | --- |
| `add+rmsnorm`, `add_rmsnorm` | HIP Qwen/GGUF; CUDA Maple helper | add/residual boundary → RMSNorm |
| `head_rmsnorm+partial_rotary` | HIP PARO/GGUF/Laguna | head RMSNorm → partial rotary |
| `head_rmsnorm+partial_rotary+kv_write` | HIP Laguna | head RMSNorm → partial rotary → KV write |
| `attention_projection+head_rmsnorm+partial_rotary+kv_write` | HIP Laguna | projection (pair/triple/quad as applicable) → head RMSNorm → partial rotary → KV write |
| `rotate+selected_dual_pack8_gemv` | HIP PARO | selected dual pack8 GEMV → output rotate, or explicit rotate and projection primitives matching the variant |
| `split_qgate+key_cast` | HIP PARO | split query/gate → key cast |
| `weighted_lanes_sum+shared_add` | HIP PARO | weighted lane reduction → shared add |
| `shared_gate_combine+residual` | HIP PARO/GGUF | shared-gate combine → residual add |
| `weighted_sum+shared_gate+residual` | HIP PARO/GGUF | selected weighted sum → shared-gate combine → residual add |
| MoE tail + RMSNorm composites | HIP PARO/GGUF/Laguna | weighted/shared combine → residual/tail → next RMSNorm |
| `moe_linear+weighted_sum` | HIP GGUF selected down | selected down projection → slot-order weighted reduction |
| `linear+residual` | HIP GGUF | linear projection → rounded residual add |
| `linear+add+rmsnorm` | HIP Laguna | source-F16 projection → add/residual → RMSNorm |
| Linear-attention snapshot composites | HIP GGUF/DFlash | Conv or GDN primitive → cast if named → state snapshot |
| `laguna_attention_decode+attention_gate` | HIP Laguna | attention decode → softplus/sigmoid gate publication |
| `moonshine_partial_rope+moonshine_self_cache` | HIP and CUDA Moonshine | partial RoPE → fixed self-cache append |
| `moonshine_residual+moonshine_layernorm` | HIP and CUDA Moonshine | rounded residual add → LayerNorm |
| Moonshine MLP projection composites | HIP/CUDA Moonshine | bias projection → gated SiLU; projection → rounded residual |
| `moe_ffn_selected/fused_dual_silu_down_*` | HIP GGUF Q4_K | selected dual gate/up projection → SiLU/product → selected down projection |
| `router_topk` (Gemma 4 rows=1) | HIP gfx1100 Gemma 4 decode | router_prescale → router_logits → router_select → expert_weight_scale |
| `moe_ffn_selected/fused_rotate_dual_silu_rotate_down_*` | HIP PARO | rotate1 → selected dual pack8 gate/up → SiLU/down-rotate → selected down pack8 projection |

Fallback requirements:

- Strict fused and unfused paths share exact/parent-parity fixtures at every
  published low-precision boundary. Production fused paths share the strict
  fixture plus the full strict-teacher profile gate; free-running ID equality is
  diagnostic unless strict/batch-invariant says otherwise.
- Removing a strict fallback is an architectural change and requires updating this table plus `PLAN.md` if the invariant changes.
- A library call can be one stage of an unfused chain, but it does not waive the independent primitive/oracle route.

## Qwen4Exp router ordered DPP sibling

`moe/router.{hip,py}` registers
`router_logits/f32/f32_hidden_token_tile4_dpp_exact`, aliased to gfx1151
alongside the unchanged `f32_hidden_token_tile4_dense_exact` strict parent.
The candidate keeps tile4's per-thread FMA assignment and 256-way reduction
tree: one LDS publication, register-folded inter-wave pairs, ordered DPP
wave finish. Raw-pointer signatures, output strides and selection ABI are
unchanged. The gfx1151 `gguf_ud_q4_k_xl` production profile selects the
F16 WMMA GEMM producer; DPP serves small multirow widths and named rollback.
Its historical canonical D128 full-logit/state/KV gate,
576 natural-router captures and row-isolation/ownership fixtures passed. The
tracked-clean same-residency twelve-case A/B improves weighted prefill
+0.553%/+0.486%/+0.589% at p512/p1024/p4096, all cases positive. Strict
and Q4_K_M keep tile4; no gfx1100 execution or decode-speed claim.
The tile4 parent remains registered as strict fallback and temporary rollback.
Evidence: `benchmarks/results/2026-10-05-qwen4exp-router-dpp/README.md`.

On gfx1151, `router_logits/f32/f32_hidden_k2048_e256_vector_dpp_exact`
refines the tile4 route for K2048, 256 experts, and 33–4096 rows. It uses
aligned vector operand loads and preserves the same FP32 reduction tree.
Unaligned inputs use the dense tile4 parent.

## Qwen4Exp experts of 2 to 56 rows

`quant/qwen4_exp_shared_experts.{hip,py}` serves steps of several requests and
checks of drafts at K2048, N512, 256 experts and top 8, from the raw GGUF
tensors. All keys have the variant `shared_experts_k2048_n512_e256_top8`:

- `moe_group_compact/generic`: sorts up to 448 routed lanes by expert, with the
  bounds of each expert's lanes and the list of experts in use, in one launch.
- `moe_linear_pair/{gguf_q4_k,gguf_q5_k}`: gate, up and SwiGLU in one launch.
- `moe_linear/{gguf_q5_k,gguf_q6_k}`: the projection back.

A wave decodes one weight row and multiplies it with up to four rows that chose the
expert, so memory is read once per expert in use. Each lane takes a 4-byte word of a
block, so that one load of a wave brings all codes of 256 weights, and the loads of
four blocks go out together. That reads 200 to 220 GB/s on a Radeon 8060S. A row has
the same bits in any company, but not those of the exact one-row kernels, so these
kernels belong to the production plan (`few_rows`). Strict, and other shapes and
formats, take the routes below.

## Qwen4Exp passes of one to eight rows

With so few rows a pass takes as long as reading its weights, so these kernels keep
memory busy. `small_block_kernels` publishes them for the production plan through
`hipengine/runtime/gguf_few_rows.py`. All are registered for `hip_gfx1151`.

- `gr_mixer/gguf_q8_0/one_launch_f16` (`fused/qwen4_exp_mixer.{hip,py}`): a whole
  residual mixer, K2048 with rank 256 or K2560 with rank 320. Its groups take the
  items of each phase from counters and load the weights of the next phase while they
  wait. A group only waits for items that running groups hold. The state of a mixer
  (`STATE_BYTES`) has to be zero before its first launch, and every launch leaves it so.
  The mixed rows come out in FP32 and in half precision.
- `router/f32/one_launch` (`moe/qwen4_exp_router.{hip,py}`): the products with all experts'
  rows, the choice of the likeliest ones with their weights, and the rows in BF16, for 256
  experts of K2048 or 512 of K2560. The loader keeps the FP32 router once more in BF16 where
  that loses nothing, as in files made from BF16 models, and the kernel reads that copy.
- `linear_set/gguf_q8_0/wave_set_f32_out` (`quant/gguf_q8_0_wave_rows.{hip,py}`): up to
  four matrices times the same rows, for the recurrent layer's and the attention's
  inputs. Up to four rows may be FP32. More are read in half precision. Matrices of up
  to 3 MB also take 9 to 56 rows, eight per launch, as they stay in a cache meanwhile.
- `linear/gguf_q8_0/wave_rows_*`: one matrix, with BF16 forms for the DFlash2 drafter.

The GGUF launchers of Qwen3.5 and Qwen3.6 use the same kernels with BF16 rows and results
(`hipengine/runtime/gguf_q8_raw.py`): wave rows for one to eight rows, register tiles from
40 on. A backend asks for weights in that form with `GGUF_DENSE_Q8_0_RAW`. Only gfx1151 does.

## Screened output head

`quant/gguf_screened_head.{hip,py}` finds the likeliest token after each row, 16 rows
at a time, without reading the whole output head. It takes Q6_K and Q8_0 heads of 2,048,
2,304, 2,560, 2,816 or 5,120 features (key `head_sketch / gguf_q6_k / two_signs_k2048` and so on),
and BF16 heads of up to 4,096 features (`head_sketch / bf16 / two_signs_bf16`), with FP32 or BF16
inputs. Q6_K rows may also lie in the T16 tiles of the Qwen3.5 loader. Each format, width and input is a build of its
own. The keys resolve to the class `HeadSketch`, which
belongs to the weights and is made on the device: 130 MB for Qwen4's 248,320 tokens
(`hipengine/runtime/qwen4_exp_head.py`), 277 MB for NemoChonk's 262,144 tokens of 3,072
features. Each user has a `ScreenedHead` with scratch of its own.

Every head row has one sign per weight under a fixed random rotation of 2,048, 2,560, 3,072,
4,096 or 5,120 values. Shorter rows end in zeros. A scan
of the signs gives each token an upper bound for its logit. The 64 best estimates
are computed exactly, and the tokens whose bounds reach the best of them are looked at
again with a second sign per weight. The few that are still left are computed
exactly, with the bits of the one-row head. A bound lies 6.5 standard deviations
above its estimate, so in theory the result is that of the whole head but for about
one token in 10^10. Observed with `scripts/qualify_screened_head.py`: no difference in 90,720
positions of real text of Qwen4 (on gfx1151) and in 27,008 of NemoChonk (on gfx1100). On
2027-01-02 it counted apart what the screen decides itself, by rows per pass, on gfx1151:

| Model, real text | Positions | Left to the whole head, passes of 1 / 4 / 16 rows | Wrong among the others |
| --- | ---: | ---: | ---: |
| Qwen3.6-35B-A3B | 26,672 | 0 / 0 / 0 | 0 |
| Qwen3.8-27B | 6,832 | 0 / 0 / 0 | 0 |
| Inkling 2 Mini | 27,520 | 0 / 0 / 0 | 0 |
| Hy4.1 Flash | 7,168 | 0 / 0 / 0 | 0 |
| Qwen3.8-Flash-Next | 27,040 | 8 / 32 / 128 | 0 |
| Gemma 4 26B-A4B | 27,072 | 316 / 1,168 / 6,624 | 0 |

If a pass leaves more candidates than the list holds, all its rows go to the whole head. That happens with random tokens
and at uncertain positions in some languages, such as Thai and Korean.

`launch_draws` prepares sampling. A row with temperature `T` gets a `Shortlist`: the exact
logits of all tokens within `10 T` of the best one, but at most 8 below it, what all others
weigh together, and how wrong that may be. The weight comes from the second sign: the sum of
`exp(estimate / T + deviation^2 / 2)`, which is right on average, and its own deviation. It lies
between 0 and that sum plus 6 deviations. `generation/sampling.py` draws from the list, and gives the
token only if it is the same for every weight that is possible. Otherwise the caller reads the
whole row, whose input is still on the device. The sums are whole numbers, so they do not
depend on the order of the additions. Observed on NemoChonk: the token of the whole row at all of 31,104
positions with five temperatures and four sets of limits, and no weight outside its range. In
answers the model wrote itself, 0 to 4 of 512 draws needed the whole row at temperatures up to 1,
and 208 at 1.5.

The Qwen4 batch runner uses the sketch in `production` and `fast` for steps and checks in
which nobody asks for logits. Sampled requests need them, and so do all others in
the same pass. NemoChonk's runner uses it for greedy and for sampled requests, but not if one in
the pass asks for logprobs. Gemma 4 uses it for checks and steps in which all requests are
greedy and need no other score, and Inkling 2 for a greedy request alone. Qwen3.5 and 3.6
(`hipengine/runtime/gguf_greedy_head.py`) use it in every pass of a production plan whose
caller wants tokens alone, recorded ones included: there `launch_tokens` leaves the tokens on
the device, and its kernels compute the whole head themselves if the lists overflow. Logits
that somebody asks for afterwards are computed from the hidden rows. Their MTP drafts take
the 16 likeliest tokens from it. Hy4.1 gives it every row whose request a list can settle:
`winners` are lists of the likeliest token alone for greedy requests, `launch_draws` serves the others,
and `generation/row_scores.py` computes a whole row when somebody asks for it. `strict` always reads the whole head.
`shortlist` finds the 16 likeliest tokens in the same way, with the 16th best of the
64 exact products as the limit and bounds of one deviation. Qwen4's DFlash2
drafter takes its candidates from it, and NemoChonk's MTP head its drafts. That head also
needs the chance of a draft: its share of the 16 tokens and 27 times the 16th, which
stands for all others.

## Qwen4Exp routed-expert F16 GEMMs

`quant/qwen4_exp_routed_f16.{hip,py}` registers three routes, aliased to
gfx1151, that read the **raw** GGUF expert tensors (no repacked copy):

- `moe_linear/{gguf_q4_k,gguf_q5_k}/selected_routed_f16_dual_silu_wmma_prefill_bf16_bf16_out`
  (Q5_K also under `linear`): gate and up in one launch with the SwiGLU
  epilogue, macro tiles of 64 or 128 grouped rows.
- `moe_linear/{gguf_q5_1,gguf_q8_0,gguf_q4_k,gguf_q5_k,gguf_q6_k}/selected_routed_f16_wmma_prefill_bf16_bf16_out`
  (Q8_0 also under `linear`): one projection, macro tiles of 16, 48 or 64
  grouped rows (16 or 48 for Q4_K and Q5_K).
- `moe_linear/{gguf_q5_1,gguf_q8_0,gguf_q4_k,gguf_q5_k,gguf_q6_k}/selected_routed_f16_wmma_prefill_work_queue_bf16_bf16_out`:
  the single-projection work-queue variant. `qwen4_exp_routed_f16_tile_map_ordered`
  sorts experts by descending grouped row count, emits the tile map, and resets
  the claim counter; the persistent kernel claims `(tile, row_block)` items
  from that counter instead of launching the static capacity grid.

Each block stages two 32-element K blocks of packed codes for 128 output
rows in LDS, decodes them to F16 in registers (`1024 + q` through a byte
permute into the half mantissa, then one packed FMA with the block scale and
bias), and runs F16 WMMA with F32 accumulation over the whole K extent
against up to 128 grouped activation rows. A weight tile is therefore decoded
once per macro tile rather than once per 16 rows, and there is no integer
risk tracking or repair pass. Outputs are BF16 rows in the grouped
(expert-sorted) order. The paired gate/up kernel reads token-major BF16
activations through the grouped lane map (`row_lanes[r] // top_k`), so the
runner launches the metadata-only `qwen35_moe_group_scatter` and no grouped
copy of the activations is written; without a lane map it reads grouped rows
as `qwen35_moe_group_scatter_gather_lowp` lays them out. Activations are
converted to F16 while staged. `qwen4_exp_routed_f16_tile_map` expands
the int64 grouped prefix into `(expert | tile << 16)` int32 entries on the
device and publishes the live count, so the static GEMM grid is sized to a
bound with no device read. Both tile maps accept inclusive `min_rows` and
exclusive `max_rows` filters, and the runner bounds each filtered cohort's
tile capacity; above a mean bucket of six rows (and at least 16 experts) the
runner launches mixed-width cohorts without a device read: gate/up sends
experts below 65 rows to 64-row tiles and hot experts to 128-row tiles, while
down sends experts below 49 rows to 48-row tiles and hot experts to 64-row
tiles when the quant supports 64 (Q4_K/Q5_K down stays uniform at its 48-row
cap). Smaller batches keep the uniform single-cohort launch. The production
Qwen4Exp down route builds the ordered map and uses the persistent work queue;
strict/fast and the paired gate/up owner keep the static grid and map, and all
profiles share the bit-exact cohort planner.

The kernel body is ported from gufo v0.12.0 (`88090afb`, MIT),
`src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp`
`RoutedF16GEMMKernel`; the file header records the hipEngine changes.

This is a reduced-precision operand route: it changes arithmetic relative to
the exact grouped owners. The `production` plan for `qwen4_exp_gguf` /
`hip_gfx1151` / `gguf_ud_q4_k_xl` selects it
(`HIPENGINE_QWEN4_EXP_ROUTED_F16`, published by that plan's binder) as part
of the F16 route composition gated in
`benchmarks/results/2026-10-14-qwen4exp-fast-composition-gate-2/README.md`.
The strict fallbacks are the registered exact grouped chains. Correctness test:
`tests/test_gpu_qwen4exp_routed_f16.py` (CPU-reference outer floor plus a
relative-error bound, all four quants, every tile width, ragged buckets and
non-tile-multiple output widths). Evidence:
`benchmarks/results/2026-10-13-qwen4exp-fast-routed-f16/README.md`.

## Qwen4Exp QSA block scoring

`attention/qwen4_exp_qsa.hip` `qsa_score_h4_d128_tiled_f32_kernel` scores a
16-query x 16-block tile per workgroup from operands staged in LDS, one
thread per (query, block) pair, for four index heads of 128 dimensions and
at least 16 queries. For one to four queries,
`qsa_score_h4_d128_reg_rows_f32_kernel<NQ>` gives each lane one (block, head)
pair, eight blocks per warp, stages the query and key tiles once per CTA in
padded LDS, and reduces the four ReLU terms with two shuffles. 5 to 15
queries, such as a draft check with four drafts, run it for up to four at a
time. Other geometries keep `qsa_score_f32_kernel` (one 32-thread
workgroup per pair, four threads doing work). Each head's dot product and the
four-term ReLU sum keep the parent's order, so the scores are bit-identical;
`parent=True` on the wrapper launches the parent on any geometry. Correctness
tests: `tests/test_gpu_qwen4exp_qsa_score_tiled.py` and
`tests/test_gpu_qwen4exp_qsa_score_reg_rows.py` (bitwise parity over ragged
tiles and ReLU/zero edges, plus the CPU reference). They run in every profile.

## Qwen4Exp fused sigmoid gated mean without a gate store

`fused/qwen4_exp_gr.hip` `gated_mean_sigmoid_f32_kernel<STORE_GATE>`: the
`false` instantiation (`qwen4_exp_gated_mean_sigmoid_f32(store_gate=False)`)
applies the sigmoid inside the gated-mean pass and leaves the logits buffer
untouched. The wide hyper-connection up route uses it in place of
`sigmoid_f32` followed by `gated_mean_f32`; no caller reads the gate after a
hyper-connection read, and on that route `scratch.gate` holds logits. The
mixed output is bit-identical to the pair. Correctness test:
`tests/test_gpu_qwen4exp_gr_sigmoid_mean_no_gate.py`.

## Qwen4Exp hyper-connection read kernels (prefill)

A read of more than 256 rows in the `gguf_ud_q4_k_xl` production plan is
three launches plus the down GEMM, none of which writes the FP32 normalized
plane or the gate logits:

- `fused/qwen4_exp_gr.hip` `grouped_rmsnorm_bf16_f16_scale_kernel`: the
  grouped RMS norm, storing the F16 plane the down projection reads and
  `inv_rms[rows, branches]`. Same summation tree as
  `grouped_rmsnorm_bf16_f32_kernel`, so both are the bits that kernel stores.
- `hipengine/kernels/hip_gfx1100/quant/gguf_q8_0_dense_wide.hip` `q8_0_gr_up_mean_kernel`: the K320/N10240
  up projection with the sigmoid gated mean in its epilogue. A block's 128
  weight rows are 32 hidden columns of each of the four branches, so a wave
  holds all four logits of every output it owns. The normalized value is
  recomputed as `bf16(residual) * inv_rms * weight`. It can also write
  `half(mixed)`. Bit-identical to the wide256 F16 projection followed by
  `gated_mean_sigmoid_f32_kernel`.
- `fused/qwen4_exp_gr.hip` `gr_inject_bf16_kernel`: the four inject logits
  from the BF16 residual, one block per row, in the scalar FP32 GEMV's
  summation order.

Tests: `tests/test_gpu_qwen4exp_gr_f16_direct.py`,
`tests/test_gpu_qwen4exp_gr_up_mean_fused.py`,
`tests/test_gpu_qwen4exp_gr_read_residual.py`. No external kernel body is
ported. Strict fallback: the unfused chain (`grouped_rmsnorm_bf16_f32`,
`dense_wide*`, `gated_mean_sigmoid`, scalar GEMV), restored by
`HIPENGINE_QWEN4_EXP_GR_F16_DIRECT=0`.

## F16 activation image registry

`hipengine/kernels/hip_gfx1100/linear/f16_mirror.py` holds one context-local declaration: "this F16 buffer
is `half()` of that FP32 buffer, for exactly this extent". The fused
hyper-connection up kernel and the row-split GDN norm/gate epilogue write
such an image; the F16 wide dispatch (`hipengine/runtime/gguf_linear.py`) and the
small-matrix F16 GEMM (`hipengine/kernels/hip_gfx1100/linear/dense_f16_gemm.py`) look it up by pointer and
extent and read it instead of converting. Producers' owners invalidate the
declaration before either buffer can be rewritten. Tests:
`tests/test_unit_f16_mirror.py`, `tests/test_gpu_dense_f16_gemm.py`.

## Small-matrix F16 GEMM staged kernel

`hipengine/kernels/hip_gfx1100/linear/dense_f16_gemm.hip` `dense_f16_gemm_staged_kernel` is the launch
default for uncompressed FP32/BF16 weight matrices of at least 16 columns at
64 rows or more (router logits, indexer projections, the 48-column GDN gate
projections): four-element vector staging converted in registers, the next K
tile fetched while the current one multiplies, coalesced row stores,
128x128 tile. Bit-identical to the scalar kernel in the same file, which
serves K extents that are not a multiple of 64. F16-activation entry points
skip the conversion when an image is declared.

For Hk16/Hv32/D128 bulk prefill, the gfx1151 `qwen4exp_sigmoid_prescale_prefill` variant uses separate waves to reduce query and key normalization and publishes both sums at one barrier. It keeps each output column in registers and publishes the output RMS sum separately from the next token's query and key scratch, so no barrier is needed after the output store. The narrow wave-norm variant is its strict fallback.

On gfx1151, `linear_pair / f32 / gdn_coeff_pair_k2048_n32_f32_out` computes GDN alpha and beta in one launch for K2048/N32 dense FP32 weights. It uses one row per tile in singleton decode and eight rows per tile for 512–4,096 prefill rows, with the same FP32 accumulation and reduction order as the two independent projections. Other shapes and backends keep the separate projections.

## Qwen4Exp row-split GDN prefill recurrence

`linear_attn/qwen4_exp_gdn.hip`
`qwen4_exp_gdn_prefill_rowsplit_f32_kernel<4, 4>`, registered for
`hip_gfx1151` as `gdn_recurrence_norm_gate / f32_state /
qwen4exp_gdn_rowsplit_prefill` and selected by the `gguf_ud_q4_k_xl`
production composition binder. The separate Q4_K_M production plan names
`qwen4exp_gdn_tiled16_multi_prefill`, but has a recorded numerical qualification
failure and resolves to strict. Ported from gufo `GdnRowSplitKernel` (commit 9cad139,
MIT); the file header records the hipEngine changes (state layout, in-block
norms, decay and beta). Four lanes own one value column of the 128x128
state, blocks are 128 threads, tokens are staged four at a time through LDS
with three windows of loads in flight. It applies the key and query scales
to the two dot products and sums in a different FP32 order than the
column-warp owners (relative L2 1.5e-7 over 4096 tokens). Its norm/gate
epilogue can publish `half(core)` for the output projection. It also has a
ReplaySSM verify producer (`replay_records_ptr`): the committed recurrent
state is left read-only and each token writes a compact FP32 record
(`k_heads * 128` raw keys, `v_heads * 128` values, and per-value-head
`inv_k`, `decay`, `beta`). Test:
`tests/test_gpu_qwen4exp_gdn_rowsplit_prefill.py`. Strict fallback:
`qwen4exp_sigmoid_strict_prefill`. The multi-column and row-split
implementations remain separately registered.

Both `linear_attn/qwen4_exp_gdn.hip` and `linear_attn/gdn.hip` evaluate
softplus with the fast FP32 form (`__expf` plus small-argument series or
`__logf`) and use `__expf` for decay and sigmoid gates; no global fast-math
flag is enabled. `attention/qwen4_exp_qsa.hip` uses a 32-entry constant
inverse-frequency table for 64-dim `theta=1e7` QSA RoPE and `sincosf`, with
`powf`/`cosf`/`sinf` fallback for other thetas or rotary dimensions; the QSA
context gate uses `__expf`. Router top-k selection and softmax keep libm.

## Qwen4Exp ReplaySSM verify and commit

`linear_attn/qwen4_exp_gdn.hip` registers the verify producer and commit pair
under `gdn_state_layout / f32_state`:
`qwen4_exp_gdn_prefill_rowsplit_replay_f32_kernel` (exposed through
`qwen4_exp_gdn_prefill_rowsplit_f32(replay_records_ptr=...)`) and
`qwen4_exp_gdn_replay_rowsplit_f32_kernel` (`replay_rowsplit`). The commit
kernel runs one launch across all GDN layers and replays the first `consumed`
records into the committed matrix with the same row-split geometry and FP32
update order, so the result is byte-identical to the snapshot state rows for
every acceptance count. `qwen4_exp_gdn_restore_conv_row` (`restore_conv_row`)
restores only the convolution history because conv and PLE still use row
snapshots and recompute respectively. `Qwen4ExpGGUFResidentModelRunner` selects
the replay producer only when the resolved tile-16 owner advertises
`supports_replay_records`, and keeps the per-token `gdn_matrix_rows` snapshot
path as fallback. Tests:
`tests/test_gpu_qwen4exp_gdn_rowsplit_prefill.py` covers Hv32 and Hv48
byte-exact state/conv/output replay for every acceptance count, and
`tests/test_unit_qwen4_exp_runner_transaction.py` covers capability gating,
workspace accounting and commit routing.

## Qwen4Exp GDN rows of several requests

The batch runner does not write a request's recurrent state after every token.
A pass notes what it adds to the state in a ring of records per layer and slot,
and the next passes repeat that on the state they read. After eight tokens a pass
writes the state with everything noted before it
(`hipengine/runtime/qwen4_exp_batch_updates.py`). The kernels are in
`linear_attn/qwen4_exp_gdn.hip` (`GdnUpdates`):

- `gdn_updates / f32_state / decode`: a step of independent rows, as the indexed
  decode below, which notes its update.
- `gdn_updates / f32_state / settle`: writes the states of some slots with all
  their updates, in every layer.
- `gdn_chains / f32_state / recurrence`: a check of several requests' drafts. The
  rows of a request are successive tokens, and a small table names the first row,
  the row count, the state slot and the updates of each request, so one launch per
  layer covers all of them. Keeping some of the rows moves a count and takes no launch.
- `gdn_chains / f32_state / conv` (`linear_attn/conv.hip`) and `commit`: the
  convolution of a check, which leaves the live history alone, and the launch that
  takes the inputs of the kept rows into it.

Results are bit-identical to each request alone and to steps that write the
state (`tests/test_gpu_qwen4exp_gdn_chains.py`). `Qwen4ExpGGUFBatchRunner.check`,
`commit_check` and `discard_check` use the check.

## Qwen4Exp indexed GDN decode primitive

`linear_attn/qwen4_exp_gdn.{hip,py}` provides
`qwen4_exp_gdn_decode_rowsplit_indexed_f32_kernel`, registered as
`gdn_recurrence_norm_gate / f32_state / qwen4exp_gdn_indexed_decode`.
Each row advances one independent recurrent-state slot, rather than one token
in a shared causal chain. Inputs and outputs have explicit row strides; the
state slab is `[state_slots, value_heads, 128, 128]` FP32. Slot indices must be
unique and in range. The raw-pointer caller remains responsible for allocation
sizes and lifetime. This variant is available through the gfx1100 kernel package
and its gfx1151 registration; source location is not device qualification.

The single-row `qwen4exp_gdn_rowsplit_decode` and
`qwen4exp_sigmoid_strict` variants remain available as fallbacks/oracles.
Focused tests are `tests/test_unit_qwen4exp_gdn_indexed_decode.py` and
`tests/test_gpu_qwen4exp_gdn_indexed_decode.py`. Evidence and hardware scope:
[primitive worklog](../worklog/entries/20261018T000834.117311Z-lhl-qwen4exp-gdn-indexed-decode-380030.md).
The batch runner uses the form that notes its updates, `gdn_updates`.

## Qwen4Exp indexed F32 convolution decode primitive

`linear_attn/conv.{hip,py}` registers
`linear_attn_conv_decode / f32_state / qwen4exp_conv_indexed_decode` in the
gfx1100 package and its gfx1151 mirror. One packed input row advances one unique
slot in a `[state_slots, channels, kernel_size]` FP32 history slab. Duplicate
or out-of-range slots reject the entire batch before any state/output write;
host index validation provides the diagnostic. Raw-pointer callers own buffer
sizes, lifetimes and validation before using output. The single-row
`qwen35_linear_attn_conv_decode_f32` remains the arithmetic oracle/fallback.

Tests: `tests/test_unit_qwen4exp_conv_indexed_decode.py` and
`tests/test_gpu_qwen4exp_conv_indexed_decode.py`. The
[worklog](../worklog/entries/20261018T002058.635279Z-lhl-qwen4exp-conv-indexed-decode-6eb613.md)
records zbook/gfx1151 primitive correctness and dispatch evidence, not gfx1100
qualification or serving performance. Serving integration remains open.

## Qwen4Exp indexed PLE decode primitive

`fused/qwen4_exp_ple.{hip,py}` registers
`ple_dilated_depthwise_conv / f32 / qwen4exp_ple_indexed_decode` in the gfx1100
package and its gfx1151 mirror. Each packed row is one token for a distinct
request, selecting a unique history slot in a
`[state_slots, (kernel_size - 1) * dilation, channels]` FP32 slab. Duplicate or
out-of-range slot vectors cause whole-batch no-write rejection. Callers must
validate indices on the host before relying on output and own buffer sizes and
lifetimes. The `strict` single-request variant remains the fallback.

Tests: `tests/test_unit_qwen4exp_ple_indexed_decode.py` and
`tests/test_gpu_qwen4exp_ple_indexed_decode.py`. This is a primitive, not a serving
batch path; QSA/KV ownership and runner integration remain separate requirements.

## Workgroup size and CU mode on gfx1151

Two measured facts that decide tile and build choices on this backend:

- A kernel whose blocks run for the whole launch (the GDN recurrence) is
  sensitive to workgroup size: the same row-split code measures 5.58 ms in
  128-thread blocks and 7.93 ms in 256-thread blocks at 4096 tokens.
- `-mcumode` (the `decode` build profile) is not uniformly better or worse.
  Dense wide Q8_0 launches prefer the build without it up to 1024 rows and
  for the long-K 128x128 tile, and the CU-mode build otherwise; the
  routed-expert kernels prefer no CU mode; the hyper-connection elementwise
  and GDN conv kernels show no difference. Measure in one process with both
  builds loaded: cross-process runs differ by more than these effects.

## Qwen4Exp GDN eight-wave norm/gate

`linear_attn/qwen4_exp_gdn.hip` gains
`qwen4_exp_gdn_core_norm_gate_waves_f32_kernel`, the per-head RMS norm,
weight and sigmoid output gate that follows the column-warp and tiled GDN
recurrences. The parent `qwen4_exp_gdn_core_norm_gate_f32_kernel` launches one
32-thread workgroup per (token, value head): 196,608 workgroups for a
4096-token chunk at 48 heads, about 10 ms per layer, nearly all of it launch
overhead. The eight-wave kernel runs the same per-lane partial sums, the same
wave reduction and the same epilogue with one (token, head) pair per wave,
eight pairs per 256-thread workgroup, and reads the sum from lane 0 as the
parent does. The result is **bit-identical** (T0), so all four internal
launch sites use it in every profile. The parent stays reachable through
`qwen4_exp_gdn_core_norm_gate_f32` as the strict reference. Parity test:
`tests/test_gpu_qwen4exp_gdn_norm_gate_waves.py`. Evidence:
`benchmarks/results/2026-10-14-qwen4exp-gdn-norm-gate-waves/README.md`.

## INT8-WMMA GQA decode attention

`attention/paged_attn_decode.{hip,py}` registers
`paged_attn_decode/int8_per_token_head/wmma_i8_gqa_splitk_spans` and its
BF16/FP16 gated siblings for the supported 16Q/2KV/D256 and 24Q/4KV/D256
decode geometries at `chunk_size <= 512` (production passes 256). Each query
row is quantized per row to INT8; QK runs on wave32 INT8 WMMA with INT32
accumulators and FP32 rescale, softmax is computed per split chunk, V's
per-token scale is folded into P before per-row P quantization, and PV runs
on INT8 WMMA. The shared-memory footprint is about 18 KiB at 128-token chunks
and 24 KiB at 256 tokens. The exact scalar `gqa_splitk_*` variants remain
registered and are selected for unsupported chunks; `paged_attn_decode`
per-token/head gate dispatch uses the WMMA gate variant.

## Longest-tiles-first causal prefill scheduling

Causal prefill kernels map their highest query block or row to CTA index 0
so the longest causal prefixes launch first and short early blocks backfill
the tail wave; per-block addressing and arithmetic are unchanged, so outputs
stay bit-identical. Applied to `flash_prefill_wmma` query blocks, the dense
and sparse `qwen4_exp_qsa_wmma` query groups (keeping the two KV heads of
nearby queries adjacent), `muse_glimmer_flash_prefill` single- and
multi-token blocks for full-causal layers only (SWA blocks walk a nearly
constant window and keep their forward order), `dense_flash_prefill` query
row blocks, and the `paged_attn_decode` Qwen35 causal prefill row kernels
(`fp16`, `bf16`, `int8_groupwise`, `int8_flash`, `tree_fp16`, `varlen_fp16`)
plus the INT8-WMMA prefill query tile. Evidence: GPU operator tests,
bit-identical baseline-vs-current kernel outputs, and real-model prefill
checks; see
`worklog/entries/20261220T122718.290253Z-lhl-longest-tiles-first-causal-prefill-3b70b0.md`.

## Qwen4 dense QSA head pairs

`attention/paged_attn_decode.{hip,py}` registers
`qsa_dense_prefill/bf16_kv/h256_head_pair_initial_spans_exact` on gfx1151.
Two query heads in one KV group share paged loads while preserving the
fixed256 per-head arithmetic. The route covers initial chunks of 320–768
rows with 16 query heads, two KV heads, 256 dimensions, and an int32 KV
element range. Other chunks use the existing dense attention path.

## Qwen4Exp WMMA QSA prefill attention

`attention/qwen4_exp_qsa_wmma.{hip,py}` registers
`qsa_sparse_attention/bf16_kv/wmma_f16_masked_prefill_f32` and the same
function under `paged_attn_decode/w4_paro`, aliased to gfx1151, plus two
support launches:

- `WmmaCausalAttentionKernel`: 24 query heads of 256 dims over two KV heads.
  Queries (scaled by 1/16), keys and values are F16 fragments on the matrix
  units with F32 score and output accumulation and an online softmax; the
  next 16-key tile's K/V is prefetched into registers behind the current
  tile's score, softmax and PV phases. The dense causal window packs 16
  queries x 2 heads per workgroup. The masked sparse window packs 4 queries
  x 12 heads and gathers key tiles from the union of those queries' selected
  four-token blocks, so a sweep costs the union of the selections rather
  than the context.
- `PagedKvToF16Kernel` (hipEngine): gathers the paged BF16 K/V caches for
  positions `[first, context)` into contiguous F16 rows. Every BF16 value in
  F16 range converts exactly.
- `SelectionMaskKernel` (hipEngine): folds each query's selected-position
  list into a bitmask over four-token blocks. The attention kernel treats a
  query's own incomplete tail block as always visible, matching the tail
  positions the selection lists carry.

The attention kernel is ported unchanged from gufo v0.12.0 (`88090afb`, MIT),
`src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp`.

The gather wrapper takes a `KVLiveSpans` and accepts uniform BF16 spans
only, like the scalar sparse-attention wrappers beside it; it reads the page
table the spans carry over one request's contiguous positions. It is not a
route for DMS/H2O/SnapKV policies, which need a variable-span gather. Decode
attention is unchanged.

Selected by the `production` plan for `qwen4_exp_gguf` /
`hip_gfx1151` / `gguf_ud_q4_k_xl` (`HIPENGINE_QWEN4_EXP_QSA_WMMA`, published
by that plan's binder); strict fallbacks are the scalar FP32 span kernels.
Correctness test: `tests/test_gpu_qwen4exp_qsa_wmma.py` (float64 reference,
dense windows with and without prior context, masked sparse windows with
shuffled selection lists, a permuted block table). Evidence:
`benchmarks/results/2026-10-14-qwen4exp-fast-qsa-wmma/README.md`.

## Small-N BF16 WMMA projections

`linear/dense_small_n.{hip,py}` registers the 2-8 row BF16 WMMA owner under
`dense_gemv/bf16` (`small_n_w8_bf16_bf16_out`, `small_n_w8_bf16_f32_out`, and
`small_n_w8_f32_bf16w_f32_out`) and `router_logits/bf16`
(`small_n_w8_bf16_hidden`) for gfx1100 and gfx1151. A 256-thread CTA owns a
16-column output tile; its eight warps split K in 64-element chunks, stage
each 16x64 BF16 weight chunk with coalesced 128-byte row loads, stage the
activation chunk once per warp, multiply through BF16 WMMA with FP32
accumulation, and reduce the eight partial tiles in shared memory with no
atomics. FP32 activations are rounded to BF16 in registers before WMMA.

`_dense_small_n_dispatch` routes only `production` profile owners and
unprofiled direct calls (`dense_small_n_session` binds the owning profile's
decision for Qwen4Exp; `LaunchDecisionOwner.production` covers Qwen35-family
profiles). It requires rows 2-8, `in_features % 64 == 0`,
`out_features % 16 == 0`, no explicit thread override, and a registered
variant. Measured on gfx1151, output tiles of at least 128 columns switch from
three rows up; two-row calls switch at 256+ columns when K <= 4096 or at
512+ columns for any K. Narrow 32-column projections (GDN a/b), the 2-row
128-column QSA key projection, and the 2-row K=5120/N=256 shape stay on the
scalar parent. The Qwen35 BF16-weight router adapter selects
`small_n_w8_bf16_hidden` for eligible shapes; the FP32-weight router keeps its
existing scalar/hi-lo owners because a measured small-N hi/lo BF16 WMMA
variant was slower at rows 2 and 4. Correctness tests:
`tests/test_gpu_dense_small_n.py` and
`tests/test_unit_dense_small_n_dispatch.py`.

## Small-matrix F16 WMMA GEMM

`linear/dense_f16_gemm.{hip,py}` registers
`dense_gemv/{f32,bf16}/f16_wmma_f32_hidden_f32_out` and
`router_logits/f32/f32_hidden_f16_wmma_gemm`, aliased to gfx1151. FP32
activations and FP32 or BF16 weights are rounded to F16 while staged in LDS
(128 output columns x 64 rows x BK 32 per workgroup), multiplied with F16
WMMA and F32 accumulation, and written as unrounded FP32; any output width is
accepted and waves whose columns are past the matrix skip the matrix work.
The staging and fragment layout follow `dense_prefill_wmma_out_kernel` in
`dense_gemv.hip`. It is a reduced-precision operand route selected by
the `production` plan for `qwen4_exp_gguf` / `hip_gfx1151` /
`gguf_ud_q4_k_xl`: `HIPENGINE_QWEN4_EXP_DENSE_F16_GEMM` moves FP32
projections with at least 64 rows and 96 output columns (the indexer
projections), and the plan's `router_logits` row selects the router
variant. Strict fallbacks are the scalar FP32 GEMV and the tile4 router.
Correctness test: `tests/test_gpu_dense_f16_gemm.py` (against the FP32 product
of the F16-rounded operands at 2e-5 of the output scale, and against the
unrounded product at 2e-3 relative). Evidence:
`benchmarks/results/2026-10-13-qwen4exp-fast-indexer-f16-gemm/README.md`.

### Hi/lo BF16 router WMMA GEMM

`linear/dense_f16_gemm.{hip,py}` also registers the hi/lo router variants
`router_logits/f32/bf16_hidden_bf16_hilo_wmma_gemm` (BF16 hidden, FP32
weight), `router_logits/f32/f32_hidden_bf16_hilo_wmma_gemm` (FP32 hidden,
FP32 weight), and `router_logits/bf16/f32_hidden_bf16_hilo_wmma_gemm` (FP32
hidden, BF16 weight), aliased to gfx1151. Each FP32 operand is split in
registers into `hi = bf16_rne(v)` and `lo = bf16_rne(v - float(hi))`; a native
BF16 operand is already exact. The two BF16 products accumulate in FP32 into
one accumulator, keeping about 16 significant bits per split operand without
extra weight storage or traffic. Tiles are 64x128 (or 128x128 when the
BF16-hidden path has more than 128 output columns), BK 64, 256 threads, and
output tails are scalar-safe.

`plan_router_hilo` in the same module owns the shape gate: BF16-hidden/FP32-
weight and FP32-hidden/BF16-weight select the variant only for `rows >= 128`,
`out_features >= 64`, and `in_features % 64 == 0`; the both-FP32 four-term
variant is operator-tested but not selected because the existing F16 WMMA
owner is faster, and small rows/shared gates keep their scalar/`bf16_hidden`
fallback. The Qwen35 GGUF BF16-hidden router adapter uses the planner; the
registered keys and planner are reusable by any router adapter with matching
operands. Correctness test: `tests/test_gpu_dense_f16_gemm.py` (three operand
combinations, ragged rows/columns, sentinel rows, float64 reference, measured
relative L2 0.9e-5-2.0e-5) and `tests/test_unit_router_hilo_plan.py`.

### Narrow-output FP16 WMMA owner

`hipengine/core/projection_sizing.py` owns the shape/device decision for
library-backed FP16 projections: `plan_fp16_projection` selects
`dense_gemv_out_fp16_wmma` for narrow outputs (`<= 64` columns, K aligned to
16 and at least 256, 16x16 tile grid `<= 256` blocks, whole-K) and keeps
rocBLAS otherwise. The WMMA kernel computes 16x16 tiles with F32 accumulation
and is bit-identical to standard rocBLAS dispatch for the measured narrow
shapes (K 2560/4096, N 32/48, rows 17-2048) while filling more of the 40-CU
gfx1151 device; EVIE fp16 GDN a/b projections use it. `plan_split_k` records
the per-architecture wave target (2 blocks per CU, minimum 4096 K per split,
even aligned chunks) for future split-K owners; split-K itself is not selected
because it changes summation order. Tests: `tests/test_unit_projection_sizing.py`,
`tests/test_gpu_dense_gemv_wmma.py`.

## Narrow-output FP32 GEMM

`linear/narrow_f32_gemm.{hip,py}` registers `dense_gemv/f32/narrow_f32_f32_out`
for gfx1100 and gfx1151. It serves a projection of 24, 32, 64 or 128 outputs
whose input count is a multiple of 128, 128, 64 or 32: a wave32 splits the
inputs over its lanes and the outputs over lane groups, keeps two rows a lane
in FP32 partial sums, and adds the lane partials in a fixed xor tree. A block
of eight waves covers 16 rows and reads every weight once: the weights of a
chunk are staged in shared memory, the next chunk fetched under the products
of the current one. The products and sums stay FP32; only the order of the sum
differs from rocBLAS.
The Inkling GGUF projections take it under `fast` and `production` from two
rows for 24 and 32 outputs and from nine for 64 and 128. Below those thresholds,
`dense_gemv/f32/small_rows` handles one to four rows or eight rows with a
256-thread block per output. It also shares 64 → 2,304 controller weights
across two to four rows. Other short batches use serial rocBLAS
matrix-vector products. `strict` uses rocBLAS. Correctness test:
`tests/test_gpu_inkling2_narrow_f32.py`.

## Qwen4Exp GR-up ordered DPP sibling

`quant/gguf_k_gemv.{hip,py}` registers
`linear+gr_gated_mean/gguf_q8_0/coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact`
for gfx1100 and its gfx1151 peer. It keeps the parent's FMA, four-wave
publication, sigmoid and branch-mean order, changing only the published
lane-zero reduction to `permlanex16` plus `row_shl8/4/2/1` data-parallel
primitive (DPP) operations. The wave-scale fused parent, unscaled fused
parent and projection/sigmoid/mean primitive chain remain available. The
`wave_scale_dpp_k256_full_rows_f32_exact` sibling specializes the existing
DPP route for rank 256, hidden width 2048 and complete groups of four rows
from 260 through 4096. On gfx1151, `wave_scale_dpp_k256_full_rows_parallel_f32_exact` computes the gates in one wave, exchanges gates and normalized inputs with lane shuffles, and sums the gated values in branch order. The serial rank-256 kernel remains the fallback; partial groups use the generic DPP kernel.

The resolved profile publishes `gr_dpp_reduction` on its execution owners;
`gr_dpp_reduction(owner, True)` selects the sibling diagnostically, only
within the existing rows>256/four-branch route. Raw-bit tests
cover tails through 4096 rows; real Q8_0 banks at rows512/1024/4096 improve
1.54-1.57x on physical gfx1151 host
`55ea6c509d0b49eea8de7094a1023668`. The compiler reduces VGPR72->57 and
static instructions311->243. These are operation-level results, not an
engine-rate claim; gfx1100 execution is unverified.
Evidence: `benchmarks/results/2026-10-05-qwen4exp-gr-dpp-reduction/`.

## Source-lineage audit

R7 compiler-version override-identity cache (2026-09-10): the env compiler-
version cache in `hipengine/core/build.py` is keyed by override identity - compiler
plus the raw values of all four override vars - not compiler alone (f70c7b75d,
prefix-memoized public-API resolution refined in bb0c78afa after a bytes-key
`_data` fast path silently missed str keys). Fixes order-dependent stale
resolution where a compiler-only key reused the first version after environment
changes and selected the wrong build artifact (tests/test_unit_build.py 11/12 ->
12/12, order-dependent state leakage). Corrected cache resolves in 1.32us
(~7x cheaper than uncached; 0.03us with the original fix), order-independent.
No measurable TG effect: the earlier -1.9 ms/token claim was measured with the
buggy compiler-only cache and is WITHDRAWN (TRUE all-off-arm attribution shows
~0 ms; retained as correctness/robustness). Evidence:
`2026-09-10-r7-wrapper-host-screen.json` (supersessions_and_corrections),
`2026-09-10-r7-combined-tg-attribution.json`.

R7 PLE page-cache warm sweep, opt-in `HIPENGINE_QWEN4_EXP_PLE_WARM` (2026-09-10):
one-time 15.1s mmap-touch sweep (chunked uint64 sum through the byte view) of
the 28.8 GB PLE weight mapping at runner init, eliminating cold-cache PLE
staging gather faults (1.4-27.7 ms/step, case-dependent, ~10 major faults/step
on btrfs-compressed NVMe; stage 28.2 -> 0.11 ms/step on code-p512). fadvise/
madvise WILLNEED measured ineffective, POPULATE_READ EINVAL on this kernel.
Gates: bit-exact (A/B-harness digest ea0412231532bc7b, cold-cache A/B with
POSIX_FADV_DONTNEED reset); TG median 57.14 -> 52.33 ms/token (-4.8 ms,
~8.4%) standalone; -7.35 ms (-12.2% latency = +13.9% throughput) in the TRUE
all-off-arm attribution. Resource profile (demotion trigger): +15.4 s and
+6,015 major faults PER RUNNER CONSTRUCTION (28.8 GB read from storage);
amortization 577-15,400 tokens (median ~2,050 - canonical benches at ~576
tokens per construction never amortize); 28.8 GB page-cache residency
unqualified on constrained shared hosts (comparator-confound retraction
recorded: shared page-cache pressure, not immunity). DEFAULT OFF since
0211fe125; enable with `HIPENGINE_QWEN4_EXP_PLE_WARM=1` for long-lived
serving. Evidence: `2026-09-10-r7-wrapper-host-screen.json`
(ple_page_cache_promotion, ple_resource_qualification),
`2026-09-10-r7-baseline-retention-v8.md`, `2026-09-10-r7-combined-tg-attribution.json`.

2026-12-21 background PLE pre-warm: `HIPENGINE_QWEN4_EXP_PLE_WARM` now
defaults to `bg`. `Qwen4ExpPLEMMapTable.start_background_warm_page_cache`
starts a cancellable daemon worker after load, walks the PLE mapping in
bounded 262,144-row explicit-read chunks (temporarily `MADV_SEQUENTIAL`, then
restores the profile's random/normal mapping mode), and skips the sweep when
`MemAvailable` is below the table bytes plus 4 GiB. `1`/`sync` retains the
blocking sweep and `0`/`off` disables warming. On gfx1151 with Qwen3.8-Flash-
Next UD-Q4_K_XL (28.8 GB PLE, btrfs-compressed NVMe): start returns in 0.4 ms
and the table warms in 17.4 s; 16-step decode PLE gather `15.8-16.0 ms`
(41 major faults) -> `2.04 ms` (0 major faults), decode wall
`1.019-1.033 -> 0.9785 s` (-4.0 to -5.3%) after graph warmup; model prepare
remained about 24.5 s and short 512+8 `LLM.generate()` output/timing was unchanged
while the worker ran. Bit-exact cache population; no arithmetic change.

R7 wrapper-host promote (2026-09-10): `HIPENGINE_QWEN4_EXP_BATCHED_POSITION`
default ON replaces 24 per-layer 8B blocking `set_position` H2D copies per
decode step (12 QSA layers x position+context, unique states) with one shared
interleaved [position,context] int64 region and a single 192B H2D via
`position_prepared`. Bit-exact token streams (digest ea0412231532bc7b, all
fixture cases, 3 reps/arm - the A/B-harness digest per the 2026-09-10
digest-mismatch investigation; canonical-contract digest 19045b7c9fd442e5,
arm-equality unaffected), TG median -0.77ms/token (~1.3%) at the original screen; -0.54 ms (-0.9%
latency = +0.9% throughput) in the TRUE all-off-arm attribution
(`2026-09-10-r7-combined-tg-attribution.json`); copy surface
27->4 per step. Opt-out via `=0`. Evidence: `2026-09-10-r7-wrapper-host-screen.json`,
retention v7 `2026-09-10-r7-baseline-retention-v7.json` (TG +1.6/+1.4/+3.6%
at p512/p1024/p4096; packet PP deltas environmental, direct interleaved PP A/B
within +/-0.85%). Promote commit b7e9f19b9.

H256 QSA exposes kernel-only `strict_h256_head_quad_rows_spans`,
four-head specialization of exact K/V-sharing body,page256 and GQA
divisible by4. Synthetic selected2051 attention512/1024 ratios
1.033x/1.063x versus two-head candidate,20 pairs exact.23 tests
including extreme query scales and poisoned unused KV pass.
VGPR72->112,no LDS/scratch. No runtime/default or CPU-recovery claim.
Evidence: `2026-09-07-framework-qwen4exp-qsa-head-quad.json`.
Default-off `HEAD_PAIR=quad` model admission passes six full-logit/state/
KV cases including all four p4096 categories,24 sparse calls each,
zero dense/decode calls. Page256-parent Hq24/Hkv2 only;profile binders0.
Admission: `2026-09-07-framework-qwen4exp-qsa-head-quad-state.json`.
Production now bindsquad/strict0 after staged72 exact trajectories;
all4 p4096 request means improve including transition,PP+3.571%,
TG-3.531% explicitly retained. Dense/decode kernels unchanged;not a
statistical all-case non-regression or CPU-recovery fix.
Production: `2026-09-07-framework-qwen4exp-qsa-head-quad-production.json`.

For Qwen4-35B-A3B strict prefill, the 16-query/2-KV-head page256 route uses `strict_h256_head_quad_rows_spans`, falling back to `strict_h256_page256_wave_rows_spans` when the grouped variant is unavailable. On gfx1151, `strict_h256_head_quad_single_exp_rows_spans` replaces the four-head kernel for sparse chunks of at least 1,024 rows with selection stride 2,051. It preserves the ordered online softmax and uses the original scale calculation for nonfinite scores.

H256 QSA exposes the promoted ordered-v2 c1 decode rewrite
`strict_ordered_three_pass_v2_spans` in the source lineage: warp-tree scores on an
eight-token grid, an exact `fmaxf` block scan with pointwise `expf` and a prefetched
serial denominator, and staged-tile values with clamped unconditional loads after a
per-load select was shown to defeat memory-level parallelism (406 versus122us).
Named kernel medians at clean source, cache-only build: scores33.5us, coefficients
14.3us, values100.7us (VGPR32/40/96,scratch0) versus parent399.7/176.1/533.0us;
leaf route1.154->0.179ms/layer,6.45x,bit-exact. Six-case off/on/off full
logits/4-step/state/full-KV gate passes at committed source with exact engagement
accounting; canonical A/B 72 trajectories exact, p4096 weighted TG+14.705%
(arithmetic-mean-rate ratio+16.516%). Evidence:
`2026-09-08-framework-qwen4exp-qsa-ordered-v2-kernels.json`.

On gfx1151, H256 QSA batch decode uses `strict_h256_ordered_dense_c1_live_count_spans`
for one dense row with contiguous positions and an int64 KV live count.
`strict_h256_ordered_c1_device_count_spans` handles one sparse row with device selection
and is the fallback for a staged dense row. Both variants use page256, 16 query heads,
two KV heads, and runner-owned workspace. The value pass uses two 128-column blocks per query head.
Other batch rows use `strict_h256_head_pair_rows_spans` for page256
with an even GQA ratio, or `strict_rows_spans` for other shapes.
Two adjacent query heads share each K/V
load but retain independent score/online-softmax state. Explicit
`fma(acc,old_scale,score_scale*value)` preserves parent's contraction;
initial alternative failed strict equality.23 tests pass including
poisoned unused KV and parent CPU-reference chain. Synthetic2051-selected
attention512/1024 rows2.544x/2.610x,30 pairs exact.
VGPR40->72,no scratch/LDS,half head blocks.
Evidence: `2026-09-07-framework-qwen4exp-qsa-head-pair.json`.
Default-off private-runner prefill admission via `HIPENGINE_QWEN4_EXP_QSA_HEAD_PAIR=1`
passes eight full-logit/state/KV cases at chunk1024,all four p4096
categories included.24 calls per sparse p4096 arm,zero decode,dense
short paths unchanged. Hq24/Hkv2 page256 parent only;both binders0.
Admission: `2026-09-07-framework-qwen4exp-qsa-head-pair-state.json`.
Staged full-model qualification preserves72 trajectories and improves
p4096 PP3.560%,but TG drops6.526%;two long-request averages regress.
The private-runner prefill candidate stays default-off pending causal decode/phase investigation.
Model evidence: `2026-09-07-framework-qwen4exp-qsa-head-pair-model.json`.

Raw-vector64x64 MMQ tested against current128x64 on Framework:
actual Q layers3/7 at512/1024 rows0.959-0.985x,80 pairs exact,
27 tests pass. VGPR160/scratch0 both,threads256->128,
dynamic LDS48384->28928B. Candidate removed;production128x64 stays.
Evidence: `2026-09-07-framework-qwen4exp-mmq-square64-rejected.json`.

Prepacked token64 MMQ specialization tested and removed:actual qkv/SSM
at512/1024 rows0.931-0.969x,80 pairs exact,27 tests pass.
VGPR144->112,scratch0,dynamic LDS57856->48384B. Prepacked128 and
promoted raw-Q64 remain independently selected;no blanket tile policy.
Evidence: `2026-09-07-framework-qwen4exp-prepacked-token64-rejected.json`.

Raw Q8 MMQ exposes kernel-only
`mmq128_token64_q8_1_d4x3_guarded_f32_f32_out`:128-output/64-token
tile with existing vector activation staging. Exact per-output arithmetic,
risk set and repaired outputs;23 tests pass. Large Q projection screens
win1.109x/1.138x at1024 rows on layers3/7;all200 screen pairs exact.
VGPR184->160,dynamic LDS57856->48384B,scratch0. Short-Q/long-GR
mixed order results excluded from proposed runtime scope;prepacked path
unchanged. No production default change.
Evidence: `2026-09-07-framework-qwen4exp-mmq-token64.json`.
Default-off `HIPENGINE_QWEN4_EXP_MMQ_TOKEN64=1` model admission passes
five chunk1024 full-logit/state/KV cases,12/48 calls,zero decode/final
owners. Parent raw-vector K2560/N12288 rows>=512 only;prepacked unchanged.
Production binder1/strict0 after full72 exact trajectories and all12
prefill means improve. One request-case loss0.183% explicitly retained
under prefill-first policy;prepacked/GR unchanged.
Admission: `2026-09-07-framework-qwen4exp-mmq-token64-state.json`.
Production: `2026-09-07-framework-qwen4exp-mmq-token64-production.json`.

Q8 MMQ bank-first compute experiment removed:actual qkv/Q512 medians
1.000x/0.998x,1024 medians1.013x/1.020x but opposite-order means
regress for all four shapes.80 pairs exact,22 tests pass,
VGPR184->192,scratch0. No model admission or production change.
Evidence: `2026-09-07-framework-qwen4exp-mmq-bank-first-rejected.json`.

Q8 raw-vector MMQ output-scale hoist tested and removed:actual qkv/Q
projections at512/1024 rows yield0.319-0.338x operation-complete speedup,
80 pairs exact,22 tests pass. VGPR184->256,scratch0->1132B.
Original raw-vector kernel/wrapper/registry/harness restored.
Evidence: `2026-09-07-framework-qwen4exp-mmq-scale-cache-rejected.json`.

Q5_1 per-row publication row16 specialization was tested and removed:
actual two-bank512/1024 synthetic-routing screen0.429x/0.412x,
40 pairs exact,9 tests pass. Dynamic LDS8672->16864B,VGPR96->88,
scratch0 both. Production row8 unchanged; no runtime candidate remains.
Evidence: `2026-09-07-framework-qwen4exp-q51-row16-rejected.json`.

GDN registers `qwen4exp_sigmoid_wave_norm_narrow_prefill` as the gfx1151
UD production serial owner at Hk16/Hv48/D128, 2–4096 rows. It preserves FP32
recurrence and reduction association, with int32 element indexing checked in
Python and the int64 host ABI. Wide-index remains outside the bound and for
explicit plan rollback; strict primitives stay registered. The Qwen4-35B-A3B
strict plan selects the same leaf for Hk16/Hv32/D128 at 2–4096 rows, with the
strict serial kernel as fallback. Flash-Next strict and Q4_K_M production do
not select the narrow leaf. The Flash-Next UD manifests name disjoint
bounded/outside serial scopes rather than inactive peer/tiled layer scopes.
On host `55ea6c509d0b49eea8de7094a1023668`, synthetic complete-operation
speedup is 1.0443x/1.0419x/1.0424x at 512/1024/4096; scratch 36→28B,
spills 8→6, VGPR 256 unchanged. Natural-model owner timing improves
1.027–1.044x; 20 full-state/KV cases and 72 engine trajectories pass exactly.
Engine weighted prefill gains +0.149%/+0.303%/+0.227%; one case -0.008%
and mixed request walls remain explicit. Native binder smoke verifies
selected counts and state/KV parity. Evidence:
`benchmarks/results/2026-10-06-qwen4exp-gdn-narrow-index/README.md`.

GDN exposes kernel-only `qwen4exp_sigmoid_wave_norm_prefill`: exact128
normalization reduction, stride64/32 grouped as parent then wave shuffle
16/8/4/2/1; serial recurrence unchanged. Dk=Dv128 only. Synthetic
Hk16/Hv48 at512/1024 tokens2.812->2.699ms /5.574->5.358ms.
Output/state exact including split execution; VGPR256 unchanged,
private scratch24->36B,dynamic LDS2560B unchanged. No runtime default.
Evidence: `2026-09-07-framework-qwen4exp-gdn-wave-norm.json`.
Default-off model admission via `HIPENGINE_QWEN4_EXP_GDN_WAVE_NORM=1`
passes five full-logit/state/KV cases at chunk1024. Existing serial
prefix21 layers only,21/84 prefill calls,zero decode; tiled suffix unchanged.
Both binders0 pending throughput gate.
Admission: `2026-09-07-framework-qwen4exp-gdn-wave-norm-state.json`.
Full canonical72 trajectories exact; model means nearzero and mixed,
not a statistical non-regression result. Keep default-off pending
actual-model owner timing; kernel saving is retained,not discarded.
Model evidence: `2026-09-07-framework-qwen4exp-gdn-wave-norm-model.json`.
Superseding owner qualification:378 actual-model calls exact,all paired
means faster across six cases; p4096 serial GDN~487->467ms. Production
now binds1/strict0 under sub-window-retention policy. Prior mixed model
means stay explicit; no headline speedup claimed.
Owner evidence: `2026-09-07-framework-qwen4exp-gdn-wave-norm-owner.json`.

Q4 pair2 two-block weight-pipeline experiment removed: actual layer3
gate/up+SiLU screen0.910x/0.909x at512/1024 tokens,40 exact pairs,
14 tests pass. VGPR88->112,LDS4608B/scratch0 unchanged. Original
pair2 kernel/wrapper/registry/screen restored; no runtime admission.
Evidence: `2026-09-07-framework-qwen4exp-q4-block-pair-rejected.json`.

Q5_1 promotes
`selected_grouped_prefill_pair2_row_publish_bf16_bf16_out`: K640
register-cache pair2, per-row folded partial publication with identical
original LDS tree. Actual two-bank512/1024 synthetic-routing screen
1.413x/1.523x; captured mixed512 routing1.498x. All60 pairs exact,
22 tests pass. VGPR96/dynamic LDS8672B unchanged,scratch36->0B.
`HIPENGINE_QWEN4_EXP_Q51_ROW_PUBLISH=1` selects only existing
register-cache parent at rows>=512/K640. Five chunk1024 full-logit/
state/KV cases exact,25/100 prefill calls,zero decode calls/final owners.
Production binder1/strict0 after72 exact canonical trajectories and all12
prefill/request averages improve;PP gains4.296%/4.732%/4.323%.
Evidence: `2026-09-07-framework-qwen4exp-q51-row-publish.json`.
Admission: `2026-09-07-framework-qwen4exp-q51-row-publish-state.json`.
Production: `2026-09-07-framework-qwen4exp-q51-row-publish-production.json`.

Q5_1 register-cache paired-down first-wave reduction experiment removed:
exact stride64/32 LDS reads followed by shuffle tail is0.809x/0.798x
at512/1024 synthetic-routing tokens with actual layer0/1 weights.
All40 pairs exact,21 tests pass; VGPR96 unchanged,scratch36->24B,
dynamic LDS8672B unchanged. Production register-cache tree remains.
Evidence: `2026-09-07-framework-qwen4exp-q51-wave-tail-rejected.json`.

Q8 coltile paired-load candidate is removed after full12-case model A/B:
one prefill/nine request cases regress, aggregate p4096 decode -14.822%,
despite72 exact trajectories and kernel-only gate wins. Wave-scale
production stays. Kernel/state evidence at e23029b4c/067a9bcc0 is historical;
no candidate registry key or runtime route remains.
Evidence: `2026-09-07-framework-qwen4exp-q8-prefetch2-rejected.json`.

Q8 down promotes `selected_grouped_row4_register_gemv_bf16_bf16_out`,
restricted to K640/128 threads. Five decoded weights/thread are reused
across the expert row loop;row4 bundled reduction and mapped output order
unchanged. Compact/mapped screens37.373->32.127ms /37.228->30.808ms,
40 pairs exact,both orders positive.18 tests pass,VGPR24->32/LDS512B/
scratch0. `HIPENGINE_QWEN4_EXP_Q8_DOWN_REGISTER=1` replaces only the
compact/mapped bundle at rows>=512/K640; existing bundle remains fallback.
Five chunk1024 model state/full-KV cases pass exactly, zero decode calls;
production binder1/strict0 after canonical72 exact trajectories and all12
prefill/request averages improve. PP gains0.851%/0.701%/0.647%.
Evidence: `2026-09-07-framework-qwen4exp-q8-down-register.json`.
Admission: `2026-09-07-framework-qwen4exp-q8-down-register-state.json`.
Production: `2026-09-07-framework-qwen4exp-q8-down-register-production.json`.

Router shuffle-tail candidate was removed after full-model A/B failed
retention:one prefill/four request cases lose despite72 exact trajectories.
Earlier kernel/state evidence below is historical,not an available variant.
Original shared-tree router restored;21 focused regression tests pass.
Evidence: `2026-09-07-framework-qwen4exp-router-shuffle-rejected.json`.

F32 router exposes kernel-only `f32_hidden_token_tile4_shuffle_exact`.
Per-thread dense accumulation and shared128/64 reduction stay unchanged;
wave0 handles32..1 with the same tree,saving six block barriers.
Actual layer0/27 router1024 rows improve3.043->2.635ms /
3.051->2.648ms,exact.16 tests pass,80 timed pairs exact,both orders
positive;32 VGPR/scratch0/dynamic LDS4096B unchanged. Existing tile4
shared-tree owner remains strict fallback;model gates pending.
Evidence: `2026-09-07-framework-qwen4exp-router-shuffle.json`.

Default-off router model admission passes five chunk1024 full-logit/
routing/state/KV cases.48/192 enabled prefill calls,zero decode/final
owners;18 CPU tests. Both binders0;only existing exact multirow router
eligible. Canonical A/B remains. Evidence:
`2026-09-07-framework-qwen4exp-router-shuffle-state.json`.

Existing Q8 `selected_grouped_row4_bundle_gemv_bf16_bf16_out` supports
non-null sorted-lane-to-original-row maps,not just compact buffers. Actual
layer2 weights with borrowed layer0 counts screen2.126x/2.153x over
selected GEMV,exact. Potential integration reuses the map from Q5_K row4
gate/up and preserves token-major outputs;requires explicit map ownership
and model gates. No new kernel/default. Evidence:
`2026-09-06-framework-qwen4exp-q8-mapped-down.json`.

Earlier mapped-down model admission passed five full-logit/state/KV cases,
four decode steps,0/1/0 calls at512 or0/8/0 at4096,zero decode/final
owners. Current-call map-ready guard prevents stale scratch use.22 CPU
tests pass;both binders0 at admission. Counter hooks distinguish
mapped versus compact calls to the shared bundled kernel.
Evidence: `2026-09-06-framework-qwen4exp-q8-mapped-down-state.json`.
Clean8740dc13f canonical12-case A/B now passes72 exact trajectories and
all prefill/request cases. Production selects mapped-down only with a
current-call map,rows>=512;strict selects original GEMV. PP gains
1.284%/1.427%/1.594%,no new memory. Manifest and counter scope distinguish
token-major mapped calls from existing compact calls to the same kernel.
Evidence: `2026-09-06-framework-qwen4exp-q8-mapped-down-production.json`.

Q8 MMQ exposes `mmq128_raw_vec4_q8_1_d4x3_guarded_f32_f32_out`.
It retains raw-weight staging and uses the previously proven aligned
activation copies. Actual GR/query/output512 complete chains improve
1.891->1.371 /6.452->5.293 /2.891->2.229ms,all120 pairs exact and
both orders positive.25 tests pass;trace184 VGPR/scratch0 unchanged.
No packed-weight sidecar. Existing raw and strict fallbacks remain;
subsequent model state/KV and canonical A/B qualify promotion below.
Evidence: `2026-09-06-framework-qwen4exp-mmq-raw-vector.json`.

Earlier default-off raw-vector admission passed five full-logit/state/KV cases,
four decode steps:0/242/0 at512 and0/1936/0 at4096,zero decode/final
owners.32 CPU tests pass. Both binders0;existing raw MMQ rows>=64 only,
prepacked path independent.
Evidence: `2026-09-06-framework-qwen4exp-mmq-raw-vector-state.json`.
Cleancea077722 full12-case A/B now passes72 exact trajectories and all
prefill/request cases. Production binds raw-vector1,strict0;PP gains
3.367%/2.849%/2.969%,total request1.01730x,no memory increase.
Small decode losses retained explicitly. Manifest raw/prepacked roles
now name their respective vector kernels and strict fallbacks.
Evidence: `2026-09-06-framework-qwen4exp-mmq-raw-vector-production.json`.

Four-wave K64 Q4 residual staging is rejected/removed:61.357ms versus
exact17.403ms,224 VGPR/18432B LDS/no scratch. No-unroll59.887ms and
padded-stride57.152ms still lose. Numerical equality with residual reference
does not imply model qualification. Evidence:
`2026-09-06-framework-qwen4exp-q4-cooperative-rejected.json`.

`selected_dual_wmma_f16x2_bf16_bf16_out` was a **T2 diagnostic reference**,
now removed after the cooperative follow-up also failed. It reconstructed raw Q4_K
weights with FP16 high/residual planes, accumulates each separately and
adds before the BF16 gate/up boundary.16-row tiles with16/32/64 output
columns preserve reference outputs across tile widths. On one captured
actual-weight screen, gate/up BF16 agreement improves89.66%->99.65% and
post-SiLU82.46%->99.37%,but all tested widths lose to exact pair2.
The template branches,export/wrapper/key,harness and candidate tests are
removed;original Q4 files match24934b692. No production route ever used
the reference. Reproduction source20e39e32e retains the implementation.
25 existing Q4 regression tests pass after removal. Evidence:
`2026-09-06-framework-qwen4exp-q4-residual-wmma-reference.json`.

Q4 pair2 paired-BF16 input layout was rejected and removed. Bitwise
2x128->128x2 packing allowed32-bit pair loads but consumer17.333->
22.657ms regressed,with only0.184ms packing cost. VGPR88->72 did not
translate to throughput. Original pair2 layout/producer remain unchanged.
Recipe: `2026-09-06-framework-qwen4exp-q4-input-pair-rejected.json`.

Q4 pair2 wave-metadata scalarization was rejected and removed: readfirstlane
on wave-uniform scale/min operands reduced VGPR88->80 but actual gate/up+
SiLU remained flat/order-sensitive (17.478->17.490ms). No tile/arithmetic
change;original pair2 production retained. Recipe:
`2026-09-06-framework-qwen4exp-q4-wave-meta-rejected.json`.

Q5_1 exposes
`selected_grouped_prefill_pair2_register_cache_bf16_bf16_out` for K640.
It predecodes ten weights per thread across an output pair, reusing them
without growing LDS. Captured code/mixed two-bank512 projections improve
34.450->28.195ms /33.756->27.819ms (1.222x/1.213x), all40 pairs exact
and both orders positive.17 GPU tests pass. Trace VGPR72->96 and
private scratch0->36B, dynamic LDS8672B unchanged: not spill-free.
Full-residency model gates subsequently passed; original folded-pair and M1 fallbacks
stay registered. Evidence: `2026-09-06-framework-qwen4exp-q51-register-cache.json`.

Earlier default-off model admission passed five full-logit/state/KV cases with
four decode steps. Invocation0/25/0 at512 or0/200/0 at4096,zero decode/
final allocations.18 CPU tests passed. Both binders0 at admission,only existing folded-pair
rows>=512,K640.
Evidence: `2026-09-06-framework-qwen4exp-q51-register-cache-state.json`.
Clean67fdfccb4 full12-case A/B now passes72 exact trajectories and all
prefill/request cases. Production binds register-cache1,strict0;manifest
explicitly names rows>=512/K640 and original strict fallback. PP gains
2.892%/2.936%/2.716%,total request1.01790x;no extra tracked allocation,
private scratch36B remains. Evidence:
`2026-09-06-framework-qwen4exp-q51-register-cache-production.json`.

The Q5_1 folded-pair decoded-LDS weight-cache experiment is rejected and
removed: captured actual two-bank projection34.449->58.987ms (0.584x),
exact. Dynamic LDS8672->13792B,VGPR72/scratch0 unchanged. Original
folded-pair production and strict fallback remain. Do not repeat unchanged
LDS materialization;see `2026-09-06-framework-qwen4exp-q51-weight-cache-rejected.json`.

Q8 MMQ also exposes
`mmq128_prepacked_vec4_q8_1_d4x3_guarded_f32_f32_out`. It copies aligned
four-word activation groups instead of scalar words, preserving all three
planes, tail clamping, WMMA accumulation and risk repair. Actual QKV/SSM
512-row complete chains improve1.292x/1.325x, both orders positive.
All80 pairs exact;25 tests pass including CPU-reference floors and exact
risk sets. Cached trace VGPR144/LDS57856B/scratch0 unchanged. Subsequent
model admission and promotion are recorded below.
Evidence: `2026-09-06-framework-qwen4exp-mmq-activation-vec4.json`.

Earlier default-off model admission passed five full-logit/state/KV cases,
four decode steps each, calls0/72/0 at512 and0/576/0 at4096, zero decode
calls/final owners. Both profile binders pinned0; only existing prepacked
rows>=64 were eligible.23 CPU tests passed.
Evidence: `2026-09-06-framework-qwen4exp-mmq-vec4-state.json`.
Subsequent clean `9b0d14cec` canonical A/B passes all72 exact trajectories
and all12 prefill/request-wall cases. Production now binds vec4=1,strict=0;
PP512/1024/4096 improves2.021%/2.173%/2.056%. Scope remains existing
prepacked rows>=64. No new memory;small decode losses are explicitly
retained. Evidence: `2026-09-06-framework-qwen4exp-mmq-vec4-production.json`.

Q8 MMQ registers a separate T0
`mmq128_prepacked_q8_1_d4x3_guarded_f32_f32_out` candidate. It consumes
K-major `[K/256, ceil(N/128)*128, 76]` int32 words:64 quant words,8 exact
FP32 scales and4 padding words. Padded output rows repeat the last real row.
The aligned weight tile copies directly to the unchanged57856-byte dynamic
LDS arena; activation planes, integer dots, F32 accumulation and risk detection
are unchanged. Exact repair still consumes **raw Q8**, not packed weights.
Framework real QKV rows512 confirms1.094/1.095x on layers0/4, SSM output1.022x;
58 tests pass, trace VGPR184->144 and scratch0. GR remains excluded:
its near-flat/order-sensitive evidence is retained. Production now selects
prepacked MMQ only for measured GDN QKV/SSM shapes after full72-trajectory
exact A/B with every prefill case faster (+0.58-0.66% weighted).
Mixed512 request wall loses0.14%; retention follows prefill-first direction.
Raw MMQ remains production-parent rollback, strict coltile the declared
numerical fallback. Evidence: `2026-09-06-framework-qwen4exp-mmq-prepack-production.json`.
Evidence: `2026-09-06-framework-qwen4exp-mmq-prepack.json`.
The registered `weight_pack/gguf_q8_0/mmq_kmajor76` packer now builds this
layout directly from resident raw device weights. Nine focused tests cover
byte-exact CPU layout, signed-zero/subnormal scales, output tails and repeats;
cached trace shows24 VGPR, no scratch/LDS.
Evidence: `2026-09-06-framework-qwen4exp-mmq-gpu-pack.json`.
Qwen4Exp runtime admission passes five full logits/state/KV
cases with live calls0/72/0 at512 and0/576/0 at4096. Runner-owned72 sidecars
add1,793,064,960 bytes and close cleanly; session maps only substitute the
matmul weight pointer, never decode/repair. The full12-case performance gate
is retained above. Evidence: `2026-09-06-framework-qwen4exp-mmq-prepack-state.json`.

The GR up+sigmoid+branch-mean composite also registers the separate T0
`coltile2_branch4_rowbatch4_wave_scale_f32_exact` sibling. At rows512,
actual layer0 attention/FFN up banks improve1.032/1.039x without memory
preconditioning, with means and both order strata positive; layer4 confirms
1.036/1.032x. Gate and mixed F32 bits are exact,20 focused tests pass,
and both trace variants use72 VGPR/512-byte LDS/zero scratch. Small-row
unconditioned order reversals remain disclosed. Production selects the wave-scale
composite only in existing rows>256/four-branch scope after all72 model
trajectories pass exactly and all12 cases improve prefill and request wall.
Weighted prefill improves0.34-0.44%. The registered
parent and unfused projection/sigmoid/mean chain remain strict fallbacks.
Evidence: `2026-09-06-framework-qwen4exp-gr-wave-production.json`.

Grouped Q8 expert down has a T0 production rows>=512
`selected_grouped_row4_gemv_bf16_bf16_out` owner. Four independent rows
reuse decoded weights with the original reduction order. Actual layer4
weights/counts improve1.107x; layer30 weights with explicitly borrowed
layer4 counts improve1.137x, not actual layer30 routing.19 GPU tests pass;
trace remains24 VGPR/512B LDS/scratch0. Row1 remains the small-chunk owner/
rollback and strict selected GEMV remains the numerical fallback.
Evidence: `2026-09-06-framework-qwen4exp-q8-down-row4.json`.

Earlier default-off runtime admission selected row4 only within existing grouped
Q8 down for rows>=512. Five category/shape cases pass full logits/four decode
steps/state/full KV exactly, candidate calls4 or32 only in prefill, zero final
allocations.31 CPU route/profile/harness tests pass. Clean12-case throughput
A/B was the promotion blocker; both binders pinned0 at that stage.
Evidence: `2026-09-06-framework-qwen4exp-q8-down-row4-state.json`.

The `selected_grouped_row4_bundle_gemv_bf16_bf16_out` sibling
bundles the four original row reductions through one shared publication phase.
Actual layer4 weights/counts and layer30 weights/explicit borrowed layer4 counts
improve1.152x/1.153x versus row4; means/both orders positive.
Twenty-four GPU tests pass; trace24 VGPR/512B LDS/no spills unchanged.
Full-model engagement/state/KV and12-case A/B subsequently pass.
Evidence: `2026-09-06-framework-qwen4exp-q8-down-bundle.json`.

Earlier default-off bundle admission passes five full-model logits/state/KV cases,
four decode steps each; candidate calls4/32 only in prefill and final owners0.
Only existing row4 rows>=512 is eligible,both binders0 at admission.
Twenty-eight CPU tests pass.
Evidence: `2026-09-06-framework-qwen4exp-q8-down-bundle-state.json`.

Clean c0fc635b5 full12-case A/B passes72 exact trajectories and every
prefill/request wall. PP512/1024/4096 improves0.829%/0.671%/0.768%.
Production now binds bundle1,strict0; no new memory. Tiny aggregate decode
losses remain explicit in `2026-09-06-framework-qwen4exp-q8-down-bundle-production.json`.

Clean c7dd804cb full12-case A/B now passes72 exact trajectories and all
prefill/request-wall cases. PP512/1024/4096 improves0.822%/0.635%/0.705%.
Production binds1 for rows>=512; strict0. No new allocation or intrinsic
decode change. Evidence: `2026-09-06-framework-qwen4exp-q8-down-row4-production.json`.

The raw Q8 coltile family has a separate T0
`coltile8_rowbatch4_wave_scale_f32_f32_out` sibling. It makes the Q8 scale
block index wave-uniform while preserving original F32 FMA and reduction
order. On Framework gfx1151, under symmetric256MiB device-fill preconditioning,
actual attention-gate rows512 improves6.299->5.678ms (1.109x),
independently1.111x on layer4; shared-down improves1.089x. Both orders and
mean timings are positive under that condition. Unconditioned attention-gate
timing reverses by order; the original odd-pair1.20x claim is superseded.
Both kernels use72 VGPR,
512-byte LDS and zero scratch in the cached trace. Normal-model full72-trajectory
A/B now passes exactly and improves prefill0.75-1.29%, with every case's request
wall positive. Production selects the wave-scale sibling only for the exact
Q8 F32 coltile prefill route; strict retains original coltile. MMQ/WMMA and
decode stay unchanged. The adverse unconditioned microbench is preserved,
not relabeled. Evidence: `2026-09-05-framework-qwen4exp-q8-wave-scale-production.json`.

The Qwen4Exp serial GDN family registers the T0
`qwen4exp_sigmoid_register_prefill` candidate for Dk=Dv128.
It retains serial arithmetic and the FP32 state boundary while keeping state
across tokens. Framework gfx1151 complete-kernel tokens512 is 21.072->2.808 ms;
256 VGPR and 24-byte scratch are an explicit reviewed tradeoff.
Production now selects it at Hk16/Hv48/D128 and rows>=2 in the serial
branch only; strict retains the original registered serial kernel.
The full12-case A/B preserves all72 trajectories, improves prefill9.50-10.55%,
and speeds every complete request3.28-6.79%. Decode p4096 loses3.63%;
retention follows the owner's prefill-first direction, with decode followup.
Suffix tile16 scope is unchanged. Evidence:
`2026-09-05-framework-qwen4exp-gdn-register-production.json`.

The Qwen4Exp Q5_1 selected family registers an exact output-pair prefill
candidate that reuses BF16 activation loads across two output columns.
It preserves separate logical256 accumulations and reuses one LDS reduction
arena sequentially. Qwen4Exp production selects pair2 at rows>=64; M1 remains
the small-row and opt-out parent, and strict retains its original exact owner.

Its `selected_grouped_prefill_pair2_fold128_bf16_bf16_out`
owner folds the original first stride128 addition in registers and halves
dynamic reduction scratch, leaving the LDS64..1 tree unchanged.
Nine GPU tests pass (including K4096/CPU KL/top1), and captured layer0/1
code/mixed routing screens improve1.031x/1.036x with both orders positive.
Trace72 VGPR/no spills, dynamic LDS8672->4576B at K640. Existing pair2/M1
remain rollback/strict fallback routes.
Evidence: `2026-09-06-framework-qwen4exp-q51-fold128.json`.

Production rows>=512 `selected_grouped_prefill_pair2_fold128_pair_bf16_bf16_out`
combines folded partials for both output columns in one exact LDS reduction.
Actual captured code/mixed512-row screens improve1.163x/1.160x versus fold128,
both orders positive.13 GPU tests pass,trace72 VGPR/no spills;dynamic LDS
4576->8672B at K640 (not the rejected unfolded dual's16864B).
Small64-row candidate-first loses0.936x,so only rows>=512 is eligible for
admission;smaller rows retain sequential fold128.
Evidence: `2026-09-06-framework-qwen4exp-q51-fold-pair.json`.

Earlier default-off folded-pair admission passes five full-model logits/state/KV
cases,four decode steps each;25/200 candidate calls only in enabled prefill,
zero final allocations. Only fold128-selected rows>=512 eligible,both binders0.
Twenty-eight CPU route/profile/harness tests pass at that stage.
Evidence: `2026-09-06-framework-qwen4exp-q51-fold-pair-state.json`.

Clean f24130796 full12-case A/B now passes72 exact trajectories and all
prefill/request walls. PP512/1024/4096 improves1.950%/1.543%/1.896%.
Production binds folded-pair1 only at rows>=512,strict0;smaller folded rows
remain sequential. Adverse TG and increased dynamic LDS remain explicit.
Evidence: `2026-09-06-framework-qwen4exp-q51-fold-pair-production.json`.

Earlier default-off model admission passes five full logits/state/full-KV cases,
four decode steps each, with25/200 candidate calls only in enabled prefill
and zero final allocations.38 CPU route/profile/harness tests pass.
Only existing pair2 rows>=64 is eligible; both binders pinned0 at admission.
Evidence: `2026-09-06-framework-qwen4exp-q51-fold128-state.json`.

Clean318e0ad26 full12-case A/B passes72 exact trajectories and all prefill/
request walls. PP512/1024/4096 improves0.716%/0.978%/0.915%; production
now binds fold128=1, strict0, existing pair2 scope only. No new allocation;
tiny adverse decode rows preserved. Evidence:
`2026-09-06-framework-qwen4exp-q51-fold128-production.json`.

The Q4_K selected-prefill family has a separately registered exact bundled
publication sibling of its row8/output4/expertgrid64 owner. It preserves
per-row FMA and wave/serial-wave reduction order while publishing all
gate/up row sums in one LDS phase. The existing owner remains strict
fallback. Qwen4Exp production selects bundled publication in its exact
grouped-Q4 prefill branch; the WMMA suffix and c1 decode remain separate.

Its `selected_dual_grouped_pair2_bf16_bf16_out` sibling concurrently accumulates
two output columns with shared original-BF16 activation loads, preserving
each128-lane K sequence, wave reduction and BF16 gate/up boundary. The actual
Q4 gate/up+SiLU screen at tokens512 measures25.155->18.696 ms (1.345x);
an independent layer4 skewed map measures26.412->18.344 ms (1.440x).
gfx1151 trace:88 VGPR,4608-byte LDS, zero scratch. Production now selects pair2
at rows>=64 and supported K; smaller rows keep bundled output4, and strict
keeps its original exact owner. Full72-trajectory A/B is exact and improves
prefill5.44-5.90%; all12 request walls improve. Decode p4096 loses1.63% amid
drift, retained under the owner's prefill-first direction. Evidence:
`2026-09-05-framework-qwen4exp-q4-pair-production.json`.

The Qwen4Exp `attention/qwen4_exp_qsa.{hip,py}` family registers a separate
`strict_h256_wave_rows_spans` candidate for D=256 paged BF16 sparse rows.
Eight coordinates per lane preserve the parent 256-element score tree;
an explicit product register boundary prevents compiler contraction across
the parent's rounding point. `strict_rows_spans` remains its fallback.
For private-runner prefill, Qwen4Exp production selects its page256 sibling
for sparse rows; strict retains the original rows owner.
Its separately registered `strict_h256_page256_wave_rows_spans` sibling
specializes 256-token page addressing to remove runtime division/modulo;
it rejects other page sizes and retains the generic H256 wave parent.

External repositories are references, never the development tree. Before porting an externally derived family:

```bash
python3 scripts/check_lineage.py --kind kernel --diff stat
```

Useful filters:

```bash
python3 scripts/check_lineage.py --file '*paroquant*' --diff patch
python3 scripts/check_lineage.py --file '*DFlash*' --diff stat
python3 scripts/check_lineage.py --file '*MTP*' --diff stat
python3 scripts/check_lineage.py --fail-on-drift
```

`docs/source_lineage.json` is authoritative for baseline commits and external artifacts. If a source reports **DRIFT**, inspect the commit/diff and relevant worklog evidence before copying code. Update the baseline only as part of an intentional, logged source refresh.

Stable porting rules:

1. Develop and profile in this repository under `hipengine/kernels/<backend>/`.
2. Cite external source file and commit in the port commit message and worklog.
3. Preserve kernel math, launch bounds, and storage ABI during a mechanical port; do optimization as a later unit.
4. Replace `torch::Tensor`/framework bindings with raw pointers and explicit shapes/strides/dtypes.
5. Extract embedded source strings into real `.hip`/`.cu` files.
6. Register through `(backend, layer, quant, variant)`; do not add backend/quant branches to engine/model dispatch.

## Build layer

`hipengine.core.build` calls `hipcc` or `nvcc`, links a shared object, loads it with `ctypes.CDLL`, and caches by source/flags/compiler/target metadata under `~/.cache/hipengine/build/`. It does not use `torch.utils.cpp_extension`.

### Host uploads and reusable device state

Use `hipengine.core.memory.copy_host_array_to_device` for synchronous uploads
of temporary NumPy arrays. It retains the source through the copy, requires
C-contiguous storage, and checks both source and destination bounds. Passing
`host_array_ptr(np.asarray(...))` to the pointer-only copy API erases the owner
before the copy starts. A named local held through a synchronous copy is also
valid; no additional device-wide synchronization is required. Async uploads
need ownership through stream completion and are outside this helper's contract.

Reset mutable scratch at its use boundary when a kernel reads unwritten slots,
including masked slots in full-capacity GEMMs. Use stream-ordered byte clears
for zero initialization: multiplication by zero preserves NaNs. Do not poison
weights or initialized, read-only constants when testing scratch hygiene; test
request history separately from deliberate scratch corruption.

### HIP build profiles

Journey Q8 selected-down residual-weight experiment is rejected and removed:
the full594-row gate improves max KL to0.019447 but fails top1 at587/594
(98.82%) and prefill-last mean KL0.001256. CPU weight error improvement
does not certify the model. Original WMMA/strict fallback bodies are restored;
the corrected GPU oracle and fresh-process parent registration remain.

Journey multi-column GDN remains experimental:
`qwen4exp_gdn_tiled16_multi_prefill` uses eight columns per warp, eight
warps and token-tile16 with DPP. The single-column DPP default remains the
fallback. Parent parity is not exact; CPU-reference/numerical smoke,
carried-state and deterministic repeats pass. Full production envelope
qualification is required before any default selection.

The multi-column full594-row gate has now run: overall maxKL0.048222 and
590/594 top1, but Japanese/prefill-last scopes fail. It remains unpromoted
with a concrete numerical blocker; the incumbent also fails related scopes.

Journey GDN DPP experiment: gfx1151 registers
`gdn_recurrence_norm_gate/f32_state/qwen4exp_gdn_tiled16_dpp_prefill`.
It compiles `linear_attn/qwen4_exp_gdn.hip` in the separately hashed
`qwen4_exp_gdn_dpp` family with `HIPENGINE_QWEN4_GDN_DPP=1`; the ordinary
tile16 and serial strict keys remain unchanged fallbacks. Source:
pwilkin/llama.cpp `964c6f2`, `ggml/src/ggml-cuda/gated_delta_net.cu`,
inspected at `f5daaa3c`. The named gfx1151 UD-Q4_K_XL production profile now
selects this key within its existing tiled16 suffix; other quant/strict scopes
retain their prior owners.
Complete output/carried-state parent parity, CPU-reference outer checks
and cached profiler smoke pass; full72-sample whole-model A/B is exact and
improves weighted PP0.125%/0.265%/0.262% at512/1K/4K. Evidence:
`benchmarks/results/2026-09-14-journey-gdn-dpp/artifact.json`.

| Profile | Important flags | Wavefront | Typical use |
| --- | --- | --- | --- |
| `decode` | local unroll threshold plus `-mcumode` | 32 | paged attention, GEMV, decode MoE |
| `prefill` | local unroll threshold, WGP mode | 32 | GEMM/WMMA and multi-row prefill |
| `baseline` | minimal flags | 32 | debug and fallback |

Wave32 is the gfx11 default. Use wave32 shuffles within a wave and LDS for cross-wave exchange. Wave64 is an isolated experiment only and requires explicit flags, probes, ISA checks, correctness fixtures, and end-to-end evidence.

### JIT cache and profiling

The env compiler-version cache in `hipengine/core/build.py` is keyed by override
identity (compiler plus the raw values of all four override vars), not compiler
alone: later environment changes re-resolve instead of reusing the first
version's build artifact. Resolution is order-independent and ~7x cheaper than
uncached.

A stale object can present as a kernel call hanging with the GPU idle. Remove only the affected family cache when known:

```bash
rm -rf ~/.cache/hipengine/build/<family>-<hash>*
```

Clearing the complete cache is acceptable when diagnosis cannot identify the family:

```bash
rm -rf ~/.cache/hipengine/build/
```

When profiling Python/ctypes JIT kernels, prebuild outside `rocprofv3` and make the profiled process cache-only. Do not let a profiler-injected child spawn `hipcc`/clang.

```bash
hipcc --version > /tmp/hipengine-hipcc-version.txt
python3 scripts/smoke.py --mode smoke-add-hip --n 1024 \
  --compiler-version-file /tmp/hipengine-hipcc-version.txt
rocprofv3 --kernel-trace --output-format csv -d /tmp/hipengine-smoke -- \
  python3 scripts/smoke.py --mode smoke-add-hip --n 1024 \
    --compiler-version-file /tmp/hipengine-hipcc-version.txt \
    --require-cached-build
```

To attribute cost across wave widths, trace two runs of the same workload at different row counts
and diff them per kernel with `scripts/gguf_rocprof_width_scale_diff.py`. It separates the two
signatures that look alike in a single trace: `per_row_launches` (launch count scales with rows,
i.e. one launch per row) and `per_row_inside_launch` (launch count flat, each launch longer).
Kernels present in only one run are reported as `only_in_base` / `only_in_candidate` rather than
dropped, which matters because an MTP verifier that engages only at rows >= 2 otherwise reads as
row scaling - the reason a rows-scaling trace must be taken with speculation removed from both
runs, not just from the summary. `scripts/gguf_packed_ar_rocprof.py` profiles this model but
builds two warmups (`c1` and `c4`) regardless of `--concurrency`, and `--skip-warmbuild` fails
inside `rocprofv3`, so budget 40-45 min per configuration or trace a narrower driver instead. Its
`_default_roctx_sdk` now falls back to the legacy `/opt/rocm/lib/libroctx64.so.4`, which is what
images without the pip ROCm SDK packages actually ship.

For Generation-2 GGUF owner profiling, use the mechanical isolated-cache
workflow instead of mutating the shared cache:

```bash
python3 scripts/gguf_continuous_owner_rocprof.py \
  --source-root /path/to/clean/source \
  --model /models/gguf/model.gguf --backend hip_gfx1151 \
  --compiler-version-file /tmp/hipcc-version.txt \
  --cache-root /tmp/lane/cache/<commit>/<compiler>/<profile> \
  --run-root /tmp/lane/profiles --run-tag c8-owner \
  --gpu-max-hw-queues 2 --rebuild --profile \
  --out /tmp/lane/profiles/c8-owner.json
```

`--rebuild` requires a new/empty scoped cache and never deletes the shared cache.
The workflow runs an unprofiled build child, snapshots every cache file and
build manifest, runs an unprofiled `HIPENGINE_REQUIRE_CACHED_BUILD=1` warm child,
then wraps only the final direct child in rocprof. A PATH compiler guard,
descendant-process monitor, and pre/post content/mode/mtime tree hashes reject
compiler activity or cache mutation. `HIPENGINE_BUILD_CACHE_ROOT` and
`HIPENGINE_REQUIRE_CACHED_BUILD` apply this policy to all HIP/CUDA builders in
the child, including lazy libraries that do not expose per-call cache flags.

Check expected kernel identity, plausible duration, workgroup/grid, VGPR, LDS, and scratch. `Scratch_Size > 0` on a hot path is a review trigger. Some profiler versions expose start/end timestamps instead of `DurationNs`; subtract them. Raw profiler dumps stay outside Git.

For MTP, profile the final child (`scripts/mtp_verifier_rocprof.py` or the final smoke), not the parent economics/prompt-suite harness that launches nested Python processes. Wrapper defaults, flag syntax, padding, compiler-probe, and PMC-counter traps for `rocprofv3` on this toolchain are cataloged in [`RDNA3-TUNING-GUIDE.md`](RDNA3-TUNING-GUIDE.md), section 4.9.

## Device-memory hygiene

`hipMalloc` returns zeroed pages for a fresh allocation, but a *recycled* block
keeps its previous contents at small sizes (measured on gfx1151: a 1 MiB block
comes back holding what was written to it, 4 MiB and above come back zeroed).
Three rules follow, and the first two were violated by the Surya and Evie
runners:

- **Re-zero device state with a memset, never with a scale-by-zero kernel.**
  `x * 0.0` is a no-op for a NaN or an Inf (`NaN * 0 == NaN`), so a recurrent
  state "cleared" that way keeps whatever the previous owner of the block left
  in it and turns every later output into NaN. `runtime.memset(ptr, 0, nbytes)`
  is the correct re-zero. That form is free in a hot loop: `hipMemset` acts on
  the NULL stream, which is the stream the runners launch their kernels on, and
  it only enqueues (measured on gfx1151: a 1 MiB memset behind 2.47 ms of
  queued work returns in 28 us, against 15 us for `hipMemsetAsync`), so a
  per-layer re-zero costs one enqueue and no host synchronization. This is why
  the Surya text decoder returned all-NaN
  logits after a long test suite and finite logits in isolation, and why the
  failure looked like device-state poisoning:
  `tests/test_live_surya_gpu.py::test_gpu_state_rezero_clears_recycled_nan` and
  `tests/test_evie_gpu_runtime.py::test_state_rezero_clears_recycled_nan` pin
  it by poisoning the state buffers with `0xFF` and requiring an unchanged
  result.
- **A kernel that reads a buffer before writing it is correct only by accident
  of allocation.** Any per-call buffer whose unread region is assumed to be
  zero is a latent full-suite failure. Poison it with `0xFF` in a test and
  require the result to be bit-identical. Re-zero it **where it is used, not
  where it is allocated** when the buffer is mutable request state. TimesFM
  2.5's full-capacity attention can read masked V slots left nonfinite by an
  earlier request; clearing the cache at use prevents `0 * NaN` contamination.
  TimesFM 3.0's `q_offset` is instead an initialized, read-only zero constant:
  poisoning it does not establish a read-before-write defect. Exclude initialized
  constants and weights from scratch probes. `tests/_poison_probe.py` snapshots
  reference output arrays, collects after warmup, rejects empty coverage, and
  raises when traversal limits prevent complete collection. Callers must still
  identify the expected mutable buffer families explicitly.
- **Bind the source of an H2D copy to a local, because the pointer is a bare
  address.** ``copy_host_to_device`` takes an ``int``, so the array has to
  outlive the call on its own. ``copy_host_to_device(buf,
  host_array_ptr(np.zeros_like(x)))`` does not: CPython drops the temporary's
  last reference when ``host_array_ptr`` returns, so the array is already freed
  and reusable *before* the copy is entered -- measured on gfx1151, the freed
  block is handed straight back to the next same-size allocation (same address),
  and the copy then reads whatever that allocation wrote. ``SuryaGpuRunner._upload``
  states the contract; hoist the temporary into a local. This made
  `tests/test_gpu_surya_kv_spans.py::test_scatter_f32_spans_honors_page_table_and_eviction`
  pass or fail depending on which Surya test ran before it -- 4 denormal
  values in the slots the scatter never writes. Hoisting is not optional and is
  not a style question: the same statement can pass alone and fail in a suite,
  because whether the freed block is recycled before the copy runs depends on
  what the *next* allocation does.
- **The transfer itself is complete when the copy returns, so a named local
  needs no synchronization.** Overwriting the source in place immediately after
  ``copy_host_to_device`` returns leaves the destination untouched at 1, 16, 64,
  and 128 MiB on gfx1151, so an unpinned source does not have to outlive the
  call and a per-call ``device_synchronize()`` buys nothing for source lifetime.
  Surya's upload helper uses that synchronous contract during loading, prefill,
  and decode and does not add a device-wide synchronization. An async upload
  must explicitly retain its source until stream completion; changing the copy
  API to async requires updating its callers. Do not add a defensive device-wide
  drain to a synchronous upload. `tests/test_gpu_device_memory_hygiene.py`
  enforces the always-allocating forms (`np.zeros*`, `np.ones*`, `np.full*`,
  `np.array`, `np.asarray`, `np.tile`, `.astype(...)`, `.copy()`, `.flatten()`)
  by AST scan over `hipengine/`, `tests/`, `scripts/`, and `benchmarks/`.

## Registering a kernel

Wrappers register explicit keys:

```python
from hipengine.kernels.registry import KernelKey, register

register(
    KernelKey(
        backend="hip_gfx1100",
        layer="paged_attn_decode",
        quant="w4_paro",
        variant="gqa_splitk_spans",
    ),
    paged_attn_decode,
)
```

The resolver tries exact variant, no variant, same-backend FP16 fallback, then CPU-reference candidates. Code that needs to know whether a *specific* optimized key exists must use `is_registered()`, not broad fallback resolution.

Execution profile does not change `KernelKey`. Model/session construction
resolves `strict`, `production`, or `batch_invariant` to an immutable selection
of existing variant keys plus a strict fallback for each production selection.
Dispatch consumes that plan; do not add profile branches or a fifth registry
axis. Artifacts record the selected and strict manifest hashes.

Backend packages may refresh missing keys after test isolation. `hip_gfx1151` aliases only allowed gfx11 registrations; `cuda_sm120a` registers only independent CUDA implementations.

## Correctness and profiler gate

A new or ported kernel lands only when all applicable checks pass:

1. **Declaration:** name execution profile, precision class, supported
   backend/model/quant/shape envelope, and strict fallback.
2. **RED fixture/oracle:** write or identify the strict/CPU/primitive oracle
   before implementation when math or storage changes.
3. **Registry:** exact intended and strict-fallback keys resolve under the correct backend, layer, quant, and variant; manifest selection adds no fifth axis.
4. **Numerics:** apply the precision-class operator test against the float64
   reference and preserve exact contracts. At production promotion require
   model quality, determinism and isolation per [execution profiles](EXECUTION-PROFILES.md)
   §§3–5. Strict-relative KL and top-1 are diagnostics across variants.
5. **Fallback:** every fused/production composite retains its registered strict unfused chain.
6. **Profiler:** cache-only `rocprofv3 --kernel-trace` or Nsight trace names the expected kernel with plausible resources/duration.
7. **Integration:** run the narrowest applicable strict, production, or batch-invariant model/dynamic gate from `TESTING.md`.
8. **Evidence:** performance claims follow `BENCHMARK.md` and record profile/schema and selected/fallback manifest hashes in artifact/rollup/changelog/worklog; do not add the narrative here.

## Per-family port checklist

1. Audit `source_lineage.json` and run the narrow lineage check.
2. Declare the execution profile/arithmetic class and add the strict exact/
   parent-parity or production numerical fixture (RED), plus the CPU-reference
   outer oracle.
3. Copy one functional family into `hipengine/kernels/<backend>/<family>/`; do not mix unrelated families.
4. Retype launch wrappers to raw pointers and explicit metadata.
5. Preserve or document storage layout, low-precision boundaries, `KVLiveSpans`, launch bounds, and build profile.
6. Register exact four-axis keys and the required strict unfused/fallback keys;
   profile selection remains outside the key.
7. Update the relevant catalog row and fused fallback map without benchmark commentary.
8. Run registry, declared-profile numerical/control, profiler, and narrow integration gates.
9. Record decisions/results in a new immutable worklog entry; write compact benchmark artifacts only when making a performance claim.
10. Commit the validated family as one logical unit with source commit provenance when ported.
| `add+rmsnorm`, `add_rmsnorm` | Qwen/GGUF, CUDA Maple | Residual add → RMSNorm |
| `head_rmsnorm+partial_rotary` | PARO/GGUF/Laguna | Head RMSNorm → rotary |
| `head_rmsnorm+partial_rotary+kv_write` | Laguna | Head RMSNorm → rotary → cache write |
| Projection + head norm + rotary + cache write | Laguna | Projection → head RMSNorm → rotary → cache write |
| `rotate+selected_dual_pack8_gemv` | PARO | Selected projections and rotation in variant order |
| `split_qgate+key_cast` | PARO | Query/gate split → key cast |
| `weighted_lanes_sum+shared_add` | PARO | Weighted reduction → shared add |
| `shared_gate_combine+residual` | PARO/GGUF | Shared-gate combine → residual add |
| `weighted_sum+shared_gate+residual` | PARO/GGUF | Weighted sum → shared-gate combine → residual add |
| Expert tail + RMSNorm | PARO/GGUF/Laguna | Expert combine → residual → RMSNorm |
| `moe_linear+weighted_sum` | GGUF | Selected down projection → weighted reduction |
| `linear+residual` | GGUF | Projection → rounded residual add |
| `linear+add+rmsnorm` | Laguna | Projection → residual add → RMSNorm |
| Linear-attention snapshot composites | GGUF/DFlash | Convolution or recurrence → named cast → state snapshot |
| `laguna_attention_decode+attention_gate` | Laguna | Attention → output gate |
| `moonshine_partial_rope+moonshine_self_cache` | HIP/CUDA Moonshine | Rotary → cache append |
| `moonshine_residual+moonshine_layernorm` | HIP/CUDA Moonshine | Rounded residual add → LayerNorm |
| Moonshine MLP projection composites | HIP/CUDA Moonshine | Bias projection → gated SiLU; projection → rounded residual |
| Selected-expert feed-forward composite | GGUF Q4_K | Gate/up projections → SiLU/product → down projection |
| Selected-expert rotation/feed-forward composite | PARO | Input rotation → gate/up → SiLU/down rotation → down projection |

## CUDA sm_120a

Device sources: `hipengine/kernels/cuda_sm120a/`. These are independent CUDA
implementations. `cuda_sm86` is a scaffold with no device kernels.

| Source | Purpose |
| --- | --- |
| `quant/maple_ternary.cu` | Maple ternary projections and affine4 embedding/head operations. |
| `attention/maple_attention.cu` | Maple normalization, rotary transforms, cache writes, and attention. |
| `moe/maple_moe.cu` | Maple routing, SwiGLU, and weighted residuals. |
| `moe/group_scatter.cu` | Group expert assignments and pack tile metadata. |
| `norm/maple_rmsnorm.cu` | Maple root-mean-square normalization and residual/head variants. |
| `linear/maple_lm_head.cu` | Maple vocabulary projection, argmax, and top-k. |
| `linear/moonshine_projection.cu` | Moonshine FP16 decoder projections. |
| `linear/lm_head.cu` | Vocabulary projection and final reductions. |
| `norm/moonshine_layernorm.cu` | Moonshine layer normalization and residual/normalization. |
| `fused/moonshine_mlp.cu` | Moonshine gated SiLU activation. |
| `fused/moonshine_glue.cu` | Moonshine embedding, residual, rotary, cache, and decode control. |
| `attention/moonshine_attention.cu` | Moonshine decoder self-attention and cross-attention. |
| `attention/moonshine_attention_cutlass.cu` | Moonshine self-attention through CUTLASS. |
| `encoder/moonshine_encoder.cu` | Moonshine encoder convolution, normalization, activation, and attention. |
| `encoder/moonshine_encoder_lt.cu` | Moonshine encoder projections/attention through cuBLASLt. |
| `encoder/moonshine_encoder_cudnn.cu` | Moonshine encoder convolution through cuDNN. |
| `smoke/smoke_add.cu` | Vector addition for build/runtime smoke tests. |
