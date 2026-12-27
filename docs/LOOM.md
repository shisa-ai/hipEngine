---
status: current
owns: Compiling Loom kernels for HIP, binding them to the kernel registry, and validating mixed HIP and Loom execution on AMD GPUs.
---
# Loom kernels in hipEngine

Loom is a kernel implementation option, not a new backend. A compiled AMD GPU
code object (HSACO) can run on a hipEngine HIP stream alongside native HIP
kernels. It uses the same GPU buffers and can participate in the same HIP
graph. It does not require `loom-serve`, a second scheduler or a separate HSA
queue. The compiler, `hrx-loom`, installs with hipEngine on x86-64 Linux with
Python 3.12 or later. Imports and native execution do not need it.

The shared example is a BF16-to-FP32 cast. Native HIP remains the default.
The Loom variant requires a prepared module; it is not an automatic speed
selection. On `epyc` we compiled the example and the external Qwen4 vocabulary
kernels for `gfx1100` and `gfx1151` with `hrx-loom==0.3.0`. We executed them on
the W7900 (`gfx1100`). On Strix Halo (`gfx1151`), we ran the cast and
[Ornith’s Q5_K projection](../worklog/entries/20261217T213333.402974Z-lhl-halo-loom-q5-ff7758.md)
through the shared HIP module loader. The projection replayed in a graph
between two native casts. This tests interoperability, not model quality.

On Strix Halo the Loom kernels of Qwen4-35B-A3B now run by default too: wide Q8 projections,
routed experts, the recurrent state and the checks of drafts. On the Radeon 8060S they pass the
operator tests, and the model passes the quality gate on 52 texts and on 48 with long prompts.
Prompts of 4,096 tokens are read 5% faster and drafted text comes 2% faster
([results](../benchmarks/results/2026-12-28-gfx1151-release/README.md#qwen4-35b-a3b-with-and-without-loom)).

## Run the shared example

Use a separate compiler environment so the inference environment is unchanged:

```bash
uv venv --python 3.12 /tmp/hipengine-loom-tools
uv pip install --python /tmp/hipengine-loom-tools/bin/python hrx-loom==0.3.0
export PATH="$PATH:/tmp/hipengine-loom-tools/bin"
uv run pytest tests/test_unit_loom.py tests/test_gpu_loom_cast.py
```

The GPU test skips without HIP or `loom-compile`. Check that it ran. It tests
all BF16 bit patterns and checks that partial workgroups leave the tail alone.
To inspect the compiled ABI without a GPU, substitute the target you need:

```bash
loom-compile hipengine/kernels/hip_gfx1100/convert/bf16_to_f32.loom \
  --root=hipengine_bf16_to_f32 --target=amdgpu:gfx1151 \
  --format=amdgpu-hsaco --output=/tmp/cast.hsaco
llvm-readelf --notes /tmp/cast.hsaco
```

## Swap implementations

After normal backend registration, select the exact key before capture. The
following function takes existing device pointers and a caller-owned stream.
For repeated use, move preparation outside the request loop and keep the
module alive until all dependent graphs have been destroyed.

```python
from hipengine.kernels.hip_gfx1100.convert.loom_cast import BF16_TO_F32
from hipengine.kernels.registry import KernelKey, is_registered, resolve


def cast_once(backend, runtime, src, dst, count, stream):
    op = dict(backend=backend, layer="cast_bf16_to_f32", quant="fp32")
    if not is_registered(KernelKey(**op, variant="loom")):
        raise LookupError(f"no Loom cast for {backend}")
    cast = resolve(**op, variant="loom")
    with BF16_TO_F32.prepare(backend, runtime=runtime) as module:
        cast(src, dst, count, library=module, runtime=runtime, stream=stream)
        runtime.stream_synchronize(stream)
```

For HIP, use `resolve(**op)` and omit `library` or supply the native cast
library. Do not use a successful fallback lookup as proof that a named
variant exists. `is_registered` checks an exact key; `resolve` alone can fall
back to the unnamed implementation. Register callables, not GPU handles or
shared scratch buffers, in the process-wide registry.

## Add a kernel

1. Write a self-contained source module, or materialize its dependencies
   before compilation. [The custom cast](../hipengine/kernels/hip_gfx1100/convert/bf16_to_f32.loom)
   uses a generic gfx11 wave32 target, a bounded tail and no model constants.
   The compiler must support the requested ISA and the source's target
   constraints. Do not reuse a `gfx1100` binary on `gfx1151`.
2. Inspect the actual code object. Match argument order, offsets, sizes,
   static shared memory and workgroup geometry. The arguments before
   `launch` describe scheduling; they are not necessarily runtime arguments.
   For the cast, the count and two addresses start at bytes 0, 8 and 16.
   HIP does not execute the Loom host scheduling program. The wrapper must
   calculate the grid and provide any runtime records the kernel consumes.
3. Declare a `ctypes.Structure` and a [LoomSpec](../hipengine/kernels/loom.py).
   Map the backend to its target via `HIP_BACKEND_TARGET_ARCH`. Use
   `compile_loom` directly for generated modules. The Python types check the
   wrapper contract, not the binary layout. Review the metadata whenever the
   source, configuration or compiler changes.
4. Implement a [raw-pointer wrapper](../hipengine/kernels/hip_gfx1100/convert/loom_cast.py)
   with the same argument and stream semantics as its HIP peer. Register a
   distinct variant under `(backend, layer, quant, variant)`. The shared
   gfx11 cast uses the existing gfx1151 alias registration. For different
   storage layouts or scratch requirements, adapt them explicitly or expose
   a different contract. Never reinterpret a repacked weight as raw GGUF.
5. Verify against a float64 reference, including partial tiles and writes
   outside the active range. Trace the symbol with `rocprofv3 --kernel-trace`.
   Include input conversions, packing and dispatch in the comparison. Follow
   [the optimization loop](OPTIMIZATION.md) and [quality gates](EXECUTION-PROFILES.md#4-the-production-quality-gate)
   before selecting a faster implementation in an execution profile.

### Cache and lifetime

[The builder and launcher](../hipengine/core/loom.py) hash the assembled
source, target, root, sorted config, compiler driver and adjacent `libloomc.so`
and `libiree.so`. The wheel ships those libraries beside the driver. A custom
compiler using libraries elsewhere should use a separate cache root per
toolchain. Builds publish atomically under `HIPENGINE_BUILD_CACHE_ROOT/loom`.
`HIPENGINE_REQUIRE_CACHED_BUILD=1` prohibits compilation on a miss. Computing a
cache key still requires the toolchain. `LoomKernel(path, root, runtime=...)`
loads a trusted precompiled artifact directly without a compiler.

Prepare on the intended device before capture. Supply an explicit stream or
use hipEngine's ambient capture stream. Keep every bound allocation and module
alive through the last replay. Drain outstanding work, destroy graph executables
and graphs, then close modules and free buffers. A graph retains the captured
kernel, not a live registry lookup. Recapture when changing variants or use
separate processes for A/B runs. Never load untrusted model-supplied code.

## W7900 Qwen4 evidence and priorities

The [initial handoff](../worklog/entries/20261217T190557.942891Z-lhl-qwen4-w7900-a826fd.md)
records the package revision, source dependencies, HIP argument layout and
isolated `LLM.generate()` comparisons. The external [Qwen4 package](https://huggingface.co/loom-fun/Qwen4-35B-A3B-UD-Q4_K_XL-loom/tree/da3648458a5fd85b7e354a98f38bb69aec30bc90)
uses raw Q6_K vocabulary weights and a padded BF16 input. Its stock expanded
output rounds to BF16 before returning FP32. Preserving the FP32 accumulator
removes this rounding, not the activation conversion. The head ran faster in
isolation, but replacing only the head did not materially improve generation.
That is not evidence for making it the default. Check each source file's
license and notices separately from those of [HRX](https://github.com/ROCm/hrx-system).

### Qwen4 dense prefill

The wheel includes the Q8 tile and matrix store from the pinned revision
above. See [source and notices](../hipengine/kernels/hip_gfx1100/quant/loom_src/NOTICE.txt).
The runtime never reads kernel source from the checkpoint. Only the live
tests use `LOOM_QWEN4_PACKAGE` for the GGUF shards under `parameter/` and
the separate Q6 example. The compiler installs with hipEngine:

```bash
uv sync
. .venv/bin/activate
hipengine serve --model "$MODEL" --backend hip_gfx1100 --execution-profile production
```

hipEngine searches `PATH`, then the running Python environment's scripts
directory. This also works when invoking `.venv/bin/hipengine` without
activation. Its only Linux wheel needs glibc 2.39, so a source install with
Python 3.12 or later fails on older systems. Use Python 3.11 there. It skips
Loom, and the separate compiler environment above can supply it on glibc 2.39.
Without `loom-compile`, hipEngine runs native HIP. With it, production
selects `linear/gguf_q8_0/loom_q8_128x256_f32_f32_out` for raw Qwen4
attention and recurrent projections with 128–2047 rows for (input, output)
widths (2048, 8192) and (2048, 4096), or 128–1023 rows for (4096, 2048).
On the W7900 with TheRock, the native long-input tile wins at 1024 rows
and native packed weights win from 2048 rows. Strict, decode, repacked
weights and other shapes keep their existing paths. Set
`HIPENGINE_KERNEL_CENSUS=1` before startup and inspect
`hipengine.kernels.launch_census.snapshot()['rows']` after `LLM.generate()`
for the variant under `symbol`. The context-local dispatch recorder in the
calling thread need not see worker launches. Compiler availability is checked
when binding the profile. A compile error on an eligible projection fails the
request. To compare against native HIP, use an environment without the
compiler and remove any separate compiler installation from `PATH`.

The first eligible call prepares three modules and runner-local scratch.
Native HIP converts FP32 to BF16. Loom multiplies BF16 activations by signed
codes, applies block scales in FP32 and rounds the result to BF16. HIP expands
the result to FP32. This changes arithmetic. The live test compares sampled
columns on every row against float64, checks the full output for nonfinite
values and replays the mixed graph with a different input.

### Routed experts on gfx1100

Production also selects `moe_routed/loom_routed_f16` for eligible Qwen4
prefill blocks of 128–4096 rows, independently of the dense cutovers. This
requires raw Q4_K or Q5_K gate/up, raw Q5_K or Q6_K down, hidden width 2048,
expert width 512 and eight routes among 256 experts. Look for
`q4_expert_routes` in the launch census. The kernel reads 64-bit expert IDs
and builds 128-lane records in unused grouped scratch. Gate and down run as
a unit because the intermediate is FP16, not the BF16 expected by native
down projections. HIP still computes the weighted sum. Other verifier shapes
and unsupported layouts retain their native routes.

### Chunked recurrent prefill on gfx1100

With `loom-compile` available, the `production` and `fast` Qwen4 profiles
use `loom_gdn_card_bf16`
for 512–4096 rows with 16 key heads, 32 value heads and head dimension 128.
Look for `gdn_prep_card` and `gdn_split_card` in the launch census. The two
kernels share private tiles and process complete groups of 32 tokens. HIP
transposes the FP32 state back to the runner's layout before processing any
remaining tokens with the native recurrence. No padding advances the state.
The first use allocates 154804224 bytes (about 147.6 MiB) of temporary GPU
storage per runner.

The Loom path rounds convolution and gate inputs and the gated output to
BF16. It does not promise identical logits to the FP32 recurrence. Short
prompts, other head layouts, verification with per-token state snapshots and
`strict` execution keep their native recurrence.

On epyc W7900, three paired visits at 8K, 16K and 32K reduced median
first-token latency by 6.3%, 6.6% and 6.1%. Both `production` and `fast`
selected the chunked route through `LLM.generate()` with identical outputs.

### Small-row expert verification on gfx1100

With `loom-compile` available, Qwen4 `production` and `fast` verification
rows 2–4 use Loom's small-row gate/up and down kernels where the quant pair is
supported: Q4_K gate/up with Q5_K or Q6_K down, and the rounded Q5_K gate on
production verification rows. The kernels write the verifier's compact sorted
row order and are bit-exact with the native routed-F16 and verify-gate
kernels. Loom modules register their function handles and HSACO paths so the
PM4 graph inspector lowers them alongside HIP stub kernels, including the
module launch's hidden block-count argument. `strict` keeps the native path.

On epyc W7900, a four-row NextN verification replay was 13.92–13.98 ms GPU
time natively versus 13.52–13.55 ms with Loom (PM4 timestamps, 40 replays per
arm in both orders); wall time was 15.61–15.63 ms versus 15.14–15.15 ms.
Production NextN streams over three paired visits generated identical tokens
and accepted counts at 113.37 → 116.26 tok/s (code-p512) and 115.94 → 119.63
tok/s (general_en-p512). A subsequent HIP change sharing GR down weights
across verification rows reached 117.44 and 120.38 tok/s on the same streams
(see [`benchmarks/EXPERIMENTS.md`](../benchmarks/EXPERIMENTS.md)).

### DFlash2 draft projections on gfx1100

`DFlash2NativeDrafter` uses `dflash_linear_q8_wmma_le8` when the compiler is
available and Q8 draft weights are enabled. For blocks of up to eight rows,
compatible projections keep the quantizer's raw 34-byte blocks instead of
repacking them into tile-16. The input width must be a multiple of 128 up
to 16384, and the output width a multiple of eight up to 262144. Unsupported
Q8 projections keep tile-16. Check the launch census for the kernel name.
This changes proposal computation only. The target still selects every
output token, including the replacement for a rejected proposal.

### Serve Qwen4 with DFlash2

Set `MODEL` to the UD-Q4_K_XL target directory and `DRAFT` to the BF16 or
Q8_0 DFlash2 GGUF file. The sidecar is a separate model, not the NextN MTP
file. Select it explicitly:

```bash
hipengine serve --model "$MODEL" --backend hip_gfx1100 --execution-profile production \
  --max-active-requests 1 --max-context-tokens 4096 --prefix-cache off \
  --speculative-mtp-serving enabled --speculative-provider qwen4_exp_dflash2 \
  --draft-model "$DRAFT" --speculative-candidate-budget 3
```

Send `"speculative_mtp": true` in the request and check
`hipengine.speculative_mtp.used` in the response. Loading the provider alone
is not evidence that the request used it. For direct generation, check
`speculative_provider` and `target_hidden_handoff` in the final diagnostics:
expect `qwen4_exp_dflash2` and `device_hc_mixed`.

Each draft owns its context and receives the target's mixed features before
attention at the layers specified by `dflash.target_layers`. Only the
committed prefix enters the draft KV cache. This requires a request-local
target runner rather than the shared mixed batch. The draft embeds one
anchor and seven mask tokens on the GPU. With Loom installed, it pads the
seven prediction rows to a 16-row input for the bundled Q6_K vocabulary
kernel. Without the compiler it uses the native HIP projection. Neither
choice changes the target vocabulary kernel. While mixed taps are active,
the target verifier uses the exact Q5_K gate/up repair path. The faster
rounded gate missed the code-task threshold with DFlash2. NextN verification
keeps its existing policy.

### W7900 measurements

The [Qwen4 matrix](../benchmarks/results/2026-12-18-qwen4-loom-w7900-matrix.json)
compares public hipEngine streams, standalone Loom HTTP and Citron server
timings. They share a target quant, prompt lengths and output budget, not
identical timing boundaries. Use the two Q8_0 DFlash2 rows to isolate the
benefit of the Loom draft kernels. Both use the same target prefill.
NextN MTP was faster than either DFlash2 route in hipEngine.

The [kernel inventory](../benchmarks/results/2026-12-18-qwen4-loom-w7900-roots.json)
groups the standalone exports by disposition. A compiled kernel still needs
compatible buffers. For example, Loom's attention kernels cannot consume
`KVLiveSpans` directly. The bundled dense tile instantiates a template rather
than calling the standalone export.

## Strix Halo Ornith Q5_K

Measure graph eligibility separately from arithmetic. A graph threshold in
one model family does not establish the same problem in another.

The [stage comparison](../worklog/entries/20261217T214606.282135Z-lhl-halo-loom-profile-bdb1b7.md)
identified the raw Q5_K attention output projection as a major prefill cost.
The external [Ornith kernel](https://huggingface.co/loom-fun/bartowski-Ornith-1.5-35B-A3B-loom/blob/ebeabe44a393ff7c2d748637b2c6bbe641fccd3c/program/llm.loom)
`g_gemm_q5_k_store_m256` takes FP16 activations and scale pairs and writes
FP32. The interoperability probe used unit scales. That is unsafe for BF16
inputs outside the FP16 range.

The native HIP variant `wmma128_bf16_bf16_out` instead stages BF16 operands
in workgroup memory, reuses decoded weights across 128 tokens and accumulates
in FP32. It needs neither conversion buffers nor a Loom compiler. The gfx1151
MoE production profile selects it for single-request raw Q5_K prefill at
M/K/N = 256/4096/2048. Strict and partial chunks retain the exact path.

The same native-HIP adaptation covered shared Q6_K prefill: Loom-shaped
64/128/256-row schedules split each 64-column output slab into 32-column wave
groups with two M16x16 accumulators per wave, cutting VGPR pressure. On gfx1151
they measured 35% faster Q6_K prefill at 128 rows and 2.5x faster on the wide
(5120, 10240) shape at 256 rows than the previous shared schedule. Production
selects them by row band and shape; strict keeps the retained path.

GDN prefill adopted the Qwen4Exp gfx1151 row-split layout as the
`chain_rowsplit` route. Four lanes share one value column, each holding 32
state rows as eight `float4` vectors, and four waves cover 32 columns per
block; Q/K rows, V and per-token scales are prefetched into a four-token LDS
window. On Strix Halo with Ornith Q4_K_M the GDN prefill leaf measured 2.33 ms
against 5.03 ms at 1024 tokens (2.2x), and the ordinary production HTTP server
medians improved +8.0% at pp1024 and +9.6% at pp4096 (four repetitions each).
The kernel agrees with the exact direct LDS32 recurrence to FP32 round-off.
Against the exact route, the model-quality gate passed with mean ΔNLL +0.00184,
worst category +0.00929 and retrieval 16/16 for prompts up to 8,192 tokens.
A 16,380-token slab drifted enough to miss one long-retrieval answer (15/16),
so `GGUF_GDN_PREFILL_ROWSPLIT_MAX_ROWS = 8192` sends larger prompts to the
exact direct nonvolatile recurrence. Strict-exact keeps that route at every
size.
