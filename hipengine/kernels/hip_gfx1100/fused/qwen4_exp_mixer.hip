// The residual mixer of one to eight rows in one launch: the write of the block before it, the
// grouped norm, the projection down with its SiLU, the projection up and the gated mean, and the
// inject logits.
//
// As five launches the small phases leave memory idle: every launch waits for the one before, and
// 256 rows down are too few to fill the bus. Here the groups take the items of a phase from a
// counter and go on to the next phase, whose weights they load while they wait. A group only ever
// waits for items that running groups hold, so the launch cannot hang however few of its groups
// run at once, and the last one leaves every counter at zero for the next launch or replay.
//
// The scheme is that of gufo's HcMixQ8FusedKernel (MIT License, Copyright (c) 2026 gufo
// contributors, hc_mix_fused.hip.hpp at 7906f0e). The arithmetic is ours: BF16 residuals and
// half-precision activations instead of eight-bit ones. A row has the same bits at every width.
#include <hip/hip_runtime.h>

#include <stdint.h>

namespace {

using half_t = _Float16;
constexpr int kThreads = 256, kWaves = 8, kLanes = 32;
constexpr int kStreams = 4;
constexpr int kMostRows = 8, kMostHidden = 2560, kMostRank = 320;
constexpr int kBlockBytes = 34;  // Of 32 weights.

struct State {
  unsigned taken[3];   // Items taken: streams to write, tiles down, units up.
  unsigned done[2];    // Streams and tiles finished.
  unsigned units;      // Units finished.
  unsigned exited;     // Groups finished.
  unsigned unused;
  float low[kMostRows * kMostRank];
  float dots[kMostRows * kStreams * kMostHidden / kLanes];
  half_t x[kMostRows * kStreams * kMostHidden];
};

struct Mixer {
  const uint16_t* source;   // The residual before the write, or the residual itself.
  const void* block;        // What the write adds, or null.
  const float* logits;      // Its scale for each stream.
  uint16_t* residual;       // The residual after the write.
  const float* norm;
  const uint8_t* down;      // Q8_0 [rank][4 hidden]
  const uint8_t* up;        // Q8_0 [4 hidden][rank]
  const float* inject;      // FP32 [4][4 hidden], or null: then the logits are zero.
  float* normalized;
  float* mixed;
  half_t* mixed_half;       // The same rows once more, or null.
  float* inject_out;
  State* state;
  float eps;
};

__device__ __forceinline__ float FromBf16(uint16_t v) {
  return __builtin_bit_cast(float, static_cast<uint32_t>(v) << 16);
}

__device__ __forceinline__ uint16_t ToBf16(float v) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, v);
  return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float Sigmoid(float v) { return 1.0f / (1.0f + __expf(-v)); }

// The value of lane (own ^ kOffset). A register move, where __shfl_xor goes through LDS.
template <int kOffset>
__device__ __forceinline__ float Crossed(float v) {
  const uint32_t bits = __builtin_bit_cast(uint32_t, v);
  if constexpr (kOffset == 16) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
        bits, bits, 0x76543210u, 0xFEDCBA98u, false, false));
  } else {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        static_cast<int>(bits), 0x160 | kOffset, 0xF, 0xF, true));
  }
}

__device__ __forceinline__ float WaveSum(float v) {
  v += Crossed<16>(v);
  v += Crossed<8>(v);
  v += Crossed<4>(v);
  v += Crossed<2>(v);
  return v + Crossed<1>(v);
}

template <int kOffset, int N>
__device__ __forceinline__ void Halve(float* s, int lane) {
  const bool upper = lane & kOffset;
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
    s[i] = (upper ? s[N / 2 + i] : s[i]) + Crossed<kOffset>(upper ? s[i] : s[N / 2 + i]);
}

// Eight sums over the wave at once: lane 4 i has number i.
__device__ __forceinline__ float EightSums(float (&s)[8], int lane) {
  Halve<16, 8>(s, lane);
  Halve<8, 4>(s, lane);
  Halve<4, 2>(s, lane);
  s[0] += Crossed<2>(s[0]);
  return s[0] + Crossed<1>(s[0]);
}

// The group's next item of a phase.
__device__ __forceinline__ unsigned Take(unsigned* counter, unsigned* item) {
  __syncthreads();
  if (threadIdx.x == 0) *item = atomicAdd(counter, 1u);
  __syncthreads();
  return *item;
}

// Publishes what the group wrote, then counts its item. True for the last of ``all``.
__device__ __forceinline__ void Finish(unsigned* counter) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0)
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void Await(unsigned* counter, unsigned all) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < all)
      __builtin_amdgcn_s_sleep(1);
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

__device__ __forceinline__ void Clear(unsigned* counter) {
  __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Eight weights of a lane, and their scale.
struct Codes {
  uint64_t q;
  uint16_t d;
  __device__ __forceinline__ void Load(const uint8_t* block, int part) {
    __builtin_memcpy(&q, block + 2 + part * 8, 8);
    __builtin_memcpy(&d, block, 2);
  }
  __device__ __forceinline__ float Scale() const {
    return static_cast<float>(__builtin_bit_cast(half_t, d));
  }
  __device__ __forceinline__ float operator[](int i) const {
    const uint32_t word = i < 4 ? static_cast<uint32_t>(q) : static_cast<uint32_t>(q >> 32);
    return static_cast<float>(static_cast<int8_t>(word >> (8 * (i & 3))));
  }
};

// Two weights of a lane and their scale, from the 64 of a row that are left after eight for each lane.
struct Rest {
  uint16_t q, d;
  __device__ __forceinline__ void Load(const uint8_t* blocks, int lane) {
    const uint8_t* block = blocks + lane / 16 * kBlockBytes;
    __builtin_memcpy(&q, block + 2 + lane % 16 * 2, 2);
    __builtin_memcpy(&d, block, 2);
  }
  __device__ __forceinline__ float Scale() const {
    return static_cast<float>(__builtin_bit_cast(half_t, d));
  }
  __device__ __forceinline__ float operator[](int i) const {
    return static_cast<float>(static_cast<int8_t>(q >> (8 * i)));
  }
};

template <int T, int H, int R, class Block>
__launch_bounds__(kThreads, 1) __global__ void mixer_kernel(Mixer m) {
  using half4 = half_t __attribute__((ext_vector_type(4)));
  constexpr int D = kStreams * H, kColumns = H / kThreads;
  constexpr unsigned kItems = T * kStreams, kTiles = R / kWaves, kUnits = H / kLanes;
  static_assert(H % kThreads == 0 && D % (4 * 256) == 0 && (R == 256 || R == 320));
  State* st = m.state;
  __shared__ unsigned item;
  __shared__ float part_s[kWaves];
  __shared__ float low_s[T * R];
  __shared__ float gate_s[T][kStreams][kLanes];
  const int tid = threadIdx.x, lane = tid % kLanes, wave = tid / kLanes;

  // The write and the norm of one stream of one row.
  for (unsigned u; (u = Take(&st->taken[0], &item)) < kItems;) {
    const int t = u / kStreams, s = u % kStreams;
    const uint16_t* from = m.source + static_cast<int64_t>(u) * H;
    const Block* add = static_cast<const Block*>(m.block) + static_cast<int64_t>(t) * H;
    // As in gr_write_bf16_f32_kernel, so that a write has the same bits here and in a launch of its own.
    const float scatter = m.block ? 2.0f / (1.0f + expf(-m.logits[u] * 0.25f)) : 0.0f;
    float v[kColumns], sum = 0.0f;
#pragma unroll
    for (int c = 0; c < kColumns; ++c) v[c] = FromBf16(from[tid + c * kThreads]);
    if (m.block) {
      float b[kColumns];
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        if constexpr (sizeof(Block) == 2) b[c] = FromBf16(add[tid + c * kThreads]);
        else b[c] = add[tid + c * kThreads];
      }
#pragma unroll
      for (int c = 0; c < kColumns; ++c) {
        const uint16_t bits = ToBf16(v[c] + scatter * b[c]);
        m.residual[static_cast<int64_t>(u) * H + tid + c * kThreads] = bits;
        v[c] = FromBf16(bits);
      }
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) sum = fmaf(v[c], v[c], sum);
    sum = WaveSum(sum);
    if (lane == 0) part_s[wave] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) total += part_s[w];
    const float inverse = rsqrtf(total / static_cast<float>(H) + m.eps);
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
      const int k = tid + c * kThreads;
      const float n = v[c] * inverse * m.norm[s * H + k];
      m.normalized[static_cast<int64_t>(u) * H + k] = n;
      st->x[u * H + k] = static_cast<half_t>(n);
    }
    Finish(&st->done[0]);
  }

  // Eight outputs of the projection down, one per wave.
  for (unsigned tile; (tile = Take(&st->taken[1], &item)) < kTiles;) {
    constexpr int kSteps = D / 256, kAhead = T <= 4 ? 8 : 4;
    const int row = tile * kWaves + wave, part = lane % 4;
    const uint8_t* weights = m.down + static_cast<int64_t>(row) * (D / 32 * kBlockBytes) + lane / 4 * kBlockBytes;
    Codes next[kAhead];
#pragma unroll
    for (int j = 0; j < kAhead; ++j) next[j].Load(weights + j * 8 * kBlockBytes, part);
    Await(&st->done[0], kItems);
    float sum[T] = {};
    for (int step = 0; step < kSteps; step += kAhead) {
#pragma unroll
      for (int pair = 0; pair < kAhead; pair += 2) {
        half4 x[2][T][2];
        Codes w[2] = {next[pair], next[pair + 1]};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
          for (int t = 0; t < T; ++t) {
            const half4* p = reinterpret_cast<const half4*>(
                st->x + t * D + (step + pair + j) * 256 + lane * 8);
            x[j][t][0] = p[0];
            x[j][t][1] = p[1];
          }
        }
        if (step + kAhead < kSteps) {
#pragma unroll
          for (int j = 0; j < 2; ++j)
            next[pair + j].Load(weights + (step + kAhead + pair + j) * 8 * kBlockBytes, part);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float q[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) q[i] = w[j][i];
          const float scale = w[j].Scale();
#pragma unroll
          for (int t = 0; t < T; ++t) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(static_cast<float>(x[j][t][i / 4][i % 4]), q[i], acc);
            sum[t] = fmaf(scale, acc, sum[t]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
      const float v = WaveSum(sum[t]) * 0.25f;
      if (lane == 0) st->low[t * R + row] = v * Sigmoid(v);
    }
    Finish(&st->done[1]);
  }

  // Thirty-two columns of all four streams: up, the gated mean, and a part of the inject logits.
  bool staged = false;
  for (unsigned unit; (unit = Take(&st->taken[2], &item)) < kUnits;) {
    constexpr int kRows = 16, kRowBytes = R / 32 * kBlockBytes;
    constexpr bool kMore = R > 256;
    const int s = wave / 2, first = wave % 2 * kRows, part = lane % 4;
    const uint8_t* weights = m.up + (static_cast<int64_t>(s) * H + unit * kLanes + first) * kRowBytes;
    Codes w[kRows];
    Rest rest[kMore ? kRows : 1];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      w[r].Load(weights + r * kRowBytes + lane / 4 * kBlockBytes, part);
      if constexpr (kMore) rest[r].Load(weights + r * kRowBytes + 8 * kBlockBytes, lane);
    }
    Await(&st->done[0], kItems);
    const int column = unit * kLanes + lane;
    float v[kStreams], iw[kStreams][kStreams];
    if (wave < T) {
#pragma unroll
      for (int q = 0; q < kStreams; ++q) v[q] = m.normalized[(wave * kStreams + q) * H + column];
      if (m.inject) {
#pragma unroll
        for (int o = 0; o < kStreams; ++o) {
#pragma unroll
          for (int q = 0; q < kStreams; ++q) iw[o][q] = m.inject[o * D + q * H + column];
        }
      }
    }
    if (!staged) {
      Await(&st->done[1], kTiles);
      for (int k = tid; k < T * R; k += kThreads) low_s[k] = st->low[k];
      __syncthreads();
      staged = true;
    }
    // Four rows at a time: the inputs and sums of eight would take more registers than are free
    // when all groups run at once.
#pragma unroll
    for (int from = 0; from < T; from += 4) {
      constexpr int kMost = T < 4 ? T : 4;
      const int n = T - from < kMost ? T - from : kMost;
      if (from) {
        // Decode the weights again. Kept as numbers they would take 128 registers.
#pragma unroll
        for (int r = 0; r < kRows; ++r) asm volatile("" : "+v"(w[r].q));
      }
      float x[kMost][8], x2[kMore ? kMost : 1][2];
#pragma unroll
      for (int t = 0; t < n; ++t) {
        const float4* p = reinterpret_cast<const float4*>(low_s + (from + t) * R + lane * 8);
        const float4 a = p[0], b = p[1];
        x[t][0] = a.x, x[t][1] = a.y, x[t][2] = a.z, x[t][3] = a.w;
        x[t][4] = b.x, x[t][5] = b.y, x[t][6] = b.z, x[t][7] = b.w;
        if constexpr (kMore) {
          x2[t][0] = low_s[(from + t) * R + 256 + lane * 2];
          x2[t][1] = low_s[(from + t) * R + 257 + lane * 2];
        }
      }
#pragma unroll
      for (int g = 0; g < kRows; g += 8) {
        float sum[kMost][8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          float q[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) q[i] = w[g + r][i];
          const float scale = w[g + r].Scale();
#pragma unroll
          for (int t = 0; t < n; ++t) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(x[t][i], q[i], acc);
            sum[t][r] = scale * acc;
            if constexpr (kMore)
              sum[t][r] = fmaf(rest[g + r].Scale(), fmaf(x2[t][0], rest[g + r][0], x2[t][1] * rest[g + r][1]), sum[t][r]);
          }
        }
#pragma unroll
        for (int t = 0; t < n; ++t) {
          const float value = EightSums(sum[t], lane);
          if (lane % 4 == 0) gate_s[from + t][s][first + g + lane / 4] = value;
        }
      }
    }
    __syncthreads();
    if (wave < T) {
      float mean = 0.0f;
#pragma unroll
      for (int q = 0; q < kStreams; ++q) mean = fmaf(v[q], Sigmoid(gate_s[wave][q][lane]), mean);
      mean *= 0.25f;
      m.mixed[wave * H + column] = mean;
      if (m.mixed_half) m.mixed_half[wave * H + column] = static_cast<half_t>(mean);
      if (m.inject) {
#pragma unroll
        for (int o = 0; o < kStreams; ++o) {
          float dot = 0.0f;
#pragma unroll
          for (int q = 0; q < kStreams; ++q) dot = fmaf(iw[o][q], v[q], dot);
          dot = WaveSum(dot);
          if (lane == 0) st->dots[(wave * kStreams + o) * kUnits + unit] = dot;
        }
      }
    }
    if (!m.inject) {
      if (unit == 0 && m.inject_out && tid < static_cast<int>(kItems)) m.inject_out[tid] = 0.0f;
      continue;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
      item = __hip_atomic_fetch_add(&st->units, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (item == kUnits - 1) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (tid < static_cast<int>(kItems)) {
        float total = 0.0f;
#pragma unroll 8
        for (unsigned p = 0; p < kUnits; ++p) total += st->dots[tid * kUnits + p];
        m.inject_out[tid] = total;
      }
    }
  }

  __syncthreads();
  if (tid == 0 && __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                                         __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    for (unsigned& counter : st->taken) Clear(&counter);
    for (unsigned& counter : st->done) Clear(&counter);
    Clear(&st->units);
    Clear(&st->exited);
  }
}

template <int H, int R, class Block>
int launch(const Mixer& m, int rows, hipStream_t stream) {
#define ROWS(T)                                                                            \
  case T:                                                                                  \
    mixer_kernel<T, H, R, Block><<<R / kWaves + H / kLanes, kThreads, 0, stream>>>(m);     \
    break;
  switch (rows) {
    ROWS(1) ROWS(2) ROWS(3) ROWS(4) ROWS(5) ROWS(6) ROWS(7) ROWS(8)
    default: return hipErrorInvalidValue;
  }
#undef ROWS
  return hipGetLastError();
}

}  // namespace

extern "C" int64_t hipengine_qwen4_exp_mixer_state_bytes() { return sizeof(State); }

extern "C" int hipengine_qwen4_exp_mixer(
    const void* source, const void* block, const void* logits, void* residual, const void* norm,
    const void* down, const void* up, const void* inject, void* normalized, void* mixed,
    void* mixed_half, void* inject_out, void* state, float eps, int rows, int hidden, int rank,
    int block_bf16, hipStream_t stream) {
  if (!source || !norm || !down || !up || !normalized || !mixed || !state ||
      (block && (!logits || !residual)) || (inject && !inject_out))
    return hipErrorInvalidValue;
  const Mixer m{static_cast<const uint16_t*>(source), block, static_cast<const float*>(logits),
                static_cast<uint16_t*>(residual), static_cast<const float*>(norm),
                static_cast<const uint8_t*>(down), static_cast<const uint8_t*>(up),
                static_cast<const float*>(inject), static_cast<float*>(normalized),
                static_cast<float*>(mixed), static_cast<half_t*>(mixed_half),
                static_cast<float*>(inject_out), static_cast<State*>(state), eps};
  if (hidden == 2048 && rank == 256)
    return block_bf16 ? launch<2048, 256, uint16_t>(m, rows, stream)
                      : launch<2048, 256, float>(m, rows, stream);
  if (hidden == 2560 && rank == 320)
    return block_bf16 ? launch<2560, 320, uint16_t>(m, rows, stream)
                      : launch<2560, 320, float>(m, rows, stream);
  return hipErrorInvalidValue;
}
