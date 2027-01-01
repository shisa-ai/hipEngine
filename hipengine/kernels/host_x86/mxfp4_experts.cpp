// MXFP4 expert pairs on an x86 host with AVX2, for experts that are not in VRAM.
//
// The sums run in the order of the small-row GPU kernels (mxfp4_lane_row_dot_packed
// in hip_gfx1151/nemochonk.hip): four chains of FP32 FMAs for each output row, BF16
// rounding after each matrix and the same activation table. So an expert gives
// the same bits on either processor, and the cache never changes an answer.
//
// Design follows Tephra and Pyroclast (both MIT): experts that are missing run
// on the CPU beside those in VRAM, and the columns of the second matrix that
// belong to zeros are never read. The code is hipEngine's own.
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#define INLINE __attribute__((always_inline)) inline

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kStrip = 32;      // columns that share a scale
constexpr int kPart = 128;      // rows of the second matrix in one piece
constexpr int kMaxTokens = 8;
constexpr int kColumnBytes = kPart / 2;

// First matrix:  [strip][row][16 bytes], low nibble first.
// Second matrix: [strip][part][column][64 bytes]. Row 64 m + 8 j + i of a part
// is nibble j of 32-bit word i of half m, so one shift decodes eight rows.
struct Geometry {
  int latent, hidden;
  int64_t up_bytes() const { return int64_t(latent) * hidden / 2; }
  int64_t scale_bytes() const { return int64_t(latent) * hidden / kStrip; }
};

// Eight 32-bit words of eight codes each: code j of every word as FP32 in v[j].
// A value fits into BF16, so two byte lookups give its halves for 32 codes at once.
struct Codes {
  __m256 v[8];
};

INLINE Codes decode(__m256i words) {
  const __m256i low = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(0, 0, -128, -64, 0, 64, -128, -64, 0, 0, -128, -64, 0, 64, -128, -64));
  const __m256i high = _mm256_broadcastsi128_si256(
      _mm_setr_epi8(0, 63, 63, 63, 64, 64, 64, 64, -128, -65, -65, -65, -64, -64, -64, -64));
  // Bytes 0 and 1 of the four words of a lane, then bytes 2 and 3.
  const __m256i order = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15));
  const __m256i nibble = _mm256_set1_epi8(15), upper = _mm256_set1_epi32(int(0xffff0000u));
  const __m256i bytes = _mm256_shuffle_epi8(words, order);
  Codes out;
#pragma GCC unroll 2
  for (int odd = 0; odd < 2; ++odd) {
    const __m256i code = _mm256_and_si256(odd ? _mm256_srli_epi16(bytes, 4) : bytes, nibble);
    const __m256i l = _mm256_shuffle_epi8(low, code), h = _mm256_shuffle_epi8(high, code);
    const __m256i a = _mm256_unpacklo_epi8(l, h), b = _mm256_unpackhi_epi8(l, h);
    out.v[odd] = _mm256_castsi256_ps(_mm256_slli_epi32(a, 16));
    out.v[odd + 2] = _mm256_castsi256_ps(_mm256_and_si256(a, upper));
    out.v[odd + 4] = _mm256_castsi256_ps(_mm256_slli_epi32(b, 16));
    out.v[odd + 6] = _mm256_castsi256_ps(_mm256_and_si256(b, upper));
  }
  return out;
}

INLINE __m256 scales8(const uint8_t* e) {
  // 2^(e - 127). Zero stands for the subnormal 2^-127.
  const __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(e)));
  const __m256i zero = _mm256_cmpeq_epi32(v, _mm256_setzero_si256());
  return _mm256_castsi256_ps(_mm256_or_si256(_mm256_slli_epi32(v, 23), _mm256_and_si256(zero, _mm256_set1_epi32(1 << 22))));
}

INLINE __m256i round_bf16(__m256 x) {
  const __m256i v = _mm256_castps_si256(x);
  const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(v, 16), _mm256_set1_epi32(1));
  return _mm256_srli_epi32(_mm256_add_epi32(v, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff))), 16);
}

INLINE float widen(uint16_t v) {
  const uint32_t bits = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// Column j of each of a strip's four chains, twice: lanes 0-3 and 4-7 hold two rows.
struct UpInput {
  alignas(32) float x[128][8][8];
};

void arrange(const uint16_t* x, int latent, UpInput& to) {
  for (int s = 0; s < latent / kStrip; ++s)
    for (int j = 0; j < 8; ++j)
      for (int c = 0; c < 4; ++c)
        to.x[s][j][c] = to.x[s][j][c + 4] = widen(x[s * kStrip + c * 8 + j]);
}

// Rows [begin, end) of the first matrix, a multiple of eight, for M tokens.
template <int M>
void up_rows(const uint8_t* w, const uint8_t* scale, const Geometry& g, const UpInput* const* in,
                  const uint16_t* activation, uint16_t* const* out, int begin, int end) {
  const int strips = g.latent / kStrip;
  constexpr int kBlock = 128, kAhead = 2;
  // RAM is the limit: ask for the codes and scales of a strip long before they are due.
  auto fetch = [&](int s, int row) {
    const char* codes = reinterpret_cast<const char*>(w + (int64_t(s) * g.hidden + row) * 16);
    for (int i = 0; i < kBlock; i += 64)
      _mm_prefetch(reinterpret_cast<const char*>(scale + int64_t(s) * g.hidden + row + i), _MM_HINT_T0);
    for (int i = 0; i < kBlock * 16; i += 64) _mm_prefetch(codes + i, _MM_HINT_T0);
  };
  for (int s = 0; s < std::min(kAhead, strips); ++s) fetch(s, begin);
  for (int base = begin; base < end; base += kBlock) {
    const int rows = std::min(kBlock, end - base);
    alignas(32) float chain[M][kBlock / 2][8];
    std::memset(chain, 0, sizeof(chain));
    for (int s = 0; s < strips; ++s) {
      const uint8_t* codes = w + (int64_t(s) * g.hidden + base) * 16;
      const uint8_t* e = scale + int64_t(s) * g.hidden + base;
      if (s + kAhead < strips) fetch(s + kAhead, base);
      else if (base + kBlock < end) fetch(s + kAhead - strips, base + kBlock);
      alignas(32) float unit[kBlock];
      for (int r = 0; r < rows; r += 8) _mm256_store_ps(unit + r, scales8(e + r));
      for (int r = 0; r < rows / 2; ++r) {  // two rows at a time
        const Codes pair = decode(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + r * 32)));
        const __m256 d = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_broadcast_ss(unit + r * 2)),
                                              _mm_broadcast_ss(unit + r * 2 + 1), 1);
#pragma GCC unroll 8
        for (int m = 0; m < M; ++m) {
          __m256 sum = _mm256_setzero_ps();
#pragma GCC unroll 8
          for (int j = 0; j < 8; ++j) sum = _mm256_fmadd_ps(pair.v[j], _mm256_load_ps(in[m]->x[s][j]), sum);
          _mm256_store_ps(chain[m][r], _mm256_fmadd_ps(d, sum, _mm256_load_ps(chain[m][r])));
        }
      }
    }
    for (int m = 0; m < M; ++m)
      for (int r = 0; r < rows; r += 4) {
        // (chain 0 + chain 1) + (chain 2 + chain 3), as the GPU's two shuffles add them
        const __m256 h = _mm256_hadd_ps(_mm256_load_ps(chain[m][r / 2]), _mm256_load_ps(chain[m][r / 2 + 1]));
        const __m256 t = _mm256_hadd_ps(h, h);  // rows 0, 2 | 1, 3
        alignas(32) uint32_t bits[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(bits), round_bf16(t));
        uint16_t* y = out[m] + base + r;
        y[0] = activation[bits[0]];
        y[1] = activation[bits[4]];
        y[2] = activation[bits[1]];
        y[3] = activation[bits[5]];
      }
  }
}

// One part of 128 rows of the second matrix for one token, times the routing weight.
void down_part(const uint8_t* w, const uint8_t* scale, const Geometry& g, const uint16_t* x,
                    const uint32_t* used, float weight, float* out, int part) {
  const int strips = g.hidden / kStrip, parts = g.latent / kPart;
  alignas(32) float chain[4][kPart / 8][8];
  std::memset(chain, 0, sizeof(chain));
  auto fetch = [&](int s) {
    const uint8_t* codes = w + (int64_t(s) * parts + part) * kStrip * kColumnBytes;
    for (uint32_t left = used[s]; left; left &= left - 1)
      _mm_prefetch(reinterpret_cast<const char*>(codes + __builtin_ctz(left) * kColumnBytes), _MM_HINT_T0);
    const char* e = reinterpret_cast<const char*>(scale + int64_t(s) * g.latent + part * kPart);
    _mm_prefetch(e, _MM_HINT_T0);
    _mm_prefetch(e + 64, _MM_HINT_T0);
  };
  constexpr int kAhead = 8;
  for (int s = 0; s < std::min(kAhead, strips); ++s) fetch(s);
  for (int s = 0; s < strips; ++s) {
    if (s + kAhead < strips) fetch(s + kAhead);
    if (!used[s]) continue;
    const uint8_t* codes = w + (int64_t(s) * parts + part) * kStrip * kColumnBytes;
    const uint8_t* e = scale + int64_t(s) * g.latent + part * kPart;
    for (int c = 0; c < 4; ++c) {
      const uint32_t mine = used[s] >> (c * 8) & 255;
      if (!mine) continue;  // adds exactly zero
      for (int m = 0; m < 2; ++m) {
        __m256 sum[8];
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) sum[j] = _mm256_setzero_ps();
        for (uint32_t left = mine; left; left &= left - 1) {
          const int col = c * 8 + __builtin_ctz(left);
          const __m256 v = _mm256_set1_ps(widen(x[s * kStrip + col]));
          const Codes column = decode(
              _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes + col * kColumnBytes + m * 32)));
#pragma GCC unroll 8
          for (int j = 0; j < 8; ++j) sum[j] = _mm256_fmadd_ps(column.v[j], v, sum[j]);
        }
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
          float* to = chain[c][m * 8 + j];
          _mm256_store_ps(to, _mm256_fmadd_ps(scales8(e + m * 64 + j * 8), sum[j], _mm256_load_ps(to)));
        }
      }
    }
  }
  const __m256 p = _mm256_set1_ps(weight);
  for (int i = 0; i < kPart / 8; ++i) {
    const __m256 t = _mm256_add_ps(_mm256_add_ps(_mm256_load_ps(chain[0][i]), _mm256_load_ps(chain[1][i])),
                                   _mm256_add_ps(_mm256_load_ps(chain[2][i]), _mm256_load_ps(chain[3][i])));
    const __m256 r = _mm256_castsi256_ps(_mm256_slli_epi32(round_bf16(t), 16));
    _mm256_storeu_ps(out + part * kPart + i * 8, _mm256_mul_ps(p, r));
  }
}

void find_used(const uint16_t* x, int n, uint32_t* used) {
  const __m256i magnitude = _mm256_set1_epi16(0x7fff), zero = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 32) {
    auto half = [&](int at) {
      const __m256i v = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + at)), magnitude);
      return _mm256_cmpeq_epi16(v, zero);
    };
    const __m256i bytes = _mm256_permute4x64_epi64(_mm256_packs_epi16(half(i), half(i + 16)), 0xd8);
    used[i / 32] = ~uint32_t(_mm256_movemask_epi8(bytes));
  }
}

// One strip of the second matrix, 32 columns, from [row][16 bytes] to the column layout.
void pack_strip(uint8_t* strip, int latent, uint8_t* scratch) {
  std::memcpy(scratch, strip, size_t(latent) * kStrip / 2);
  const __m256i nibble = _mm256_set1_epi32(15);
  for (int half = 0; half < latent / 64; ++half) {
    const uint8_t* rows = scratch + half * 64 * 16;
    __m256i word[4][8];  // [columns / 8][i]: nibble j comes from row 8 j + i
    for (int i = 0; i < 8; ++i)
      for (int q = 0; q < 4; ++q) {
        __m256i all = _mm256_setzero_si256();
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
          int32_t codes;
          std::memcpy(&codes, rows + (j * 8 + i) * 16 + q * 4, 4);
          const __m256i columns = _mm256_and_si256(
              _mm256_srlv_epi32(_mm256_set1_epi32(codes), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), nibble);
          all = _mm256_or_si256(all, _mm256_slli_epi32(columns, 4 * j));
        }
        word[q][i] = all;
      }
    for (int q = 0; q < 4; ++q) {
      __m256i a[8], b[8];
      for (int k = 0; k < 4; ++k) {
        a[2 * k] = _mm256_unpacklo_epi32(word[q][2 * k], word[q][2 * k + 1]);
        a[2 * k + 1] = _mm256_unpackhi_epi32(word[q][2 * k], word[q][2 * k + 1]);
      }
      for (int k = 0; k < 8; k += 4) {
        b[k] = _mm256_unpacklo_epi64(a[k], a[k + 2]);
        b[k + 1] = _mm256_unpackhi_epi64(a[k], a[k + 2]);
        b[k + 2] = _mm256_unpacklo_epi64(a[k + 1], a[k + 3]);
        b[k + 3] = _mm256_unpackhi_epi64(a[k + 1], a[k + 3]);
      }
      for (int c = 0; c < 8; ++c) {
        const __m256i column = c < 4 ? _mm256_permute2x128_si256(b[c], b[c + 4], 0x20)
                                     : _mm256_permute2x128_si256(b[c - 4], b[c], 0x31);
        uint8_t* to = strip + int64_t(half / 2 * kStrip + q * 8 + c) * kColumnBytes + half % 2 * 32;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(to), column);
      }
    }
  }
}

// And back.
void unpack_strip(uint8_t* strip, int latent, uint8_t* scratch) {
  const int bytes = latent * kStrip / 2;
  std::memcpy(scratch, strip, bytes);
  std::memset(strip, 0, bytes);
  for (int row = 0; row < latent; ++row) {
    const int r = row % kPart, m = r / 64, j = r % 64 / 8, i = r % 8;
    for (int col = 0; col < kStrip; ++col) {
      const int from = (row / kPart * kStrip + col) * kPart + m * 64 + i * 8 + j;
      strip[row * 16 + col / 2] |= (scratch[from / 2] >> (from % 2 * 4) & 15) << (col % 2 * 4);
    }
  }
}

// What the GPU writes for a block: see nemo_split_routes in nemochonk.hip. It
// waits for the answer only if an expert is missing, so the number can be newer
// than the one a request names. That request then has nothing left to do.
struct Mail {
  std::atomic<uint32_t> ready;     // sequence number, written last
  std::atomic<uint32_t> answered;  // the same number once `sums` is complete
  uint32_t failed, unused[13];
  int32_t expert[kMaxTokens * 16];  // below zero: in VRAM, or no route
  float weight[kMaxTokens * 16];
  // then BF16 latent rows, then FP32 sums for each pair
};

struct Bank {
  const uint8_t *up, *up_scale, *down, *down_scale;
};

// Pairs of a prompt, grouped by expert: those of job i are start[i] up to start[i + 1].
struct Pairs {
  int jobs = 0;
  const int32_t *expert, *start, *token;
  const float* weight;
  const uint16_t* latent;  // one row per token
  float* sums;             // one row per pair
};

struct Request {
  Mail* mail;
  Bank bank;
  uint32_t sequence;
  int tokens;
  Pairs pairs;  // with jobs, everything is here already and only `answered` is used
};

// Threads that spin while a pass runs and sleep between requests.
class Engine {
 public:
  Engine(int latent, int hidden, int top_k, int threads, const uint16_t* activation)
      : g_{latent, hidden}, top_k_(top_k), threads_(threads), activation_(activation, activation + 65536) {
    hidden_.resize(size_t(kMaxTokens) * top_k * hidden);
    used_.resize(size_t(kMaxTokens) * top_k * hidden / kStrip);
    inputs_.resize(kMaxTokens);
    for (int t = 1; t < threads; ++t) pool_.emplace_back([this, t] { help(t); });
    pool_.emplace_back([this] { serve(); });
  }
  ~Engine() {
    stop_ = true;
    wake();
    for (auto& t : pool_) t.join();
  }
  void submit(const Request& r) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queue_.push_back(r);
      ++submitted_;
    }
    wake();
  }
  void stats(double* out) const {
    out[0] = experts_run_;
    out[1] = busy_us_;
    out[2] = requests_;
    out[3] = failures_;
  }
  void compute(const Bank& bank, const Pairs& pairs) {
    std::lock_guard<std::mutex> lock(direct_);
    run(bank, pairs);
  }
  // Compute without a mailbox, for tests.
  void compute(const Bank& bank, const int32_t* expert, const float* weight, const uint16_t* latent,
               float* sums, int tokens) {
    std::lock_guard<std::mutex> lock(direct_);
    run(bank, expert, weight, latent, sums, tokens);
  }

 private:
  struct Job {
    int expert, rows, pair[kMaxTokens];
  };
  void wake() {
    if (sleepers_.load() || stop_) {
      std::lock_guard<std::mutex> lock(mutex_);
      changed_.notify_all();
    }
  }
  // Spin for a while, then sleep until `done` may have changed.
  template <class F>
  void await(F&& done) {
    auto limit = Clock::now() + std::chrono::milliseconds(3);
    for (int i = 0;; ++i) {
      if (done()) return;
      _mm_pause();
      if (i % 256 == 255 && Clock::now() > limit) {
        std::unique_lock<std::mutex> lock(mutex_);
        ++sleepers_;
        changed_.wait(lock, [&] { return done(); });
        --sleepers_;
        return;
      }
    }
  }
  void serve() {
    for (uint64_t served = 0;; ++served) {
      await([&] { return stop_ || submitted_.load() > served; });
      if (stop_) return;
      Request r;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        r = queue_.front();
        queue_.erase(queue_.begin());
      }
      active_ = true;  // helpers keep spinning
      if (sleepers_.load()) wake();
      if (r.pairs.jobs) {
        const auto start = Clock::now();
        compute(r.bank, r.pairs);
        busy_us_ = busy_us_ + std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        requests_ = requests_ + 1;
        r.mail->answered.store(r.sequence, std::memory_order_release);
        active_ = submitted_.load() > served + 1;
        continue;
      }
      auto limit = Clock::now() + std::chrono::seconds(10);
      bool arrived = true;
      for (int i = 0; int32_t(r.mail->ready.load(std::memory_order_acquire) - r.sequence) < 0; ++i) {
        _mm_pause();
        if (stop_) return;
        if (i % 1024 == 1023 && Clock::now() > limit) {
          arrived = false;
          break;
        }
      }
      if (arrived && r.mail->ready.load(std::memory_order_acquire) != r.sequence) {
        // passed
      } else if (arrived) {
        auto* latent = reinterpret_cast<const uint16_t*>(r.mail + 1);
        auto* sums = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(r.mail + 1) + size_t(kMaxTokens) * g_.latent * 2);
        const auto start = Clock::now();
        std::lock_guard<std::mutex> lock(direct_);
        run(r.bank, r.mail->expert, r.mail->weight, latent, sums, r.tokens);
        busy_us_ = busy_us_ + std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        requests_ = requests_ + 1;
        r.mail->answered.store(r.sequence, std::memory_order_release);
      } else
        failures_ = failures_ + 1;
      active_ = submitted_.load() > served + 1;
    }
  }
  void help(int t) {
    uint64_t seen = 0;
    for (;;) {
      await([&] { return stop_ || phase_.load(std::memory_order_acquire) != seen || active_; });
      if (stop_) return;
      const uint64_t now = phase_.load(std::memory_order_acquire);
      if (now == seen) {
        _mm_pause();
        continue;
      }
      seen = now;
      work();
      finished_.fetch_add(1, std::memory_order_acq_rel);
    }
  }
  enum Step { kFirst, kSecond, kWhole };
  void parallel(int tasks, Step step) {
    step_ = step;
    tasks_ = tasks;
    next_.store(0, std::memory_order_relaxed);
    finished_.store(0, std::memory_order_relaxed);
    phase_.fetch_add(1, std::memory_order_acq_rel);
    if (sleepers_.load()) wake();
    work();
    while (finished_.load(std::memory_order_acquire) != threads_ - 1) _mm_pause();
  }
  void work() {
    for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < tasks_;)
      step_ == kFirst ? first_matrix(i) : step_ == kSecond ? second_matrix(i) : whole_expert(i);
  }
  static constexpr int kUpRows = 256;
  void up(int rows, const uint8_t* w, const uint8_t* e, const UpInput* const* in, uint16_t* const* out,
          int begin, int end) {
    switch (rows) {
      case 1: return up_rows<1>(w, e, g_, in, activation_.data(), out, begin, end);
      case 2: return up_rows<2>(w, e, g_, in, activation_.data(), out, begin, end);
      case 3: return up_rows<3>(w, e, g_, in, activation_.data(), out, begin, end);
      case 4: return up_rows<4>(w, e, g_, in, activation_.data(), out, begin, end);
      default: return up_rows<8>(w, e, g_, in, activation_.data(), out, begin, end);
    }
  }
  void first_matrix(int i) {
    const int pieces = g_.hidden / kUpRows;
    const Job& job = jobs_[i / pieces];
    const int begin = i % pieces * kUpRows;
    const uint8_t* w = bank_.up + job.expert * g_.up_bytes();
    const uint8_t* e = bank_.up_scale + job.expert * g_.scale_bytes();
    for (int at = 0; at < job.rows; at += 4) {
      const int rows = std::min(4, job.rows - at);
      const UpInput* in[4];
      uint16_t* out[4];
      for (int k = 0; k < rows; ++k) {
        in[k] = &inputs_[job.pair[at + k] / top_k_];
        out[k] = hidden_.data() + size_t(job.pair[at + k]) * g_.hidden;
      }
      up(rows, w, e, in, out, begin, begin + kUpRows);
      for (int k = 0; k < rows; ++k)
        find_used(out[k] + begin, kUpRows, used_.data() + (size_t(job.pair[at + k]) * g_.hidden + begin) / kStrip);
    }
  }
  void second_matrix(int i) {
    const int parts = g_.latent / kPart;
    const Job& job = jobs_[i / parts];
    const uint8_t* w = bank_.down + job.expert * g_.up_bytes();
    const uint8_t* e = bank_.down_scale + job.expert * g_.scale_bytes();
    for (int k = 0; k < job.rows; ++k) {
      const size_t pair = job.pair[k];
      down_part(w, e, g_, hidden_.data() + pair * g_.hidden, used_.data() + pair * g_.hidden / kStrip,
                weight_[pair], sums_ + pair * g_.latent, i % parts);
    }
  }
  // All of an expert's rows on one thread, for requests with many experts.
  void whole_expert(int i) {
    thread_local std::vector<UpInput> inputs(8);
    thread_local std::vector<uint16_t> hidden;
    thread_local std::vector<uint32_t> used;
    hidden.resize(size_t(8) * g_.hidden);
    used.resize(size_t(8) * g_.hidden / kStrip);
    const int64_t expert = pairs_.expert[i];
    const uint8_t *up_codes = bank_.up + expert * g_.up_bytes(), *up_scale = bank_.up_scale + expert * g_.scale_bytes();
    const uint8_t *down = bank_.down + expert * g_.up_bytes(), *down_scale = bank_.down_scale + expert * g_.scale_bytes();
    for (int at = pairs_.start[i], rows; at < pairs_.start[i + 1]; at += rows) {
      const int left = pairs_.start[i + 1] - at;
      rows = left >= 8 ? 8 : std::min(left, 4);
      const UpInput* in[8];
      uint16_t* out[8];
      for (int k = 0; k < rows; ++k) {
        arrange(pairs_.latent + int64_t(pairs_.token[at + k]) * g_.latent, g_.latent, inputs[k]);
        in[k] = &inputs[k];
        out[k] = hidden.data() + size_t(k) * g_.hidden;
      }
      up(rows, up_codes, up_scale, in, out, 0, g_.hidden);
      for (int k = 0; k < rows; ++k) {
        uint32_t* mine = used.data() + size_t(k) * g_.hidden / kStrip;
        find_used(out[k], g_.hidden, mine);
        for (int part = 0; part < g_.latent / kPart; ++part)
          down_part(down, down_scale, g_, out[k], mine, pairs_.weight[at + k], pairs_.sums + int64_t(at + k) * g_.latent, part);
      }
    }
  }
  void run(const Bank& bank, const Pairs& pairs) {
    bank_ = bank;
    pairs_ = pairs;
    parallel(pairs.jobs, kWhole);
    experts_run_ = experts_run_ + double(pairs.jobs);
  }
  void run(const Bank& bank, const int32_t* expert, const float* weight, const uint16_t* latent,
           float* sums, int tokens) {
    jobs_.clear();
    bool needed[kMaxTokens] = {};
    for (int p = 0; p < tokens * top_k_; ++p) {
      if (expert[p] < 0) continue;
      needed[p / top_k_] = true;
      auto job = std::find_if(jobs_.begin(), jobs_.end(), [&](const Job& j) { return j.expert == expert[p]; });
      if (job == jobs_.end()) job = jobs_.insert(job, Job{expert[p], 0, {}});
      job->pair[job->rows++] = p;
    }
    if (jobs_.empty()) return;
    for (int t = 0; t < tokens; ++t)
      if (needed[t]) arrange(latent + size_t(t) * g_.latent, g_.latent, inputs_[t]);
    bank_ = bank;
    weight_ = weight;
    sums_ = sums;
    parallel(int(jobs_.size()) * (g_.hidden / kUpRows), kFirst);
    parallel(int(jobs_.size()) * (g_.latent / kPart), kSecond);
    experts_run_ = experts_run_ + double(jobs_.size());
  }

  const Geometry g_;
  const int top_k_, threads_;
  const std::vector<uint16_t> activation_;
  std::vector<uint16_t> hidden_;
  std::vector<uint32_t> used_;
  std::vector<UpInput> inputs_;
  std::vector<Job> jobs_;
  Bank bank_{};
  const float* weight_ = nullptr;
  float* sums_ = nullptr;
  Step step_ = kFirst;
  Pairs pairs_;
  int tasks_ = 0;
  alignas(64) std::atomic<int> next_{0};
  alignas(64) std::atomic<int> finished_{0};
  alignas(64) std::atomic<uint64_t> phase_{0};
  alignas(64) std::atomic<bool> active_{false};
  std::atomic<bool> stop_{false};
  std::atomic<int> sleepers_{0};
  std::atomic<uint64_t> submitted_{0};
  std::atomic<double> experts_run_{0}, busy_us_{0}, requests_{0}, failures_{0};
  std::mutex mutex_, direct_;
  std::condition_variable changed_;
  std::vector<Request> queue_;
  std::vector<std::thread> pool_;
};

}  // namespace

extern "C" {

int64_t hipengine_host_experts_mail_bytes(int latent, int top_k) {
  return int64_t(sizeof(Mail)) + int64_t(kMaxTokens) * latent * 2 + int64_t(kMaxTokens) * top_k * latent * 4;
}

// Put the second matrices of `count` experts into the column layout, or back.
int hipengine_host_experts_flip(uint8_t* down, int64_t count, int latent, int hidden, int pack, int threads) {
  if (!down || count < 1 || latent % kPart || hidden % kStrip || threads < 1) return 1;
  const int64_t strips = count * (hidden / kStrip), bytes = int64_t(latent) * kStrip / 2;
  std::atomic<int64_t> next{0};
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      std::vector<uint8_t> scratch(bytes);
      for (int64_t s; (s = next.fetch_add(64)) < strips;)
        for (int64_t i = s; i < std::min(s + 64, strips); ++i) 
          pack ? pack_strip(down + i * bytes, latent, scratch.data()) : unpack_strip(down + i * bytes, latent, scratch.data());
    });
  for (auto& t : pool) t.join();
  return 0;
}

void* hipengine_host_experts_create(int latent, int hidden, int top_k, int threads, const uint16_t* activation) {
  if (latent < kPart || latent % kPart || latent > 4096 || hidden < 256 || hidden % 256 || top_k < 1 ||
      top_k > 16 || threads < 1 || !activation)
    return nullptr;
  return new Engine(latent, hidden, top_k, threads, activation);
}

void hipengine_host_experts_destroy(void* engine) { delete static_cast<Engine*>(engine); }

void hipengine_host_experts_submit(void* engine, void* mail, const uint8_t* up, const uint8_t* up_scale,
                                   const uint8_t* down, const uint8_t* down_scale, uint32_t sequence, int tokens) {
  static_cast<Engine*>(engine)->submit({static_cast<Mail*>(mail), {up, up_scale, down, down_scale}, sequence, tokens, {}});
}

void hipengine_host_experts_submit_pairs(void* engine, void* mail, const uint8_t* up, const uint8_t* up_scale,
                                         const uint8_t* down, const uint8_t* down_scale, const int32_t* expert,
                                         const int32_t* start, const int32_t* token, const float* weight,
                                         const uint16_t* latent, float* sums, uint32_t sequence, int jobs) {
  static_cast<Engine*>(engine)->submit({static_cast<Mail*>(mail), {up, up_scale, down, down_scale}, sequence, 0,
                                        {jobs, expert, start, token, weight, latent, sums}});
}

void hipengine_host_experts_compute(void* engine, const uint8_t* up, const uint8_t* up_scale, const uint8_t* down,
                                    const uint8_t* down_scale, const int32_t* expert, const float* weight,
                                    const uint16_t* latent, float* sums, int tokens) {
  static_cast<Engine*>(engine)->compute({up, up_scale, down, down_scale}, expert, weight, latent, sums, tokens);
}

void hipengine_host_experts_stats(void* engine, double* out) { static_cast<Engine*>(engine)->stats(out); }
}
