// Model-free gfx1151 stall stress: the kernels from the captured stall, with random weights.
//
//   K=hipengine/kernels/hip_gfx1100
//   F="-O3 -std=c++17 --offload-arch=gfx1151 --offload-device-only --no-gpu-bundle-output"
//   hipcc $F $K/quant/gguf_t16_selected_gemv.hip       -o gemv.hsaco
//   hipcc $F $K/fused/gguf_ops.hip                     -o ops.hsaco
//   hipcc $F $K/quant/gguf_k_t16_selected_prefill.hip  -o prefill.hsaco
//   hipcc -O2 scripts/repro_gfx1151_stall_kernels.cpp  -o stall_kernels
//   ./stall_kernels --seconds 60             # problem: launch-time prefetch as compiled
//   ./stall_kernels --seconds 60 --pref 0    # candidate fix: same code, INST_PREF_SIZE = 0
//
// Prints CLEAN (exit 0) or STALL (exit 1 once killed). A burst that takes longer than --limit is a
// stall; it normally takes milliseconds. On STALL the process stays alive for
// capture_gfx1151_stall.py. Options, each independent:
//   --pref N|asis   rewrite every kernel's INST_PREF_SIZE in memory before loading
//   --mode decode|prefill|mix   which captured kernel sequence to run
//   --groups N      cap workgroups per launch (0 = captured size); small caps launch faster
//   --copies N      load each code object N times and rotate, spreading code over more pages
//   --queues N      concurrent host threads, each with its own stream
//   --layers N      weight sets to rotate through (about 280 MiB each)
//   --burst N       layers per burst; -N draws 1..N at random (default 64)
//   --gap US        host pause between bursts, drawn from 0..US microseconds
//   --drain 1       wait for the GPU after every launch
//   --keepalive US  second queue launching one tiny workgroup every US microseconds
//   --limit S       seconds without completion that count as a stall (default 12)
//   --rescue 1      on a stall, make KFD unmap and remap this process's queues, then carry on;
//                   the rescued burst is replayed and its output compared bit for bit
//   --seed N
#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <dirent.h>
#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
#define CHECK(call) do { hipError_t e_ = (call); if (e_ != hipSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); _exit(2); } } while (0)

template <class T> T at(const std::vector<char>& b, size_t o) { T v; memcpy(&v, &b[o], sizeof v); return v; }

// Rewrite COMPUTE_PGM_RSRC3.INST_PREF_SIZE (bits 4-9) in each 64-byte kernel descriptor.
int set_prefetch(std::vector<char>& elf, int units) {
  const auto table = at<uint64_t>(elf, 40);
  const auto stride = at<uint16_t>(elf, 58), count = at<uint16_t>(elf, 60);
  auto section = [&](int i, size_t field) { return at<uint64_t>(elf, table + i * stride + field); };
  int changed = 0;
  for (int i = 0; i < count; ++i) {
    if (at<uint32_t>(elf, table + i * stride + 4) != 11) continue;  // SHT_DYNSYM
    const auto names = section(at<uint32_t>(elf, table + i * stride + 40), 24);
    for (size_t s = section(i, 24), end = s + section(i, 32); s < end; s += 24) {
      const std::string name(&elf[names + at<uint32_t>(elf, s)]);
      if (at<uint64_t>(elf, s + 16) != 64 || name.size() < 3 || name.substr(name.size() - 3) != ".kd") continue;
      const int home = at<uint16_t>(elf, s + 6);
      const size_t word = section(home, 24) + at<uint64_t>(elf, s + 8) - section(home, 16) + 44;
      const uint32_t value = (at<uint32_t>(elf, word) & ~(63u << 4)) | uint32_t(units) << 4;
      memcpy(&elf[word], &value, 4);
      ++changed;
    }
  }
  return changed;
}

struct Op { int module; const char* name; unsigned gx, gy, wg; int kind; long in, out; };
#define ANON "_ZN12_GLOBAL__N_1"
const Op kDecode[] = {  // one decode-layer tail, in captured order
  {0, ANON "34q5_k_t16_dense_rowtile_gemv_kernelItLi4ELi8ELNS_14Q5RowtileLoadsE0ELb0EEEvPKT_PKhPS2_ll", 640, 1, 128, 0, 6144, 5120},
  {1, "_Z39gguf_add_rmsnorm_bf16_f32_weight_kernelPKtS0_PKfPtS3_fl", 4, 1, 256, 1, 0, 5120},
  {0, ANON "44q4_k_t16_dense_dual_rowtile_silu_gemv_kernelItLi2EEEvPKT_PKhS5_PS1_ll", 2176, 2, 64, 2, 5120, 17408},
  {0, ANON "43q4_k_t16_dense_rowtile_residual_gemv_kernelItLi4EEEvPKT_PKhS3_PS1_ll", 640, 1, 32, 3, 17408, 5120},
  {1, "_Z35gguf_rmsnorm_bf16_f32_weight_kernelPKtPKfPtfl", 4, 1, 256, 4, 0, 5120},
  {0, ANON "39q4_k_t16_dense_rowtile16_w2_gemv_kernelItLi4EEEvPKT_PKhPS1_ll", 768, 1, 64, 0, 5120, 12288},
  {0, ANON "39q4_k_t16_dense_rowtile_col4_gemv_kernelItLi4EEEvPKT_PKhPS1_ll", 256, 1, 32, 0, 5120, 1024},
};
const Op kPrefill[] = {  // the first capture's head and the two launches after it
  {2, ANON "42gguf_q4_t16_dense_wmma_prefill_bf16_kernelILb0ELi3ELi1EDF16_EEvPKT2_PKhPtlll", 640, 2, 32, 5, 5120, 10240},
  {1, "_Z39gguf_add_rmsnorm_bf16_f32_weight_kernelPKtS0_PKfPtS3_fl", 4, 1, 256, 1, 0, 5120},
  {2, ANON "42gguf_q4_t16_dense_wmma_prefill_bf16_kernelILb0ELi3ELi1EDF16_EEvPKT2_PKhPtlll", 384, 2, 32, 5, 5120, 6144},
};

struct Options { double seconds = 60, limit = 12; int pref = -1, groups = 0, copies = 1, queues = 1, layers = 6, burst = 64, gap = 0, drain = 0, keepalive = 0, rescue = 0; long seed = 1; std::string mode = "mix"; };
std::atomic<uint64_t> launches{0}, bursts{0};
std::atomic<bool> done{false}, stalled{false};
std::atomic<int> rescues{0}, mismatches{0};
struct Progress { std::atomic<int64_t> since_us{0}; std::atomic<const char*> what{""}; };
Progress progress[17];  // one per submitting thread; the last is main's setup. since_us is 0 when nothing is pending

int64_t now_us() { return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count(); }

// Marks GPU work as pending for the watchdog while in scope.
struct Watched {
  Progress& slot;
  Watched(int index, const char* what) : slot(progress[index]) { slot.what = what; slot.since_us = now_us(); }
  ~Watched() { slot.since_us = 0; }
};

// Setting a queue's CU mask makes KFD unmap it (saving its waves) and map it again. The mask is
// all ones, so nothing else changes. Needs no privilege: a process may do this to its own queues.
int remap_queues() {
  const std::string root = "/sys/class/kfd/kfd/proc/" + std::to_string(getpid()) + "/queues";
  const int kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
  DIR* dir = opendir(root.c_str());
  int remapped = 0;
  while (dirent* entry = dir ? readdir(dir) : nullptr) {
    int type = -1;
    if (entry->d_name[0] == '.' || !(std::ifstream(root + "/" + entry->d_name + "/type") >> type) || type != 0) continue;  // 0 = compute
    uint32_t mask[2] = {~0u, ~0u};
    kfd_ioctl_set_cu_mask_args args{};
    args.queue_id = atoi(entry->d_name);
    args.num_cu_mask = 64;
    args.cu_mask_ptr = reinterpret_cast<uint64_t>(mask);
    if (ioctl(kfd, AMDKFD_IOC_SET_CU_MASK, &args) == 0) ++remapped;
    else perror("AMDKFD_IOC_SET_CU_MASK");
  }
  if (dir) closedir(dir);
  close(kfd);
  return remapped;
}

// Runs beside the submitting threads, so it also sees hangs inside blocking HIP calls.
void watch(double limit, bool rescue, Clock::time_point start) {
  while (!done) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    for (int q = 0; q < 17; ++q) {
      const int64_t since = progress[q].since_us;
      if (!since || now_us() - since < limit * 1e6) continue;
      const char* what = progress[q].what;
      const double onset = std::chrono::duration<double>(Clock::now() - start).count() - limit;
      if (!rescue) {
        stalled = true;
        printf("STALL pid %d queue %d after %.1f s, %lu bursts, %lu launches, in %s\n", getpid(), q, onset, bursts.load(), launches.load(), what);
        fflush(stdout);
        return;
      }
      // A remapped queue can stall again, so keep trying: each attempt gets 500 ms, 20 at most.
      int attempts = 0, remapped = 0;
      auto began = Clock::now();
      while (!done && progress[q].since_us == since && attempts < 20) {
        ++attempts;
        began = Clock::now();
        remapped = remap_queues();
        while (!done && progress[q].since_us == since && Clock::now() - began < std::chrono::milliseconds(500))
          std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
      const double took = std::chrono::duration<double, std::milli>(Clock::now() - began).count();
      if (progress[q].since_us == since) {
        stalled = true;
        printf("STALL pid %d queue %d after %.1f s: %d remaps of %d queues did NOT free it, in %s\n", getpid(), q, onset, attempts, remapped, what);
        fflush(stdout);
        return;
      }
      ++rescues;
      printf("rescued queue %d: stalled at %.1f s in %s, %d queues remapped, attempts %d, work finished %.1f ms later\n", q, onset, what, remapped, attempts, took);
      fflush(stdout);
    }
  }
}

void drive(const Options& opt, int queue, const std::vector<hipFunction_t>& decode, const std::vector<hipFunction_t>& prefill,
           char* weights, size_t set_bytes, Clock::time_point start) {
  CHECK(hipSetDevice(0));
  std::mt19937_64 rng(opt.seed * 1000 + queue);
  constexpr size_t kAct = 32u << 20, kUsed = 2u << 20;  // each launch touches at most 2 MiB of an activation buffer
  char* act; float* norm; hipStream_t stream;
  auto setup = std::make_unique<Watched>(queue, "thread setup");
  CHECK(hipMalloc(&act, 8 * kAct));
  std::vector<uint16_t> values(8 * kAct / 2);
  for (auto& v : values) v = 0x3c00 | (rng() & 0x81ff);  // small signed bf16 values
  CHECK(hipMemcpy(act, values.data(), 8 * kAct, hipMemcpyHostToDevice));
  char* saved = nullptr;
  std::vector<char> first(8 * kUsed), second(8 * kUsed);
  if (opt.rescue) {  // random inputs; each burst starts from a different window of them
    CHECK(hipMalloc(&saved, 8 * kAct));
    CHECK(hipMemcpy(saved, values.data(), 8 * kAct, hipMemcpyHostToDevice));
  }
  CHECK(hipMalloc(&norm, 1 << 20));
  CHECK(hipMemsetD32(norm, 0x3f800000, 1 << 18));
  CHECK(hipStreamCreate(&stream));
  setup.reset();
  auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
  while (!done && since(start) < opt.seconds) {
    const bool pre = opt.mode == "prefill" || (opt.mode == "mix" && rng() % 3 == 0);
    const Op* ops = pre ? kPrefill : kDecode;
    const int count = pre ? std::size(kPrefill) : std::size(kDecode);
    const auto& table = pre ? prefill : decode;
    const int length = opt.burst < 0 ? 1 + int(rng() % -opt.burst) : opt.burst;
    const auto draws = rng;  // replaying from here repeats the same launches
    auto submit = [&](bool replay) {
      if (opt.rescue)  // stale data from a lost launch would then show up as a difference
        for (int k = 0; k < 8; ++k) CHECK(hipMemcpyDtoDAsync(act + k * kAct, saved + rng() % 60000 * 4096, kUsed, stream));
#ifdef DROP_ONE  // self-test of the comparison: lose one launch of the replay
      const int drop = replay ? 7 : -1;
#else
      const int drop = -1;
      (void)replay;
#endif
      for (int layer = 0; layer < length; ++layer) {  // about one token (or one packed prefill) of launches
        char* w = weights + set_bytes * ((layer + rng()) % opt.layers);
        for (int i = 0; i < count; ++i) {
          const Op& op = ops[i];
          void *a = act + kAct * ((layer + i) % 8), *b = act + kAct * ((layer + i + 1) % 8), *c = act + kAct * ((layer + i + 2) % 8);
          void *t0 = w + (i * 37 % 4) * (size_t(1) << 20), *t1 = w + (96u << 20);
          void* n = norm;
          float eps = 1e-6f;
          long in = op.in, out = op.out, rows = 96;
          void* args[7] = {};  // unused slots stay null; HIP reads as many as the kernel declares
          switch (op.kind) {
            case 0: args[0] = &a; args[1] = &t0; args[2] = &b; args[3] = &in; args[4] = &out; break;
            case 1: args[0] = &a; args[1] = &b; args[2] = &n; args[3] = &c; args[4] = &b; args[5] = &eps; args[6] = &out; break;
            case 2: args[0] = &a; args[1] = &t0; args[2] = &t1; args[3] = &b; args[4] = &in; args[5] = &out; break;
            case 3: args[0] = &a; args[1] = &t0; args[2] = &b; args[3] = &c; args[4] = &in; args[5] = &out; break;
            case 4: args[0] = &a; args[1] = &n; args[2] = &b; args[3] = &eps; args[4] = &out; break;
            default: args[0] = &a; args[1] = &t0; args[2] = &b; args[3] = &rows; args[4] = &in; args[5] = &out; break;
          }
          unsigned gx = op.gx, gy = op.gy;
          if (opt.groups) { gx = std::min<unsigned>(gx, opt.groups); gy = 1; }
          const hipFunction_t kernel = table[(rng() % opt.copies) * count + i];
          if (layer * count + i != drop) CHECK(hipModuleLaunchKernel(kernel, gx, gy, 1, op.wg, 1, 1, 0, stream, args, nullptr));
          ++launches;
          if (opt.drain) CHECK(hipStreamSynchronize(stream));
        }
      }
      hipError_t state;
      while ((state = hipStreamQuery(stream)) == hipErrorNotReady) std::this_thread::sleep_for(std::chrono::microseconds(20));
      CHECK(state);
      int token;  // the server reads its sampled token back after every step
      CHECK(hipMemcpyWithStream(&token, act, sizeof token, hipMemcpyDeviceToHost, stream));
    };
    auto read_back = [&](std::vector<char>& out) {
      for (int k = 0; k < 8; ++k) CHECK(hipMemcpyWithStream(&out[k * kUsed], act + k * kAct, kUsed, hipMemcpyDeviceToHost, stream));
    };
    const int before = rescues;
    { Watched w(queue, "a burst"); submit(false); }
    if (stalled) return;
    ++bursts;
    if (opt.rescue) {
      std::this_thread::sleep_for(std::chrono::microseconds(200));  // let the watchdog count a rescue
      if (rescues != before) {
        { Watched w(queue, "the readback after a rescue"); read_back(first); }
        rng = draws;
        { Watched w(queue, "a replay"); submit(true); read_back(second); }
        size_t nan = 0;  // a check on data that has collapsed to NaN would prove nothing
        std::vector<bool> seen(65536);
        for (size_t v = 0; v < first.size(); v += 2) {
          const uint16_t bits = at<uint16_t>(first, v);
          nan += (bits & 0x7f80) == 0x7f80;
          seen[bits] = true;
        }
        const bool same = first == second;
        if (!same) ++mismatches;
        printf("  replay of the rescued burst: output %s (%zu MiB, %ld distinct values, %.2f%% inf/nan)\n", same ? "bit-identical" : "DIFFERS",
               first.size() >> 20, std::count(seen.begin(), seen.end(), true), 200.0 * nan / first.size());
        fflush(stdout);
      }
    }
    if (opt.gap) std::this_thread::sleep_for(std::chrono::microseconds(rng() % opt.gap));
  }
}

// Keep the shader array from idling between bursts, using the RMSNorm kernel on one workgroup.
void keep_alive(int period, hipFunction_t norm_kernel) {
  CHECK(hipSetDevice(0));
  hipStream_t stream;
  char* buffer;
  CHECK(hipStreamCreate(&stream));
  CHECK(hipMalloc(&buffer, 1 << 20));
  CHECK(hipMemset(buffer, 0, 1 << 20));
  void *in = buffer, *weight = buffer + (256 << 10), *out = buffer + (512 << 10);
  float eps = 1e-6f;
  long width = 5120;
  void* args[] = {&in, &weight, &out, &eps, &width};
  while (!done) {
    CHECK(hipModuleLaunchKernel(norm_kernel, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr));
    CHECK(hipStreamSynchronize(stream));
    std::this_thread::sleep_for(std::chrono::microseconds(period));
  }
}

int main(int argc, char** argv) {
  Options opt;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--seconds") opt.seconds = stod(v);
    else if (k == "--pref") opt.pref = v == "asis" ? -1 : stoi(v);
    else if (k == "--groups") opt.groups = stoi(v);
    else if (k == "--copies") opt.copies = stoi(v);
    else if (k == "--queues") opt.queues = stoi(v);
    else if (k == "--layers") opt.layers = stoi(v);
    else if (k == "--limit") opt.limit = stod(v);
    else if (k == "--rescue") opt.rescue = stoi(v);
    else if (k == "--drain") opt.drain = stoi(v);
    else if (k == "--keepalive") opt.keepalive = stoi(v);
    else if (k == "--burst") opt.burst = stoi(v);
    else if (k == "--gap") opt.gap = stoi(v);
    else if (k == "--seed") opt.seed = stol(v);
    else if (k == "--mode") opt.mode = v;
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  if (opt.layers < 1 || opt.copies < 1 || opt.queues < 1 || opt.queues > 16 || opt.burst == 0) {
    fprintf(stderr, "--layers, --copies and --queues (at most 16) must be at least 1, --burst nonzero\n");
    return 2;
  }
  const auto start = Clock::now();
  std::thread watchdog(watch, opt.limit, opt.rescue != 0, start);
  const char* dir = getenv("STALL_HSACO_DIR");
  std::vector<hipFunction_t> decode, prefill;
  std::vector<std::vector<char>> images;
  int patched = 0;
  for (const char* name : {"gemv.hsaco", "ops.hsaco", "prefill.hsaco"}) {
    std::ifstream file(std::string(dir ? dir : ".") + "/" + name, std::ios::binary);
    if (!file) { fprintf(stderr, "missing %s\n", name); _exit(2); }
    images.emplace_back(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    if (opt.pref >= 0) patched += set_prefetch(images.back(), opt.pref);
  }
  for (int copy = 0; copy < opt.copies; ++copy) {
    hipModule_t modules[3];
    for (int m = 0; m < 3; ++m) CHECK(hipModuleLoadData(&modules[m], images[m].data()));
    hipFunction_t f;
    for (const Op& op : kDecode) { CHECK(hipModuleGetFunction(&f, modules[op.module], op.name)); decode.push_back(f); }
    for (const Op& op : kPrefill) { CHECK(hipModuleGetFunction(&f, modules[op.module], op.name)); prefill.push_back(f); }
  }
  constexpr size_t kSet = size_t(280) << 20;
  std::vector<uint32_t> noise(kSet / 4);
  std::mt19937 rng(opt.seed);
  for (auto& x : noise) x = rng() & 0x3fff3fff;  // finite fp16 scales, busy bit patterns
  char* weights;
  CHECK(hipMalloc(&weights, kSet * opt.layers));
  for (int l = 0; l < opt.layers; ++l) {
    Watched w(16, "a weight upload");
    CHECK(hipMemcpy(weights + kSet * l, noise.data(), kSet, hipMemcpyHostToDevice));
  }
  printf("pref=%s (%d descriptors rewritten) mode=%s groups=%d copies=%d queues=%d layers=%d burst=%d gap=%d\n",
         opt.pref < 0 ? "asis" : std::to_string(opt.pref).c_str(), patched, opt.mode.c_str(), opt.groups, opt.copies, opt.queues, opt.layers, opt.burst, opt.gap);
  fflush(stdout);
  const auto began = Clock::now();
  std::vector<std::thread> threads;
  for (int q = 0; q < opt.queues; ++q)
    threads.emplace_back(drive, std::cref(opt), q, std::cref(decode), std::cref(prefill), weights, kSet, began);
  std::thread alive;
  if (opt.keepalive) alive = std::thread(keep_alive, opt.keepalive, decode[4]);
  for (auto& t : threads) t.join();
  done = true;
  if (alive.joinable()) alive.join();
  watchdog.join();
  if (stalled) pause();  // stay for the capture tools; the caller kills it
  if (opt.rescue) printf("%d rescues, %d replays differed\n", rescues.load(), mismatches.load());
  printf("CLEAN %.0f s, %lu bursts, %lu launches\n", std::chrono::duration<double>(Clock::now() - began).count(), bursts.load(), launches.load());
  return 0;
}
