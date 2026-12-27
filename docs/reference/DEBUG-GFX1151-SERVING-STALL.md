---
status: current
owns: Open gfx1151 short-prompt serving no-progress stall: reproduction, KFD/AQL evidence, and cross-machine handoff.
---
# Debugging the gfx1151 short-prompt serving stall

**Status:** open; reproduced on two machines, and without a model or server in about 2 s. An unprivileged KFD queue remap frees the stalled queue<br>
**Last updated:** 2026-12-27<br>
**Capture host:** Framework Desktop, Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`), kernel `7.3.8-1-cachyos`, MES `0x96`<br>
**Reproducer:** [`scripts/repro_gfx1151_serving_stall.py`](../../scripts/repro_gfx1151_serving_stall.py), commit `3ae7621d1`<br>
**Companion 128K record:** [`DEBUG-GFX1151-STALL.md`](DEBUG-GFX1151-STALL.md)<br>
**Upstream issues:** [ROCm/TheRock#10959](https://github.com/ROCm/TheRock/issues/10959) (this stall, with the single-file reproducer); [ROCm/TheRock#9243](https://github.com/ROCm/TheRock/issues/9243) (gfx1151 umbrella); [ROCm/TheRock#9306](https://github.com/ROCm/TheRock/issues/9306) (closest frozen-HQD report)<br>
**Compact artifact:** [`benchmarks/results/2026-12-24-gfx1151-serving-stall-seed12.json`](../../benchmarks/results/2026-12-24-gfx1151-serving-stall-seed12.json)

This document is the handoff for the short-prompt serving stall seen on
gfx1151. It records the reproduction, the exact capture, what the KFD hardware
queue and AQL ring actually contained, what is still unknown, and what another
machine should run to confirm or reject the same behavior. The older 128K
prefill record is in [`DEBUG-GFX1151-STALL.md`](DEBUG-GFX1151-STALL.md); this
document does not replace it.

> **Evidence boundary (first capture, Framework):** the capture proves that a real, active 1 MiB AQL
> queue held an unretired kernel dispatch with no reported hardware error for
> more than two minutes. It does **not** yet distinguish a stuck shader/wave
> from a CP/MES queue-service stall, does not prove the named kernel is faulty,
> and does not identify the cause of the later drain.

## Executive summary

On 2026-12-24, the short-prompt reproducer was run against a fresh server on
gfx1151. Seed 11 completed cleanly (940 requests, 270 s). Seed 12 stalled after
250 requests (71 s).

At the stall:

- the engine thread was blocked in `device_synchronize` during a packed
  prefill;
- `rocm-smi` reported **100% GPU use, 2.9 GHz, 47.012 W**;
- KFD reported zero faults, page-ins, page-outs, and evictions; `rls` said
  `No active runlist`;
- two KFD `hqds` snapshots more than two minutes apart were **byte-identical**;
- the active non-empty queue was **CP Pipe 1 Queue 2**, a 1 MiB AQL queue:
  - `ACTIVE=1`, `PQ_EMPTY=0`, `CP_HQD_ERROR=0`, `DEQUEUE_REQUEST=0`;
  - `rptr=0xd1a0`, `wptr=0x1b91410` (dwords);
  - **1063 unread AQL packets** modulo the 1 MiB ring;
- a live read of the AQL ring found all slots before the head `INVALID` except
  one still-valid packet immediately before the hardware read pointer. That
  packet is a kernel dispatch for
  `gguf_q4_t16_dense_wmma_prefill_bf16_kernel<false, 3, 1, __fp16>`
  (grid `20480x2`, workgroup `32x1`, 95 VGPR, 31 SGPR, wave32, no LDS or
  private storage);
- the hardware read pointer itself points at a
  `gguf_cast_bf16_to_f16_kernel` dispatch; 1063 valid packets (1060 kernel
  dispatches and 3 `BARRIER_AND` packets) follow;
- the exposed MES event log was byte-identical across the stall, matching the
  July 128K behavior;
- more than seven hours later the same process was idle, its server answered
  `/health`, and its queue had drained. No amdgpu reset or fault was logged.
  The recovery time and trigger are unknown.

The strongest new lead is the **named unretired head dispatch**. The next work
is to separate a shader/wave hang in that dispatch from a CP/MES queue-service
stall, and to test whether the queue-count and GFXOFF workarounds reported in
TheRock#9306 affect this gfx1151 stall.

## Model-free reproducer and recovery (24 December 2026, zbook)

This is the shortest path to the problem and the best mitigation so far. Every
number here was measured on zbook. Nothing here has been repeated on another
host yet.

**One file.** `scripts/repro_gfx1151_stall_standalone.cpp` needs only HIP, no
root, and no other file from this repository. Its matrix kernel compiles to the
same instructions as the captured
`gguf_q4_t16_dense_wmma_prefill_bf16_kernel<false, 3, 1, __fp16>`:

```bash
hipcc -O3 -std=c++17 -mcumode --offload-arch=gfx1151 scripts/repro_gfx1151_stall_standalone.cpp -o stall_repro
./stall_repro 60      # counts stalls and frees each one with a queue remap
./stall_repro 60 0    # stops at the first stall and stays alive for a capture
```

As built above it stalled 10 times in 1,166 bursts, about once every 8 s.

**The captured kernels.** `scripts/repro_gfx1151_stall_kernels.cpp` runs the real
code objects, has more options, and checks the output after each rescue. The
other results in this section come from it unless noted. The trigger is the same:
the Q4 dense WMMA prefill sequence with random weights, in bursts of 12 launches
separated by random 0-100 ms host pauses:

```bash
./stall_kernels --mode prefill --copies 32 --burst 4 --gap 100000 --limit 1             # stalls
./stall_kernels --mode prefill --copies 32 --burst 4 --gap 100000 --limit 1 --rescue 1  # stalls, and recovers
```

Pauses matter: millions of back-to-back launches, and runs with pauses up to
3 ms, did not stall except twice on a process's first burst. Eight busy CPU cores
lowered the rate but did not prevent it (16 / 852 against 33 / 761 bursts). One
weight set instead of six made no difference (21 / 517), nor did one copy of each
kernel instead of 32.

**Code position matters.** `-DSHIFT=n` puts n `s_nop` instructions at the start
of the single file's matrix kernel, which moves the rest by n x 4 bytes and
changes nothing else. Stalls / bursts, interleaved 12 s runs:

| Shift, modulo 32 bytes | Stalls / bursts |
| ---: | ---: |
| 0 (runs at 0, 32 and 64 bytes) | 31 / 2,372 |
| 4 | 0 / 1,416 |
| 8 | 3 / 567 |
| 12 | 1 / 590 |
| 16 | 1 / 581 |
| 20 | 1 / 585 |
| 24 | 2 / 571 |
| 28 | 0 / 607 |

Shifts of 0, 32 and 64 bytes all stalled often (10 / 1,166, 10 / 603 and
11 / 603), so the effect repeats every 32 bytes or less. The other seven
positions together gave 8 / 4,917. That points toward instruction fetch, but does
not prove it: turning instruction prefetch off did not help. Two consequences:

- A small code change can hide the stall. Do not call a kernel rewrite a fix
  without shifting it too.
- Alignment is not a mitigation. Most positions still stall, and other kernels
  have been found at the head of a stalled queue.

**Recovery.** `AMDKFD_IOC_SET_CU_MASK` with an all-ones mask makes KFD unmap
and remap a queue. A process may call it on its own queues without root. In a
soak of 30 fresh processes it freed 83 of 83 stalls on the first attempt, with no
GPU reset. After a rescue the tool replays the burst from the same random inputs
and compares 16 MiB of output; no replay has differed. With one launch
deliberately dropped from the replay, the check reported a difference 3 times out
of 3.

**One remap is not always enough, so repeat it.** Forcing a remap whenever a burst
had run for 4 ms, which is mostly healthy work, left the queue stopped twice in
about 900 remaps. The first time the tool tried only once and the queue stayed
stopped. After the tool was changed to retry, a second remap freed the other one,
and all 567 replays in that run matched. One earlier 20 s run also hung with no
output and was killed. A single failed remap would explain it, but its log was not
kept.

**What else does and does not free a stalled queue:**

| Action on a stalled queue | Effect |
| --- | --- |
| Waiting (up to 3 minutes) | none |
| Reading `GRBM_STATUS`, dumping HQDs | none |
| Reading KFD `cu_occupancy`; running another GPU process | none (one stall) |
| Reading waves through debugfs (`SQ_IND_INDEX`) | queue advances in 7 of 7: it drained in 4, and in 3 it stopped again and a VMID 0 page fault was logged |
| KFD queue remap | drains; 83 of 83 on the first attempt in the soak |

So the queue, its waves and its data are intact, and the rest of the GPU keeps
working. That fits a lost wake-up in or near the shader sequencer. This is an
inference: no capture shows which event is lost. It also explains the creeping
capture below, whose progress came from our own wave reads.

**In hipEngine.** `hipengine/core/gpu_stall.py` does this automatically. Every
`HipRuntime` call that waits for the GPU is guarded; when one has blocked for 2 s, a
background thread remaps the process's compute queues, and repeats every 2 s
until the call returns. It is always on when the host has a gfx1151 and does
nothing elsewhere. It steps aside, with a warning, if `HSA_CU_MASK` or
`ROC_GLOBAL_CU_MASK` is set, because the remap would overwrite that mask. A
false alarm on long healthy work costs a save and restore, and the repeat covers
the rare remap that leaves the queue stopped. On the real server a 600 s stock
workload (seed 400) finished all 1,585 requests with one rescue; two of three
complete stock rounds without the guard had stalled for good. The log shows each
event:

```text
GPU wait exceeded 2.0 s; remapped 3 compute queue(s) in case of a gfx1151 queue stall
GPU wait finished 287 ms after the queue remap
```

**Most of these warnings are slow steps, not stalls.** The guard cannot tell them
apart when the limit passes. The logs of campaign L (24 to 27 December, `zbook`) have
about 480 remaps in 24 runs, and every wait ended. They come from work that takes
longer than 2 s in one piece: the strict profile, a prompt of thousands of tokens that
is launched at once, or two processes on one GPU. How to read the log afterwards:

- **A slow step** lasts as long each time. One test had three waits of 26.2 s and two
  of 34.1 s, and each went on through several remaps.
- **A stall** ended after its first remap in 83 of 83 cases, and the same work is fast
  when it runs again.
- **A hang** does not end. The server then logs which calls and requests are stuck.

If no queue could be remapped, the log says `queue remap failed` with the reason,
and later `GPU wait finished after N s without a successful queue remap`.

The guarded calls were chosen by measurement, because the HIP header documents a
wait for only some of them. Each call was timed behind a 0.5 s kernel (HIP
7.17.26434):

| HIP call | Waits for the GPU |
| --- | --- |
| `hipDeviceSynchronize`, `hipStreamSynchronize`, `hipEventSynchronize` | yes |
| `hipFree`, `hipHostFree`, `hipHostUnregister` | yes, even for memory the work does not use |
| `hipStreamDestroy` | yes, while the stream has work |
| `hipMemcpy` | yes, for work on the default stream |
| `hipMemcpyAsync` | yes, for pageable host memory: any read back from the GPU, and uploads of 32 MiB but not 4 KiB |
| `hipMemset` | yes, for host memory and unaligned device ranges |
| Kernel and graph launches, `hipMemsetAsync` | returned behind the test kernel, but can block on submission |

With the guard's limit set to 0.1 s, every call marked yes triggered remaps, and the
interrupted kernel's output was correct after 5 remaps each. The guard costs
0.36 us per call on gfx1151 and 0.09 us elsewhere.
`tests/test_unit_gpu_stall.py` fails when a new HIP call is added to `HipRuntime`
without being classified.

HIP waits for the GPU once more in its own exit handler, when Python and the guard
have already stopped. Two test processes hung there on 25 December, with the same
stack in both cores: the handler waited for a signal that never came. A stalled queue
explains that, but nobody inspected the queues. `get_hip_runtime` now waits for the
GPU just before Python stops, under the guard, so that handler finds no work left.

**Blocked launches (27 December, zbook).** The guard now covers Python calls into
`build_hip` libraries on gfx1151 hosts, Loom module launches, graph launches and
`hipMemsetAsync`. It watches the host call, not the time the kernel spends on the GPU.
A native caller using a raw function address bypasses the Python hook.

After a clean reboot the standalone reproducer stalled 5 times in 433 bursts.
In a separate probe we submitted one counter increment behind a stalled burst,
then another 20,000 in one call. The first submission returned immediately. The
batch blocked in `hipLaunchKernel` (`sched_yield`), consistent with filling the
16,384-packet queue. Before the fix it needed a separate remap. With the guard it
returned 11 ms after the first remap, and the counter read 20,001. This does not
explain why two earlier tests blocked at startup: six paired reruns before the
fix did not repeat that hang.

**Settings tried as prevention.** Two interleaved 20 s runs each, counting
stalls freed by the rescue:

| Setting | Stalls / bursts |
| --- | ---: |
| Stock | 10 / 582 |
| All graphics clock gating off (`power_dpm_force_performance_level=profile_peak`, needs root) | 0 / 723 |
| Second queue launching one tiny workgroup every 1 ms | 4 / 669 |
| Instruction prefetch off | 16 / 531 |
| Waiting for the GPU after every launch | 14 / 536 |
| `GPU_MAX_HW_QUEUES=1` | 18 / 506 |
| GFXOFF disabled | 19 / 506 |

Clock gating off is the only clear effect (one-sided p = 0.0003). It is not a
guarantee: it stalled once in an earlier 10 s run. The rest are no better than
stock, or not clearly so. Pinning the clocks (`high`) also stalled.

**Capping the GPU clock at 2,000 MHz lowers the rate but does not prevent the
stall.** TheRock#10703 reports that this cap stops page faults on another
gfx1151 machine. With the single-file reproducer, interleaved, it gave 3 stalls
in 2,367 bursts against 20 in 3,836 uncapped (one-sided p = 0.0083). The
uncapped runs are 10 / 2,226 at stock settings and 10 / 1,610 in manual mode with
the stock 2,900 MHz limit, so manual mode is not the cause. Whether the two
reports share a cause is not known.

## ZBook replication and wave capture (24 December 2026)

Host: HP ZBook Ultra G1a, `gfx1151`, kernel `7.4.0-2-cachyos`, booted the same
day. MES `0x96`, MES KIQ `0x75`, MEC `0x24`, RLC `0x11530506` and the HIP build
match the Framework host. SMC firmware differs (`0x0a640700`), and so do the
`amdgpu` debug parameters, which are all at their defaults.

### What the GPU is stuck on

The stall captured on zbook held **eight live waves whose PCs did not change
over 5 s**. All eight belong to the dispatch in the slot just behind
`CP_HQD_PQ_RPTR`, which was
`q5_k_t16_dense_rowtile_gemv_kernel<uint16_t, 4, 8, 0, false>` in batched
decode. They form two four-wave workgroups on one WGP (`se0.sa0.wgp0`):

| Waves | PC | State |
| --- | --- | --- |
| 6 | `+0x12ec` | past `s_barrier`, `IN_BARRIER=1`, waiting for the fourth wave of their group |
| 1 | `+0x60` | at `s_waitcnt lgkmcnt(0)` with `LGKM_CNT=2`: two scalar loads have not returned |
| 1 | `+0x0` | has not run its first instruction |

So the slot behind the read pointer **is** the in-flight dispatch, and a hung
shader is what holds the queue. Both blocking waves are waiting on requests
served by the shader sequencer cache (SQC): scalar data for one, instructions
for the other. That the SQC or its path to memory loses the request is a
**hypothesis**, not a finding.

Two limits on this capture:

- The stall began within about a second of a debugfs wave read, so the read may
  have triggered it. Two later stalls had no reads before them (onset about
  181 s and 197 s into traffic), so reads are not required. The second of those
  is the capture described next.
- `EXEC`, `MODE` and `GPR_ALLOC` read zero for the two blocking waves. Busy
  healthy waves sometimes read that way too, so it does not mean the waves were
  uninitialised.

The head kernel differs from the Framework capture (Q4 dense WMMA prefill), so
no single kernel is the cause.

### A second capture that was still creeping

Stock round `default-s301` stalled after 530 requests with no debug reads
before it. This one was **not frozen**. Between two snapshots 5.1 s apart the
read pointer advanced by 4 packets, out of 528 pending, and the resident waves
changed. The waves were in `dense_gemv_bf16_f32w_bf16_out_kernel` and the
linear-attention convolution prefill. The GPU sat at 2.9 GHz and 53 W, and the
client had received nothing for 12 s.

So a stall is not always one lost wave. Either the queue advances only when
something disturbs it, such as our own register reads, or it runs orders of
magnitude too slowly. `scripts/nudge_gfx1151_stall.py` separates the two: it
follows the read pointer from process memory, without touching a register, and
then adds one kind of register read at a time. On later stalls it showed that
the wave reads were what moved the queue.

Killing this server logged `MES failed to respond to msg=REMOVE_QUEUE`, then
`msg=SUSPEND`, then `failed to wait on hqd deactivate`, and left the GPU 100%
busy with no client. MODE2 cleared it.

### Rounds so far on zbook

| Arm | Seed | Result | Requests | Traffic time |
| --- | ---: | --- | ---: | ---: |
| stock, one debug read | 11 | STALL | 222 | about 80 s |
| stock | 100 | clean | 755 | 270 s |
| stock | 200 | STALL | not kept | onset about 181 s |
| stock | 301 | STALL | 530 | 209 s |
| instruction prefetch off | 300 | clean | 1603 | 600 s |

The clean prefetch-off round was chance: the rate comparison above shows no
benefit.

### A killed stall can leave the GPU degraded

After SIGKILL of the first stalled server, the driver logged
`failed to wait on hqd deactivate`, `queue id 0x1 at pasid ... is reset` and
`device wedged, but no recovery needed`. The two blocking waves were still
resident, now with a context save pending, and the GPU read 100% busy at
2.9 GHz **with no KFD client**. A page fault from `SQC (inst)` at the dead
process's code page followed. A debugfs MODE2 reset cleared it in about 3 s.
Of three killed stalls, two left the GPU busy and one did not.

**Rounds that start on a busy, clientless GPU do not count.** Before each round:

```bash
ls /sys/class/kfd/kfd/proc/                        # must be empty
cat /sys/bus/pci/devices/<pci-address>/gpu_busy_percent   # must fall below 10
sudo cat /sys/kernel/debug/dri/<pci-address>/amdgpu_gpu_recover   # otherwise reset; affects every GPU client
```

### A hang that a remap did not free (27 December 2026)

**Solved. The cause was a kernel of hipEngine, not the GPU.** Qwen4-35B-A3B and NemoChonk Nano 95B ran side by side on zbook and stopped in 3 of 3 rounds. Any other work on the GPU can cause it, and v0.10.0 to v0.12.1 have it.

What the capture of the third round showed, taken with `scripts/capture_gfx1151_stall.py`:

| Evidence | Value |
| --- | --- |
| Packets Qwen 4's queue retired in 12 s | 0, with 1,016 waiting |
| Packets NemoChonk's queues retired in the same 12 s | 94 |
| Waves on the GPU | 1,276, all of Qwen 4's queue, all in `qwen4_exp_gr_decode_fused_kernel` |
| Where they were | 957 at a barrier of their workgroup, 319 in one loop of 40 bytes |
| Free wave slots | 4 of 1,280, all in one WGP |

The kernel joined three launches into one and separated its stages with a barrier of its own: each workgroup counts itself in, and one of its waves then loops until all have arrived. The launch asked for as many workgroups as the GPU holds, 320 of 4 waves. So all 1,280 slots had to be its own at once. NemoChonk's waves used the last four in turn, one workgroup never started, and the other 319 waited for it. A remap saves and restores the same waiting waves, so it changes nothing. NemoChonk went on in those four slots, at about 8 launches a second.

The kernel is gone. The three launches it replaced give the same bits. On zbook 12 answers of 256 tokens had the same text, plain decoding is 1 to 4 % slower, and decoding with drafts, the server's default, is as fast as before.

- `tests/test_gpu_qwen4exp_gr_read_shared_gpu.py` shows it without a model: foreign waves hold three quarters of the GPU, and the read has to finish beside them. It fails on the code before the fix.
- The W7900 had the bug too, but was harder to stop. The kernel took half of its 3,072 wave slots, so it finished beside 1,530 foreign waves and hung beside 1,540. One foreign wave, which is enough on gfx1151, does not show it there.
- `tests/test_unit_kernel_waits.py` lists the kernels that wait for other workgroups, and why those have started.
- The pair that hung ran six more rounds, two of them with the remap off, and two Qwen 4 servers ran one. All passed, with no remap and no report of a stuck request. Neither process had all units while the other had none for longer than 1.5 s. In the hang it was 129 s. Free memory was as low as before, below 1 GB in five of the seven rounds.

How to tell it from the stall above: remaps count up without effect, one process holds all compute units and the other none, and the power is low for the clock. In the capture, `waves_by_queue` names one queue, nearly every slot is taken, and the waves stand at a few addresses of one kernel.

Not explained by this: the queue stall that this document is about, and two Qwen3.8 27B servers that printed nothing for 800 s on 25 December.

### Corrections to the first capture

- `CP_HQD_PERSISTENT_STATE` bit 31 is `DISP_ACTIVE`. It reads both 0 and 1
  during healthy work, and 0 in a stall with waves resident. It does not
  separate hang classes.
- `GPU_MAX_HW_QUEUES` was unset in the environment, but the `hip_gfx1151`
  backend defaults it to **2**. The runs above used two queues, not four.
- TheRock#9306 reports no waves at its hangs. This stall has waves, so treat it
  as a different class.
- The kernel keeps GFXOFF enabled during compute here: `v7.4`
  `amdgpu_amdkfd_set_compute_idle` only disables it for MES KIQ versions up to
  64, and this firmware is 117. A GFXOFF-off arm is therefore a real test.

### Tools

```bash
# after a stall; read-only, about 6 s
sudo python3 scripts/capture_gfx1151_stall.py PID OUTDIR [--umr UMR_CHECKOUT]

# mitigation rates without a model; stalls are freed and counted (build steps are in the .cpp)
python3 scripts/run_gfx1151_kernel_trials.py --out DIR --bin DIR_WITH_BINARY --passes 2 \
  --arm stock --arm 'pref0 --pref 0' --arm 'keepalive --keepalive 1000'

# mitigation A/B on the real server: fresh server per round, clean-GPU check, capture on stall
python3 scripts/run_gfx1151_stall_arms.py --out DIR --rounds 3 --seconds 600 \
  --arm default --arm gfxoff-off,gfxoff=0 --arm q1,GPU_MAX_HW_QUEUES=1

# do register reads restart a stalled queue? run before the capture, or pass --nudge to the runner
sudo python3 scripts/nudge_gfx1151_stall.py PID

# JIT cache copy with launch-time instruction prefetch disabled
python3 scripts/patch_kernel_inst_pref.py OUT_CACHE

# no model or server: one file, build line above
./stall_repro 60

# no model or server: the captured kernels with random weights (build steps are in the file)
./stall_kernels --seconds 60 [--pref 0]
```

The runners need passwordless sudo and a host with no other GPU user. All tools
pick the only gfx1151 by default; pass `--pci` on a host with several GPUs. The
capture also saves the MES event log, which exists only when the driver was
loaded with `mes_log_enable=1`.

## Environment at capture

Record the exact values on every machine; the companion fast-reproduction
section records another host at `7.3.0-5-cachyos`, while this capture host
reports the following.

| Field | Value |
| --- | --- |
| System | Framework Desktop (AMD Ryzen AI Max 300 Series) |
| GPU | AMD Radeon 8060S Graphics, Strix Halo, `gfx1151`, PCI `0000:c2:00.0` |
| Kernel | `7.3.8-1-cachyos` |
| MES / MES KIQ / MEC / RLC / SMC firmware | `0x96` / `0x75` / `0x24` / `0x11530506` / `0x0a640600` |
| HIP / compiler | HIP `7.17.26434-0000000`, clang `24.0.0git bdc35841c97f` |
| `amdgpu` parameters | `sched_policy=0`, `uni_mes=1`, `cwsr_enable=1`, `mes_log_enable=1`, `gpu_recovery=1`, `send_sigterm=1` |
| Model | `/models/gguf/Qwen3.8-27B-Q4_K_M.gguf`, 17,106,775,008 bytes, `gguf_q4_k_m` |
| hipEngine | commit `3ae7621d1` (detached HEAD at capture) |
| Environment | `HIPENGINE_HIP_ARCH=gfx1151`; `GPU_MAX_HW_QUEUES`, `HSA_*`, and `GPU_*` unset |

## Reproduction

### Server

```bash
export HIPENGINE_HIP_ARCH=gfx1151
hipengine serve --model /models/gguf/Qwen3.8-27B-Q4_K_M.gguf \
  --served-model-name pilot --host 127.0.0.1 --port 18741 \
  --max-context-tokens 2048 --speculative-mtp-serving enabled \
  --max-active-requests 4
```

Wait for `/ready` (or `/health`) before starting the loop.

### Loop

```bash
for s in 11 12 13 14; do
  python3 scripts/repro_gfx1151_serving_stall.py --model pilot \
    --url http://127.0.0.1:18741 --seconds 270 --seed $s || break
done
```

The script sends plain 2-token completions with prompts of roughly 80 tokens,
one or four at a time. `STALL` means a request received no answer for 40 s.
The committed script stalled after 145 requests (67 s) on the original zbook
run; earlier versions varied between 0 and 145 s. In this capture, seed 11 was
clean and seed 12 stalled.

Observed in this capture:

```text
CLEAN 940 requests, 270 s
STALL after 250 requests, 71 s
```

The server logged five `REQUEST_FAILED ... status=499 ... request cancelled`
lines after the client timed out. The server process remained alive and
ignored SIGTERM as described in the companion document; use SIGKILL when
stopping a stalled server.

### Important run hygiene

- Two fresh servers stalled on their first request soon after another stall in
  the earlier work. The GPU may stay degraded. Reset or reboot between rounds
  before trusting a comparison.
- Read the server's own log first. `REQUEST_STUCK` says whether the GPU, the
  engine's thread or the handling of the request has stopped, and shows the
  stacks ([API](../API.md#a-request-that-gets-stuck)).
- Capture the first stall promptly. The stall in this capture later drained on
  its own (or after some unknown event); do not wait hours before sampling.
- Do not kill the process until after the first two HQD snapshots and the
  process/queue state are saved. Capture the MES log after termination as a
  separate, controlled sample.

## Host and GPU state at stall

`py-spy dump --pid 45560` showed the engine thread (`46465`) active in:

```text
device_synchronize (hipengine/core/hip.py:514)
_read_target_block_row_tokens (hipengine/runtime/qwen35_gguf_runner.py:30320)
_prefill_batch_native_single_slab (hipengine/runtime/qwen35_gguf_runner.py:25554)
_prefill_batch_native_impl (hipengine/runtime/qwen35_gguf_runner.py:23937)
prefill_batch_native (hipengine/runtime/qwen35_gguf_runner.py:23544)
_prefill_native_row (hipengine/generation/qwen35_gguf.py:11938)
prefill_batch (hipengine/generation/qwen35_gguf.py:11042)
_run_prefill (hipengine/generation/engine_loop.py:3171)
_tick_once (hipengine/generation/engine_loop.py:2870)
tick (hipengine/generation/engine_loop.py:2753)
poll (hipengine/generation/engine_loop.py:2743)
poll (hipengine/generation/engine_loop.py:1209)
_drive (hipengine/generation/engine_service.py:1092)
```

So the host was waiting on the GPU stream, not deadlocked in a Python lock.
The kernel-side thread stacks showed the other worker threads waiting in
futex or `kfd_wait_on_events`; the active engine thread's kernel stack was
empty in that sample.

Measured at the stall:

- `rocm-smi`: sclk 2900 MHz, GPU use 100%, package power 47.012 W;
- `/sys/class/kfd/kfd/proc/45560/counters_9254`: faults 0, page_in 0,
  page_out 0, evicted_ms 0;
- `/sys/kernel/debug/kfd/rls`: `Node 1, gpu_id 2426: No active runlist`;
- filtered kernel journal: no amdgpu/KFD fault, timeout, or reset.

The GPU was therefore reporting busy at high clock while making no visible
progress on the request.

## KFD HQD capture and decode

### Capture commands

```bash
out=~/gfx1151-debug/serving-stall-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$out"

sudo timeout 10 cat /sys/kernel/debug/kfd/hqds >"$out/kfd-hqds.txt"
sudo timeout 10 cat /sys/kernel/debug/kfd/mqds >"$out/kfd-mqds.txt"
sudo timeout 10 cat /sys/kernel/debug/kfd/rls  >"$out/kfd-rls.txt"
sudo timeout 10 cat /sys/kernel/debug/dri/0000:c2:00.0/amdgpu_mes_event_log \
  >"$out/mes-event-log.txt"
sudo timeout 10 cat /sys/kernel/debug/dri/0000:c2:00.0/amdgpu_fence_info \
  >"$out/amdgpu-fence-info.txt"
sudo timeout 10 cat /sys/kernel/debug/dri/0000:c2:00.0/amdgpu_vm_info \
  >"$out/amdgpu-vm-info.txt"
rocm-smi --showuse --showpower >"$out/rocm-smi.txt" 2>&1
sudo /path/to/py-spy dump --pid "$PID" >"$out/pyspy.txt" 2>&1
```

Capture `hqds` a second time after at least 30-60 seconds and compare the
files byte-for-byte. `hqds` reads hardware registers and may perturb the
queue; take it once the stall is established, and treat a changed state after
the read with suspicion.

### Register map used

The decode follows the mainline gfx11 HQD dump order from
`CP_MQD_BASE_ADDR` through `CP_HQD_PQ_WPTR_HI` (56 registers) and the gfx1151
`gc_11_5_0` CP offsets. KFD uses a four-bit AQL write-pointer shift, and the
queue size field in `CP_HQD_PQ_CONTROL` encodes the ring size in dwords as
`2 << QUEUE_SIZE`. AQL packets are 64 bytes (16 dwords).

At the stall, three active compute queues were present:

| HQD | Ring | State |
| --- | --- | --- |
| Inst 0, CP Pipe 0, Queue 2 | 4 KiB | active, `rptr=wptr=0x350`, `PQ_EMPTY=1`, error 0 |
| **Inst 0, CP Pipe 1, Queue 2** | **1 MiB** | **active, non-empty, `rptr=0xd1a0`, `wptr=0x1b91410`, `PQ_EMPTY=0`, error 0, dequeue 0** |
| Inst 0, CP Pipe 2, Queue 2 | 1 MiB | active, `rptr=wptr=0xa00`, `PQ_EMPTY=1`, error 0 |

Stalled queue details:

- ring base address: `0x00007f68ac200000`;
- `CP_HQD_PQ_CONTROL=0x18084511` (queue size field 17 → 1 MiB);
- `CP_HQD_PQ_DOORBELL_CONTROL=0xe000400a` (doorbell enabled);
- `CP_HQD_PERSISTENT_STATE=0x40005501` (bit 31 **clear**);
- `CP_HQD_AQL_CONTROL=1`;
- `CP_HQD_PQ_RPTR=0xd1a0` dwords;
- `CP_HQD_PQ_WPTR_LO=0x1b91410` dwords (WPTR is a monotonic dword counter, so
  compare modulo the queue size: `0x1b91410 mod 0x40000 = 0x11410`);
- gap: `(0x11410 - 0xd1a0) mod 0x40000 = 0x4270` dwords = 17,008 dwords =
  68,032 bytes = **1063 AQL packets**.

The two HQD snapshots had identical SHA-256:

```text
01cef5c9978a6dc1a0628267ee6ece3f22fd4f3d3f4214b24f1fef6d51f3f23a
```

## AQL ring decode

### How the ring was read

The 1 MiB queue is mapped into PID 45560 at CPU/GPU virtual address
`0x7f68ac200000` (`rw-s /dev/dri/renderD128` in `/proc/45560/maps`). The ring
was copied through `/proc/45560/mem` and decoded as 64-byte HSA packets:

- header low byte `2`: kernel dispatch;
- header low byte `3`: `BARRIER_AND`;
- header low byte `1`: `INVALID`.

Kernel objects in the packets were mapped to names by finding the containing
code-object ELF mapping, parsing its AMDGPU note metadata
(`amdhsa.kernels`), locating the 64-byte kernel descriptor table (the entries
match the metadata kernarg sizes), and matching the packet's `kernel_object`
address to the descriptor address. This is reproducible from the saved ELF
images and ring dump; see the evidence directory below.

### What was in the ring

The hardware read pointer is at slot 3354 (byte offset `0x34680` in the ring).
All slots before slot 3353 were `INVALID`. Slot 3353 was still valid:

| Field | Value |
| --- | --- |
| Slot | 3353 (byte offset `0x34640`) |
| Header | `0x0b02` (kernel dispatch) |
| Kernel object | `0x00007f6889421940` |
| Kernel | `gguf_q4_t16_dense_wmma_prefill_bf16_kernel<false, 3, 1, __fp16>` |
| Symbol | `_ZN12_GLOBAL__N_142gguf_q4_t16_dense_wmma_prefill_bf16_kernelILb0ELi3ELi1EDF16_EEvPKT2_PKhPtlll` |
| Grid | `20480 x 2 x 1` workitems |
| Workgroup | `32 x 1 x 1` |
| Group segment | 0 bytes |
| Private segment | 0 bytes per workitem |
| Kernarg segment | 48 bytes |
| VGPR / SGPR / wave | 95 / 31 / wave32 |
| Max flat workgroup | 32 |

The packet at the read pointer (slot 3354, byte offset `0x34680`) is:

| Field | Value |
| --- | --- |
| Kernel object | `0x00007f69bcaeb300` |
| Kernel | `gguf_cast_bf16_to_f16_kernel` |
| Symbol | `_Z28gguf_cast_bf16_to_f16_kernelPKtPDF16_l` |
| Grid | `48128 x 1 x 1` |
| Workgroup | `256 x 1 x 1` |

From the read pointer through the write pointer there were **1063 valid
packets**:

- 1060 kernel dispatches;
- 3 `BARRIER_AND` packets at indices 619, 748, and 1062 relative to the read
  pointer, with dependency-signal handles
  `0x00007f69be7ffa00`, `0x00007f69be7fcf80`, and `0x00007f69be7ead00`.

The barrier signal values were not sampled at the stall.

### Interpretation and its boundary

The hardware read pointer points at the next unread slot (3354). Slot 3353 is
the only still-valid slot behind it, which is consistent with a dispatch that
the CP fetched but did not retire. Under that reading, the **first unretired
dispatch is the q4_t16 dense WMMA prefill kernel**; the cast kernel at the read
pointer is next in line. If the hardware RPTR convention differs from the HSA
read-index convention, the cast kernel is the pending head instead. The zbook
wave capture settles this: the resident waves belong to the slot just behind
the read pointer, so that slot is the in-flight dispatch.

This is the first capture in this investigation that names the unretired
kernel dispatch. It does not show whether the kernel's waves are still
executing, whether a wave is stuck, or whether the CP never dispatched it.

## MES event log

The exposed MES event log (`amdgpu_mes_event_log`) was byte-identical in the
two stall snapshots:

```text
da9140878a37706218cedebd736c71a7c8f35d63a0f4eb6f107c35cbc9bc13eb
```

This matches the July 128K behavior: the log does not change while the queue
is stalled, then changes around process teardown. The log remains undecoded.
A later snapshot after the recovery/other-process activity had hash
`9af83f08b3f8ddf86e1d16bdadeb3266e7e0afbd456125944ef49c595b42b690`, but that
was not a controlled post-termination capture and should not be treated as a
teardown observation.

## Recovery observation

More than seven hours after the capture, PID 45560 was still alive but idle:

- the engine thread was waiting on its queue rather than in
  `device_synchronize`;
- the server answered `/health` with 200;
- all of PID 45560's compute queues had `rptr == wptr` and were empty;
- no new completion was logged for PID 45560;
- a separate process (PID 777837, a hipEngine DFlash2 server on port 8123) had
  started about a minute earlier and was using the GPU;
- no amdgpu reset or fault appeared in the kernel log.

The recovery time and trigger are unknown. This is important for collaborators:
do not assume the stalled queue is permanent, and do not wait to capture it.

## Working hypotheses and next experiments

| Hypothesis | Current evidence | Next discriminating test |
| --- | --- | --- |
| CP/MES queue-service stall (queue active, no waves) | **Rejected on zbook:** waves of the head dispatch are resident and frozen. Not checked on the Framework host | Run `capture_gfx1151_stall.py` on a Framework stall |
| Lost wake-up in or near the shader sequencer | Two captures with a wave that never ran its first instruction and one stopped near a scalar-load wait; wave reads and a queue remap both free the queue | AMD to identify the lost event |
| Fault in one named kernel | **Weakened:** the head was a Q4 WMMA prefill kernel on one host and a Q5 decode GEMV on the other, and moving the same instructions by 4 bytes changes the stall rate | Compare heads across more captures |
| Barrier/signal dependency problem | Three `BARRIER_AND` packets are queued behind the head; their signal values were not captured | Capture the dependency signal values at stall; check whether the head kernel is waiting on a signal or the queue is waiting on a barrier |
| Multi-queue / oversubscription / cross-HQD interaction | Process had two 1 MiB queues and one 4 KiB queue; TheRock#9306 reports queue-count and GFXOFF workarounds | Run matched rounds with `GPU_MAX_HW_QUEUES=1` and `2`, and with GFXOFF disabled, resetting the GPU between rounds |
| Firmware/kernel regression | TheRock#9306 reports firmware/version sensitivity; this host is on MES `0x96`, kernel `7.3.8-1-cachyos` | Repeat the same reproducer on zbook and the EPYC machine with exact firmware/kernel recording; compare stall rates and HQD state |

Additional observations from TheRock#9306:

- their stuck HQDs had `CP_HQD_PERSISTENT_STATE` bit 31 set; this capture's
  stalled HQD had bit 31 clear. That bit is `DISP_ACTIVE` and does not separate
  the two classes; resident waves do;
- no `Runlist is getting oversubscribed` line was logged during this capture;
- their report separates a GFXOFF-related class from a barrier-signal
  over-decrement class; neither is proven to be the gfx1151 cause.

## Cross-machine collaboration plan

Use the same commit (`3ae7621d1` or later `main` containing
`scripts/repro_gfx1151_serving_stall.py`) and record every difference in
kernel, firmware, HIP, GPU architecture, model file, and queue configuration.

### ZBook

1. Record `uname -r`, GPU arch, MES/MES KIQ/MEC/RLC/SMC firmware, HIP/clang
   version, `amdgpu` parameters, `GPU_MAX_HW_QUEUES`, and the exact model file
   size and path.
2. Run the server and loop above with a fresh process and, if possible, a
   fresh GPU reset. Do not reuse a server that has already stalled.
3. At the first stall, capture the state listed below before killing the
   process. Save the two `hqds` snapshots and the AQL ring.
4. If the stall is rare or does not reproduce, try the matched queue-count
   (`GPU_MAX_HW_QUEUES=1`, `2`) and GFXOFF-off arms with resets between
   rounds, and record the stall rate per arm rather than a single run.
5. Report whether the stalled HQD has the same `CP_HQD_PERSISTENT_STATE` bit
   31 state, whether the head packet is the same q4_t16 dense WMMA prefill
   kernel, and whether `CP_HQD_PQ_RPTR` is one slot ahead of the last valid
   packet.

### EPYC machine

The EPYC machine may have a different GPU architecture or firmware. Record
the architecture and whether the same kernel path and queue layout are used.
If the architecture differs, the capture still matters as a comparison point,
but label it separately rather than assuming the same defect.

### Capture checklist

For a stalled PID, save at least:

- `kfd-hqds.txt` and `kfd-hqds-2.txt` (30-60 s apart, byte-compared);
- `kfd-mqds.txt`, `kfd-rls.txt`, `/sys/class/kfd/kfd/proc/<pid>/...`;
- `/proc/<pid>/maps`, `/proc/<pid>/status`, `/proc/<pid>/task/*/stack`;
- `py-spy dump --pid <pid>` (or an equivalent Python stack dump);
- the AQL ring dump from `/proc/<pid>/mem` at the stalled queue base (1 MiB);
- the code-object ELF mappings needed to map `kernel_object` addresses;
- `amdgpu_mes_event_log` before and after termination;
- `rocm-smi --showuse --showpower`, `amdgpu_fence_info`, `amdgpu_vm_info`;
- filtered `dmesg`/journal and the server log;
- exact command line and environment.

Then send the small text files, hashes, and the decoded HQD/AQL summary. Do
not commit raw memory dumps, model weights, or full process memory.

## Evidence locations

- Compact artifact:
  [`benchmarks/results/2026-12-24-gfx1151-serving-stall-seed12.json`](../../benchmarks/results/2026-12-24-gfx1151-serving-stall-seed12.json)
- Local raw capture (not in git):
  `~/gfx1151-debug/2026-12-24-serving-stall-seed12/`
  - `kfd-hqds.txt`, `kfd-hqds-2.txt` (identical),
    `kfd-hqds-3.txt` (later recovery/other-process observation);
  - `kfd-mqds.txt`, `kfd-rls.txt`, `kfd_proc.txt`;
  - `mes_event_log.txt`, `mes_event_log-2.txt`, `mes_event_log-3.txt`;
  - `pyspy.txt`, `process_stacks.txt`, `journal.txt`;
  - `rocm_smi.txt`, `server_tail.txt`, `server_exact.log`;
  - `aql-queue.bin`, `elf-7f6889400000.so`, `elf-7f69bcae0000.so`;
  - `README.md`, `SHA256SUMS`.

Key hashes:

```text
kfd-hqds.txt     01cef5c9978a6dc1a0628267ee6ece3f22fd4f3d3f4214b24f1fef6d51f3f23a
kfd-hqds-2.txt   01cef5c9978a6dc1a0628267ee6ece3f22fd4f3d3f4214b24f1fef6d51f3f23a
mes_event_log.txt    da9140878a37706218cedebd736c71a7c8f35d63a0f4eb6f107c35cbc9bc13eb
mes_event_log-2.txt  da9140878a37706218cedebd736c71a7c8f35d63a0f4eb6f107c35cbc9bc13eb
```

## Open questions for AMD and collaborators

1. On gfx1151/MES `0x96`, what is the exact relationship between
   `CP_HQD_PQ_RPTR` and the HSA read index when one packet slot behind the
   pointer remains valid? Is the still-valid slot the in-flight dispatch?
   **Answered on zbook: yes**, its waves are the resident ones.
2. Can AMD confirm the gfx1151 HQD decode and the AQL packet at slot 3353?
3. Why does no user-queue hangcheck, timeout, recovery, or autonomous SIGTERM
   fire while the queue is active and non-empty with `CP_HQD_ERROR=0`?
4. What is the safe, low-perturbation way to capture waves, MEC pipe busy
   state, and the last retired packet on gfx1151 (`umr` or debugfs)?
5. Is `gguf_q4_t16_dense_wmma_prefill_bf16_kernel<false, 3, 1, __fp16>` a
   known trigger on any gfx11 configuration, or is it only the packet that
   happened to be at the head?
6. Do the TheRock#9306 workarounds (`GPU_MAX_HW_QUEUES=2`, GFXOFF off) affect
   this gfx1151 serving stall? **Answered on zbook: no** for both. Bit 31 of
   the persistent state is `DISP_ACTIVE` and does not separate hang classes.
7. What does the undecoded `amdgpu_mes_event_log` say, and why is it unchanged
   during the stall but changed after teardown in the July capture?
