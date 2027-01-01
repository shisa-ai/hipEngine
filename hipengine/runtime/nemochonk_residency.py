"""Placement and lifetime of NemoChonk's strip-major MXFP4 expert banks."""

from __future__ import annotations

import ctypes
import logging
import math
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hipengine.core.failure import DeviceWorkFailed
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.host_x86.mxfp4_experts import (
    MAIL_TOKENS, HostExperts, mail_bytes, supports_experts,
)

# Experts one promotion can hold at once (NEMO_POOL_PAIRS in nemochonk.hip).
MAX_POOL_PAIRS = 256
# A prompt streams the experts it misses through borrowed slots, in parts that
# are copied and read in turn.
STAGE_BATCH = 64
STAGE_PARTS = 4
# Small batches leave missing experts to the CPU, and a block gives at most
# PROMOTE_MOST of them a slot each time it runs. An expert's heat grows by one
# with each use and keeps HEAT_KEEP of itself from pass to pass. It takes the
# slot of a colder one if it exceeds PROMOTE_MARGIN times that heat plus
# PROMOTE_FLOOR.
PROMOTE_MOST = 2
HEAT_KEEP = 0.97
PROMOTE_MARGIN = 1.1
PROMOTE_FLOOR = 1.5
# The CPU skips activations of zero, and prompts have more of them than random
# inputs. They took 0.66 to 0.71 of the time for each row with 1 to 16 cores,
# and were split best with 0.7.
CPU_PROMPT_SHARE = 0.7
# Rows of a prompt batch that the CPU takes at most.
CPU_PAIRS = 24576
# How long the GPU waits for the CPU, in ms. Usually well under one, but Linux can hold a process up for
# seconds, and a wait in vain ends with an error after which the model has to be loaded again.
CPU_PATIENCE = 60_000
# Slots that stay with the pool while the others hold a prompt's arrays.
LEAST_SLOTS = 128
_PAGE = 4096
# Host memory left for the page cache, the process and everything else.
_HOST_MARGIN = 8 << 30


def split_costs(link_us: float, cpu_us: Sequence[tuple[int, float]]) -> tuple[float, float]:
    """What the CPU needs for an expert of a prompt and for each of its rows, by the time of a copy over the link.

    ``cpu_us`` holds times of an expert with a number of random rows. The steps
    of 19% keep the noise of a measurement out of the split, which changes
    the rounding of a prompt's sums.
    """
    rows, times = np.array(cpu_us, np.float64).T
    fit = np.linalg.lstsq(np.stack([1 / times, rows / times], 1), np.ones(len(rows)), rcond=None)[0]
    shares = np.maximum(fit * CPU_PROMPT_SHARE / link_us, 1e-4)
    # A Ryzen 9 5950X beside PCIe 4.0 x8 lies in the middle of its steps, 4 and 1 of 27.
    expert, row = 2 ** (np.round(4 * np.log2(27 * shares)) / 4) / 27
    return float(expert), float(row)


def available_host_bytes() -> int | None:
    try:
        with open('/proc/meminfo') as lines:
            return next(int(line.split()[1]) << 10 for line in lines if line.startswith('MemAvailable'))
    except (OSError, StopIteration):
        return None


def host_expert_budget() -> int | None:
    available = available_host_bytes()
    return None if available is None else max(0, available - _HOST_MARGIN)


def host_spill_fits(nbytes: int) -> bool:
    """Whether one more mapped expert bank fits while keeping the host margin."""
    available = available_host_bytes()
    return available is None or available >= int(nbytes) + _HOST_MARGIN


@dataclass(frozen=True)
class RuntimePlan:
    reserve: int
    target_pages: int
    draft_pages: int


KV_PAGE_SIZE = 16


def pool_page_count(pages: int, wanted: int, pool_bytes: int, page_bytes: int) -> int:
    """Cap the shared pool, but allow at least one complete context."""
    return min(wanted, max(pages, pool_bytes // page_bytes))


RUNTIME_FLOOR = 5 << 30


def plan_runtime(*, context: int, slots: int, target_page: int, draft_page: int,
                 state_bytes: int, pool_bytes: int, prefix_contexts: int,
                 bank_bytes: int, spare: int) -> RuntimePlan:
    """Reserve live pages before placing experts. Only spare space buys extra prefixes.

    ``spare`` is free VRAM after budgeting all banks and the embedding. Small
    setups get at least 5 GiB, of which 0.5 GiB can hold state and KV. The rest
    covers bounded prefill, drafts and repacking, and what others may take: eight
    long prompts at once leave 0.4 GiB of it on a card with 23.6 GiB.
    """
    pages = (context + KV_PAGE_SIZE - 1) // KV_PAGE_SIZE
    wanted = pool_page_count(pages, max(slots, prefix_contexts) * pages, pool_bytes, target_page)
    live = min(slots * pages, wanted)
    workspace = 9 << 29
    floor = max(2 * bank_bytes, RUNTIME_FLOOR)
    page_cost = target_page + draft_page
    available = max(floor, spare) - workspace - state_bytes
    # Admission uses the target pool, so the draft must cover every live page too.
    target = min(wanted, max(live, available // page_cost))
    draft = 0
    if draft_page:
        draft = min((slots + prefix_contexts) * pages,
                    max(target, (available - target * target_page) // draft_page))
    reserve = max(floor, workspace + state_bytes + target * target_page + draft * draft_page)
    return RuntimePlan(reserve, target, draft)


def _tails(base: int, width: int, slots: int, lent: int) -> list[tuple[int, int]]:
    """Start and size of the memory of a pool's last ``lent`` slots.

    The pool holds two planes of weights, ``width`` bytes for each slot, and
    after each plane its scales.
    """
    tails = []
    for size in (width, width // 16) * 2:
        start, end = base + size * (slots - lent), base + size * slots
        start = -(-start // _PAGE) * _PAGE
        tails.append((start, max(0, end - start)))
        base += size * slots
    return tails


def _place(arrays: dict[str, int], spans: list[tuple[int, int]]) -> dict[str, int] | None:
    """An address in ``spans`` for each array, given its bytes, or None if they do not fit."""
    spans, places = list(spans), {}
    for name, size in sorted(arrays.items(), key=lambda item: -item[1]):
        size = -(-max(1, size) // _PAGE) * _PAGE
        for i, (start, room) in enumerate(spans):
            if size <= room:
                places[name], spans[i] = start, (start + size, room - size)
                break
        else:
            return None
    return places


def _slots_for(batches: Sequence[dict[str, int]], expert: int) -> int:
    """Slots whose memory holds the arrays of any one of ``batches``."""
    width = expert * 8 // 17  # two matrices with a byte of scale for 16 of weights
    lent = max((sum(arrays.values()) for arrays in batches), default=0) // expert
    while not all(_place(arrays, _tails(1, width, lent, lent)) for arrays in batches):
        lent += 1
    return lent


@dataclass
class _StagedPrompt:
    """What a batch of more than a few tokens does about the experts it misses."""

    lookup: np.ndarray  # slot + 1 of every expert, 0 if it is not in the pool
    ring: np.ndarray  # slots that carry copies
    parts: list[tuple[tuple[int, ...], int]] = field(default_factory=list)  # source bank and table of each part
    tables: int = 0
    sent: int = 0
    read: int = 0
    # Block whose routes are on their way to the host, and its pairs.
    routed: tuple[int, int] | None = None


@dataclass(frozen=True)
class _CpuPairs:
    """Pairs of a prompt's block that the CPU computes."""

    sequence: int
    count: int


@dataclass(frozen=True)
class _CpuShare:
    """What ties a block's GPU kernels to the experts the CPU computes for it."""

    bank: tuple[int, ...]
    mail: int
    failed: int
    sequence: int


class _CpuExperts:
    """The CPU's side of the pool: its threads, and one mailbox for each block."""

    def __init__(self, residency: ExpertResidency, blocks: list[int], spec, activation: np.ndarray) -> None:
        runtime = self.runtime = residency.runtime
        latent, top_k = spec.expert_latent_dim, spec.num_experts_per_tok
        self.latent, self.top_k = latent, top_k
        self.index = {block: i for i, block in enumerate(blocks)}
        self.stride = -(-mail_bytes(latent, top_k) // 4096) * 4096
        size = self.stride * len(blocks)
        self.host, self.device = residency.mapped_both(size + 4096, coherent=True)
        ctypes.memset(self.host, 0, size + 4096)
        # A kernel that waited in vain sets this word, for the host and for the other kernels.
        self.failed, self.failed_device = ctypes.c_uint32.from_address(self.host + size), self.device + size
        self.engine = HostExperts(latent=latent, hidden=spec.expert_hidden_dim, top_k=top_k, activation=activation)
        # Per block: its copies are chosen, and have landed.
        self.events = [(runtime.event_create(), runtime.event_create()) for _ in blocks]
        self.sequence = 0
        self.last_copy: int | None = None
        self.copied: set[int] = set()
        # Routes and inputs of a prompt's block, and the sums of the CPU's pairs.
        self.tokens = 0
        self.routed = runtime.event_create()
        self.pairs: _CpuPairs | None = None
        self.held: tuple[Any, ...] = ((), ())  # arrays that the CPU may still read
        self._mapped = residency.mapped_both

    def make_room(self, tokens: int) -> None:
        """Host memory for a prompt batch of ``tokens``."""
        if tokens <= self.tokens:
            return
        tokens = 1 << (tokens - 1).bit_length()
        pairs = tokens * self.top_k
        rows = min(pairs, CPU_PAIRS)
        sizes = (4096, pairs * 4, pairs * 4, tokens * self.latent * 2, rows * 4, rows * self.latent * 4)
        at = np.concatenate(([0], np.cumsum([-(-size // 4096) * 4096 for size in sizes])))
        host, device = self._mapped(int(at[-1]), coherent=True)
        ctypes.memset(host, 0, 4096)
        # Flags, routes, weights, inputs, places of the sums, sums
        self.room = [(host + int(o), device + int(o)) for o in at[:-1]]
        self.tokens, self.rows = tokens, rows

    def compute_pairs(self, bank: tuple[int, ...], experts: np.ndarray, starts: np.ndarray, tokens: np.ndarray,
                      weights: np.ndarray) -> None:
        """Start on pairs grouped by expert. ``bank`` holds host pointers, and the inputs lie in the room."""
        arrays = experts, starts, tokens, weights
        self.sequence += 1
        self.held = self.held[1:] + (arrays,)
        self.engine.submit_pairs(self.room[0][0], bank, *arrays, self.room[3][0], self.room[5][0], self.sequence)

    def measure(self, bank: tuple[int, ...], experts: int) -> list[tuple[int, float]]:
        """Microseconds for an expert with a few numbers of random rows."""
        rng = np.random.default_rng(0)
        tokens = -(-2048 // self.top_k)
        self.make_room(tokens)
        inputs = rng.standard_normal(tokens * self.latent).astype(np.float32).view(np.uint32) >> 16
        self.view(3, len(inputs), np.uint16)[:] = inputs
        best = {1: math.inf, 4: math.inf, 16: math.inf}
        answer = ctypes.c_uint32.from_address(self.room[0][0] + 4)
        began, turns = time.perf_counter(), 0
        while turns < 2 or time.perf_counter() - began < 0.5:
            turns += 1
            for rows in best:
                count = min(experts, 2048 // rows, 256)
                pairs = (rng.permutation(experts)[:count].astype(np.int32), np.arange(count + 1, dtype=np.int32) * rows,
                         rng.integers(0, tokens, count * rows, np.int32), np.ones(count * rows, np.float32))
                start = time.perf_counter()
                self.compute_pairs(bank, *pairs)
                while answer.value != self.sequence:
                    if time.perf_counter() - start > 10:
                        raise RuntimeError("the CPU did not deliver experts in time")
                best[rows] = min(best[rows], (time.perf_counter() - start) * 1e6 / count)
        return list(best.items())

    def view(self, part: int, count: int, dtype) -> np.ndarray:
        size = count * np.dtype(dtype).itemsize
        return np.frombuffer((ctypes.c_char * size).from_address(self.room[part][0]), dtype)

    def close(self) -> None:
        self.engine.close()
        for event in (self.routed, *(event for pair in self.events for event in pair)):
            self.runtime.event_destroy(event)


class ExpertResidency:
    """Whole banks on the device, plus one pool of slots shared by the spilled ones."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.cold: set[int] = set()
        self._owners: list[int] = []
        # Block -> (first lookup key, bank in host memory).
        self.caches: dict[int, tuple[int, tuple[int, ...]]] = {}
        self.slots = 0
        # The last ``lent`` slots can hold the arrays of a prompt while it runs.
        # The last ``_vacant`` slots have been empty since a prompt used them.
        self.lent = self._vacant = 0
        self.limit = 0
        self.state = 0
        self.pool: tuple[int, ...] = ()
        # A promotion failure may leave the shared slot metadata partial. Until
        # it is rebuilt, no block may join the pool again.
        self._pool_valid = False
        self._failed = False
        # Host memory for banks that are still to be loaded, by size.
        self._ahead: dict[int, list[int]] = {}
        self._hot_blocks: list[int] = []
        self._owner_bytes = 0
        self._all_blocks: list[int] = []
        self.experts = 0
        self._next_cache_base = 0
        self._stage_batch = 0
        self._stage_tables: tuple[int, int] | None = None
        # Copy stream with its launcher, and two events per part: copied, read.
        self._stage_link: tuple[Any, list[int], list[int]] | None = None
        self._staged: _StagedPrompt | None = None
        self.cpu: _CpuExperts | None = None
        # CPU time of an expert of a prompt and of each of its rows, in copies of an expert over the link.
        self.costs = (math.inf, math.inf)
        self._cpu_copies = 0
        self._host_of: dict[int, int] = {}

    @staticmethod
    def _state_bytes(keys: int, slots: int) -> int:
        # Clock, lookup, owner and last use of each slot, misses of one batch,
        # heat of each expert and when it was last brought up to date.
        return 4 * (1 + 3 * keys + 2 * slots + MAX_POOL_PAIRS)

    def plan(self, blocks: list[int], *, bank_bytes: int, budget: int,
             experts: int = 0, top_k: int = 1, host_budget: int | None = None,
             batches: Sequence[dict[str, int]] = (), saved: int = 0) -> None:
        """Choose the banks that stay whole, and the slots of the pool for the others.

        ``batches`` are arrays, with their bytes, that prompts need only while
        they run. Slots can hold them, which leaves ``saved`` more bytes.
        """
        # Early layers had the least reuse in W7900 code, prose and JSON traces,
        # so they keep whole banks.
        self.slots = self.lent = 0
        count = len(blocks)
        hot = min(count, max(0, budget // bank_bytes))
        if hot < count and experts:
            expert = bank_bytes // experts
            choices = [(0, budget)]
            if batches:
                choices.insert(0, (_slots_for(batches, expert), budget + saved))
            for lent, room in choices:
                # Spill twice the shortfall. The pool then holds about half of the
                # experts that compete for it, enough for recency to choose well.
                least = max(count - max(0, room) // bank_bytes, 1)
                shortfall = count * bank_bytes - max(0, room)
                cold = min(count, max(-(-2 * shortfall // bank_bytes), -(-(lent + LEAST_SLOTS) // experts) if lent else 1))
                if host_budget is not None:
                    cold = min(cold, max(least, host_budget // bank_bytes))
                while cold >= least:
                    # The shared metadata covers every bank so an on-demand
                    # demotion can join the pool without growing it.
                    spare = room - (count - cold) * bank_bytes - self._state_bytes(count * experts, 0)
                    slots = min(cold * experts, max(0, spare) // (expert + 8))
                    if slots >= (lent + LEAST_SLOTS if lent else top_k):
                        hot, self.slots, self.lent = count - cold, slots, lent
                        break
                    cold -= 1
                if self.slots:
                    break
        self.cold = set(blocks[hot:])
        self._hot_blocks = list(blocks[:hot])
        self._all_blocks = list(blocks)
        self.experts = int(experts)

    def enable(self, weights) -> None:
        """Build the device pool shared by the spilled banks."""
        self._pool_valid = False
        slots = self.slots
        if not slots or not self.cold:
            return
        width = weights.spec.expert_hidden_dim * weights.spec.expert_latent_dim // 2
        if width % 256:
            return  # vectorized copies include a 16-byte scale vector
        experts = weights.spec.num_experts
        self.experts = int(experts)
        self.vectors = width // 16
        # Size the pool's metadata for every bank, so an on-demand demotion
        # can join the promotion pool without reallocating its state.
        self.keys = (len(self._all_blocks) or len(self.cold)) * experts
        self.limit = min(MAX_POOL_PAIRS, slots)
        plane = width * slots
        scales = plane // 16
        base = weights.allocator.alloc(2 * (plane + scales))
        self.pool = (base, base + plane, base + plane + scales, base + 2 * plane + scales)
        self.state = weights.allocator.alloc(self._state_bytes(self.keys, slots), zero=True)
        for i, block in enumerate(sorted(self.cold)):
            self.caches[block] = i * experts, self.original(weights, block)
        self._next_cache_base = len(self.cold) * experts
        self._stage_batch = min(STAGE_BATCH, (slots - self.lent) // (4 * STAGE_PARTS))
        if self._stage_batch >= 8:
            # Written by the host while the device works, so they stay in host memory.
            self._stage_tables = self.mapped_both(
                len(self._all_blocks or self.cold) * (1 + -(-experts // self._stage_batch)) * self._stage_row * 4,
                coherent=True)
        self._pool_valid = True
        self._attach_cpu(weights)

    def lend(self, arrays: dict[str, int]) -> tuple[dict[str, int], int] | None:
        """Addresses for a prompt's arrays in the last slots of the pool, and how many slots they take.

        None if they do not fit. Every caller gets the same memory, so call
        ``reclaim`` before each use.
        """
        if not self.lent or not self._pool_valid:
            return None
        width = self.vectors * 16
        for slots in range(min(self.lent, _slots_for([arrays], width * 17 // 8)), self.lent + 1):
            places = _place(arrays, _tails(self.pool[0], width, self.slots, slots))
            if places is not None:
                return places, slots
        return None

    def reclaim(self, slots: int, glue) -> None:
        """Empty the last ``slots`` of the pool before a prompt writes over them."""
        if slots <= self._vacant or not self._pool_valid:
            return
        self._vacate(self._read_state(glue), np.arange(self.slots - slots, self.slots))
        self._vacant = slots

    def _read_state(self, glue) -> np.ndarray:
        """A copy of the pool's state, once no other work changes it."""
        self.finish_batch()
        self._settle(glue)
        state = np.empty(self._state_bytes(self.keys, self.slots) // 4, np.int32)
        self.runtime.stream_synchronize(glue.stream)
        self.runtime.memcpy(state.ctypes.data, self.state, state.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return state

    def _vacate(self, state: np.ndarray, which: np.ndarray) -> np.ndarray:
        """Take the experts out of some slots, and return the lookup without them."""
        keys, slots = self.keys, self.slots
        lookup, owner, stamp = np.split(state[1:1 + keys + 2 * slots], (keys, keys + slots))
        held = owner[which]
        lookup[held[held > 0] - 1] = 0
        owner[which] = 0
        stamp[which] = 0
        # The slots have no owner before anything overwrites them.
        if len(which):
            self.runtime.memcpy(self.state, state.ctypes.data, 4 * (1 + keys + 2 * slots), MemcpyKind.HOST_TO_DEVICE)
        return lookup

    def _attach_cpu(self, weights) -> None:
        """Let the CPU compute experts that are not in the pool."""
        spec = weights.spec
        latent, hidden = spec.expert_latent_dim, spec.expert_hidden_dim
        if not self._stage_tables or not supports_experts(latent, hidden, spec.num_experts_per_tok):
            return
        from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue

        activation = np.empty(1 << 16, np.uint16)
        table = weights.allocator.alloc(activation.nbytes)
        NemochonkGlue(weights.target_arch, runtime=self.runtime).init_moe_activation(
            table, float(spec.activation_clamp_scale))
        self.runtime.memcpy(activation.ctypes.data, table, activation.nbytes, MemcpyKind.DEVICE_TO_HOST)
        weights.allocator.free(table)
        blocks = self._all_blocks or sorted(self.cold)
        self._cpu_copies = weights.allocator.alloc(len(blocks) * 2 * PROMOTE_MOST * 4)
        self.cpu = _CpuExperts(self, blocks, spec, activation)
        link, cpu = self._measure_link(NemochonkGlue(weights.target_arch, runtime=self.runtime)), self._measure_cpu()
        self.costs = split_costs(link, cpu)
        logging.getLogger('hipengine.residency').info(
            'NemoChonk: an expert takes %.0f us over the link, and %s us on %d CPU cores with %s random rows; '
            'prompts are split by %.3f copies for an expert and %.3f for a row',
            link, '/'.join(f'{us:.0f}' for _, us in cpu), self.cpu.engine.threads, '/'.join(str(n) for n, _ in cpu),
            *self.costs)

    def _measure_link(self, glue) -> float:
        """Microseconds to copy an expert into the pool, which must be empty."""
        link, batch = self._link(glue), self._stage_batch
        source = next(iter(self.caches.values()))[1]
        host, device = self._stage_tables
        table = np.frombuffer((ctypes.c_int32 * (2 * batch)).from_address(host), np.int32)
        table[:batch], table[batch:] = np.arange(batch), np.arange(batch) % self.experts
        best = math.inf
        for _ in range(4):
            start = time.perf_counter()
            for _ in range(STAGE_PARTS):
                link.copy_experts(device, device + 4 * batch, source, self.pool[0], self.slots, batch, self.vectors)
            self.runtime.stream_synchronize(link.stream)
            best = min(best, (time.perf_counter() - start) * 1e6 / (STAGE_PARTS * batch))
        return best

    def _measure_cpu(self) -> list[tuple[int, float]]:
        source = next(iter(self.caches.values()))[1]
        return self.cpu.measure(tuple(self._host_of[part] for part in source), self.experts)

    def _invalidate(self) -> None:
        """Stop using the pool. Kernels read the banks in host memory again."""
        self._pool_valid = False
        if self.cpu is not None:
            self.runtime.device_synchronize()
            self._failed = self._failed or bool(self.cpu.failed.value)
            self.cpu.close()
            self.cpu = None
        self.caches.clear()

    def check(self) -> None:
        """Raise if a kernel has given up waiting for the CPU. Call this before using what the device computed.

        Nobody knows which states and stored prompts have been wrong since then, so this stays.
        """
        if self._failed or self.cpu is not None and self.cpu.failed.value:
            self._failed = True
            raise DeviceWorkFailed(
                f"the CPU did not deliver an expert within {CPU_PATIENCE / 1000:g} s, so what the GPU computed "
                "since then is wrong; the model has to be loaded again")

    def share(self, block: int, ws, tokens: int, glue) -> _CpuShare | None:
        """Split a small batch's experts between the pool and the CPU.

        ``router_ids`` become slots, or -1 for an expert whose sums the CPU
        writes. The kernels skip those, and ``join_experts`` adds them up.
        Returns None if this batch has to bring its experts into the pool.
        """
        cpu, cache = self.cpu, self.caches.get(block)
        if cpu is None or cache is None or tokens > MAIL_TOKENS:
            return None
        self.check()
        self.finish_batch()
        runtime, (base, source) = self.runtime, cache
        link = self._link(glue)
        index = cpu.index[block]
        chosen, landed = cpu.events[index]
        if block in cpu.copied:
            runtime.stream_wait_event(glue.stream, landed)
        self._vacant = 0
        cpu.sequence += 1
        mail, copies = index * cpu.stride, self._cpu_copies + index * 2 * PROMOTE_MOST * 4
        try:
            glue.split_routes(
                ws["router_ids"], ws["router_weights"], ws["routed_in"], self.state, cpu.device + mail, copies,
                keys=self.keys, slots=self.slots, pairs=tokens * cpu.top_k, tokens=tokens, width=cpu.latent,
                experts=self.experts, base=base, most=PROMOTE_MOST, sequence=cpu.sequence,
                cooling=-math.log(HEAT_KEEP) / len(self.caches), margin=PROMOTE_MARGIN, floor=PROMOTE_FLOOR,
            )
            cpu.engine.submit(cpu.host + mail, tuple(self._host_of[part] for part in source), cpu.sequence, tokens)
            runtime.event_record(chosen, glue.stream)
            runtime.stream_wait_event(link.stream, chosen)
            link.copy_experts(copies, copies + PROMOTE_MOST * 4, source, self.pool[0], self.slots,
                              PROMOTE_MOST, self.vectors)
            runtime.event_record(landed, link.stream)
        except BaseException:
            self._invalidate()
            raise
        cpu.copied.add(block)
        cpu.last_copy = landed
        return _CpuShare(self.pool, cpu.device + mail, cpu.failed_device, cpu.sequence)

    def _settle(self, glue) -> None:
        """Let the copies ``share`` started land before something else uses the pool."""
        if self.cpu is not None and self.cpu.copied:
            self.runtime.stream_wait_event(glue.stream, self.cpu.last_copy)
            glue.settle_lookup(self.state, self.keys)
            self.cpu.copied.clear()

    def _link(self, glue):
        """Kernel launcher on the stream that copies experts beside the computation."""
        if self._stage_link is None:
            create = self.runtime.event_create
            self._stage_link = (
                type(glue)(glue.target_arch, stream=self.runtime.stream_create(), library=glue.library,
                           runtime=self.runtime),
                [create() for _ in range(STAGE_PARTS)], [create() for _ in range(STAGE_PARTS)])
        return self._stage_link[0]

    @property
    def _stage_row(self) -> int:
        # Slot + 1 of each expert, then the slots and the experts to copy.
        return self.experts + 2 * self._stage_batch

    def begin_batch(self, tokens: int, in_order: bool, glue) -> None:
        """Get ready for a batch too large for ``share``.

        Reading mapped weights inside the expert kernels would send them over
        the link once per chunk of rows and hold waves while it does. Instead
        ``prepare_block`` and ``plan_block`` copy each missing expert once,
        beside the computation, or leave it to the CPU. The coldest slots of
        the pool carry the copies and are empty afterwards. A batch
        ``in_order`` is small enough for the CPU to take every missing expert.
        """
        self.finish_batch()
        if not self._pool_valid or not self._stage_tables or in_order and self.cpu is None:
            return
        if self.cpu is not None:
            self.cpu.make_room(tokens)
        state = self._read_state(glue)
        keys, slots = self.keys, self.slots
        owner, stamp = np.split(state[1 + keys:1 + keys + 2 * slots], 2)
        heat, heated = np.split(state[1 + keys + 2 * slots + MAX_POOL_PAIRS:], 2)
        age = (state[0] - stamp).astype(np.uint32).astype(np.float64)
        warmth = np.zeros(slots)
        if self.cpu is not None:
            passes = (state[0] - heated).astype(np.uint32) / len(self.caches)
            warmth = (heat.view(np.float32) * HEAT_KEEP ** passes)[owner - 1]
        own = slots - self.lent
        ring = np.lexsort((-age[:own], warmth[:own], owner[:own] > 0))
        ring = ring[:0 if in_order else STAGE_PARTS * self._stage_batch].astype(np.int32)
        lookup = self._vacate(state, ring)
        self._link(glue)
        self._staged = _StagedPrompt(lookup, ring)

    def prepare_block(self, block: int, ws, tokens: int, top_k: int, glue) -> bool:
        """Send a block's routes to the host, ahead of the work that does not need its experts."""
        plan, cpu = self._staged, self.cpu
        if plan is None or block not in self.caches:
            return False
        pairs = tokens * top_k
        plan.routed = block, pairs
        if cpu is not None:
            for part, (name, size) in enumerate((("router_ids", pairs * 4), ("router_weights", pairs * 4),
                                                 ("routed_in", tokens * cpu.latent * 2)), 1):
                self.runtime.memcpy_async(cpu.room[part][0], ws[name], size, MemcpyKind.DEVICE_TO_HOST, glue.stream)
            self.runtime.event_record(cpu.routed, glue.stream)
        return True

    def _plan_block(self, block: int, ws, glue, *, in_order: bool, exact: bool) -> np.ndarray | None:
        """Decide where each expert of ``block`` runs, and start what does not run on the GPU.

        Returns the experts to copy. The choice follows from the routes alone,
        so a prompt gives the same bits whatever the pool holds: the CPU
        computes as decoding does, the GPU's prompt kernels round differently.
        """
        plan, cpu = self._staged, self.cpu
        if plan is None or plan.routed is None or plan.routed[0] != block:
            return None
        pairs, plan.routed = plan.routed[1], None
        base, source = self.caches[block]
        lookup = plan.lookup[base:base + self.experts]
        if cpu is None:
            routes = np.empty(pairs, np.int32)
            self.runtime.stream_synchronize(glue.stream)
            self.runtime.memcpy(routes.ctypes.data, ws["router_ids"], routes.nbytes, MemcpyKind.DEVICE_TO_HOST)
            self._table(lookup)
            used = np.unique(routes)
            return used[lookup[used] == 0]
        self.runtime.event_synchronize(cpu.routed)
        routes = cpu.view(1, pairs, np.int32)
        rows = np.bincount(routes, minlength=self.experts)
        used = np.flatnonzero(rows)
        if in_order:
            mine = used[lookup[used] == 0]
        elif exact:
            mine = used[:0]
        else:
            used = used[np.argsort(rows[used], kind='stable')]
            expert, row = self.costs
            on_cpu = np.concatenate(([0.0], np.cumsum(expert + row * rows[used])))
            on_link = np.arange(len(used), -1, -1)
            cut = int(np.argmin(np.maximum(on_cpu, on_link)))
            cut = min(cut, int(np.searchsorted(np.cumsum(rows[used]), cpu.rows, 'right')))
            mine = used[:cut]
        on_gpu = lookup.copy()
        on_gpu[mine] = 0
        cpu.pairs = None
        if len(mine):
            mine = mine[::-1]  # the long ones first
            turn = np.full(self.experts, self.experts, np.int32)
            turn[mine] = np.arange(len(mine))
            order = turn[routes]
            place = np.flatnonzero(order < self.experts)
            place = place[np.argsort(order[place], kind='stable')].astype(np.int32)
            cpu.view(4, len(place), np.int32)[:] = place
            cpu.compute_pairs(
                tuple(self._host_of[part] for part in source), mine.astype(np.int32),
                np.concatenate(([0], np.cumsum(rows[mine]))).astype(np.int32), (place // cpu.top_k).astype(np.int32),
                cpu.view(2, pairs, np.float32)[place])
            cpu.pairs = _CpuPairs(cpu.sequence, len(place))
        if in_order:
            routes[:] = on_gpu[routes] - 1
            self.runtime.memcpy_async(ws["router_ids"], cpu.room[1][0], routes.nbytes, MemcpyKind.HOST_TO_DEVICE,
                                      glue.stream)
            return None
        self._table(on_gpu)
        waiting = lookup == 0
        waiting[mine] = False
        return used[waiting[used]]

    def _table(self, lookup: np.ndarray, slots: np.ndarray = (), part: np.ndarray = ()) -> int:
        """Write slots + 1 of the experts a round of kernels reads, and the copies it needs."""
        at = self._staged.tables * self._stage_row * 4
        self._staged.tables += 1
        row = np.frombuffer((ctypes.c_int32 * self._stage_row).from_address(self._stage_tables[0] + at), np.int32)
        row[:self.experts] = lookup
        row[self.experts:] = -1
        row[self.experts:self.experts + len(slots)] = slots
        row[self.experts + self._stage_batch:self.experts + self._stage_batch + len(part)] = part
        return self._stage_tables[1] + at

    def split_batch(self, block: int, ws, glue) -> bool:
        """Point ``router_ids`` of a batch in order at the pool and start the CPU on the rest."""
        if self._staged is None or self._staged.routed is None:
            return False
        self._plan_block(block, ws, glue, in_order=True, exact=False)
        return True

    def add_sums(self, accum: int, glue) -> None:
        """Put the CPU's sums beside those of the GPU."""
        cpu = self.cpu
        if cpu is None or cpu.pairs is None:
            return
        pairs, cpu.pairs = cpu.pairs, None
        room = [device for _, device in cpu.room]
        glue.place_sums(room[0], cpu.failed_device, room[5], room[4], accum, pairs.count, cpu.latent, pairs.sequence,
                        CPU_PATIENCE)

    def _send_parts(self) -> None:
        """Queue every copy whose slots have a reader queued before it."""
        plan, (link, copied, read) = self._staged, self._stage_link
        while plan.sent < min(len(plan.parts), plan.read + STAGE_PARTS):
            part, turn = plan.sent, plan.sent % STAGE_PARTS
            plan.sent += 1
            if part >= STAGE_PARTS:
                self.runtime.stream_wait_event(link.stream, read[turn])
            source, table = plan.parts[part]
            row = table + self.experts * 4
            link.copy_experts(row, row + self._stage_batch * 4, source, self.pool[0],
                              self.slots, self._stage_batch, self.vectors)
            self.runtime.event_record(copied[turn], link.stream)

    def finish_batch(self) -> None:
        """Forget a prompt's plan. Copies nobody read must land before their slots are used again."""
        plan, self._staged = self._staged, None
        if plan is not None and plan.read < plan.sent:
            self.runtime.stream_synchronize(self._stage_link[0].stream)

    @staticmethod
    def original(weights, block):
        prefix = f'b{block}.expert_'
        return tuple(weights.ptr(prefix + key) for key in ('w1', 'w1_scale', 'w2', 'w2_scale'))

    def banks(self, weights, block, ids, pairs, glue):
        """Bring this batch's experts into the pool and rewrite ``ids`` to slots.

        A block without a cache, or a batch over ``limit``, keeps its IDs.
        """
        cache = self.caches.get(block)
        if not self._pool_valid or cache is None or pairs > self.limit:
            return self.original(weights, block)
        self.finish_batch()
        self._settle(glue)
        self._vacant = 0
        base, source = cache
        # One stream uses the pool at a time: a caller off stream zero orders
        # itself against it. Never expose remapped IDs without the matching
        # copy or reuse potentially partial metadata.
        try:
            glue.promote_experts(ids, self.state, source, self.pool[0], self.keys, self.slots,
                                 pairs, self.vectors, base)
        except BaseException:
            self._invalidate()
            raise
        return self.pool

    def sorted_banks(self, weights, block, ws, max_chunks, glue, *, exact=False) -> Iterator[tuple[tuple[int, ...], int]]:
        """Yield (bank, chunk experts) that together cover a batch sorted by expert.

        Launch everything that reads a bank before asking for the next one,
        and add the CPU's share with ``add_sums``.
        """
        cache = self.caches.get(block)
        if not self._pool_valid or cache is None:
            yield self.original(weights, block), ws['chunk_expert']
            return

        def split(table):
            glue.split_chunks(ws['chunk_expert'], ws['chunk_count'], table, ws['chunk_pooled'], ws['chunk_host'],
                              max_chunks)

        plan = self._staged
        if plan is None or plan.routed is None:
            if self.cpu is not None:
                raise RuntimeError(f"block {block} of a prompt has no plan for its missing experts")
            split(self.state + 4 * (1 + cache[0]))
            yield self.pool, ws['chunk_pooled']
            yield self.original(weights, block), ws['chunk_host']
            return
        pooled, first, batch = self._stage_tables[1] + plan.tables * self._stage_row * 4, len(plan.parts), self._stage_batch
        missing = self._plan_block(block, ws, glue, in_order=False, exact=exact)
        for start in range(0, len(missing), batch):
            part = missing[start:start + batch]
            at = len(plan.parts) % STAGE_PARTS * batch
            slots = plan.ring[at:at + len(part)]
            lookup = np.zeros(self.experts, np.int32)
            lookup[part] = slots + 1
            plan.parts.append((cache[1], self._table(lookup, slots, part)))
        self._send_parts()
        split(pooled)
        yield self.pool, ws['chunk_pooled']
        _, copied, read = self._stage_link
        for part in range(first, len(plan.parts)):
            split(plan.parts[part][1])
            self.runtime.stream_wait_event(glue.stream, copied[part % STAGE_PARTS])
            yield self.pool, ws['chunk_pooled']
            self.runtime.event_record(read[part % STAGE_PARTS], glue.stream)
            plan.read = part + 1
            self._send_parts()

    @property
    def mapped_bytes(self) -> int:
        return self._owner_bytes

    def mapped_both(self, size: int, *, coherent: bool = False) -> tuple[int, int]:
        """Pin ``size`` bytes of host memory and return (host, device) pointers."""
        host = self.runtime.host_malloc(size, coherent=True) if coherent else self.runtime.host_malloc(size)
        self._owners.append(host)
        self._owner_bytes += int(size)
        device = self.runtime.host_get_device_pointer(host)
        self._host_of[device] = host
        return host, device

    def allocate_ahead(self, sizes: Iterable[int]) -> None:
        """Get the host memory that ``mapped`` will hand out while the model is read.

        ROCm asks for pages of 2 MB. Once the file cache has filled and fragmented the memory, Linux has to move
        other pages for each of them, and the driver stops the GPU's queues whenever a page of an earlier bank moves.
        """
        for size in sizes:
            self._ahead.setdefault(size, []).append(self.mapped_both(size)[1])

    def mapped(self, size: int) -> int:
        ahead = self._ahead.get(size)
        return ahead.pop() if ahead else self.mapped_both(size)[1]

    @property
    def hot_block_count(self) -> int:
        return len(self._hot_blocks)

    def next_hot_block(self) -> int | None:
        """The hot expert bank to spill next, or None when every bank is cold."""
        return self._hot_blocks[-1] if self._hot_blocks else None

    def demote(self, weights, block: int) -> bool:
        """Move one whole expert bank from device memory to mapped host memory.

        The copy and pointer swap are ordered so a failed mapping or copy leaves
        the device bank intact. The block then reads through its host mapping;
        it joins the shared promotion pool only while that pool's metadata is
        known valid.
        """
        block = int(block)
        if block not in self._hot_blocks:
            return False
        prefix = f'b{block}.expert_'
        names = tuple(prefix + key for key in ('w1', 'w1_scale', 'w2', 'w2_scale'))
        sizes = [int(weights.sizes.get(name, 0) or 0) for name in names]
        sources = [int(weights.ptrs.get(name, 0) or 0) for name in names]
        if any(not size or not source for size, source in zip(sizes, sources)):
            return False
        start = len(self._owners)
        placed: list[tuple[int, int]] = []
        try:
            for size in sizes:
                placed.append(self.mapped_both(size))
            self.runtime.stream_synchronize(0)
            for source, size, (host, _device) in zip(sources, sizes, placed):
                self.runtime.memcpy(host, source, size, MemcpyKind.DEVICE_TO_HOST)
        except BaseException:
            added_sizes = sizes[:len(self._owners) - start]
            while len(self._owners) > start:
                host = self._owners.pop()
                self._owner_bytes -= added_sizes.pop()
                try:
                    self.runtime.host_free(host)
                except Exception:
                    pass
            raise
        # Publish the complete replacement before retiring any old storage. A
        # failed free then leaves valid mapped pointers in place instead of a
        # table that still names an allocation that is already gone.
        for name, size, (_host, device) in zip(names, sizes, placed):
            weights.ptrs[name] = device
            weights.sizes[name] = size
        self._hot_blocks.remove(block)
        self.cold.add(block)
        if self._pool_valid and self.pool and self.slots:
            base = self._next_cache_base
            self._next_cache_base += self.experts
            self.caches[block] = base, tuple(device for _host, device in placed)
        failures = []
        for source in sources:
            try:
                weights.allocator.free(source)
            except BaseException as error:  # Ownership of this old allocation is now uncertain.
                failures.append((source, error))
        if failures:
            source, error = failures[0]
            raise RuntimeError(
                f"moved expert bank {block} to host memory but could not retire old allocation "
                f"{source}; {len(failures)} of {len(sources)} old allocations remain unretired"
            ) from error
        return True

    def close(self) -> None:
        if self._owners:
            self.runtime.stream_synchronize(0)
        if self.cpu is not None:
            self.runtime.device_synchronize()
            self.cpu.close()
            self.cpu = None
        self._pool_valid = False
        self._staged = None
        if self._stage_link is not None:
            link, copied, read = self._stage_link
            self._stage_link = None
            self.runtime.stream_synchronize(link.stream)
            for event in copied + read:
                self.runtime.event_destroy(event)
            self.runtime.stream_destroy(link.stream)
        self.caches.clear()
        self._hot_blocks.clear()
        while self._owners:
            self.runtime.host_free(self._owners[-1])
            self._owners.pop()
        self._owner_bytes = 0
