"""Placement and lifetime of NemoChonk's strip-major MXFP4 expert banks."""

from __future__ import annotations

import ctypes
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.host_x86.mxfp4_experts import (
    MAIL_TOKENS, HostExperts, flip_down, mail_bytes, supports_experts,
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
# Host memory left for the page cache, the process and everything else.
_HOST_MARGIN = 8 << 30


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


def plan_runtime(*, context: int, slots: int, target_page: int, draft_page: int,
                 state_bytes: int, pool_bytes: int, prefix_contexts: int,
                 bank_bytes: int, spare: int) -> RuntimePlan:
    """Reserve live pages before placing experts. Only spare space buys extra prefixes.

    ``spare`` is free VRAM after budgeting all banks and the embedding. Keep
    the old 5.5 GiB short-context floor, of which 1 GiB can hold state and KV.
    The rest covers bounded prefill, draft workspace, head and repacking.
    """
    pages = (context + KV_PAGE_SIZE - 1) // KV_PAGE_SIZE
    wanted = pool_page_count(pages, max(slots, prefix_contexts) * pages, pool_bytes, target_page)
    live = min(slots * pages, wanted)
    workspace = 9 << 29
    floor = max(2 * bank_bytes, 11 << 29)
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


@dataclass
class _StagedPrompt:
    """Copies of one prompt batch."""

    lookup: np.ndarray  # slot + 1 of every expert, 0 for those to copy
    ring: np.ndarray  # slots that carry them
    parts: list[tuple[int, ...]] = field(default_factory=list)  # source bank of each part, in order
    by_block: dict[int, range] = field(default_factory=dict)
    sent: int = 0
    read: int = 0


@dataclass(frozen=True)
class _CpuShare:
    """What ties a block's GPU kernels to the experts the CPU computes for it."""

    bank: tuple[int, ...]
    mail: int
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
        self.host, self.device = residency.mapped_both(size, coherent=True)
        ctypes.memset(self.host, 0, size)
        # A kernel that waited in vain sets the third word of its mail.
        self.failed = np.ndarray((len(blocks),), np.uint32, (ctypes.c_char * size).from_address(self.host),
                                 offset=8, strides=(self.stride,))
        self.engine = HostExperts(latent=latent, hidden=spec.expert_hidden_dim, top_k=top_k, activation=activation)
        # Per block: its copies are chosen, and have landed.
        self.events = [(runtime.event_create(), runtime.event_create()) for _ in blocks]
        self.sequence = 0
        self.last_copy: int | None = None
        self.copied: set[int] = set()

    def close(self) -> None:
        self.engine.close()
        for pair in self.events:
            for event in pair:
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
        self.limit = 0
        self.state = 0
        self.pool: tuple[int, ...] = ()
        # A promotion failure may leave the shared slot metadata partial. Until
        # it is rebuilt, no block may join the pool again.
        self._pool_valid = False
        self._hot_blocks: list[int] = []
        self._owner_bytes = 0
        self._all_blocks: list[int] = []
        self.experts = 0
        self._next_cache_base = 0
        self._stage_batch = 0
        self._stage_tables = 0
        # Copy stream with its launcher, and two events per part: copied, read.
        self._stage_link: tuple[Any, list[int], list[int]] | None = None
        self._staged: _StagedPrompt | None = None
        # While set, second matrices in host memory lie in the CPU's column layout.
        self.cpu: _CpuExperts | None = None
        self._cpu_copies = 0
        self._host_of: dict[int, int] = {}

    @staticmethod
    def _state_bytes(keys: int, slots: int) -> int:
        # Clock, lookup, owner and last use of each slot, misses of one batch,
        # heat of each expert and when it was last brought up to date.
        return 4 * (1 + 3 * keys + 2 * slots + MAX_POOL_PAIRS)

    def plan(self, blocks: list[int], *, bank_bytes: int, budget: int,
             experts: int = 0, top_k: int = 1, host_budget: int | None = None) -> None:
        # Early layers had the least reuse in W7900 code, prose and JSON traces,
        # so they keep whole banks.
        self.slots = 0
        count = len(blocks)
        hot = min(count, max(0, budget // bank_bytes))
        if hot < count and experts:
            expert = bank_bytes // experts
            # Spill twice the shortfall. The pool then holds about half of the
            # experts that compete for it, enough for recency to choose well.
            shortfall = count * bank_bytes - max(0, budget)
            cold = min(count, -(-2 * shortfall // bank_bytes))
            if host_budget is not None:
                cold = min(cold, max(count - hot, host_budget // bank_bytes))
            while cold >= count - hot:
                # The shared metadata covers every bank so an on-demand
                # demotion can join the pool without growing it.
                spare = budget - (count - cold) * bank_bytes - self._state_bytes(count * experts, 0)
                slots = min(cold * experts, max(0, spare) // (expert + 8))
                if slots >= top_k:
                    hot, self.slots = count - cold, slots
                    break
                cold -= 1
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
        self._stage_batch = min(STAGE_BATCH, slots // (4 * STAGE_PARTS))
        if self._stage_batch >= 8:
            self._stage_tables = weights.allocator.alloc(
                len(self._all_blocks or self.cold) * -(-experts // self._stage_batch) * self._stage_row * 4)
        self._pool_valid = True
        self._attach_cpu(weights)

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
        self._shape = self.experts, latent, hidden
        for _, source in self.caches.values():
            self._flip(source, pack=True)
        self.cpu = _CpuExperts(self, blocks, spec, activation)

    def _flip(self, bank: tuple[int, ...], *, pack: bool) -> None:
        flip_down(self._host_of[bank[2]], *self._shape, pack=pack)

    def _invalidate(self) -> None:
        """Stop using the pool. Kernels read the banks in host memory again."""
        self._pool_valid = False
        if self.cpu is not None:
            self.runtime.device_synchronize()
            self.cpu.close()
            self.cpu = None
            for _, source in self.caches.values():
                self._flip(source, pack=False)
        self.caches.clear()

    def share(self, block: int, ws, tokens: int, glue) -> _CpuShare | None:
        """Split a small batch's experts between the pool and the CPU.

        ``router_ids`` become slots, or -1 for an expert whose sums the CPU
        writes. The kernels skip those, and ``join_experts`` adds them up.
        Returns None if this batch has to bring its experts into the pool.
        """
        cpu, cache = self.cpu, self.caches.get(block)
        if cpu is None or cache is None or tokens > MAIL_TOKENS:
            return None
        if cpu.failed.any():
            raise RuntimeError("the CPU did not deliver an expert in time, so the last output is wrong")
        self.finish_prompt()
        runtime, (base, source) = self.runtime, cache
        link = self._link(glue)
        index = cpu.index[block]
        chosen, landed = cpu.events[index]
        if block in cpu.copied:
            runtime.stream_wait_event(glue.stream, landed)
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
                              PROMOTE_MOST, self.vectors, columns=True)
            runtime.event_record(landed, link.stream)
        except BaseException:
            self._invalidate()
            raise
        cpu.copied.add(block)
        cpu.last_copy = landed
        return _CpuShare(self.pool, cpu.device + mail, cpu.sequence)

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

    def begin_prompt(self, glue) -> None:
        """Get ready to copy the experts that each block of a large batch misses.

        Reading mapped weights inside the expert kernels sends them over the
        link once per chunk of rows and holds waves while it does. Here every
        missing expert crosses once, beside the computation. The coldest slots
        of the pool carry them and are empty afterwards.
        """
        self.finish_prompt()
        if not self._pool_valid or not self._stage_tables:
            return
        self._settle(glue)
        keys, slots, count = self.keys, self.slots, STAGE_PARTS * self._stage_batch
        state = np.empty(self._state_bytes(keys, slots) // 4, np.int32)
        self.runtime.stream_synchronize(glue.stream)
        self.runtime.memcpy(state.ctypes.data, self.state, state.nbytes, MemcpyKind.DEVICE_TO_HOST)
        lookup, owner, stamp = np.split(state[1:1 + keys + 2 * slots], (keys, keys + slots))
        heat, heated = np.split(state[1 + keys + 2 * slots + MAX_POOL_PAIRS:], 2)
        age = (state[0] - stamp).astype(np.uint32).astype(np.float64)
        warmth = np.zeros(slots)
        if self.cpu is not None:
            passes = (state[0] - heated).astype(np.uint32) / len(self.caches)
            warmth = (heat.view(np.float32) * HEAT_KEEP ** passes)[owner - 1]
        ring = np.lexsort((-age, warmth, owner > 0))[:count].astype(np.int32)
        held = owner[ring]
        lookup[held[held > 0] - 1] = 0
        owner[ring] = 0
        stamp[ring] = 0
        # The slots have no owner before anything overwrites them.
        self.runtime.memcpy(self.state, state.ctypes.data, 4 * (1 + keys + 2 * slots), MemcpyKind.HOST_TO_DEVICE)
        self._link(glue)
        self._staged = _StagedPrompt(lookup, ring)

    def prepare_block(self, block: int, ids: int, pairs: int, glue) -> None:
        """Start copying what ``block`` of a prompt misses, now that its routes are known."""
        plan = self._staged
        if plan is None or block in plan.by_block or block not in self.caches:
            return
        routes = np.empty(pairs, np.int32)
        self.runtime.stream_synchronize(glue.stream)
        self.runtime.memcpy(routes.ctypes.data, ids, routes.nbytes, MemcpyKind.DEVICE_TO_HOST)
        used = np.unique(routes)
        experts, batch = self.experts, self._stage_batch
        base, source = self.caches[block]
        missing = used[plan.lookup[base + used] == 0]
        first, rows = len(plan.parts), []
        for start in range(0, len(missing), batch):
            part = missing[start:start + batch]
            at = (first + len(rows)) % STAGE_PARTS * batch
            slots = plan.ring[at:at + len(part)]
            row = np.full(self._stage_row, -1, np.int32)
            row[:experts] = 0
            row[part] = slots + 1
            row[experts:experts + len(part)] = slots
            row[experts + batch:experts + batch + len(part)] = part
            rows.append(row)
        plan.parts += [source] * len(rows)
        plan.by_block[block] = range(first, len(plan.parts))
        if rows:
            table = np.stack(rows)
            self.runtime.memcpy(self._stage_tables + first * self._stage_row * 4, table.ctypes.data, table.nbytes,
                                MemcpyKind.HOST_TO_DEVICE)
            self._send_parts()

    def _send_parts(self) -> None:
        """Queue every copy whose slots have a reader queued before it."""
        plan, (link, copied, read) = self._staged, self._stage_link
        while plan.sent < min(len(plan.parts), plan.read + STAGE_PARTS):
            part, turn = plan.sent, plan.sent % STAGE_PARTS
            plan.sent += 1
            if part >= STAGE_PARTS:
                self.runtime.stream_wait_event(link.stream, read[turn])
            row = self._stage_tables + part * self._stage_row * 4 + self.experts * 4
            link.copy_experts(row, row + self._stage_batch * 4, plan.parts[part], self.pool[0],
                              self.slots, self._stage_batch, self.vectors, columns=self.cpu is not None)
            self.runtime.event_record(copied[turn], link.stream)

    def finish_prompt(self) -> None:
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
        self.finish_prompt()
        self._settle(glue)
        base, source = cache
        # One stream uses the pool at a time: a caller off stream zero orders
        # itself against it. Never expose remapped IDs without the matching
        # copy or reuse potentially partial metadata.
        try:
            glue.promote_experts(ids, self.state, source, self.pool[0], self.keys, self.slots,
                                 pairs, self.vectors, base, columns=self.cpu is not None)
        except BaseException:
            self._invalidate()
            raise
        return self.pool

    def sorted_banks(self, weights, block, ws, max_chunks, glue) -> Iterator[tuple[tuple[int, ...], int]]:
        """Yield (bank, chunk experts) that together cover a batch sorted by expert.

        Launch everything that reads a bank before asking for the next one.
        """
        cache = self.caches.get(block)
        if not self._pool_valid or cache is None:
            yield self.original(weights, block), ws['chunk_expert']
            return
        plan = self._staged
        staged = None if plan is None else plan.by_block.get(block)
        glue.split_chunks(ws['chunk_expert'], ws['chunk_count'], self.state + 4 * (1 + cache[0]),
                          ws['chunk_pooled'], ws['chunk_host'], max_chunks)
        yield self.pool, ws['chunk_pooled']
        if staged is None:
            if self.cpu is not None:
                raise RuntimeError(f"block {block} of a prompt has no plan for its missing experts")
            yield self.original(weights, block), ws['chunk_host']
            return
        _, copied, read = self._stage_link
        for part in staged:
            glue.split_chunks(ws['chunk_expert'], ws['chunk_count'],
                              self._stage_tables + part * self._stage_row * 4,
                              ws['chunk_pooled'], ws['chunk_host'], max_chunks)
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

    def mapped(self, size: int) -> int:
        return self.mapped_both(size)[1]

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
            bank = tuple(device for _host, device in placed)
            if self.cpu is not None:
                self._flip(bank, pack=True)
            self.caches[block] = base, bank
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
