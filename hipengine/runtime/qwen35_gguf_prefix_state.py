"""Cache-owned prefix-state snapshots for GGUF hybrid resident sessions.

One exact 256-token KV boundary needs the paired per-layer GDN Conv and
recurrent state copied out of the live session so a later request can resume
from it. The pooled arena that backs those copies and the snapshot that owns
them live here, independent of the runner, so the capture transaction can be
exercised on CPU.

Boundary admission, KV-block ownership, and dirty packed-state checks belong to
the resident session that calls :meth:`Qwen35GGUFPrefixStateSnapshot.capture`;
this module only owns the device-side copy transaction and its cleanup.
"""

from __future__ import annotations

from dataclasses import dataclass

from hipengine.core.dtype import DType
from hipengine.core.hip import HipMemcpyKind, HipRuntime
from hipengine.core.memory import DeviceBuffer, DeviceMemoryArena, free

# Snapshot views are carved from one arena with its own alignment, so capacity
# planning rounds every per-layer state to this boundary instead of summing raw
# byte counts.
_ARENA_ALIGNMENT_BYTES = 4096
_MIN_ARENA_BYTES = 4096


def _snapshot_arena_capacity(
    conv_states: tuple[DeviceBuffer | None, ...],
    recurrent_states: tuple[DeviceBuffer | None, ...],
) -> int:
    if len(conv_states) != len(recurrent_states):
        raise ValueError(
            "GGUF prefix snapshot requires one Conv and one GDN state per"
            f" layer: got {len(conv_states)} Conv and"
            f" {len(recurrent_states)} GDN states"
        )
    arena_capacity = 0
    for layer_id, (conv_state, recurrent_state) in enumerate(
        zip(conv_states, recurrent_states)
    ):
        if (conv_state is None) != (recurrent_state is None):
            raise ValueError(
                f"GGUF prefix snapshot partial linear state at layer {layer_id}"
            )
        if conv_state is None:
            continue
        assert recurrent_state is not None
        for nbytes in (int(conv_state.nbytes), int(recurrent_state.nbytes)):
            arena_capacity += (
                (nbytes + _ARENA_ALIGNMENT_BYTES - 1) // _ARENA_ALIGNMENT_BYTES
            ) * _ARENA_ALIGNMENT_BYTES
    return arena_capacity


def _pool_capacity(nbytes: int) -> int:
    """Free-list key: the owner size ``acquire`` will allocate for a request.

    ``DeviceMemoryArena`` rounds its owner up to the arena alignment, so a
    request for an unaligned size must be rounded the same way before it is
    used as a bucket key. Keying the lookup on the raw request while
    ``release`` stored the rounded ``capacity_bytes`` meant an unaligned
    capture never found its own arena and allocated a fresh one every time.
    """

    size = max(1, int(nbytes))
    units = (size + _ARENA_ALIGNMENT_BYTES - 1) // _ARENA_ALIGNMENT_BYTES
    return units * _ARENA_ALIGNMENT_BYTES


class _GGUFPrefixSnapshotArenaPool:
    """Recycle whole snapshot arenas so a steady-state capture is memcpy-only.

    A capture used to ``malloc`` one buffer per GDN conv and recurrent state -
    ~54 allocations on a 27-GDN-layer model - plus a device sync, and paid that
    on every eligible turn whether or not the snapshot was ever reused. The
    state geometry is identical for every snapshot of a given model, so the
    arena from an evicted snapshot fits the next capture exactly. Retaining a
    few makes the common capture zero-allocation; the cost was never the
    copying.
    """

    def __init__(self, runtime: HipRuntime, *, max_retained: int = 4) -> None:
        self.runtime = runtime
        self.max_retained = max(0, int(max_retained))
        self._free: dict[int, list[DeviceMemoryArena]] = {}
        # Arenas whose queued copies have not provably retired. They are never
        # recycled - a later acquire would overwrite live device memory - and
        # never freed until their capture stream is known to be idle.
        self._quarantine: list[tuple[DeviceMemoryArena, int]] = []
        self.acquires = 0
        self.arena_allocations = 0
        self.closed = False

    def acquire(self, nbytes: int) -> DeviceMemoryArena:
        if self.closed:
            raise RuntimeError("prefix snapshot arena pool is closed")
        capacity = _pool_capacity(nbytes)
        self.acquires += 1
        bucket = self._free.get(capacity)
        if bucket:
            arena = bucket.pop()
            arena.rewind()
            return arena
        self.arena_allocations += 1
        # Allocate with the alignment the bucket key was computed from, so a
        # released arena always lands back in the bucket its next request reads.
        return DeviceMemoryArena.create(
            capacity, runtime=self.runtime, alignment=_ARENA_ALIGNMENT_BYTES
        )

    def release(self, arena: DeviceMemoryArena) -> None:
        """Take an arena back, or free it when the retention budget is full.

        The bucket is the arena's own rounded owner size, which is exactly what
        ``acquire`` computes for a request of the same size.
        """

        if any(held is arena for held, _stream in self._quarantine):
            raise RuntimeError("cannot release a quarantined prefix snapshot arena")
        if self.closed or arena.closed:
            if not arena.closed:
                arena.close()
            return
        bucket = self._free.setdefault(int(arena.capacity_bytes), [])
        if len(bucket) >= self.max_retained:
            arena.close()
            return
        arena.rewind()
        bucket.append(arena)

    def quarantine(self, arena: DeviceMemoryArena, *, stream: int = 0) -> None:
        """Retain an arena whose queued copies may not have retired yet.

        A quarantined arena is never recycled and never freed by :meth:`release`;
        only :meth:`close` may reclaim it, and only after synchronizing its
        capture stream. That is what keeps a failed retirement sync from turning
        into a device use-after-free or a silent leak.
        """

        if arena.closed:
            return
        if any(held is arena for held, _stream in self._quarantine):
            return
        self._quarantine.append((arena, int(stream)))

    def close(self) -> None:
        # Quarantined arenas may still be read by queued copies, so every
        # capture stream must retire before any of them is freed. A failed
        # synchronization leaves the quarantine, the retained arenas, and
        # ``closed`` untouched, so a later close retries the whole teardown
        # instead of leaking or recycling an unsafe arena.
        self._retire_quarantine()
        if self.closed:
            return
        self.closed = True
        for bucket in self._free.values():
            for arena in bucket:
                arena.close()
        self._free.clear()

    def _retire_quarantine(self) -> None:
        if not self._quarantine:
            return
        streams: list[int] = []
        for _arena, stream in self._quarantine:
            if stream not in streams:
                streams.append(stream)
        for stream in streams:
            _synchronize(self.runtime, stream)
        for arena, _stream in list(self._quarantine):
            if not arena.closed:
                arena.close()
        self._quarantine.clear()

    @property
    def device_allocations(self) -> tuple[tuple[int, int], ...]:
        """Idle and quarantined owners; checked-out snapshot arenas are excluded."""
        arenas = [arena for bucket in self._free.values() for arena in bucket]
        arenas.extend(arena for arena, _stream in self._quarantine)
        return tuple(sorted({
            (int(arena.owner.ptr), int(arena.owner.nbytes))
            for arena in arenas if not arena.closed
        }))

    def trim_idle(self, max_bytes: int) -> int:
        """Fit held owners to a byte bound by freeing only idle arenas.

        Quarantined owners consume allowance but cannot be reclaimed here.
        """
        if int(max_bytes) < 0:
            raise ValueError("idle arena byte bound must be non-negative")
        quarantined_bytes = sum(int(arena.capacity_bytes)
                                for arena, _stream in self._quarantine if not arena.closed)
        idle_allowance = max(0, int(max_bytes) - quarantined_bytes)
        total = sum(int(arena.capacity_bytes)
                    for bucket in self._free.values() for arena in bucket)
        released = 0
        for capacity in sorted(self._free, reverse=True):
            bucket = self._free[capacity]
            while bucket and total > idle_allowance:
                arena = bucket[-1]
                size = int(arena.capacity_bytes)
                arena.close()
                bucket.pop()
                total -= size
                released += size
        return released

    def stats(self) -> dict[str, int]:
        return {
            "acquires": int(self.acquires),
            "arena_allocations": int(self.arena_allocations),
            "retained_arenas": int(sum(len(b) for b in self._free.values())),
            "quarantined_arenas": int(len(self._quarantine)),
        }


@dataclass
class Qwen35GGUFPrefixStateSnapshot:
    """Cache-owned device snapshot for one exact GGUF hybrid-state boundary."""

    runtime: HipRuntime
    runner: object
    kv_storage_dtype: DType
    kv_storage_layout: str
    position: int
    block_ids: tuple[int, ...]
    backing: object
    layer_conv_states: tuple[DeviceBuffer | None, ...]
    layer_recurrent_states: tuple[DeviceBuffer | None, ...]
    closed: bool = False
    # When the state came from one pooled arena, the views are non-owning and
    # the arena is returned to the pool on close instead of freed per buffer.
    arena: DeviceMemoryArena | None = None
    arena_pool: "_GGUFPrefixSnapshotArenaPool | None" = None

    @classmethod
    def reserve(
        cls,
        *,
        runtime: HipRuntime,
        runner: object,
        kv_storage_dtype: DType,
        kv_storage_layout: str,
        position: int,
        block_ids: tuple[int, ...],
        backing: object,
        layer_conv_states: tuple[DeviceBuffer | None, ...],
        layer_recurrent_states: tuple[DeviceBuffer | None, ...],
        arena_pool: _GGUFPrefixSnapshotArenaPool,
    ) -> "Qwen35GGUFPrefixStateSnapshot":
        """Allocate a pooled snapshot slot for in-kernel boundary capture.

        No copies are issued: the caller's prefill kernels write directly into
        the returned per-layer views at the boundary token. The snapshot must
        be committed with :meth:`finish` or released with :meth:`abort` once
        the prefill call returns or fails.
        """

        conv_states = tuple(layer_conv_states)
        recurrent_states = tuple(layer_recurrent_states)
        if arena_pool is None:
            raise ValueError("GGUF prefix snapshot requires an arena pool")
        arena_capacity = _snapshot_arena_capacity(conv_states, recurrent_states)
        arena = arena_pool.acquire(max(_MIN_ARENA_BYTES, arena_capacity))
        conv_backups: list[DeviceBuffer | None] = []
        recurrent_backups: list[DeviceBuffer | None] = []
        try:
            for conv_state, recurrent_state in zip(conv_states, recurrent_states):
                if conv_state is None:
                    conv_backups.append(None)
                    recurrent_backups.append(None)
                    continue
                assert recurrent_state is not None
                conv_backups.append(arena.allocate(int(conv_state.nbytes)))
                recurrent_backups.append(arena.allocate(int(recurrent_state.nbytes)))
        except BaseException:
            # No kernels or copies were submitted from reserve itself.
            arena_pool.release(arena)
            raise
        return cls(
            runtime=runtime,
            runner=runner,
            kv_storage_dtype=kv_storage_dtype,
            kv_storage_layout=str(kv_storage_layout),
            position=int(position),
            block_ids=tuple(int(block_id) for block_id in block_ids),
            backing=backing,
            layer_conv_states=tuple(conv_backups),
            layer_recurrent_states=tuple(recurrent_backups),
            arena=arena,
            arena_pool=arena_pool,
        )

    def finish(self, *, stream: int = 0) -> "Qwen35GGUFPrefixStateSnapshot":
        """Retire the boundary writes and return this snapshot as committed.

        The in-kernel writes are asynchronous, so the snapshot is only safe to
        publish or recycle after the prefill stream retires. A failed retirement
        quarantines the arena in the pool rather than freeing memory that may
        still be written by queued kernels.
        """

        if self.closed:
            raise RuntimeError("GGUF prefix snapshot is closed")
        try:
            _synchronize(self.runtime, stream)
        except BaseException:
            arena = self.arena
            if arena is not None and self.arena_pool is not None:
                self.arena_pool.quarantine(arena, stream=int(stream))
                self.arena = None
            self.closed = True
            raise
        return self

    def abort(self, *, stream: int = 0) -> None:
        """Retire any queued boundary writes and release the reserved arena."""

        if self.closed:
            return
        try:
            _synchronize(self.runtime, stream)
        except BaseException:
            arena = self.arena
            if arena is not None and self.arena_pool is not None:
                self.arena_pool.quarantine(arena, stream=int(stream))
                self.arena = None
            self.closed = True
            raise
        self.close()

    @classmethod
    def capture(
        cls,
        *,
        runtime: HipRuntime,
        runner: object,
        kv_storage_dtype: DType,
        kv_storage_layout: str,
        position: int,
        block_ids: tuple[int, ...],
        backing: object,
        layer_conv_states: tuple[DeviceBuffer | None, ...],
        layer_recurrent_states: tuple[DeviceBuffer | None, ...],
        arena_pool: _GGUFPrefixSnapshotArenaPool,
        stream: int = 0,
    ) -> "Qwen35GGUFPrefixStateSnapshot":
        """Copy one boundary's paired linear state into a pooled arena.

        ``runner`` is stored only as snapshot identity: this call never looks up
        a session or runner method. The caller has already admitted the boundary
        and owns the KV blocks.

        Failure is fail-closed on device memory. Copies are issued asynchronously,
        so once a copy may have been submitted the arena cannot return to the pool
        until those copies retire: the cleanup path synchronizes first and
        releases second. If that cleanup synchronization itself fails, the arena
        is quarantined in ``arena_pool`` instead of released: it is never recycled
        and never freed until a later pool ``close()`` synchronizes the capture
        stream. The original capture failure is re-raised with a note recording
        that decision.
        """

        conv_states = tuple(layer_conv_states)
        recurrent_states = tuple(layer_recurrent_states)
        if len(conv_states) != len(recurrent_states):
            raise ValueError(
                "GGUF prefix snapshot requires one Conv and one GDN state per"
                f" layer: got {len(conv_states)} Conv and"
                f" {len(recurrent_states)} GDN states"
            )
        if arena_pool is None:
            raise ValueError("GGUF prefix snapshot requires an arena pool")
        arena_capacity = 0
        for conv_state, recurrent_state in zip(conv_states, recurrent_states):
            if conv_state is None or recurrent_state is None:
                continue
            for nbytes in (int(conv_state.nbytes), int(recurrent_state.nbytes)):
                arena_capacity += (
                    (nbytes + _ARENA_ALIGNMENT_BYTES - 1) // _ARENA_ALIGNMENT_BYTES
                ) * _ARENA_ALIGNMENT_BYTES
        arena = arena_pool.acquire(max(_MIN_ARENA_BYTES, arena_capacity))
        conv_backups: list[DeviceBuffer | None] = []
        recurrent_backups: list[DeviceBuffer | None] = []
        copies_submitted = False
        try:
            for layer_id, (conv_state, recurrent_state) in enumerate(
                zip(conv_states, recurrent_states)
            ):
                if (conv_state is None) != (recurrent_state is None):
                    raise ValueError(
                        f"GGUF prefix snapshot partial linear state at layer {layer_id}"
                    )
                if conv_state is None:
                    conv_backups.append(None)
                    recurrent_backups.append(None)
                    continue
                assert recurrent_state is not None
                conv_backup = arena.allocate(int(conv_state.nbytes))
                recurrent_backup = arena.allocate(int(recurrent_state.nbytes))
                conv_backups.append(conv_backup)
                recurrent_backups.append(recurrent_backup)
                # Set before the call: a memcpy that raises may already have
                # enqueued work, and the cleanup path must not skip its sync.
                copies_submitted = True
                runtime.memcpy_async(
                    conv_backup.ptr,
                    conv_state.ptr,
                    conv_state.nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                    int(stream),
                )
                runtime.memcpy_async(
                    recurrent_backup.ptr,
                    recurrent_state.ptr,
                    recurrent_state.nbytes,
                    HipMemcpyKind.DEVICE_TO_DEVICE,
                    int(stream),
                )
            _synchronize(runtime, stream)
        except BaseException as failure:
            if copies_submitted:
                try:
                    _synchronize(runtime, stream)
                except BaseException as sync_failure:
                    arena_pool.quarantine(arena, stream=int(stream))
                    failure.add_note(
                        "GGUF prefix snapshot arena quarantined: copies may already"
                        " be queued and the cleanup synchronization failed, so the"
                        " pool retains the arena and frees it only after a later"
                        " close synchronizes the capture stream"
                    )
                    raise failure from sync_failure
            arena_pool.release(arena)
            raise
        return cls(
            runtime=runtime,
            runner=runner,
            kv_storage_dtype=kv_storage_dtype,
            kv_storage_layout=str(kv_storage_layout),
            position=int(position),
            block_ids=tuple(int(block_id) for block_id in block_ids),
            backing=backing,
            layer_conv_states=tuple(conv_backups),
            layer_recurrent_states=tuple(recurrent_backups),
            arena=arena,
            arena_pool=arena_pool,
        )

    @property
    def device_allocations(self) -> tuple[tuple[int, int], ...]:
        """Owning device pointer/byte pairs, including arena padding once."""
        if self.closed:
            return ()
        if self.arena is not None:
            owner = self.arena.owner
            return ((int(owner.ptr), int(owner.nbytes)),)
        return tuple(sorted({
            (int(buffer.ptr), int(buffer.nbytes))
            for buffer in (*self.layer_conv_states, *self.layer_recurrent_states)
            if buffer is not None
        }))

    @property
    def nbytes(self) -> int:
        return sum(
            int(buffer.nbytes)
            for buffer in (*self.layer_conv_states, *self.layer_recurrent_states)
            if buffer is not None
        )

    def close(self) -> None:
        if self.closed:
            return
        if self.arena is not None:
            # Arena-backed: the per-layer buffers are views into one owning
            # allocation, so freeing them individually would be a double free.
            if self.arena_pool is not None:
                self.arena_pool.release(self.arena)
            else:
                self.arena.close()
        else:
            for buffer in reversed(
                (*self.layer_conv_states, *self.layer_recurrent_states)
            ):
                if buffer is not None:
                    free(buffer, runtime=self.runtime)
        self.closed = True


def _synchronize(runtime: HipRuntime, stream: int) -> None:
    """Retire queued copies on the capture stream, or device-wide for stream 0."""

    if int(stream):
        runtime.stream_synchronize(int(stream))
    else:
        runtime.device_synchronize()
