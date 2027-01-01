"""Owner-local reuse of immutable, resource-free GGUF launch decisions."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from typing import Iterator, TypeVar

_Decision = TypeVar('_Decision')


class ActivationRows:
    """Room for the FP16 copy of a product's activation rows and a scale for each, one per stream.

    It grows to the largest product and then holds only that. A launch fills it and reads it, and the next one on the
    stream overwrites it.
    """

    def __init__(self) -> None:
        self._rooms: dict[int, tuple[object, int]] = {}
        self._buffers: list[tuple[object, object]] = []
        self._recorded: set[int] = set()  # Streams whose room a recording names.

    def room(self, rows: int, stride: int, *, stream: int, runtime) -> tuple[int, int]:
        """Where ``rows`` FP16 rows go that start ``stride`` values apart, and where their FP32 scales go."""

        from hipengine.core.memory import free, malloc

        stream = int(stream)
        recording = bool(stream) and runtime.stream_is_capturing(stream)
        head = (4 * int(rows) + 255) // 256 * 256
        needed = head + 2 * int(rows) * int(stride)
        buffer, size = self._rooms.get(stream, (None, 0))
        if needed > size:
            if buffer is not None and not recording and stream not in self._recorded:
                # Launches that read the old one may still be waiting.
                runtime.stream_synchronize(stream) if stream else runtime.device_synchronize()
                self._buffers = [entry for entry in self._buffers if entry[0] is not buffer]
                del self._rooms[stream]
                free(buffer, runtime=runtime)
            buffer = malloc(needed, runtime=runtime)
            self._buffers.append((buffer, runtime))
            self._rooms[stream] = buffer, needed
            self._recorded.discard(stream)
        if recording:
            self._recorded.add(stream)
        return buffer.ptr + head, buffer.ptr

    def close(self) -> None:
        from hipengine.core.memory import free

        self._rooms.clear()
        self._recorded.clear()
        while self._buffers:
            buffer, runtime = self._buffers.pop()
            free(buffer, runtime=runtime)


class LaunchDecisionOwner:
    """Bounded decision interning after normal policy/resource resolution.

    This is not a dispatch cache: callers must resolve current policy and live
    resource availability before submitting a resource-free frozen decision.
    """

    def __init__(
        self,
        *,
        capacity: int = 256,
        production: bool = False,
        pack8_c1: tuple[str, str] | None = None,
        selected_moe_down: tuple[str, str, str, int, int] | None = None,
    ) -> None:
        self.production = bool(production)
        self.pack8_c1 = pack8_c1
        self.selected_moe_down = selected_moe_down
        if capacity <= 0:
            raise ValueError('launch decision capacity must be positive')
        self._capacity = int(capacity)
        self._generation: int | None = None
        self._decisions: OrderedDict[object, object] = OrderedDict()
        self._lock = RLock()
        self.activation_rows = ActivationRows()

    def close(self) -> None:
        """Free what its launches have allocated. They allocate it again when they need it."""

        self.activation_rows.close()

    def __len__(self) -> int:
        with self._lock:
            return len(self._decisions)

    def intern(self, decision: _Decision) -> _Decision:
        generation = int(decision.registry_generation)
        with self._lock:
            if generation != self._generation:
                self._decisions.clear()
                self._generation = generation
            key = (type(decision), decision)
            existing = self._decisions.get(key)
            if existing is not None:
                self._decisions.move_to_end(key)
                return existing
            self._decisions[key] = decision
            if len(self._decisions) > self._capacity:
                self._decisions.popitem(last=False)
            return decision


_owner: ContextVar[LaunchDecisionOwner | None] = ContextVar(
    'gguf_launch_decision_owner', default=None,
)


@contextmanager
def launch_decision_session(owner: LaunchDecisionOwner | None) -> Iterator[None]:
    """Bind one profile owner's decisions for this execution context only."""
    token = _owner.set(owner)
    try:
        yield
    finally:
        _owner.reset(token)


def pack8_c1_variant(backend: str, rows: int, in_features: int) -> str | None:
    """Resolve the bound single-row pack8 schedule, never a process default."""
    owner = _owner.get()
    if rows != 1 or in_features < 1024 or owner is None or owner.pack8_c1 is None:
        return None
    target, variant = owner.pack8_c1
    return variant if target == backend else None


def selected_moe_down_variant(
    backend: str,
    quant_key: str,
    *,
    in_features: int,
    out_features: int,
) -> str | None:
    """Resolve the bound production selected-MoE down GEMV by capability."""
    owner = _owner.get()
    if owner is None or owner.selected_moe_down is None:
        return None
    target, variant, bound_quant, in_align, out_align = owner.selected_moe_down
    if target != backend or bound_quant != quant_key:
        return None
    if int(in_features) <= 0 or int(out_features) <= 0:
        return None
    if int(in_align) > 0 and int(in_features) % int(in_align):
        return None
    if int(out_align) > 0 and int(out_features) % int(out_align):
        return None
    return variant


def launch_decision_owner() -> LaunchDecisionOwner | None:
    """The owner that is bound in this context."""

    return _owner.get()


def own_launch_decision(decision: _Decision) -> _Decision:
    """Reuse equal immutable decisions, never launch-local resident bindings."""
    owner = _owner.get()
    return decision if owner is None else owner.intern(decision)


def production_profile_enabled() -> bool:
    """Whether the active profile owner admits production-only arithmetic."""

    owner = _owner.get()
    return owner is not None and bool(owner.production)


def production_or_unprofiled_enabled() -> bool:
    """Allow production routes for production owners and unbound direct calls.

    Strict profile owners bind ``production=False`` and keep exact owners;
    direct callers without a profile owner retain the backend-qualified
    behavior that predates profile binding.
    """

    owner = _owner.get()
    return owner is None or bool(owner.production)


def capability_variant(
    policies: object,
    quant_key: str,
    *,
    in_features: int,
    out_features: int,
) -> str | None:
    """Resolve an aligned capability variant, failing closed on any miss."""

    if not isinstance(policies, Mapping):
        return None
    policy = policies.get(str(quant_key))
    if not isinstance(policy, Mapping):
        return None
    variant = policy.get("variant")
    if not isinstance(variant, str) or not variant:
        return None
    in_f = int(in_features)
    out_f = int(out_features)
    if in_f <= 0 or out_f <= 0:
        return None
    in_align = int(policy.get("in_features_align", 0) or 0)
    out_align = int(policy.get("out_features_align", 0) or 0)
    if in_align > 0 and in_f % in_align:
        return None
    if out_align > 0 and out_f % out_align:
        return None
    return variant


def capability_allows_dense_f32_pair(
    capability: object,
    *,
    rows: int,
    in_features: int,
    out_features: int,
    out_features_b: int,
) -> bool:
    """Admit the dense F32 alpha/beta pair by its kernel capability."""

    if not isinstance(capability, Mapping) or not capability:
        return False
    row_count = int(rows)
    rows_min = int(capability.get("rows_min", 0) or 0)
    rows_max = int(capability.get("rows_max", 0) or 0)
    if rows_min <= 0 or row_count < rows_min or (rows_max > 0 and row_count > rows_max):
        return False
    if int(in_features) <= 0 or int(out_features) <= 0 or int(out_features_b) <= 0:
        return False
    if bool(capability.get("out_features_equal", False)) and int(out_features) != int(out_features_b):
        return False
    return True
