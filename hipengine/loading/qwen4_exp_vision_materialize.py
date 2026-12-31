"""One-layout Qwen4Exp BF16/F32 vision weight materialization."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from hipengine.core.device import Device
from hipengine.core.hip import HipRuntime, get_hip_runtime
from hipengine.core.memory import DeviceBuffer, free, malloc
from hipengine.core.runtime import MemcpyKind
from hipengine.core.tensor import Tensor
from hipengine.loading.materialize import DeviceTensorAllocation
from hipengine.loading.qwen35_gguf_materialize import LAYOUT_DENSE_BF16, LAYOUT_DENSE_F32
from hipengine.loading.qwen4_exp_materialize import (
    Qwen4ExpDeviceWeight,
    Qwen4ExpGGUFWeightSpec,
    materialize_qwen4_exp_raw_weight,
    qwen4_exp_host_payload,
)
from hipengine.loading.qwen4_exp_vision_gguf import Qwen4ExpVisionConfig, Qwen4ExpVisionMap
from hipengine.loading.safetensors import TensorInfo

QWEN4_EXP_VISION_MAX_PATCH_TOKENS = 8192  # 1,920 x 1,088 pixels and a little more, which become 2,048 tokens.
_VISION_SLOT_ALIGNMENT = 256


@dataclass(frozen=True)
class Qwen4ExpVisionResidencyPlan:
    config: Qwen4ExpVisionConfig
    weight_specs: Mapping[str, Qwen4ExpGGUFWeightSpec]
    device_weight_bytes: int

    @property
    def specs(self):
        return tuple(self.weight_specs.values())


@dataclass
class Qwen4ExpVisionResidentWeights:
    plan: Qwen4ExpVisionResidencyPlan
    device_weights: Mapping[str, Qwen4ExpDeviceWeight]
    runtime: HipRuntime
    closed: bool = False

    def weight(self, slot: str) -> Qwen4ExpDeviceWeight:
        if self.closed:
            raise RuntimeError("Qwen4Exp vision weights are closed")
        return self.device_weights[str(slot)]

    def close(self) -> None:
        if self.closed:
            return
        for weight in reversed(tuple(self.device_weights.values())):
            weight.free(runtime=self.runtime)
        self.device_weights = MappingProxyType({})
        self.closed = True


def qwen4_exp_vision_scratch_sizes(
    max_patch_tokens: int = QWEN4_EXP_VISION_MAX_PATCH_TOKENS, *, output_size: int,
) -> dict[str, int]:
    """Device scratch bytes allocated once by ``Qwen4ExpVisionRunner``.

    The runner allocates this scratch at construction, independent of image
    size; peak scratch is therefore fixed for a given ``max_patch_tokens``.
    """

    from hipengine.kernels.hip_gfx1151.vision.hy4_vision import attention_scratch_bytes  # The kernels import this package.

    rows = int(max_patch_tokens)
    if rows <= 0 or rows % 4:
        raise ValueError("Qwen4Exp max_patch_tokens must be a positive multiple of four")
    merged = rows // 4
    f32 = np.dtype(np.float32).itemsize
    i32 = np.dtype(np.int32).itemsize
    hidden = 1_152
    intermediate = 4_304
    return {
        "initial": rows * hidden * f32,
        "norm": rows * hidden * f32,
        "qkv": rows * 3 * hidden * f32,
        "attention": rows * hidden * f32,
        "projected": rows * hidden * f32,
        "ff1": rows * intermediate * f32,
        "gelu": rows * intermediate * f32,
        "ff2": rows * hidden * f32,
        "pos_h": rows * i32,
        "pos_w": rows * i32,
        "merge_input": rows * hidden * f32,
        "merge_hidden": merged * 4 * hidden * f32,
        "merge_output": merged * int(output_size) * f32,
        # Rotated queries, keys and values, and what the attention packs of them.
        "turned": rows * 3 * hidden * f32,
        "packed_heads": attention_scratch_bytes(rows, 16, 72),
        # The operands of a product in half precision: rows, and the largest matrix, packed from BF16.
        "operand": max(rows * intermediate, merged * 4 * hidden) * 2,
        "matrix": 4 * hidden * max(4 * hidden, int(output_size)) * 2,
        # Patch embedding weights (sum, and each temporal frame's weight), position table and bias.
        "patch_weight_sum": hidden * (3 * 16 * 16) * 2,
        "patch_weight0": hidden * (3 * 16 * 16) * 2,
        "patch_weight1": hidden * (3 * 16 * 16) * 2,
        "position": 2304 * hidden * f32,
        "patch_bias": hidden * f32,
    }


def qwen4_exp_vision_scratch_bytes(
    max_patch_tokens: int = QWEN4_EXP_VISION_MAX_PATCH_TOKENS, *, output_size: int,
) -> int:
    return sum(qwen4_exp_vision_scratch_sizes(max_patch_tokens, output_size=output_size).values())


def _vision_layer_groups(
    plan: Qwen4ExpVisionResidencyPlan,
) -> tuple[tuple[tuple[str, Qwen4ExpGGUFWeightSpec], ...], ...]:
    grouped: dict[int, list[tuple[str, Qwen4ExpGGUFWeightSpec]]] = {}
    for slot, spec in plan.weight_specs.items():
        if not slot.startswith("layers."):
            continue
        parts = slot.split(".", 2)
        if len(parts) < 3:
            raise ValueError(f"invalid Qwen4Exp vision layer slot {slot!r}")
        grouped.setdefault(int(parts[1]), []).append((slot, spec))
    if not grouped:
        raise ValueError("Qwen4Exp vision plan has no layer weights")
    layers = sorted(grouped)
    if layers != list(range(len(layers))):
        raise ValueError("Qwen4Exp vision layer indices must be contiguous from zero")
    return tuple(
        tuple(sorted(grouped[index], key=lambda item: item[0])) for index in layers
    )


def _align_up(value: int, alignment: int = _VISION_SLOT_ALIGNMENT) -> int:
    return ((int(value) + alignment - 1) // alignment) * alignment


def qwen4_exp_vision_streaming_device_bytes(
    plan: Qwen4ExpVisionResidencyPlan,
    *,
    max_patch_tokens: int = QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
    include_scratch: bool = True,
) -> int:
    """Device bytes needed by the double-buffered streaming vision path."""

    layers = _vision_layer_groups(plan)
    layer_arena = max(
        sum(_align_up(spec.device_nbytes) for _, spec in group) for group in layers
    )
    nonlayer = sum(
        int(spec.device_nbytes)
        for slot, spec in plan.weight_specs.items()
        if not slot.startswith("layers.")
    )
    total = 2 * layer_arena + nonlayer
    if include_scratch:
        total += qwen4_exp_vision_scratch_bytes(max_patch_tokens, output_size=plan.config.output_size)
    return total


def qwen4_exp_vision_resident_device_bytes(
    plan: Qwen4ExpVisionResidencyPlan,
    *,
    max_patch_tokens: int = QWEN4_EXP_VISION_MAX_PATCH_TOKENS,
    include_scratch: bool = True,
) -> int:
    total = int(plan.device_weight_bytes)
    if include_scratch:
        total += qwen4_exp_vision_scratch_bytes(max_patch_tokens, output_size=plan.config.output_size)
    return total


def plan_qwen4_exp_vision_residency(model_map: Qwen4ExpVisionMap) -> Qwen4ExpVisionResidencyPlan:
    if not model_map.validation.passed:
        raise ValueError("Qwen4Exp vision map must pass before materialization")
    specs = {}
    for slot, ref in model_map.weights.items():
        layout = LAYOUT_DENSE_BF16 if ref.tensor.ggml_type_name == "BF16" else LAYOUT_DENSE_F32
        quant = "bf16" if ref.tensor.ggml_type_name == "BF16" else "f32"
        specs[slot] = Qwen4ExpGGUFWeightSpec(
            slot_path=slot,
            source_ref=ref,
            quant_key=quant,
            layout=layout,
            allocation_names=("raw",),
            device_resident=True,
            device_nbytes=int(ref.tensor.nbytes),
        )
    total = sum(spec.device_nbytes for spec in specs.values())
    return Qwen4ExpVisionResidencyPlan(
        config=model_map.config,
        weight_specs=MappingProxyType(specs),
        device_weight_bytes=total,
    )


def materialize_qwen4_exp_vision_weights(
    readers: Sequence[Any],
    *,
    plan: Qwen4ExpVisionResidencyPlan,
    backend: str = "hip_gfx1151",
    runtime: HipRuntime | None = None,
) -> Qwen4ExpVisionResidentWeights:
    parts = tuple(readers)
    active = runtime or get_hip_runtime()
    weights = {}
    try:
        for spec in plan.specs:
            allocation = materialize_qwen4_exp_raw_weight(
                spec, parts[spec.source_ref.part_index], runtime=active
            )
            weights[spec.slot_path] = Qwen4ExpDeviceWeight(
                spec=spec,
                backend=str(backend),
                allocations=MappingProxyType({"raw": allocation}),
            )
    except Exception:
        for weight in reversed(tuple(weights.values())):
            weight.free(runtime=active)
        raise
    return Qwen4ExpVisionResidentWeights(
        plan=plan,
        device_weights=MappingProxyType(weights),
        runtime=active,
    )


@dataclass(frozen=True)
class _Qwen4ExpVisionLayerEntry:
    slot: str
    spec: Qwen4ExpGGUFWeightSpec
    array: np.ndarray
    dtype: Any
    source_dtype: str
    offset: int
    nbytes: int


@dataclass
class Qwen4ExpVisionStreamingWeights:
    """Host-staged, double-buffered device slots for one vision layer.

    All non-layer weights stay resident. The 27 transformer layers live in
    pinned host RAM and stream two at a time into two reusable device arenas;
    the encode loop prefetches layer ``i + 1`` on a copy stream while the
    default stream computes layer ``i``. Text-only requests never construct
    this object.
    """

    plan: Qwen4ExpVisionResidencyPlan
    backend: str
    runtime: HipRuntime
    nonlayer_weights: Mapping[str, Qwen4ExpDeviceWeight]
    layer_entries: tuple[tuple[_Qwen4ExpVisionLayerEntry, ...], ...]
    slot_buffers: tuple[DeviceBuffer, DeviceBuffer]
    host_layer_ptrs: tuple[int, ...]
    slot_weights: tuple[tuple[Mapping[str, Qwen4ExpDeviceWeight], Mapping[str, Qwen4ExpDeviceWeight]], ...]
    copy_stream: int
    copy_events: tuple[int, int]
    compute_events: tuple[int, int]
    device_weight_bytes: int
    closed: bool = False
    _current_layer: int | None = None
    _current_slot: int | None = None

    @property
    def layer_count(self) -> int:
        return len(self.layer_entries)

    def weight(self, slot: str) -> Qwen4ExpDeviceWeight:
        if self.closed:
            raise RuntimeError("Qwen4Exp vision streaming weights are closed")
        slot = str(slot)
        if slot.startswith("layers."):
            if self._current_layer is None or self._current_slot is None:
                raise RuntimeError(
                    "Qwen4Exp vision layer weights are only readable while a layer is active"
                )
            parts = slot.split(".", 2)
            if len(parts) < 3 or int(parts[1]) != self._current_layer:
                raise RuntimeError(
                    f"Qwen4Exp vision layer weight {slot!r} is not in active layer "
                    f"{self._current_layer}"
                )
            return self.slot_weights[self._current_layer][self._current_slot][slot]
        return self.nonlayer_weights[slot]

    def begin_encoding(self) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp vision streaming weights are closed")
        self._current_layer = None
        self._current_slot = None
        self._prefetch_layer(0)

    def activate_layer(self, layer: int) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp vision streaming weights are closed")
        index = int(layer)
        if index < 0 or index >= self.layer_count:
            raise IndexError(f"Qwen4Exp vision layer {index} is out of range")
        slot = index % 2
        self.runtime.stream_wait_event(0, self.copy_events[slot])
        self._current_layer = index
        self._current_slot = slot

    def after_layer(self, layer: int) -> None:
        if self.closed:
            raise RuntimeError("Qwen4Exp vision streaming weights are closed")
        index = int(layer)
        self.runtime.event_record(self.compute_events[index % 2], 0)
        self._prefetch_layer(index + 1)

    def finish_encoding(self) -> None:
        if self.closed:
            return
        self._current_layer = None
        self._current_slot = None
        self.runtime.stream_synchronize(self.copy_stream)

    def _prefetch_layer(self, layer: int) -> None:
        if layer < 0 or layer >= self.layer_count:
            return
        slot = layer % 2
        if layer >= 2:
            self.runtime.stream_wait_event(
                self.copy_stream, self.compute_events[slot]
            )
        host_ptr = self.host_layer_ptrs[layer]
        device_ptr = self.slot_buffers[slot].ptr
        for entry in self.layer_entries[layer]:
            self.runtime.memcpy_async(
                device_ptr + entry.offset,
                host_ptr + entry.offset,
                entry.nbytes,
                MemcpyKind.HOST_TO_DEVICE,
                self.copy_stream,
            )
        self.runtime.event_record(self.copy_events[slot], self.copy_stream)

    def close(self) -> None:
        if self.closed:
            return
        self.runtime.device_synchronize()
        self.runtime.stream_synchronize(self.copy_stream)
        for event in (*self.copy_events, *self.compute_events):
            self.runtime.event_destroy(event)
        self.runtime.stream_destroy(self.copy_stream)
        for ptr in self.host_layer_ptrs:
            self.runtime.host_free(ptr)
        for buffer in self.slot_buffers:
            free(buffer, runtime=self.runtime)
        for weight in reversed(tuple(self.nonlayer_weights.values())):
            weight.free(runtime=self.runtime)
        self.slot_weights = ()
        self.layer_entries = ()
        self.nonlayer_weights = MappingProxyType({})
        self.closed = True


def materialize_qwen4_exp_vision_streaming_weights(
    readers: Sequence[Any],
    *,
    plan: Qwen4ExpVisionResidencyPlan,
    backend: str = "hip_gfx1151",
    runtime: HipRuntime | None = None,
) -> Qwen4ExpVisionStreamingWeights:
    """Materialize non-layer weights and two reusable layer slots.

    Layer host arrays stay as GGUF memmap views until their prefetch copies
    them into pinned staging buffers. Two device arenas and two pinned host
    buffers let the copy stream load layer ``i + 1`` while layer ``i`` runs.
    """

    parts = tuple(readers)
    active = runtime or get_hip_runtime()
    nonlayer_weights: dict[str, Qwen4ExpDeviceWeight] = {}
    slot_buffers: list[DeviceBuffer] = []
    host_layer_ptrs: list[int] = []
    copy_stream = 0
    events: list[int] = []
    slot_weights: list[list[Mapping[str, Qwen4ExpDeviceWeight] | None]] = [
        [None, None] for _ in range(len(_vision_layer_groups(plan)))
    ]
    try:
        for spec in plan.specs:
            if spec.slot_path.startswith("layers."):
                continue
            allocation = materialize_qwen4_exp_raw_weight(
                spec, parts[spec.source_ref.part_index], runtime=active
            )
            nonlayer_weights[spec.slot_path] = Qwen4ExpDeviceWeight(
                spec=spec,
                backend=str(backend),
                allocations=MappingProxyType({"raw": allocation}),
            )
        layers = _vision_layer_groups(plan)
        entries_by_layer: list[tuple[_Qwen4ExpVisionLayerEntry, ...]] = []
        offsets_by_layer: list[tuple[int, ...]] = []
        for group in layers:
            offset = 0
            entries: list[_Qwen4ExpVisionLayerEntry] = []
            offsets: list[int] = []
            for slot, spec in group:
                array, dtype, source_dtype = qwen4_exp_host_payload(
                    spec, parts[spec.source_ref.part_index]
                )
                if not isinstance(array, np.ndarray):
                    array = np.asarray(array)
                if not array.flags.c_contiguous:
                    array = np.ascontiguousarray(array)
                nbytes = int(array.nbytes)
                if nbytes != int(spec.device_nbytes):
                    raise ValueError(
                        f"Qwen4Exp vision slot {slot!r} host payload is {nbytes} bytes; "
                        f"plan expects {spec.device_nbytes}"
                    )
                entries.append(
                    _Qwen4ExpVisionLayerEntry(
                        slot=slot,
                        spec=spec,
                        array=array,
                        dtype=dtype,
                        source_dtype=source_dtype,
                        offset=offset,
                        nbytes=nbytes,
                    )
                )
                offsets.append(offset)
                offset += _align_up(nbytes)
            entries_by_layer.append(tuple(entries))
            offsets_by_layer.append(tuple(offsets))
        layer_arena = max(
            sum(_align_up(spec.device_nbytes) for _, spec in group)
            for group in layers
        )
        device = Device("hip", 0)
        for _ in range(2):
            slot_buffers.append(malloc(layer_arena, runtime=active))
        try:
            for layer_index, entries in enumerate(entries_by_layer):
                host_ptr = active.host_malloc(layer_arena)
                host_layer_ptrs.append(host_ptr)
                for entry in entries:
                    ctypes.memmove(
                        host_ptr + entry.offset, entry.array.ctypes.data, entry.nbytes
                    )
        except Exception as exc:
            raise MemoryError(
                "Qwen4Exp vision host streaming needs "
                f"{len(entries_by_layer) * layer_arena / (1024 ** 2):.1f} MiB "
                "of pinned host memory; free host memory or use a larger device"
            ) from exc
        for slot in range(2):
            buffer = slot_buffers[slot]
            for layer_index, (entries, offsets) in enumerate(
                zip(entries_by_layer, offsets_by_layer)
            ):
                weights: dict[str, Qwen4ExpDeviceWeight] = {}
                for entry, offset in zip(entries, offsets):
                    source = TensorInfo(
                        name=entry.spec.source.name,
                        shard_path=Path("<qwen4-exp-vision-stream>"),
                        dtype=entry.source_dtype,
                        shape=tuple(int(dim) for dim in entry.array.shape),
                    )
                    tensor = Tensor.from_handle(
                        buffer.ptr + offset,
                        source.shape,
                        entry.dtype,
                        device,
                    )
                    allocation = DeviceTensorAllocation(
                        name=entry.spec.source.name,
                        source=source,
                        buffer=DeviceBuffer(
                            ptr=buffer.ptr + offset, nbytes=entry.nbytes
                        ),
                        tensor=tensor,
                        owns_buffer=False,
                    )
                    weights[entry.slot] = Qwen4ExpDeviceWeight(
                        spec=entry.spec,
                        backend=str(backend),
                        allocations=MappingProxyType({"raw": allocation}),
                    )
                slot_weights[layer_index][slot] = MappingProxyType(weights)
        copy_stream = active.stream_create(nonblocking=True)
        events = [
            active.event_create(),
            active.event_create(),
            active.event_create(),
            active.event_create(),
        ]
        device_weight_bytes = 2 * layer_arena + sum(
            int(spec.device_nbytes)
            for slot, spec in plan.weight_specs.items()
            if not slot.startswith("layers.")
        )
        return Qwen4ExpVisionStreamingWeights(
            plan=plan,
            backend=str(backend),
            runtime=active,
            nonlayer_weights=MappingProxyType(nonlayer_weights),
            layer_entries=tuple(entries_by_layer),
            slot_buffers=(slot_buffers[0], slot_buffers[1]),
            host_layer_ptrs=tuple(host_layer_ptrs),
            slot_weights=tuple(
                (per_slot[0], per_slot[1])  # type: ignore[arg-type]
                for per_slot in slot_weights
            ),
            copy_stream=copy_stream,
            copy_events=(events[0], events[1]),
            compute_events=(events[2], events[3]),
            device_weight_bytes=device_weight_bytes,
        )
    except Exception:
        if events:
            for event in events:
                try:
                    active.event_destroy(event)
                except Exception:
                    pass
        if copy_stream:
            try:
                active.stream_destroy(copy_stream)
            except Exception:
                pass
        for ptr in host_layer_ptrs:
            try:
                active.host_free(ptr)
            except Exception:
                pass
        for buffer in slot_buffers:
            try:
                free(buffer, runtime=active)
            except Exception:
                pass
        for weight in reversed(tuple(nonlayer_weights.values())):
            try:
                weight.free(runtime=active)
            except Exception:
                pass
        raise


__all__ = [
    "QWEN4_EXP_VISION_MAX_PATCH_TOKENS",
    "Qwen4ExpVisionResidencyPlan",
    "Qwen4ExpVisionResidentWeights",
    "Qwen4ExpVisionStreamingWeights",
    "materialize_qwen4_exp_vision_streaming_weights",
    "materialize_qwen4_exp_vision_weights",
    "plan_qwen4_exp_vision_residency",
    "qwen4_exp_vision_resident_device_bytes",
    "qwen4_exp_vision_scratch_bytes",
    "qwen4_exp_vision_scratch_sizes",
    "qwen4_exp_vision_streaming_device_bytes",
]
