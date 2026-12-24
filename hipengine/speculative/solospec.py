"""Device-resident SoloSpec adapter state for target-model draft passes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from hipengine.core.hip import HipRuntime, get_hip_runtime
from hipengine.core.memory import (
    DeviceBuffer,
    copy_host_array_to_device,
    free,
    malloc,
)
from hipengine.kernels.registry import resolve
from hipengine.loading.solospec import (
    SoloSpecAdapter,
    SoloSpecLayerLayout,
    remap_solospec_lora_a_for_gguf_gdn,
    validate_solospec_layout,
)


@dataclass(frozen=True)
class SoloSpecDeviceLayer:
    """One layer's uploaded F32 LoRA pair and validated projection layout."""

    layout: SoloSpecLayerLayout
    lora_a: DeviceBuffer
    lora_b: DeviceBuffer


class SoloSpecLoRAState:
    """Own the uploaded SoloSpec adapter and its per-call rank workspace.

    The adapter stays in F32 on device so the delta kernel matches the
    checkpoint's F32 A/B arithmetic. The kernel adds
    ``scale * (x @ A^T) @ B^T`` to the existing BF16 projection output.
    """

    def __init__(
        self,
        adapter: SoloSpecAdapter,
        *,
        backend: str,
        target_config,
        target_tensor_shapes: Mapping[str, tuple[int, ...]],
        max_rows: int = 32,
        runtime: HipRuntime | None = None,
    ) -> None:
        self.runtime = runtime or get_hip_runtime()
        self.backend = str(backend)
        self.max_rows = int(max_rows)
        if self.max_rows <= 0:
            raise ValueError("max_rows must be positive")
        self.scale = float(adapter.scale)
        self.rank = int(adapter.rank)
        validate_solospec_layout(adapter.layout, target_config, target_tensor_shapes)
        self._workspace: DeviceBuffer | None = malloc(
            self.max_rows * self.rank * 4,
            runtime=self.runtime,
        )
        self._layers: dict[int, SoloSpecDeviceLayer] = {}
        self._closed = False
        self._kernel = None
        num_k_heads = int(getattr(target_config, "ssm_group_count", 0))
        num_v_heads = int(getattr(target_config, "ssm_time_step_rank", 0))
        try:
            for layer in adapter.layers:
                lora_a_host = layer.lora_a
                if layer.projection == "ssm_out":
                    lora_a_host = remap_solospec_lora_a_for_gguf_gdn(
                        layer.lora_a,
                        num_k_heads=num_k_heads,
                        num_v_heads=num_v_heads,
                    )
                lora_a = malloc(lora_a_host.nbytes, runtime=self.runtime)
                try:
                    lora_b = malloc(layer.lora_b.nbytes, runtime=self.runtime)
                except Exception:
                    free(lora_a, runtime=self.runtime)
                    raise
                # Owned before the uploads, so a failed copy still frees both.
                self._layers[int(layer.layer_id)] = SoloSpecDeviceLayer(
                    layout=layer.layout,
                    lora_a=lora_a,
                    lora_b=lora_b,
                )
                copy_host_array_to_device(lora_a, lora_a_host, runtime=self.runtime)
                copy_host_array_to_device(lora_b, layer.lora_b, runtime=self.runtime)
            self._kernel = resolve(
                backend=self.backend,
                layer="solospec_lora",
                quant="bf16_f32w",
                variant="delta_add",
            )
        except Exception:
            self.close()
            raise

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._layers))

    def apply(
        self,
        layer_id: int,
        x_ptr: int,
        y_ptr: int,
        rows: int,
        *,
        stream: int = 0,
        runtime: HipRuntime | None = None,
    ) -> None:
        """Add one layer's LoRA delta in place to ``y_ptr`` (BF16)."""

        if self._closed or self._workspace is None or self._kernel is None:
            raise RuntimeError("SoloSpec LoRA state is closed")
        layer = self._layers.get(int(layer_id))
        if layer is None:
            raise ValueError(
                f"layer {layer_id} has no SoloSpec adapter projection; "
                f"adapter covers layers {self.layer_ids}"
            )
        row_count = int(rows)
        if row_count <= 0 or row_count > self.max_rows:
            raise ValueError(
                f"SoloSpec LoRA rows must be in [1, {self.max_rows}], got {rows}"
            )
        self._kernel(
            int(x_ptr),
            layer.lora_a.ptr,
            layer.lora_b.ptr,
            int(y_ptr),
            self._workspace.ptr,
            row_count,
            int(layer.layout.in_features),
            int(layer.layout.out_features),
            int(layer.layout.rank),
            self.scale,
            stream=int(stream),
            runtime=runtime or self.runtime,
        )

    def close(self) -> None:
        if self._closed:
            return
        for layer in self._layers.values():
            free(layer.lora_a, runtime=self.runtime)
            free(layer.lora_b, runtime=self.runtime)
        self._layers.clear()
        if self._workspace is not None:
            free(self._workspace, runtime=self.runtime)
            self._workspace = None
        self._closed = True
