"""Torch-free SoloSpec two-pass LoRA adapter loading and target mapping.

A SoloSpec adapter is a PEFT LoRA checkpoint (``adapter_model.safetensors``
plus ``adapter_config.json``) trained on the frozen target model's two output
projections: ``self_attn.o_proj`` on full-attention layers and
``linear_attn.out_proj`` on GDN layers.  This module reads the checkpoint
metadata and F32 weights without importing torch and maps each layer to its
Qwen3.5/3.8 GGUF target weight (``attn_output.weight`` or ``ssm_out.weight``).
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from hipengine.loading.qwen35_gguf import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    Qwen35GGUFConfig,
)

_SOLOSPEC_PROJECTIONS = {
    "linear_attn.out_proj": "ssm_out",
    "self_attn.o_proj": "attn_output",
}
_TARGET_SLOT_SUFFIX = {
    "ssm_out": "ssm_out.weight",
    "attn_output": "attn_output.weight",
}
_LAYER_TENSOR_PATTERN = re.compile(
    r"(?:^|\.)layers\.(?P<layer_id>\d+)\.(?P<module>linear_attn\.out_proj|self_attn\.o_proj)"
    r"\.lora_(?P<side>[AB])\.weight$"
)
_SAFETENSORS_DTYPES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


class SoloSpecAdapterError(ValueError):
    """Raised when a SoloSpec adapter checkpoint is malformed or unmappable."""


@dataclass(frozen=True)
class SoloSpecLayerLayout:
    """Metadata for one LoRA pair before the weights are read."""

    layer_id: int
    projection: str
    source_module: str
    lora_a_name: str
    lora_b_name: str
    lora_a_shape: tuple[int, int]
    lora_b_shape: tuple[int, int]
    lora_a_offset: tuple[int, int]
    lora_b_offset: tuple[int, int]

    @property
    def rank(self) -> int:
        return int(self.lora_a_shape[0])

    @property
    def in_features(self) -> int:
        return int(self.lora_a_shape[1])

    @property
    def out_features(self) -> int:
        return int(self.lora_b_shape[0])

    @property
    def target_tensor_name(self) -> str:
        return f"blk.{self.layer_id}.{_TARGET_SLOT_SUFFIX[self.projection]}"


@dataclass(frozen=True)
class SoloSpecAdapterLayout:
    """Parsed adapter metadata: config, rank/scale, and per-layer tensor layout."""

    path: Path
    weights_path: Path
    config: Mapping[str, Any]
    rank: int
    alpha: float
    scale: float
    layers: tuple[SoloSpecLayerLayout, ...]

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return tuple(layer.layer_id for layer in self.layers)

    def by_layer(self) -> Mapping[int, SoloSpecLayerLayout]:
        return {layer.layer_id: layer for layer in self.layers}


@dataclass(frozen=True)
class SoloSpecLayerAdapter:
    """One layer's F32 LoRA pair."""

    layout: SoloSpecLayerLayout
    lora_a: np.ndarray
    lora_b: np.ndarray

    @property
    def layer_id(self) -> int:
        return self.layout.layer_id

    @property
    def projection(self) -> str:
        return self.layout.projection

    @property
    def target_tensor_name(self) -> str:
        return self.layout.target_tensor_name

    @property
    def rank(self) -> int:
        return int(self.lora_a.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.lora_a.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.lora_b.shape[0])


@dataclass(frozen=True)
class SoloSpecAdapter:
    """Loaded SoloSpec adapter with F32 A/B arrays per layer."""

    layout: SoloSpecAdapterLayout
    layers: tuple[SoloSpecLayerAdapter, ...]

    @property
    def path(self) -> Path:
        return self.layout.path

    @property
    def config(self) -> Mapping[str, Any]:
        return self.layout.config

    @property
    def rank(self) -> int:
        return self.layout.rank

    @property
    def alpha(self) -> float:
        return self.layout.alpha

    @property
    def scale(self) -> float:
        return self.layout.scale

    def by_layer(self) -> Mapping[int, SoloSpecLayerAdapter]:
        return {layer.layer_id: layer for layer in self.layers}

    def by_target_tensor(self) -> Mapping[str, SoloSpecLayerAdapter]:
        return {layer.target_tensor_name: layer for layer in self.layers}


def _adapter_paths(path: str | Path) -> tuple[Path, Path, Path]:
    resolved = Path(path).expanduser().resolve()
    if resolved.is_file():
        weights_path = resolved
        directory = resolved.parent
    else:
        directory = resolved
        weights_path = directory / "adapter_model.safetensors"
    config_path = directory / "adapter_config.json"
    if not config_path.is_file():
        raise SoloSpecAdapterError(f"missing adapter config: {config_path}")
    if not weights_path.is_file():
        raise SoloSpecAdapterError(f"missing adapter weights: {weights_path}")
    return directory, config_path, weights_path


def _read_json_object(path: Path, description: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SoloSpecAdapterError(f"invalid {description}: {path}") from exc
    if not isinstance(data, dict):
        raise SoloSpecAdapterError(f"{description} must be a JSON object: {path}")
    return data


def _read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    try:
        with path.open("rb") as handle:
            length_bytes = handle.read(8)
            if len(length_bytes) != 8:
                raise SoloSpecAdapterError(f"truncated safetensors header: {path}")
            header_len = struct.unpack("<Q", length_bytes)[0]
            header_bytes = handle.read(int(header_len))
    except OSError as exc:
        raise SoloSpecAdapterError(f"cannot read safetensors file: {path}") from exc
    if len(header_bytes) != int(header_len):
        raise SoloSpecAdapterError(f"truncated safetensors header: {path}")
    try:
        header = json.loads(header_bytes)
    except json.JSONDecodeError as exc:
        raise SoloSpecAdapterError(f"invalid safetensors header JSON: {path}") from exc
    if not isinstance(header, dict):
        raise SoloSpecAdapterError(f"safetensors header must be an object: {path}")
    header.pop("__metadata__", None)
    return header, 8 + int(header_len)


def _validate_tensor_meta(path: Path, name: str, meta: Any) -> tuple[str, tuple[int, ...], tuple[int, int]]:
    if not isinstance(meta, dict):
        raise SoloSpecAdapterError(f"invalid tensor metadata for {name!r} in {path}")
    dtype = meta.get("dtype")
    shape = meta.get("shape")
    offsets = meta.get("data_offsets")
    if not isinstance(dtype, str) or dtype not in _SAFETENSORS_DTYPES:
        raise SoloSpecAdapterError(f"unsupported dtype for {name!r}: {dtype!r}")
    if not isinstance(shape, list) or not shape or any(
        not isinstance(dim, int) or dim <= 0 for dim in shape
    ):
        raise SoloSpecAdapterError(f"invalid shape for {name!r}: {shape!r}")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(isinstance(value, int) for value in offsets)
        or offsets[0] < 0
        or offsets[1] < offsets[0]
    ):
        raise SoloSpecAdapterError(f"invalid data_offsets for {name!r}: {offsets!r}")
    count = 1
    for dim in shape:
        count *= dim
    expected_nbytes = count * _SAFETENSORS_DTYPES[dtype]
    if offsets[1] - offsets[0] != expected_nbytes:
        raise SoloSpecAdapterError(
            f"byte size mismatch for {name!r}: offsets span {offsets[1] - offsets[0]}, "
            f"expected {expected_nbytes}"
        )
    return dtype, tuple(int(dim) for dim in shape), (int(offsets[0]), int(offsets[1]))


def _validate_adapter_config(config: Mapping[str, Any]) -> tuple[int, float, float]:
    peft_type = str(config.get("peft_type", "")).upper()
    if peft_type != "LORA":
        raise SoloSpecAdapterError(f"expected a PEFT LORA adapter, got peft_type={peft_type!r}")
    if bool(config.get("use_dora", False)):
        raise SoloSpecAdapterError("SoloSpec adapter must not use DoRA")
    if bool(config.get("fan_in_fan_out", False)):
        raise SoloSpecAdapterError("SoloSpec adapter must not use fan_in_fan_out")
    if config.get("bias", "none") != "none":
        raise SoloSpecAdapterError("SoloSpec adapter must not carry LoRA biases")
    if config.get("modules_to_save") is not None:
        raise SoloSpecAdapterError("SoloSpec adapter must not declare modules_to_save")
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if not isinstance(rank, int) or rank <= 0:
        raise SoloSpecAdapterError(f"invalid LoRA rank r={rank!r}")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or alpha <= 0:
        raise SoloSpecAdapterError(f"invalid lora_alpha={alpha!r}")
    scale = float(alpha) / float(rank)
    return rank, float(alpha), scale


def inspect_solospec_adapter(path: str | Path) -> SoloSpecAdapterLayout:
    """Read and validate adapter metadata without loading weight arrays."""

    directory, config_path, weights_path = _adapter_paths(path)
    config = _read_json_object(config_path, "adapter config")
    rank, alpha, scale = _validate_adapter_config(config)
    header, _ = _read_safetensors_header(weights_path)

    modules: dict[tuple[int, str], dict[str, Any]] = {}
    for name, raw_meta in sorted(header.items()):
        match = _LAYER_TENSOR_PATTERN.search(name)
        if match is None:
            raise SoloSpecAdapterError(f"unexpected adapter tensor name: {name!r}")
        dtype, shape, offsets = _validate_tensor_meta(weights_path, name, raw_meta)
        if dtype != "F32":
            raise SoloSpecAdapterError(
                f"SoloSpec adapter tensor {name!r} must be F32, got {dtype}"
            )
        layer_id = int(match.group("layer_id"))
        module = match.group("module")
        side = match.group("side")
        entry = modules.setdefault((layer_id, module), {})
        if side in entry:
            raise SoloSpecAdapterError(
                f"duplicate lora_{side} tensor for layer {layer_id} {module}"
            )
        entry[side] = (name, shape, offsets)

    layers: list[SoloSpecLayerLayout] = []
    for (layer_id, module), sides in sorted(modules.items()):
        if set(sides) != {"A", "B"}:
            raise SoloSpecAdapterError(
                f"layer {layer_id} {module} is missing lora_{'B' if 'A' in sides else 'A'}"
            )
        a_name, a_shape, a_offsets = sides["A"]
        b_name, b_shape, b_offsets = sides["B"]
        if len(a_shape) != 2 or len(b_shape) != 2:
            raise SoloSpecAdapterError(
                f"layer {layer_id} {module} LoRA tensors must be 2-D, got {a_shape} and {b_shape}"
            )
        if a_shape[0] != rank or b_shape[1] != rank:
            raise SoloSpecAdapterError(
                f"layer {layer_id} {module} rank mismatch: config r={rank}, "
                f"A={a_shape}, B={b_shape}"
            )
        layers.append(
            SoloSpecLayerLayout(
                layer_id=layer_id,
                projection=_SOLOSPEC_PROJECTIONS[module],
                source_module=module,
                lora_a_name=a_name,
                lora_b_name=b_name,
                lora_a_shape=a_shape,
                lora_b_shape=b_shape,
                lora_a_offset=a_offsets,
                lora_b_offset=b_offsets,
            )
        )
    if not layers:
        raise SoloSpecAdapterError(f"adapter contains no LoRA layer pairs: {weights_path}")
    return SoloSpecAdapterLayout(
        path=directory,
        weights_path=weights_path,
        config=config,
        rank=rank,
        alpha=alpha,
        scale=scale,
        layers=tuple(layers),
    )


def _read_f32_tensor(
    weights_path: Path,
    data_start: int,
    name: str,
    shape: tuple[int, int],
    offsets: tuple[int, int],
) -> np.ndarray:
    begin, end = offsets
    try:
        with weights_path.open("rb") as handle:
            handle.seek(data_start + begin)
            payload = handle.read(end - begin)
    except OSError as exc:
        raise SoloSpecAdapterError(f"cannot read tensor {name!r} from {weights_path}") from exc
    if len(payload) != end - begin:
        raise SoloSpecAdapterError(f"truncated tensor payload for {name!r} in {weights_path}")
    return np.frombuffer(payload, dtype=np.float32).reshape(shape)


def load_solospec_adapter(
    path: str | Path,
    *,
    verify_hashes: bool = False,
) -> SoloSpecAdapter:
    """Load a SoloSpec PEFT adapter without torch."""

    layout = inspect_solospec_adapter(path)
    if verify_hashes:
        verify_solospec_hashes(layout.path)
    header, data_start = _read_safetensors_header(layout.weights_path)
    layers: list[SoloSpecLayerAdapter] = []
    for layer in layout.layers:
        a_meta = header[layer.lora_a_name]
        b_meta = header[layer.lora_b_name]
        _validate_tensor_meta(layout.weights_path, layer.lora_a_name, a_meta)
        _validate_tensor_meta(layout.weights_path, layer.lora_b_name, b_meta)
        layers.append(
            SoloSpecLayerAdapter(
                layout=layer,
                lora_a=_read_f32_tensor(
                    layout.weights_path,
                    data_start,
                    layer.lora_a_name,
                    layer.lora_a_shape,
                    layer.lora_a_offset,
                ),
                lora_b=_read_f32_tensor(
                    layout.weights_path,
                    data_start,
                    layer.lora_b_name,
                    layer.lora_b_shape,
                    layer.lora_b_offset,
                ),
            )
        )
    return SoloSpecAdapter(layout=layout, layers=tuple(layers))


def remap_solospec_lora_a_for_gguf_gdn(
    lora_a: np.ndarray,
    *,
    num_k_heads: int,
    num_v_heads: int,
) -> np.ndarray:
    """Permute a GDN LoRA A input from HF grouped order to GGUF tiled order.

    llama.cpp's Qwen3.5 GGUF conversion reorders the GDN value heads from HF's
    grouped order (contiguous V heads per K head) to tiled order (K heads
    fastest) in every GDN tensor.  The engine's ``recurrent_bf16`` handoff to
    ``ssm_out`` is therefore tiled, while a SoloSpec adapter's ``lora_A`` was
    trained against HF's grouped ``core_attn_out``.  Permuting the A input
    columns keeps ``A_perm @ x_gguf == A @ x_hf`` without a runtime shuffle.
    """

    a = np.asarray(lora_a, dtype=np.float32)
    if a.ndim != 2:
        raise SoloSpecAdapterError(
            f"GDN LoRA A must be rank-2, got shape {a.shape}"
        )
    k_heads = int(num_k_heads)
    v_heads = int(num_v_heads)
    if k_heads <= 0 or v_heads <= 0 or v_heads % k_heads != 0:
        raise SoloSpecAdapterError(
            "invalid GDN head geometry for LoRA remap: "
            f"num_k_heads={k_heads}, num_v_heads={v_heads}"
        )
    rank, in_features = a.shape
    if in_features % v_heads != 0:
        raise SoloSpecAdapterError(
            f"GDN LoRA input width {in_features} is not divisible by "
            f"num_v_heads={v_heads}"
        )
    if k_heads == v_heads:
        return np.ascontiguousarray(a)
    head_dim = in_features // v_heads
    # GGUF tiled slot j holds HF grouped head (j % k) * (v // k) + j // k.
    perm = np.asarray(
        [
            (slot % k_heads) * (v_heads // k_heads) + (slot // k_heads)
            for slot in range(v_heads)
        ],
        dtype=np.intp,
    )
    grouped = a.reshape(rank, v_heads, head_dim)
    return np.ascontiguousarray(
        grouped[:, perm, :].reshape(rank, in_features)
    )


def validate_solospec_layout(
    layout: SoloSpecAdapterLayout,
    target_config: Qwen35GGUFConfig,
    target_tensor_shapes: Mapping[str, tuple[int, ...]],
) -> Mapping[str, SoloSpecLayerLayout]:
    """Map every adapter layer to its Qwen3.5/3.8 GGUF target weight.

    Returns ``{target_tensor_name: layer_layout}`` after checking the layer
    count, projection type per layer, and target weight shape.
    """

    layer_types = tuple(target_config.layer_types)
    if len(layer_types) != int(target_config.block_count):
        raise SoloSpecAdapterError(
            "target config layer_types length does not match block_count"
        )
    by_layer = layout.by_layer()
    expected_ids = set(range(int(target_config.block_count)))
    actual_ids = set(by_layer)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)
        raise SoloSpecAdapterError(
            f"SoloSpec adapter layers do not match target blocks: missing={missing}, extra={extra}"
        )
    mapping: dict[str, SoloSpecLayerLayout] = {}
    for layer_id in range(int(target_config.block_count)):
        layer = by_layer[layer_id]
        layer_type = layer_types[layer_id]
        if layer_type == FULL_ATTENTION:
            expected_projection = "attn_output"
        elif layer_type == LINEAR_ATTENTION:
            expected_projection = "ssm_out"
        else:
            raise SoloSpecAdapterError(
                f"unknown target layer type {layer_type!r} at layer {layer_id}"
            )
        if layer.projection != expected_projection:
            raise SoloSpecAdapterError(
                f"layer {layer_id} is {layer_type} and expects {expected_projection} LoRA, "
                f"got {layer.projection}"
            )
        target_name = layer.target_tensor_name
        if target_name not in target_tensor_shapes:
            raise SoloSpecAdapterError(
                f"target model has no weight {target_name!r} for SoloSpec layer {layer_id}"
            )
        expected_shape = (layer.out_features, layer.in_features)
        actual_shape = tuple(int(dim) for dim in target_tensor_shapes[target_name])
        if actual_shape != expected_shape:
            raise SoloSpecAdapterError(
                f"{target_name} shape {actual_shape} does not match LoRA projection "
                f"(out, in)={expected_shape}"
            )
        mapping[target_name] = layer
    return mapping


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_solospec_hashes(adapter_dir: str | Path) -> dict[str, str]:
    """Verify the core adapter file hashes declared by the manifest and sums."""

    directory = Path(adapter_dir).expanduser().resolve()
    sums: dict[str, str] = {}
    sums_path = directory / "SHA256SUMS"
    if sums_path.is_file():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split(None, 1)
            if len(parts) != 2:
                raise SoloSpecAdapterError(f"malformed SHA256SUMS line: {line!r}")
            expected, relative = parts[0], parts[1].lstrip("*")
            sums[relative] = expected
    manifest_hashes: dict[str, str] = {}
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json_object(manifest_path, "manifest")
        files = manifest.get("files_sha256")
        if not isinstance(files, dict) or not files:
            raise SoloSpecAdapterError("manifest.json has no files_sha256 mapping")
        for relative, expected in files.items():
            if not isinstance(relative, str) or not isinstance(expected, str):
                raise SoloSpecAdapterError("manifest.json files_sha256 entries must be strings")
            manifest_hashes[relative] = expected
    required = manifest_hashes or {
        "adapter_config.json": sums.get("adapter_config.json", ""),
        "adapter_model.safetensors": sums.get("adapter_model.safetensors", ""),
    }
    if manifest_hashes and "manifest.json" in sums:
        required = {**required, "manifest.json": sums["manifest.json"]}
    if not any(required.values()):
        raise SoloSpecAdapterError(
            f"no SHA256SUMS or manifest.json file hashes found under {directory}"
        )
    checked: dict[str, str] = {}
    digests: dict[Path, str] = {}
    for relative, expected in sorted(required.items()):
        if not expected:
            raise SoloSpecAdapterError(f"no expected SHA256 for required file {relative!r}")
        target = (directory / relative).resolve()
        if directory not in target.parents and target != directory:
            raise SoloSpecAdapterError(f"hash path escapes adapter directory: {relative!r}")
        if not target.is_file():
            raise SoloSpecAdapterError(f"required adapter file is missing: {relative}")
        actual = digests.get(target)
        if actual is None:
            actual = _sha256_file(target)
            digests[target] = actual
        if actual != expected:
            raise SoloSpecAdapterError(
                f"SHA256 mismatch for {relative}: expected {expected}, got {actual}"
            )
        declared = sums.get(relative)
        if declared is not None and declared != actual:
            raise SoloSpecAdapterError(
                f"SHA256SUMS mismatch for {relative}: expected {declared}, got {actual}"
            )
        checked[relative] = actual
    return checked


__all__ = [
    "SoloSpecAdapter",
    "SoloSpecAdapterError",
    "SoloSpecAdapterLayout",
    "SoloSpecLayerAdapter",
    "SoloSpecLayerLayout",
    "inspect_solospec_adapter",
    "remap_solospec_lora_a_for_gguf_gdn",
    "load_solospec_adapter",
    "validate_solospec_layout",
    "verify_solospec_hashes",
]
