"""Unit tests for the torch-free SoloSpec adapter loader and target mapping."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from hipengine.loading.qwen35_gguf import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    Qwen35GGUFConfig,
    build_qwen35_gguf_tensor_map,
)
from hipengine.loading.gguf import scan_gguf
from hipengine.loading.solospec import (
    SoloSpecAdapterError,
    inspect_solospec_adapter,
    load_solospec_adapter,
    validate_solospec_layout,
    verify_solospec_hashes,
)

_REAL_ADAPTER = Path("/models/solospec/Qwen3.8-27B-SoloSpec")
_REAL_GGUF = Path("/models/gguf/cross-182329/dense/Qwen3.8-27B-Q4_K_M.gguf")


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], *, dtype: str = "F32") -> None:
    header: dict[str, object] = {}
    payload = bytearray()
    for name, array in tensors.items():
        array = np.ascontiguousarray(array)
        begin = len(payload)
        payload.extend(array.tobytes())
        header[name] = {
            "dtype": dtype,
            "shape": list(array.shape),
            "data_offsets": [begin, len(payload)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_adapter(
    root: Path,
    *,
    block_count: int = 4,
    full_interval: int = 2,
    rank: int = 4,
    alpha: int = 8,
    hidden: int = 8,
    attention_width: int = 8,
    with_manifest: bool = True,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    tensors: dict[str, np.ndarray] = {}
    for layer_id in range(block_count):
        is_full = full_interval > 0 and (layer_id + 1) % full_interval == 0
        module = "self_attn.o_proj" if is_full else "linear_attn.out_proj"
        prefix = f"base_model.model.model.layers.{layer_id}.{module}"
        in_features = attention_width if is_full else hidden
        tensors[f"{prefix}.lora_A.weight"] = rng.standard_normal((rank, in_features)).astype(np.float32)
        tensors[f"{prefix}.lora_B.weight"] = rng.standard_normal((hidden, rank)).astype(np.float32)
    _write_safetensors(root / "adapter_model.safetensors", tensors)
    (root / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": alpha,
                "target_modules": ["o_proj", "out_proj"],
                "bias": "none",
                "use_dora": False,
                "fan_in_fan_out": False,
                "modules_to_save": None,
            }
        ),
        encoding="utf-8",
    )
    core = {
        "adapter_config.json": _sha256(root / "adapter_config.json"),
        "adapter_model.safetensors": _sha256(root / "adapter_model.safetensors"),
    }
    if with_manifest:
        (root / "manifest.json").write_text(
            json.dumps({"files_sha256": core}), encoding="utf-8"
        )
        core["manifest.json"] = _sha256(root / "manifest.json")
    lines = [f"{digest}  {name}" for name, digest in sorted(core.items())]
    lines.append(f"{'0' * 64}  assets/not-present.png")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tensors


def _config(
    *,
    block_count: int = 4,
    full_interval: int = 2,
    hidden: int = 8,
    attention_width: int = 8,
) -> Qwen35GGUFConfig:
    layer_types = tuple(
        FULL_ATTENTION if full_interval and (layer_id + 1) % full_interval == 0 else LINEAR_ATTENTION
        for layer_id in range(block_count)
    )
    return Qwen35GGUFConfig(
        architecture="qwen35",
        block_count=block_count,
        hidden_size=hidden,
        vocab_size=32,
        feed_forward_length=16,
        context_length=128,
        head_count=2,
        head_count_kv=1,
        key_length=4,
        value_length=attention_width // 2,
        full_attention_interval=full_interval,
        layer_types=layer_types,
        rms_norm_eps=1e-6,
        rope_dimension_count=4,
        rope_dimension_sections=(2, 2),
        rope_freq_base=1e7,
        ssm_inner_size=hidden,
        ssm_group_count=1,
        ssm_state_size=4,
        ssm_conv_kernel=4,
        ssm_time_step_rank=2,
        lm_head_tensor_name="output.weight",
    )


def _target_shapes(config: Qwen35GGUFConfig, *, attention_width: int) -> dict[str, tuple[int, int]]:
    shapes: dict[str, tuple[int, int]] = {}
    for layer_id, layer_type in enumerate(config.layer_types):
        if layer_type == FULL_ATTENTION:
            shapes[f"blk.{layer_id}.attn_output.weight"] = (config.hidden_size, attention_width)
        else:
            shapes[f"blk.{layer_id}.ssm_out.weight"] = (config.hidden_size, config.ssm_inner_size)
    return shapes


def test_load_and_map_synthetic_adapter(tmp_path: Path):
    tensors = _make_adapter(tmp_path)
    layout = inspect_solospec_adapter(tmp_path)
    assert layout.rank == 4
    assert layout.alpha == 8.0
    assert layout.scale == 2.0
    assert layout.layer_ids == (0, 1, 2, 3)
    assert [layer.projection for layer in layout.layers] == [
        "ssm_out",
        "attn_output",
        "ssm_out",
        "attn_output",
    ]

    adapter = load_solospec_adapter(tmp_path)
    assert adapter.scale == 2.0
    for layer in adapter.layers:
        assert np.array_equal(layer.lora_a, tensors[layer.layout.lora_a_name])
        assert np.array_equal(layer.lora_b, tensors[layer.layout.lora_b_name])

    config = _config()
    mapping = validate_solospec_layout(
        adapter.layout, config, _target_shapes(config, attention_width=8)
    )
    assert list(mapping) == [
        "blk.0.ssm_out.weight",
        "blk.1.attn_output.weight",
        "blk.2.ssm_out.weight",
        "blk.3.attn_output.weight",
    ]
    assert set(adapter.by_target_tensor()) == set(mapping)


def test_gdn_lora_a_remap_matches_gguf_tiled_head_order():
    from hipengine.loading.solospec import remap_solospec_lora_a_for_gguf_gdn

    rank, k_heads, v_heads, head_dim = 2, 2, 6, 3
    in_features = v_heads * head_dim
    lora_a = np.arange(rank * in_features, dtype=np.float32).reshape(rank, in_features)
    got = remap_solospec_lora_a_for_gguf_gdn(
        lora_a, num_k_heads=k_heads, num_v_heads=v_heads
    )
    perm = [
        (slot % k_heads) * (v_heads // k_heads) + (slot // k_heads)
        for slot in range(v_heads)
    ]
    expected = lora_a.reshape(rank, v_heads, head_dim)[:, perm, :].reshape(
        rank, in_features
    )
    np.testing.assert_array_equal(got, expected)
    assert np.array_equal(
        remap_solospec_lora_a_for_gguf_gdn(
            lora_a, num_k_heads=v_heads, num_v_heads=v_heads
        ),
        lora_a,
    )
    with pytest.raises(SoloSpecAdapterError, match="invalid GDN head geometry"):
        remap_solospec_lora_a_for_gguf_gdn(
            lora_a, num_k_heads=4, num_v_heads=v_heads
        )
    with pytest.raises(SoloSpecAdapterError, match="not divisible"):
        remap_solospec_lora_a_for_gguf_gdn(
            lora_a, num_k_heads=k_heads, num_v_heads=4
        )


def test_mapping_rejects_wrong_layer_type_shape_and_count(tmp_path: Path):
    _make_adapter(tmp_path)
    layout = inspect_solospec_adapter(tmp_path)

    wrong_interval = _config(full_interval=4)
    with pytest.raises(SoloSpecAdapterError, match="expects ssm_out"):
        validate_solospec_layout(
            layout,
            wrong_interval,
            _target_shapes(wrong_interval, attention_width=8),
        )

    shapes = _target_shapes(_config(), attention_width=8)
    shapes["blk.1.attn_output.weight"] = (8, 4)
    with pytest.raises(SoloSpecAdapterError, match="does not match LoRA projection"):
        validate_solospec_layout(layout, _config(), shapes)

    missing = _config(block_count=5, full_interval=2)
    with pytest.raises(SoloSpecAdapterError, match=r"missing=\[4\]"):
        validate_solospec_layout(
            layout, missing, _target_shapes(missing, attention_width=8)
        )


def test_hash_verification_and_tamper_detection(tmp_path: Path):
    _make_adapter(tmp_path)
    checked = verify_solospec_hashes(tmp_path)
    assert set(checked) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "manifest.json",
    }

    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SoloSpecAdapterError, match="SHA256 mismatch"):
        verify_solospec_hashes(tmp_path)


def test_loader_rejects_malformed_adapter(tmp_path: Path):
    _make_adapter(tmp_path)
    config_path = tmp_path / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["use_dora"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SoloSpecAdapterError, match="DoRA"):
        inspect_solospec_adapter(tmp_path)

    config["use_dora"] = False
    config["r"] = 8
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SoloSpecAdapterError, match="rank mismatch"):
        inspect_solospec_adapter(tmp_path)


def test_solospec_lora_kernel_registered_for_hip_backends():
    from hipengine.kernels.hip_gfx1100.speculative import solospec as _solospec  # noqa: F401
    from hipengine.kernels.registry import KernelKey, is_registered

    for backend in ("hip_gfx1100", "hip_gfx1151"):
        assert is_registered(KernelKey(backend, "solospec_lora", "bf16_f32w", "delta_add"))


@pytest.mark.skipif(
    not (_REAL_ADAPTER.is_dir() and _REAL_GGUF.is_file()),
    reason="real SoloSpec checkpoint and Qwen3.8-27B GGUF not present",
)
def test_real_solospec_adapter_maps_to_qwen38_gguf():
    info = scan_gguf(_REAL_GGUF)
    model_map = build_qwen35_gguf_tensor_map(info, strict=True)
    layout = inspect_solospec_adapter(_REAL_ADAPTER)
    assert layout.rank == 128
    assert layout.alpha == 256.0
    assert layout.scale == 2.0
    assert len(layout.layers) == 64
    assert layout.layer_ids == tuple(range(64))
    shapes = {
        tensor.name: tensor.shape
        for layer in model_map.layers
        for tensor in layer.tensors.values()
    }
    mapping = validate_solospec_layout(layout, model_map.config, shapes)
    assert len(mapping) == 64
    assert sum("ssm_out" in name for name in mapping) == 48
    assert sum("attn_output" in name for name in mapping) == 16
    for layer in layout.layers:
        expected_in = 6144
        assert layer.in_features == expected_in
        assert layer.out_features == 5120
