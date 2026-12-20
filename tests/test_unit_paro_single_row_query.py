"""A one-row packed tail must honor the requested rotary output width."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hipengine.runtime import qwen35_paro as paro


@pytest.mark.parametrize('bf16', [False, True])
def test_single_row_rotary_output(monkeypatch, bf16):
    cfg = SimpleNamespace(num_attention_heads=16, num_key_value_heads=2, head_dim=256,
                          rotary_dim=64, rms_norm_eps=1e-6)
    tensor = SimpleNamespace(ptr=1, shape=(1, 4096), dtype=paro.DType.FP32)
    dest = SimpleNamespace(ptr=2, shape=tensor.shape, dtype=paro.DType.BF16) if bf16 else None
    owner = SimpleNamespace(config=cfg, layer_weights=SimpleNamespace(layer_id=3),
                            tensor=lambda name: tensor, runtime=None)
    scratch = SimpleNamespace(**{name: tensor for name in (
        'q_proj', 'query_raw', 'gate', 'key_bf16', 'key_raw', 'query', 'key', 'value')})
    scalar, packed = Mock(), Mock()
    monkeypatch.setattr(paro, 'qwen35_split_qgate_fp16', Mock())
    monkeypatch.setattr(paro, 'fp16_to_f32', Mock())
    monkeypatch.setattr(paro, 'qwen35_head_rmsnorm_partial_rotary_position_f32_bf16', scalar)
    monkeypatch.setattr(paro, 'qwen35_head_rmsnorm_partial_rotary_positions_q_bf16_key_f32', packed)
    query, *_ = paro.Qwen35ParoDecodeState.prepare_full_attention_qkv_fp16(
        owner, scratch, cos_table=tensor, sin_table=tensor, position=tensor,
        max_positions=2048, tokens=1, query_bf16_out=dest,
    )
    selected, other = (packed, scalar) if bf16 else (scalar, packed)
    selected.assert_called_once()
    other.assert_not_called()
    assert selected.call_args.args[7] == query.ptr == (2 if bf16 else 1)
