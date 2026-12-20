from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

from hipengine.loading.gguf import GGUFReader
from hipengine.loading.qwen4_exp_vision_gguf import build_qwen4_exp_vision_gguf_map
from hipengine.loading.qwen4_exp_vision_materialize import materialize_qwen4_exp_vision_weights,plan_qwen4_exp_vision_residency
from hipengine.runtime.qwen4_exp_vision import Qwen4ExpVisionRunner

_MMPROJ=Path('/models/gguf/Qwen3.8-Flash-Next-mmproj/Qwen3.8-Flash-Next-BF16.gguf')

def _hip_available():
    try:ctypes.CDLL('libamdhip64.so')
    except OSError:return False
    return True

@pytest.mark.skipif(not _hip_available(),reason='HIP unavailable')
@pytest.mark.skipif(not _MMPROJ.exists(),reason='local mmproj unavailable')
def test_real_qwen4_exp_vision_runner_is_finite_deterministic_and_image_sensitive():
    from hipengine.core.hip import get_hip_runtime
    rt=get_hip_runtime();reader=GGUFReader(_MMPROJ);m=build_qwen4_exp_vision_gguf_map((reader.info,));plan=plan_qwen4_exp_vision_residency(m);resident=materialize_qwen4_exp_vision_weights((reader,),plan=plan,backend='hip_gfx1151',runtime=rt);runner=None
    try:
        runner=Qwen4ExpVisionRunner(resident,patch_weight0=reader.tensor_data('v.patch_embd.weight'),patch_weight1=reader.tensor_data('v.patch_embd.weight.1'),patch_bias=reader.tensor_data('v.patch_embd.bias'),position_embedding=reader.tensor_data('v.position_embd.weight'))
        black=np.zeros((32,32,3),np.uint8);pattern=np.zeros_like(black);pattern[:16,:16,0]=255;pattern[16:,16:,1]=255
        first=runner.encode(black);repeat=runner.encode(black);other=runner.encode(pattern)
        rectangle=np.zeros((32,64,3),np.uint8);rectangle[:16,:32,0]=255;rectangle[16:,32:,1]=255
        rectangular=runner.encode_image(rectangle)
        video=runner.encode_video(np.stack((black,pattern,black),axis=0))
    finally:
        if runner is not None:runner.close()
        resident.close()
    assert first.shape==(1,2560);assert np.isfinite(first).all();np.testing.assert_array_equal(first,repeat);assert not np.array_equal(first,other)
    assert rectangular.grid_thw==(1,2,4);assert rectangular.embeddings.shape==(2,2560);assert np.isfinite(rectangular.embeddings).all()
    assert video.grid_thw==(2,2,2);assert video.embeddings.shape==(2,2560);assert np.isfinite(video.embeddings).all()
    np.testing.assert_array_equal(video.embeddings[1:],first)
    assert not np.array_equal(video.embeddings[:1],first)


@pytest.mark.skipif(not _hip_available(),reason='HIP unavailable')
@pytest.mark.skipif(not _MMPROJ.exists(),reason='local mmproj unavailable')
def test_real_qwen4_exp_vision_streaming_matches_resident_and_frees_device_memory():
    from hipengine.core.hip import get_hip_runtime
    from hipengine.loading.qwen4_exp_vision_materialize import (
        materialize_qwen4_exp_vision_streaming_weights,
        qwen4_exp_vision_resident_device_bytes,
        qwen4_exp_vision_streaming_device_bytes,
    )

    rt = get_hip_runtime()
    reader = GGUFReader(_MMPROJ)
    model_map = build_qwen4_exp_vision_gguf_map((reader.info,))
    plan = plan_qwen4_exp_vision_residency(model_map)
    assert plan.device_weight_bytes == 907_523_008
    assert qwen4_exp_vision_streaming_device_bytes(plan) == 166_083_072
    assert qwen4_exp_vision_resident_device_bytes(plan) == 928_791_488
    patch = dict(
        patch_weight0=reader.tensor_data('v.patch_embd.weight'),
        patch_weight1=reader.tensor_data('v.patch_embd.weight.1'),
        patch_bias=reader.tensor_data('v.patch_embd.bias'),
        position_embedding=reader.tensor_data('v.position_embd.weight'),
    )
    black = np.zeros((32, 32, 3), np.uint8)
    pattern = np.zeros_like(black)
    pattern[:16, :16, 0] = 255
    pattern[16:, 16:, 1] = 255
    resident = materialize_qwen4_exp_vision_weights(
        (reader,), plan=plan, backend='hip_gfx1151', runtime=rt
    )
    resident_runner = None
    try:
        resident_runner = Qwen4ExpVisionRunner(resident, **patch)
        resident_image = resident_runner.encode_image(pattern)
        resident_video = resident_runner.encode_video(
            np.stack((black, pattern, black), axis=0)
        )
    finally:
        if resident_runner is not None:
            resident_runner.close()
        resident.close()

    streaming = materialize_qwen4_exp_vision_streaming_weights(
        (reader,), plan=plan, backend='hip_gfx1151', runtime=rt
    )
    assert streaming.device_weight_bytes == 144_814_592
    streaming_runner = None
    try:
        streaming_runner = Qwen4ExpVisionRunner(streaming, **patch)
        streaming_image = streaming_runner.encode_image(pattern)
        streaming_video = streaming_runner.encode_video(
            np.stack((black, pattern, black), axis=0)
        )
        np.testing.assert_array_equal(
            streaming_image.embeddings, resident_image.embeddings
        )
        np.testing.assert_array_equal(
            streaming_video.embeddings, resident_video.embeddings
        )
    finally:
        if streaming_runner is not None:
            streaming_runner.close()
        streaming.close()
