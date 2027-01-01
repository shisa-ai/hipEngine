"""The draft's prompt cache from long tiles, against the one from its own row-by-row kernels."""
from contextlib import closing
import os

import numpy as np
import pytest

from hipengine import LLM, SamplingParams
from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr


@pytest.mark.parametrize("length", [97, 1_500, 5_000])
def test_long_tiles_keep_the_draft_s_cache_and_the_answer(hip_test_target_arch, monkeypatch, length):
    target, head = os.getenv("QWEN4_TEST_TARGET"), os.getenv("QWEN4_TEST_MTP")
    if hip_test_target_arch != "gfx1151" or not target or not head:
        pytest.skip("requires gfx1151, QWEN4_TEST_TARGET and QWEN4_TEST_MTP")
    from hipengine.runtime import qwen4_exp_mtp_prefill as tiles

    rng = np.random.default_rng(length)
    prompt = tuple(int(token) for token in rng.integers(1_000, 60_000, size=length))
    params = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True, speculative_mtp=True)
    seen = {}
    for name in ("rows", "tiles"):
        with monkeypatch.context() as patch:
            if name == "rows":
                patch.setattr(tiles, "wide_projection", lambda owner: None)
            with closing(LLM(target, draft_model=head, max_sequence_length=6_144, max_active_requests=1,
                             prefix_cache="off")) as llm:
                out = llm.generate_detailed([prompt], params)[0]
                draft = llm._get_text_generator()._speculative_provider.draft
                workspace = draft._prefill_workspace
                assert (workspace.wide is not None) == (name == "tiles")
                assert workspace.rows == (tiles.WIDE_ROWS if name == "tiles" else tiles.NARROW_ROWS)
                width = draft.config.attention_kv_head_count * draft.config.attention_key_length
                bits = np.empty((length, width), np.uint16)
                copy_device_to_host(host_array_ptr(bits), DeviceBuffer(draft.attention.key_cache.ptr, bits.nbytes),
                                    bits.nbytes, runtime=draft.runtime)
                keys = (bits.astype(np.uint32) << 16).view(np.float32)
                index = np.empty((length, draft.config.indexer_key_length), np.float32)
                copy_device_to_host(host_array_ptr(index), DeviceBuffer(draft.index.raw_keys.ptr, index.nbytes),
                                    index.nbytes, runtime=draft.runtime)
                seen[name] = out.generated_token_ids, keys, index
    assert seen["rows"][0] == seen["tiles"][0]
    for left, right in zip(seen["rows"][1:], seen["tiles"][1:], strict=True):
        error = np.linalg.norm(left - right, axis=1) / np.linalg.norm(left, axis=1)
        assert np.isfinite(error).all() and np.median(error) < 0.01 and error.max() < 0.1, (np.median(error), error.max())
