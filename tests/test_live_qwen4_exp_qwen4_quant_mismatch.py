"""Naming the Flash-Next layout for a Qwen4 artifact is refused, on the real artifact.

An explicit ``quant`` is not checked against the artifact's tensor inventory.
Without the geometry check in the profile binder, ``quant="gguf_ud_q4_k_xl"``
would bind Flash-Next's certified production plan to a Qwen4-35B-A3B model.
Needs the HIP runtime and the local artifact.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hipengine import LLM, SamplingParams

from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")

_MODEL = Path("/models/gguf/unsloth-Qwen4-35B-A3B-UD-Q4_K_XL/UD-Q4_K_XL")


def test_flash_next_layout_is_refused_for_a_qwen4_artifact() -> None:
    if not _MODEL.exists():
        pytest.skip(f"local Qwen4-35B-A3B artifact missing: {_MODEL}")
    llm = LLM(str(_MODEL), backend="hip_gfx1151", quant="gguf_ud_q4_k_xl", max_sequence_length=2048)

    assert llm.resolved_execution_profile == "production"

    with pytest.raises(Exception, match="this artifact is 'qwen4_35b_a3b'.*quant='gguf_qwen4_35b_a3b_ud_q4_k_xl'"):
        llm.generate(["The capital of France is"], SamplingParams(max_tokens=4))


def test_its_own_layout_resolves_from_the_header() -> None:
    if not _MODEL.exists():
        pytest.skip(f"local Qwen4-35B-A3B artifact missing: {_MODEL}")
    llm = LLM(str(_MODEL), backend="hip_gfx1151", max_sequence_length=2048)

    assert llm.resolved_quant == "gguf_qwen4_35b_a3b_ud_q4_k_xl"
    # The first greedy tokens; llama.cpp continues the same way for 24 tokens.
    assert llm.generate(["The capital of France is"], SamplingParams(max_tokens=8))[0].startswith(" Paris.")
