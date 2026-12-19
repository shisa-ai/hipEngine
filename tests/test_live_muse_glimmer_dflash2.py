"""Live tier: Muse Glimmer 1.5 DFlash2 exactness, acceptance, and public surface.

Requires ROCm + the local 1.5 target/draft artifacts. Greedy speculative output
must equal true AR token-for-token; the selector must actually propose accepted
tokens (not a silent AR fallback).
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import pytest

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP_AVAILABLE = True
except OSError:
    _HIP_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _HIP_AVAILABLE, reason="ROCm runtime not available")

TARGET = Path(
    "/models/gguf/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
)
DRAFT = Path(
    "/models/gguf/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
)
PROMPT = "The capital of France is"
MAX_TOKENS = 24


@pytest.fixture(scope="module")
def generator():
    if not TARGET.exists() or not DRAFT.exists():
        pytest.skip("local Muse Glimmer 1.5 artifacts not found")
    from hipengine.generation.muse_glimmer_dflash import (
        make_muse_glimmer_dflash_text_provider,
    )
    from hipengine.generation.muse_glimmer_gguf import (
        make_muse_glimmer_gguf_generator_gfx1151,
    )
    from hipengine.loading.gguf import scan_gguf
    from hipengine.models.muse_glimmer import MUSE_GLIMMER_GGUF
    from hipengine.speculative.registry import SpeculativeProviderConfig

    gen = make_muse_glimmer_gguf_generator_gfx1151(
        model_path=TARGET, weight_index=scan_gguf(TARGET),
        model_plugin=MUSE_GLIMMER_GGUF, max_sequence_length=2048,
    )
    provider = make_muse_glimmer_dflash_text_provider(
        target_generator=gen,
        config=SpeculativeProviderConfig(
            provider="dflash", draft_model=DRAFT, candidate_budget=4,
        ),
    )
    gen.attach_speculative_provider(provider)
    yield gen, provider
    gen.close()


def _request(prompt: str, max_tokens: int = MAX_TOKENS):
    from hipengine.generation.registry import GenerationRequest

    return GenerationRequest(
        prompts=(prompt,), max_tokens=max_tokens, temperature=0.0,
        top_p=1.0, ignore_eos=False,
    )


def test_dflash2_ids_equal_true_ar_and_accept(generator) -> None:
    gen, provider = generator
    ar = gen.generate_detailed(_request(PROMPT))[0]
    spec = gen.generate_speculative_detailed(_request(PROMPT))[0]
    assert spec.generated_token_ids == ar.generated_token_ids
    assert spec.text == ar.text
    assert spec.generated_token_ids[0] == 13796  # " Paris"
    counters = provider.counters
    assert counters.proposed > 0
    assert counters.accepted > 0
    print(
        f"\nDFlash2 1.5 economics: accepted {counters.accepted}/{counters.proposed} "
        f"({counters.accepted / counters.proposed:.1%}), committed {counters.committed}, "
        f"target forwards {counters.target_forwards}, draft forwards {counters.draft_forwards}"
    )


def test_public_llm_surface_uses_dflash2_provider() -> None:
    if not TARGET.exists() or not DRAFT.exists():
        pytest.skip("local Muse Glimmer 1.5 artifacts not found")
    import hipengine
    from hipengine import SamplingParams

    llm = hipengine.LLM(
        model=str(TARGET), speculative_provider="dflash",
        draft_model=str(DRAFT), max_sequence_length=2048,
    )
    try:
        assert llm.supports_speculative
        caps = llm.speculative_capabilities
        assert caps.get("provider") == "dflash"
        outputs = llm.generate_speculative_detailed(
            [PROMPT], SamplingParams(temperature=0.0, max_tokens=16)
        )
        assert len(outputs) == 1
        assert outputs[0].generated_token_ids[0] == 13796
        assert "Paris" in outputs[0].text
    finally:
        llm.close()
