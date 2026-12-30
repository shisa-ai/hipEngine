"""Live tier: Muse Glimmer DFlash exactness — greedy output == true AR.

The original 30B pair uses exact verification. On the public mtp-bench suite, the
DFlash provider's generated IDs must equal the plain AR generator's IDs
token-for-token. Also reports acceptance economics (accepted/proposed) and
checks the public LLM.generate_speculative_detailed surface on both profiles.

Requires ROCm + the local target/draft artifacts.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import pytest

from tests.support.muse_glimmer_artifacts import DRAFT, TARGET

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP_AVAILABLE = True
except OSError:
    _HIP_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _HIP_AVAILABLE, reason="ROCm runtime not available")

SUITE = Path(__file__).parent.parent / "benchmarks" / "prompts" / "mtpbench-code-general-ja.jsonl"
MAX_TOKENS = 48


@pytest.fixture(scope="module")
def generator():
    if not TARGET.exists() or not DRAFT.exists():
        pytest.skip("local Muse Glimmer artifacts not found")
    from hipengine.generation.muse_glimmer_dflash import make_muse_glimmer_dflash_text_provider
    from hipengine.generation.muse_glimmer_gguf import make_muse_glimmer_gguf_generator_gfx1151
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
            provider="dflash", draft_model=DRAFT, candidate_budget=15,
        ),
    )
    gen.attach_speculative_provider(provider)
    yield gen, provider
    gen.close()


def _suite_prompts() -> list[tuple[str, str]]:
    rows = [json.loads(line) for line in SUITE.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(row["id"], row["messages"][0]["content"]) for row in rows]


def _request(gen, prompt: str):
    from hipengine.generation.registry import GenerationRequest

    return GenerationRequest(
        prompts=(prompt,), max_tokens=MAX_TOKENS, temperature=0.0,
        top_p=1.0, ignore_eos=False,
    )


def test_dflash_ids_equal_true_ar_on_ten_prompt_suite(generator) -> None:
    gen, provider = generator
    prompts = _suite_prompts()
    assert len(prompts) == 10
    for pid, prompt in prompts:
        request = _request(gen, prompt)
        ar = gen.generate_detailed(request)[0]
        request = _request(gen, prompt)
        spec = gen.generate_speculative_detailed(request)[0]
        assert spec.generated_token_ids == ar.generated_token_ids, (
            f"{pid}: DFlash diverged from true AR\n"
            f"  ar:   {ar.generated_token_ids}\n  spec: {spec.generated_token_ids}"
        )
        assert spec.text == ar.text
    c = provider.counters
    # Ensure the comparison exercised a working drafter, not a plain fallback.
    assert 0 < c.accepted <= c.proposed
    print(f"\nDFlash economics: accepted {c.accepted}/{c.proposed} "
          f"({c.accepted / max(c.proposed, 1):.1%}), committed {c.committed}, "
          f"target forwards {c.target_forwards}, draft forwards {c.draft_forwards}")


@pytest.mark.parametrize('profile', ['production', 'fast'])
def test_public_llm_speculative_surface(generator, profile) -> None:
    import hipengine
    from hipengine import SamplingParams

    llm = hipengine.LLM(
        model=str(TARGET), speculative_provider="dflash",
        draft_model=str(DRAFT), execution_profile=profile, max_sequence_length=2048,
    )
    try:
        assert llm.supports_speculative
        caps = llm.speculative_capabilities
        assert caps.get("provider") == "dflash"
        params = SamplingParams(temperature=0.0, max_tokens=24)
        prompts = ["The capital of France is"]
        output, = llm.generate_speculative_detailed(prompts, params)
        assert output.generated_token_ids[0] == 13796  # oracle argmax " Paris"
        assert "Paris" in output.text
        if profile == 'fast':
            # This nonuniform Q4_K_M target cannot use the integer verifier.
            assert llm.resolved_execution_profile == 'fast'
            assert llm.speculative_capabilities['exactness_mode'] == 'target_corrected'
            assert 'no uniform Q4_K' in output.telemetry.diagnostics['verify_fallback']
            assert output.telemetry.diagnostics['specdec2_mtp2']['cycles'] > 0
            ordinary, = llm.generate_detailed(prompts, params)
            assert output.generated_token_ids == ordinary.generated_token_ids
    finally:
        llm.close()