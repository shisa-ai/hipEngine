"""Live tier: Muse Glimmer 1.5 SoloSpec through the public loader.

The reference decodes one token per pass with the same INT8 verifier. A packed
block, its siblings, its drafts and its adapter must not change any choice.
"""

from __future__ import annotations

from contextlib import closing
import ctypes
from dataclasses import replace

import numpy as np
import pytest

from tests.support.muse_glimmer_artifacts import SOLOSPEC_15 as ADAPTER, TARGET_15 as TARGET

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP_AVAILABLE = True
except OSError:
    _HIP_AVAILABLE = False

pytestmark = [
    pytest.mark.skipif(not _HIP_AVAILABLE, reason="ROCm runtime not available"),
    pytest.mark.skipif(not TARGET.is_file() or not ADAPTER.is_file(), reason="requires local Glimmer 1.5 and adapter"),
]
PROMPT = "Explain why the sky is blue in simple terms."
CONTEXT = 2304  # Just past the 2,048-token attention window.


@pytest.fixture(scope="module")
def llm(hip_test_target_arch):
    from hipengine import LLM

    # The provider follows from what the draft file is.
    with closing(LLM(str(TARGET), backend=f"hip_{hip_test_target_arch}", execution_profile="fast",
                     draft_model=str(ADAPTER), max_sequence_length=CONTEXT)) as llm:
        yield llm


@pytest.fixture(scope="module")
def generator(llm):
    gen = llm._get_text_generator()
    assert gen.speculative_capabilities()["provider"] == "solospec"
    return gen


def _request(prompt, max_tokens, **fields):
    from hipengine.generation.registry import GenerationRequest

    return GenerationRequest(prompts=(prompt,), **{**dict(
        max_tokens=max_tokens, temperature=0.0, top_p=1.0, ignore_eos=False), **fields})


def _one_by_one(gen, request):
    """The same arithmetic, one row per pass and no drafts."""
    from hipengine.generation.sampling import row_sampling_state, select_token

    session = gen._ensure_session()
    ids = request.prompt_token_ids(0, gen.tokenize)
    state, stops, out = row_sampling_state(request, ids), gen.stop_ids(request), []
    with session.uniform_verification(gen.uniform_verify_variant):
        row = session.prefill(ids)
        while True:
            out.append(int(select_token(row, request, state).token_id))
            if out[-1] in stops or len(out) == request.max_tokens:
                break
            row = session.verify_with_taps([out[-1]], ())[0][0]
    session.truncate(len(ids))
    return tuple(out)


def _check(gen, request):
    want = _one_by_one(gen, request)
    got, = gen.generate_speculative_detailed(request)
    assert got.generated_token_ids == want
    # No later request may continue from the INT8 rows.
    assert gen._ensure_session().history.size == got.prompt_tokens
    return got


def test_greedy_matches_one_row_passes_and_stops(generator):
    provider = generator._speculative_provider
    before = replace(provider.counters)
    request = _request(PROMPT, 64)
    out = _check(generator, request).generated_token_ids
    now = provider.counters
    assert now.accepted - before.accepted > (now.target_forwards - before.target_forwards) // 2
    stop = next(t for i, t in enumerate(out) if i > 10 and t not in out[:i])
    stopped = _check(generator, replace(request, stop_token_ids=(stop,)))
    assert stopped.finish_details.reason == "stop" and stopped.generated_token_ids[-1] == stop
    for tokens in (1, 2, 13):
        assert _check(generator, replace(request, max_tokens=tokens)).generated_token_ids == out[:tokens]


def test_sampled_draws_ignore_rejected_rows(generator):
    request = _request(PROMPT, 40, temperature=0.8, top_p=0.95, top_k=40, min_p=0.02, seed=42,
                       repetition_penalty=1.1, presence_penalty=0.3)
    one = _check(generator, request).generated_token_ids
    assert _check(generator, replace(request, seed=7)).generated_token_ids != one


def test_long_copies_use_the_wide_block(generator):
    provider = generator._speculative_provider
    source = " ".join(f"item_{i:03d}" for i in range(40))
    before = provider.counters.lookup_accepted
    _check(generator, _request(f"Repeat the following sequence verbatim:\n{source}\n\nSequence:\n", 96))
    assert provider.counters.lookup_accepted > before


def test_past_the_attention_window_and_to_the_last_context_slot(generator):
    ids = tuple(generator.tokenize("The river runs past the mill and under the old bridge. " * 400))
    _check(generator, _request(ids[:2100], 24, ignore_eos=True))
    for room in (5, 22):
        _check(generator, _request(ids[:CONTEXT - room], room, ignore_eos=True))


def test_checked_rows_never_read_drafts_or_siblings(generator):
    from hipengine.speculative.solospec import Proposal, chain

    session = generator._ensure_session()
    ids = generator.tokenize(PROMPT)
    with session.uniform_verification(generator.uniform_verify_variant):
        root = int(np.argmax(session.prefill(ids)))
        tokens = [root]
        rows = []
        for _ in range(5):
            rows.append(session.verify_with_taps([tokens[-1]], ())[0][0])
            tokens.append(int(np.argmax(rows[-1])))
        session.truncate(len(ids))
        wrong = [t + 1 for t in tokens]
        # The right continuation sits behind wrong siblings at every level.
        tree = Proposal((root, wrong[1], tokens[1], wrong[2], tokens[2], wrong[3], tokens[3]),
                        (-1, 0, 0, 2, 2, 4, 4), 2)
        logits, _, _ = session.verify_and_draft(tree, 9, logits=True)
        np.testing.assert_array_equal(logits[[0, 2, 4, 6]], rows[:4])
        path, token = tree.accept(lambda row: int(np.argmax(logits[row])))
        assert path == [0, 2, 4, 6] and token == tokens[4]
        session.commit_path(path)
        assert session.history[len(ids):].tolist() == tokens[:4]
        # The kept rows must also be right in the cache.
        logits, _, _ = session.verify_and_draft(chain(token, ()), 12, logits=True)
        np.testing.assert_array_equal(logits[0], rows[4])
        session.truncate(len(ids))


def test_ordinary_requests_are_unchanged(llm, generator):
    from hipengine import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=24)
    plain, = generator.generate_detailed(_request(PROMPT, 24))
    generator.generate_speculative_detailed(_request(PROMPT, 40))
    again, = generator.generate_detailed(_request(PROMPT, 24))
    assert again.generated_token_ids == plain.generated_token_ids
    assert llm.generate([PROMPT], params)


def test_production_drafts_and_strict_names_what_is_missing(hip_test_target_arch):
    from hipengine import LLM, SamplingParams

    def load(profile):
        return closing(LLM(str(TARGET), backend=f"hip_{hip_test_target_arch}", execution_profile=profile,
                           draft_model=str(ADAPTER), max_sequence_length=CONTEXT))

    with load("production") as llm:
        for params in (SamplingParams(temperature=0, max_tokens=24),
                       SamplingParams(temperature=0.7, top_p=0.95, seed=1, max_tokens=24)):
            if params.temperature and hip_test_target_arch == "gfx1100":
                with pytest.raises(NotImplementedError, match="SoloSpec does not implement: temperature"):
                    llm.generate_speculative_detailed([PROMPT], params)
                continue
            out, = llm.generate_speculative_detailed([PROMPT], params)
            assert out.telemetry.decode_state.execution_path == "muse_glimmer_solospec_uniform_int8"
            assert out.telemetry.diagnostics["specdec2_mtp2"]["accepted_draft_tokens"] > 0
    with load("strict") as llm, pytest.raises(Exception, match="INT8 verifier.*execution_profile='production'"):
        llm._get_text_generator()
