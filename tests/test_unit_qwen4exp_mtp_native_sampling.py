"""Native GPU sampling for Qwen4 MTP verify rows preserves host sampler semantics."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.qwen4_exp_mtp import Qwen4ExpMTPTextProvider
from hipengine.generation.sampling import select_token
from hipengine.speculative.registry import SpeculativeProviderConfig
from tests.test_unit_qwen4exp_mtp_sampling import Draft, Target, provider
from tests.test_unit_qwen4exp_mtp_structured import CASES, configure
from tests.test_unit_qwen4exp_sampling import generator, request


class NativeTarget(Target):
    """Host-backed stand-in that exposes the resident runner's native hooks."""

    def __init__(self, *, constant=None):
        super().__init__(constant=constant)
        self.native_calls = []
        self._verify_rows = ()

    def _sample(self, scores, params, state, grammar_mask_words=None):
        values = np.asarray(scores, dtype=np.float32)
        if grammar_mask_words is not None:
            words = np.asarray(grammar_mask_words, dtype=np.uint32)
            allowed = np.unpackbits(words.view(np.uint8), bitorder="little")[: values.size]
            values = values.copy()
            values[~allowed.astype(bool)] = -np.inf
        result = select_token(values, params, state)
        self.native_calls.append(int(result.token_id))
        return result

    def prefill(self, ids, *, capture_logits=True, **kwargs):
        result = super().prefill(ids, capture_logits=capture_logits, **kwargs)
        return result

    def sample_native(self, params, state, *, stream=0):
        return self._sample(self.scores(), params, state)

    def sample_native_with_grammar(self, params, state, grammar_mask_words, *, stream=0):
        return self._sample(self.scores(), params, state, grammar_mask_words)

    def verify_target_block_state_rows(self, inputs, *, capture_logits=False):
        self.calls.append(('verify', tuple(inputs), capture_logits))
        self.pending = list(self.history)
        self.inputs = list(inputs)
        rows = []
        for token in inputs:
            self.history.append(int(token))
            rows.append(self.scores())
        self.position = len(self.history)
        self._verify_rows = tuple(rows)
        return SimpleNamespace(
            token_ids=tuple(int(np.argmax(row)) for row in rows),
            logits=tuple(rows) if capture_logits else (),
            hidden_seeds=np.ones((len(rows), 8), dtype=np.float32),
        )

    def sample_verify_row_native(self, row, params, state, *, grammar_mask_words=None, stream=0):
        return self._sample(self._verify_rows[int(row)], params, state, grammar_mask_words)


def native_provider():
    target = NativeTarget()
    model = generator(target)
    draft = Draft(ord('x'))
    obj = Qwen4ExpMTPTextProvider(
        target_generator=model,
        config=SpeculativeProviderConfig(
            provider='qwen4_exp_mtp', draft_model='/tmp/fake', candidate_budget=3,
        ),
        draft_runner=draft,
        draft_resident=object(),
    )
    return obj, target, draft


@pytest.mark.parametrize('spec,text', CASES)
def test_native_mtp_sampling_matches_host_for_grammar_and_tool_routes(spec, text):
    host_obj, host_target, _ = provider(batched=True, candidate=ord('x'))
    host_ids = configure(host_obj.target_generator, host_target, text,
                         invalid_argmax=not spec.get('reasoning_open'))
    native_obj, native_target, _ = native_provider()
    configure(native_obj.target_generator, native_target, text,
              invalid_argmax=not spec.get('reasoning_open'))
    ar_target = Target()
    ar = generator(ar_target)
    configure(ar, ar_target, text, invalid_argmax=not spec.get('reasoning_open'))
    thinking = ({'thinking_hard_token_cap': 1, 'thinking_close_token_ids': (260,)}
                if spec.get('reasoning_open') else {})
    req = request(max_tokens=len(host_ids) + 4, temperature=0.8, grammar=spec,
                  top_logprobs=2, **thinking)
    expected = ar.generate_detailed(req)[0]
    host = host_obj.generate_detailed(req)[0]
    actual = native_obj.generate_detailed(req)[0]
    assert actual.generated_token_ids == host.generated_token_ids == expected.generated_token_ids
    assert actual.token_logprobs == host.token_logprobs == expected.token_logprobs
    assert actual.text == expected.text == text
    if not spec.get('reasoning_open'):
        assert native_target.native_calls
        assert any(call[0] == 'verify' and call[2] is False for call in native_target.calls)
        assert all(call[2] is True for call in host_target.calls if call[0] in ('prefill', 'step', 'verify'))


def test_native_grammar_route_requires_the_grammar_sampling_hook():
    obj, target, _ = native_provider()
    target.sample_native_with_grammar = None
    spec, text = next((spec, text) for spec, text in CASES if spec is not None)
    configure(obj.target_generator, target, text,
              invalid_argmax=not spec.get('reasoning_open'))
    req = request(max_tokens=12, temperature=0.8, grammar=spec)
    output = obj.generate_detailed(req)[0]
    assert output.generated_token_ids
    assert any(call[0] == 'verify' and call[2] is True for call in target.calls)
    assert not target.native_calls
