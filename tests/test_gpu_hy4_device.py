"""The device-resident Hy4 forward reproduces the host session on real weights.

Opt-in: needs a Hy4 Flash GGUF. Set ``HIPENGINE_HY4_MODEL`` to the first shard.
One model load covers both checks: the session-level comparison against
``Hy4Session`` and the public ``LLM`` route.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")

MODEL = Path(os.environ.get('HIPENGINE_HY4_MODEL', '/nonexistent'))
PROMPT = ('Planning a release: list the steps, name the risks for each step, and say what you would check '
          'before shipping. Keep the answer short and concrete.\n\n')


def _kl(reference, actual):
    a = np.exp(reference - reference.max())
    b = np.exp(actual - actual.max())
    a /= a.sum()
    b /= b.sum()
    mask = a > 1e-12
    return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))


@pytest.mark.skipif(not MODEL.exists(), reason='set HIPENGINE_HY4_MODEL to the first Hy4 GGUF shard')
def test_device_session_matches_host_session_and_public_route(monkeypatch):
    from hipengine import LLM, SamplingParams
    from hipengine.generation import hy4_gguf
    from hipengine.runtime.hy4_device import Hy4DeviceSession, missing_capability, sparse_limit
    from hipengine.runtime.hy4_runner import Hy4Session
    from hipengine.runtime.hy4_weights import HY4_PREFILL_ROWS

    # Production uses FP16 attention and int8 activations; only strict mirrors the FP32 host path.
    llm = LLM(MODEL, backend='hip_gfx1151', max_sequence_length=320, max_active_requests=1,
              execution_profile='strict')
    try:
        llm.prepare()
        generator = llm._get_text_generator()
        cfg, weights, engram = generator.model.config, generator.weights, generator.engram
        assert missing_capability(weights, cfg) is None
        tokens = tuple(generator.tokenize(PROMPT)[:96])
        outputs = 4
        needed = len(tokens) + outputs
        assert needed <= sparse_limit(cfg)

        reference_session = Hy4Session(cfg, weights, engram, needed, prompt_length=len(tokens))
        # Only the last chunk computes logits; earlier chunks return None.
        reference = [reference_session.prefill_chunk(tokens[first:first + HY4_PREFILL_ROWS],
                                                     logits=first + HY4_PREFILL_ROWS >= len(tokens))
                     for first in range(0, len(tokens), HY4_PREFILL_ROWS)]
        for _ in range(outputs):
            reference.append(reference_session.step(int(np.argmax(reference[-1]))))

        session = Hy4DeviceSession(cfg, weights, engram, needed, prompt_length=len(tokens))
        try:
            actual = [session.prefill_chunk(tokens[first:first + HY4_PREFILL_ROWS],
                                            logits=first + HY4_PREFILL_ROWS >= len(tokens))
                      for first in range(0, len(tokens), HY4_PREFILL_ROWS)]
            for _ in range(outputs):
                actual.append(session.step(int(np.argmax(actual[-1]))))
        finally:
            session.close()
        assert session._closed

        chunks = (len(tokens) + HY4_PREFILL_ROWS - 1) // HY4_PREFILL_ROWS
        for step, (expected, produced) in enumerate(zip(reference[chunks - 1:], actual[chunks - 1:], strict=True)):
            # Block reductions reorder FP32 sums; the contract is agreement, not bit equality.
            assert _kl(expected, produced) < 1e-5, step
            assert np.linalg.norm(expected - produced) / np.linalg.norm(expected) < 5e-4, step
            assert int(np.argmax(produced)) == int(np.argmax(expected)), step
        # Each sampled token is the argmax of the previous logits; the last step's logits are unused.
        greedy = [int(np.argmax(x)) for x in actual[chunks - 1:-1]]

        # The public route selects the device session and releases it.
        built = []
        real = hy4_gguf.Hy4DeviceSession

        def counting(*args, **kwargs):
            built_session = real(*args, **kwargs)
            built.append(built_session)
            return built_session

        monkeypatch.setattr(hy4_gguf, 'Hy4DeviceSession', counting)
        out, = llm.generate_detailed(tokens, SamplingParams(max_tokens=outputs, temperature=0, seed=12345,
                                                            ignore_eos=True))
        assert len(built) == 1 and built[0]._closed
        assert tuple(out.generated_token_ids) == tuple(greedy)
    finally:
        llm.close()
