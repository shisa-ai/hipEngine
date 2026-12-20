"""Exercise the official text checkpoint without converting it to GGUF."""
from pathlib import Path

import numpy as np
import pytest


def test_fractional_public_target_and_assistant(hip_test_target_arch):
    import hipengine
    from hipengine import SamplingParams

    hub = Path.home() / '.cache/huggingface/hub'
    paths = []
    for suffix in ('', '-assistant'):
        roots = hub.glob(f'models--meta-models--Muse-Glimmer-1.5-30B-INT4{suffix}/snapshots/*')
        path = next((p for p in roots if (p / 'model.safetensors.index.json').exists()), None)
        if path is None:
            pytest.skip('official target and assistant required')
        paths.append(str(path))
    llm = hipengine.LLM(model=paths[0], draft_model=paths[1], speculative_provider='dflash',
                        max_sequence_length=1024)
    try:
        assert llm.resolved_quant == 'fractional_q4'
        params = SamplingParams(temperature=0, max_tokens=24)
        prompt = ['The capital of France is']
        normal = llm.generate_detailed(prompt, params)[0]
        drafted = llm.generate_speculative_detailed(prompt, params)[0]
        assert normal.generated_token_ids[0] == 13796
        assert normal.generated_token_ids == drafted.generated_token_ids
        assert llm.speculative_capabilities['provider'] == 'dflash'
        provider = llm._text_generator._speculative_provider
        assert provider.candidate_budget == 7
        assert provider.counters.draft_forwards and provider.counters.accepted
        target = provider.target
        rendered = target.render_chat_prompt([{'role': 'user', 'content': 'Hello'}])
        assert target.tokenize(rendered).count(target.tokenizer.bos_token_id) == 1
        assert target._session.execution_path() == 'muse_fractional_q4_int8_bf16_kv'
        assert target._session._verify_graph_exec
        # Exercise the wider prefill owner as well as decode/verify. A bad
        # prompt must not reuse an embedding from the preceding valid request.
        long_prompt = [rendered + ' Count from one to ten.' * 6]
        assert len(target.tokenize(long_prompt[0])) > 16
        short = SamplingParams(temperature=0, max_tokens=6)
        expected = llm.generate(long_prompt, short)
        for generate in (llm.generate_detailed, llm.generate_speculative_detailed):
            with pytest.raises(ValueError, match='outside.*vocabulary'):
                generate([(1, target.config.vocab_size)], short)
            assert generate(long_prompt, short)[0].text == expected[0]
    finally:
        llm.close()


def test_fractional_text_session(hip_test_target_arch):
    from hipengine.kernels.backends import resolve_backend
    from hipengine.runtime.muse_fractional_q4 import create_session

    roots = Path.home().glob('.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-INT4/snapshots/*')
    path = next((p for p in roots if (p / 'model.safetensors.index.json').exists()), None)
    if not path:
        pytest.skip('official INT4 target not cached')
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(path / 'tokenizer.json'))
    ids = tokenizer.encode('The capital of France is', add_special_tokens=False).ids
    with create_session(path, backend=resolve_backend(execution_device=True), max_context=2048) as session:
        logits = session.prefill(ids)
        assert np.isfinite(logits).all()
        first = int(logits.argmax())
        assert tokenizer.decode([first]).strip() == 'Paris'
        expected = session.decode_step(first).copy()
        assert np.isfinite(expected).all()
        for width in (2, 5, 16, 17, 32):
            session.truncate(len(ids))
            actual, _ = session.verify_with_taps([first] * width, (2, 14, 26, 38, 50))
            np.testing.assert_array_equal(actual[0], expected)
