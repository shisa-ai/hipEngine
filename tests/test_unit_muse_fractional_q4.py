"""Meta fractional Q4: pin the language-model grid independently of GGUF."""
import numpy as np
import pytest

from hipengine.quant.muse_fractional_q4 import FractionalQ4, quantize_activation


@pytest.mark.parametrize('backend', ['hip_gfx1100', 'hip_gfx1151'])
def test_packed_registration_and_quant_resolution(backend):
    from types import SimpleNamespace
    from hipengine.generation import register_builtin_generators
    from hipengine.generation.registry import resolve_text_generator
    from hipengine.models.registry import resolve_model
    from hipengine.speculative.registry import resolve_speculative_provider_candidate_budget

    register_builtin_generators()
    plugin = resolve_model('MuseGlimmerForConditionalGeneration')
    index = SimpleNamespace(config={'quantization_config': {'quant_method': 'fractional_q4'}})
    assert plugin.resolve_default_quant(index, model_path='.') == 'fractional_q4'
    assert plugin.resolve_default_quant(SimpleNamespace(), model_path='.') == 'gguf_q4_k_m'
    for quant, budget in [('gguf_q4_k_m', 4), ('fractional_q4', 7)]:
        assert callable(resolve_text_generator(model=plugin.name, backend=backend, quant=quant))
        assert resolve_speculative_provider_candidate_budget(
            'dflash', target_model=plugin.name, backend=backend, quant=quant,
        ) == budget


def test_assistant_maps_output_layers_to_next_inputs_and_validates_geometry():
    from types import SimpleNamespace
    from hipengine.loading.muse_fractional_q4 import assistant_config

    target = SimpleNamespace(n_embd=512, vocab_size=128, n_layers=6)
    spec = dict(target_layer_ids=[0, 3], mask_token_id=35, block_size=16, conv_kernel_size=2,
                conv_group_size=16, selector_rank=128, selector_top_k=16)
    config = dict(dflash_config=spec, is_causal=False, num_hidden_layers=2, hidden_size=512,
                  intermediate_size=1024, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=128, sliding_window=32, rope_parameters={'rope_theta': 10000},
                  rms_norm_eps=1e-5, vocab_size=128, use_sliding_window=True,
                  layer_types=['sliding_attention'] * 2)
    index = SimpleNamespace(config=config)
    assert assistant_config(index, target).target_layers == (1, 4)
    for bad in ({'target_layer_ids': [0, 5]}, {'target_layer_ids': [0, 0]},
                {'mask_token_id': 128}, {'selector_rank': 257}, {'selector_top_k': 17}):
        with pytest.raises(ValueError, match='assistant'):
            assistant_config(SimpleNamespace(config=dict(config, dflash_config=spec | bad)), target)
    for bad in ({'hidden_size': 256}, {'layer_types': ['sliding_attention']},
                {'attention_bias': True}, {'hidden_act': 'gelu'}, {'is_causal': True}):
        with pytest.raises(ValueError, match='assistant'):
            assistant_config(SimpleNamespace(config=config | bad), target)


def test_packed_generator_checks_pretokenized_rows_before_scheduler_admission():
    from types import SimpleNamespace
    from hipengine.generation.muse_fractional_q4 import FractionalGenerator
    from hipengine.generation.registry import GenerationRequest

    gen = object.__new__(FractionalGenerator)
    gen.config = SimpleNamespace(vocab_size=128)
    params = dict(max_tokens=1, temperature=0.0, top_p=1.0, ignore_eos=False)
    gen.validate_request(GenerationRequest(prompts=('text', (0, 17, 127)), **params))
    with pytest.raises(ValueError, match='outside.*vocabulary'):
        gen.validate_request(GenerationRequest(prompts=((0,), (1, 128)), **params))


def test_packed_prompt_rejects_invalid_embedding_rows_before_reusing_kv():
    from types import SimpleNamespace
    from hipengine.runtime.muse_fractional_q4 import FractionalTextSession

    session = object.__new__(FractionalTextSession)
    session.config = SimpleNamespace(vocab_size=128)
    session._length = session._history_valid = 3
    for bad in (-1, 128, 1000):
        with pytest.raises(ValueError, match='outside.*vocabulary'):
            session._begin_prefill(np.array([17, bad, 42]), 0)
        assert session._length == session._history_valid == 3
    session._begin_prefill(np.array([0, 17, 127]), 0)
    assert session._length == session._history_valid == 0


def test_even_low_fractional_offset_and_group_boundaries():
    codes = np.tile(np.arange(16, dtype=np.uint8), (2, 32))
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    scale = np.array([[0.25, 1], [0.5, 0.0625]], dtype=np.float16)
    offset = np.array([[-7.5, -6.25], [-9, -7.125]], dtype=np.float16)
    weight = FractionalQ4(packed, scale, offset)
    expected = (codes.astype(np.float64) + offset.repeat(256, axis=1)) * scale.repeat(256, axis=1)
    np.testing.assert_array_equal(weight.dequantize(), expected)
    for rows in (1, 7, 15, 16, 17, 33, 4096):
        x = np.random.default_rng(rows).standard_normal((rows, 512)).astype(np.float32)
        a, s = quantize_activation(x)
        reference = (a.astype(np.float64) * s) @ expected.T
        np.testing.assert_allclose(weight.integer_linear(x), reference, atol=1e-9, rtol=1e-12)


def test_activation_scale_floor_round_to_even_and_per_token_scaling():
    x = np.array([[0, 0, 0, 0], [127, 0.5, 1.5, -2.5], [-254, 1, 3, 5]], np.float32)
    a, s = quantize_activation(x)
    assert a.dtype == np.int8 and s.dtype == np.float16
    np.testing.assert_array_equal(s, [[2**-24], [1], [2]])
    np.testing.assert_array_equal(a, [[0]*4, [127, 0, 2, -2], [-127, 0, 2, 2]])


@pytest.mark.parametrize('cols', [0, 127, 129, 256])
def test_reject_bad_weight_groups(cols):
    with pytest.raises(ValueError, match='group'):
        FractionalQ4(np.zeros((1, cols), np.uint8), np.ones((1, 1), np.float16),
                     np.zeros((1, 1), np.float16))


def test_the_packed_drafter_is_attached_like_the_gguf_one(monkeypatch):
    from types import SimpleNamespace
    import hipengine.loading.muse_fractional_q4 as loading
    import hipengine.runtime.muse_fractional_q4 as runtime
    from hipengine.generation.muse_fractional_q4 import FractionalProvider
    from hipengine.speculative.registry import SpeculativeProviderConfig

    config = SimpleNamespace(block_size=16, sliding_window=32)
    drafter = SimpleNamespace(config=config, runtime=None, kv_rows=lambda: [], context_length=0,
                              can_resume=lambda rows: True, truncate=lambda rows: None)
    monkeypatch.setattr(loading, '_packed_index', lambda path, backend: (None,))
    monkeypatch.setattr(loading, 'assistant_config', lambda index, target: config)
    monkeypatch.setattr(runtime, 'FractionalDrafter', lambda *args, **kwargs: drafter)
    session = SimpleNamespace(loaded=None, max_context=64, runtime=None, prefill_chunk=32, drafter_rows=None)
    made, seen = [], []
    target = SimpleNamespace(
        backend='hip_gfx1151', config=None, _ensure_session=lambda: session,
        with_room=lambda make: made.append(make) or make(),
        prefix_reuse_start=lambda session, ids: seen.append(session.drafter_rows.prompt.tolist()) or 0,
    )
    provider = FractionalProvider(target, SpeculativeProviderConfig(
        provider='dflash', draft_model='assistant', candidate_budget=7))
    assert provider._ensure_drafter() is drafter is provider._ensure_drafter()
    assert len(made) == 1  # Stored prompts give way to it when memory is short.
    assert provider._resume(session, drafter, (5, 6, 7)) == 0
    assert seen == [[5, 6, 7]] and session.drafter_rows.prompt is None


def test_the_packed_session_may_store_prompts_up_to_its_context(monkeypatch):
    from types import SimpleNamespace
    import hipengine.core.hip as hip
    import hipengine.loading.muse_fractional_q4 as loading
    import hipengine.runtime.muse_fractional_q4 as runtime
    from hipengine.generation.muse_fractional_q4 import FractionalGenerator
    from hipengine.kvcache.prompt_reuse import PromptReuse

    monkeypatch.setattr(hip, 'get_hip_runtime', lambda: None)
    monkeypatch.setattr(loading, 'materialize_text', lambda path, **kwargs: 'weights')
    monkeypatch.setattr(runtime, 'FractionalTextSession', lambda loaded, **kwargs: SimpleNamespace(loaded=loaded))
    gen = object.__new__(FractionalGenerator)
    gen.model_path, gen.backend, gen.context_length = 'model', 'hip_gfx1151', 640
    gen._session, gen._reuse = None, PromptReuse(0)
    assert gen._ensure_session() is gen._session and gen._loaded == 'weights'
    assert gen._reuse.context == 640
