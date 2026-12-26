from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation import GenerationRequest, register_builtin_generators, resolve_text_generator
from hipengine.generation.inkling2_mini import Inkling2ReferenceGenerator
from hipengine.models import resolve_model
from hipengine.quant import resolve_quant


def test_original_architecture_resolves_to_cpu_reference_factory():
    register_builtin_generators()
    model = resolve_model("Inkling2LoopForConditionalGeneration")
    quant = resolve_quant(model.default_quant)
    assert quant.compute_dtype == "fp32"
    factory = resolve_text_generator(model=model.name, backend="cpu_reference", quant=quant.name)
    assert factory is Inkling2ReferenceGenerator


def test_gfx1100_profiles_resolve_vocabulary_dense_and_expert_variants():
    from hipengine.execution_profiles import resolve_default_execution_profile, resolve_runtime_profile

    register_builtin_generators()
    model = resolve_model("Inkling2LoopForConditionalGeneration")
    key = dict(model=model.name, backend="hip_gfx1100", quant=model.default_quant)
    assert resolve_default_execution_profile(**key) == "production"
    native = resolve_runtime_profile(**key, profile="production")
    strict = resolve_runtime_profile(**key, profile="strict")
    assert not native.fell_back_to_strict
    fast = {item["layer"]: item for item in native.manifest["selections"]}
    exact = {item["layer"]: item for item in strict.manifest["selections"]}
    assert fast.keys() == exact.keys() == {
        "inkling2_vocabulary_projection", "inkling2_dense_projection", "inkling2_routed_ffn",
    }
    for layer, production, fallback in (
        ("inkling2_vocabulary_projection", "native_bf16", "fp32_rocblas"),
        ("inkling2_dense_projection", "native_bf16_threads64", "fp32_rocblas"),
        ("inkling2_routed_ffn", "device_pointwise", "host_pointwise"),
    ):
        assert fast[layer]["selected_variant"] == production
        assert fast[layer]["strict_fallback_variant"] == fallback
        assert exact[layer]["selected_variant"] == fallback


def test_cpu_reference_generation_uses_shared_sampler_and_enforces_context():
    class Session:
        def step(self, token, *, logits=True):
            tokens.append(token)
            return np.array([0, 9, 1], dtype=np.float32) if logits else None

    tokens = []
    gen = Inkling2ReferenceGenerator.__new__(Inkling2ReferenceGenerator)
    gen.model = SimpleNamespace(session=lambda capacity: Session())
    gen.tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(str, ids)))
    gen.max_sequence_length = 4
    gen.eos_token_id = 1
    req = GenerationRequest(prompts=((2, 0),), max_tokens=2, temperature=0, top_p=1, ignore_eos=False)
    output, = gen.generate_detailed(req)
    assert output.generated_token_ids == (1,)
    assert output.prompt_tokens == 2
    assert output.finish_details.reason == "stop"
    assert output.finish_details.eos_token_id == 1
    assert tokens == [2, 0]
    req = GenerationRequest(prompts=((2, 0),), max_tokens=3, temperature=0, top_p=1, ignore_eos=False)
    with pytest.raises(ValueError, match="context"):
        gen.generate_detailed(req)


@pytest.mark.parametrize("length", [1, 3, 4, 8])
def test_enabled_prefill_chunks_prompt_and_requests_only_last_logits(length):
    calls = []

    def run(tokens, logits):
        calls.append((tuple(tokens), logits))
        return np.array([0, 9, 1], dtype=np.float32) if logits else None

    session = SimpleNamespace(step=lambda token, *, logits: run([token], logits),
                              prefill_block=lambda tokens, *, logits: run(tokens, logits))
    gen = Inkling2ReferenceGenerator.__new__(Inkling2ReferenceGenerator)
    gen.prefill_block_width = 3
    gen.model = SimpleNamespace(session=lambda capacity: session)
    gen.tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(map(str, ids)))
    gen.max_sequence_length = length + 1
    gen.eos_token_id = 1
    ids = tuple(range(length))
    req = GenerationRequest(prompts=(ids,), max_tokens=1, temperature=0, top_p=1, ignore_eos=False)
    output, = gen.generate_detailed(req)
    assert output.generated_token_ids == (1,)
    assert calls == [(ids[i:i + 3], i + 3 >= length) for i in range(0, length, 3)]


def test_generators_count_tokens_for_server_admission():
    """`hipengine serve` counts tokens at startup and before admitting a request (2026-11-25)."""
    from hipengine.generation.inkling2_gguf import Inkling2GGUFGenerator

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return SimpleNamespace(ids=tuple(range(len(text.split()))))

    for cls in (Inkling2ReferenceGenerator, Inkling2GGUFGenerator):
        generator = cls.__new__(cls)
        generator.tokenizer = Tokenizer()
        assert generator.count_tokens("a b c") == 3 and generator.tokenize("a b") == (0, 1)


def test_prepare_request_scratch_opens_one_session_per_slot_and_releases_them():
    """The server's startup probe asks for the admitted size; each request owns its session."""
    opened, closed = [], []

    class Model:
        def session(self, capacity):
            opened.append(capacity)
            return SimpleNamespace(close=lambda: closed.append(capacity))

    generator = Inkling2ReferenceGenerator.__new__(Inkling2ReferenceGenerator)
    generator.model = Model()
    generator.max_sequence_length = 4096
    result = generator.prepare_request_scratch(
        max_prompt_tokens=4095, max_new_tokens=0, sampling_params=None, max_batch_size=2,
        release_after_probe=True)
    assert opened == [4095, 4095] and closed == [4095, 4095]
    assert result == {"sequence_capacity": 4095, "sessions": 2, "released": True}
    assert generator.prepare_request_scratch(max_prompt_tokens=100, max_new_tokens=9, max_batch_size=1,
                                             release_after_probe=False) == {
        "sequence_capacity": 108, "sessions": 1, "released": False}
    assert opened == [4095, 4095, 108] and closed == [4095, 4095]
    for prompt, new, batch in ((4096, 8, 1), (0, 1, 1), (10, 1, 0)):
        with pytest.raises(ValueError, match="sequence capacity"):
            generator.prepare_request_scratch(max_prompt_tokens=prompt, max_new_tokens=new, max_batch_size=batch)
    assert opened == [4095, 4095, 108]


def test_the_chat_template_can_be_a_file_beside_the_weights(tmp_path):
    generator = object.__new__(Inkling2ReferenceGenerator)
    generator.model_path, generator._gguf_chat_template = tmp_path, ""
    assert generator._chat_template() == ""
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    generator._cached_chat_template = None
    assert generator._chat_template() == "{{ messages }}"
