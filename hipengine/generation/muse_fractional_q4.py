"""Packed Muse text target and optional DFlash2 assistant, with BF16 KV."""
from functools import partial
import json
from pathlib import Path
import time

from hipengine.chat.muse_glimmer import MuseGlimmerReasoningParser
from hipengine.generation.muse_glimmer_dflash import MuseGlimmerDFlashTextProvider
from hipengine.generation.muse_glimmer_gguf import MuseGlimmerGGUFGenerator, _DEFAULT_CONTEXT
from hipengine.generation.registry import register_text_generator
from hipengine.speculative.registry import SpeculativeProviderKey, register_speculative_provider


class _PackedTokenizer:
    def __init__(self, path, text):
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(path / 'tokenizer.json'))
        self.bos_token_id = text['bos_token_id']
        self.eos_token_id = text['eos_token_id']
        self.padding_token_id = text['pad_token_id']
        generation = path / 'generation_config.json'
        stops = json.loads(generation.read_text()).get('eos_token_id') if generation.exists() else None
        self.stop_token_ids = tuple(stops) if isinstance(stops, list) else (stops or self.eos_token_id,)

    def encode(self, text, *, add_special_tokens=False):
        # Rendered ATEM prompts already include the beginning-of-text marker.
        ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        if add_special_tokens and (not ids or ids[0] != self.bos_token_id):
            ids.insert(0, self.bos_token_id)
        return ids

    def decode(self, ids, *, skip_special=False):
        return self._tokenizer.decode(list(ids), skip_special_tokens=skip_special)


class FractionalGenerator(MuseGlimmerGGUFGenerator):
    execution_path = 'muse_fractional_q4_int8_bf16_kv'

    def __post_init__(self):
        from hipengine.loading.muse_fractional_q4 import text_config

        if self.vision_model_path is not None:
            raise NotImplementedError('fractional_q4 supports only the packed language model')
        self.model_path = Path(self.weight_index.model_path)
        text = self.weight_index.config.get('text_config')
        if not text or not (self.model_path / 'tokenizer.json').is_file():
            raise ValueError('fractional_q4 requires the packed text config and tokenizer.json')
        self.config = text_config(text)
        self.execution_profile = self._validate_execution_profile(self.execution_profile)
        self.context_length = self._validate_context(
            _DEFAULT_CONTEXT if self.context_length is None else self.context_length
        )
        self.max_prompt_tokens = self.context_length
        self.tokenizer = _PackedTokenizer(self.model_path, text)
        self.chat_reasoning_parser = MuseGlimmerReasoningParser(self.tokenizer)
        self._reuse.context = self.context_length

    def validate_request(self, request):
        # A bad user-supplied ID is an admission error, not a failed GPU step.
        self._validate_request(request)
        for prompt in request.prompts:
            if not isinstance(prompt, str) and max(prompt) >= self.config.vocab_size:
                raise ValueError('packed Muse prompt token outside the vocabulary')

    def _validate_context(self, tokens):
        if int(tokens) <= 0:
            raise ValueError('context_length must be positive')
        return int(tokens)

    def _ensure_session(self):
        from hipengine.core.hip import get_hip_runtime
        from hipengine.loading.muse_fractional_q4 import materialize_text
        from hipengine.runtime.muse_fractional_q4 import FractionalTextSession

        if self._session is None:
            started = time.perf_counter()
            rt = get_hip_runtime()
            loaded = materialize_text(self.model_path, backend=self.backend, runtime=rt)
            try:
                self._session = FractionalTextSession(loaded, max_context=self.context_length, runtime=rt)
            except BaseException:
                loaded.free(runtime=rt)
                raise
            self._loaded = loaded
            self._load_seconds = time.perf_counter() - started
        return self._session


class FractionalProvider(MuseGlimmerDFlashTextProvider):
    def _ensure_drafter(self):
        from hipengine.loading.muse_fractional_q4 import _packed_index, assistant_config
        from hipengine.runtime.muse_fractional_q4 import FractionalDrafter

        if self._drafter is None:
            started = time.perf_counter()
            reader = _packed_index(self.draft_model, backend=self.target.backend)
            cfg = assistant_config(reader[0], self.target.config)
            if not 1 <= self.candidate_budget < cfg.block_size:
                raise ValueError(f'candidate budget outside the draft capacity {cfg.block_size - 1}')
            session = self.target._ensure_session()
            self._dcfg = cfg
            self._drafter = FractionalDrafter(
                reader, cfg, target_weights=session.loaded, backend=self.target.backend,
                max_context=session.max_context, runtime=session.runtime,
            )
            self._attach_drafter(self._drafter, session)
            self.last_load_seconds = time.perf_counter() - started
        return self._drafter


def _make_generator(*, model_path, weight_index, model_plugin, backend, max_sequence_length=None,
                    execution_profile=None, vision_model_path=None):
    return FractionalGenerator(
        model_path=model_path, weight_index=weight_index, model_plugin=model_plugin, backend=backend,
        context_length=max_sequence_length, execution_profile=execution_profile,
        vision_model_path=vision_model_path,
    )


for backend in ('hip_gfx1100', 'hip_gfx1151'):
    register_text_generator(
        model='muse_glimmer_gguf', backend=backend, quant='fractional_q4',
        factory=partial(_make_generator, backend=backend),
    )
    register_speculative_provider(
        SpeculativeProviderKey(provider='dflash', target_model='muse_glimmer_gguf',
                               backend=backend, quant='fractional_q4'),
        # Packed verify shares the same weight pass through sixteen rows.
        FractionalProvider, candidate_budget=7,
    )
