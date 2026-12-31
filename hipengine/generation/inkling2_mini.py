"""Public text generation adapter for the Inkling 2 Mini CPU reference."""

from __future__ import annotations

import json
import re
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from hipengine.generation.finish import answer_end, visible_tokens
from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.registry import (
    DecodeState, FinishDetails, GenerationOutput, GenerationRequest, GenerationTelemetry, register_text_generator,
)
from hipengine.generation.sampling import RowSamplingState, row_seed_for_index, select_token
from hipengine.loading.inkling2_mini import Inkling2TextWeights
from hipengine.models.inkling2_mini import INKLING2_MINI
from hipengine.runtime.inkling2_mini_dspark import Inkling2DSpark
from hipengine.runtime.inkling2_mini_reference import Inkling2TextReference
from hipengine.runtime.inkling2_mini_vision import Inkling2VisionReference
from hipengine.speculative.draft_policy import CopyDrafts


class Inkling2ReferenceGenerator:
    packed_verification = False
    prefill_block_width = 1
    supports_thinking_budget = False
    chat_template_reasoning_effort = True
    reasoning_parser_name = tool_parser_name = "inkling2_messages"
    # Effort 0 ("none") is a hint: live on gfx1151 the model still opened its
    # thinking channel on 6/6 probe prompts.  Off suppresses the channel.
    reasoning_off_suppress_markers = ("<|content_thinking|>",)
    # Constrained output runs through an llguidance grammar in Inkling's
    # message framing (hipengine/generation/grammar.py, inkling2_messages):
    # JSON schema, regex, choice and tool calls.  The text-level JSON-object
    # closer does not know the message headers, so it is never requested.
    supports_grammar = True
    supports_json_object_close_forcing = False
    model_owned_tool_grammar = True
    model_owned_tool_grammar_format = grammar_envelope = "inkling2_messages"

    @property
    def grammar_special_token_ids(self):
        names = {
            "message_model": "<|message_model|>",
            "end_message": "<|end_message|>",
            "content_thinking": "<|content_thinking|>",
            "content_text": "<|content_text|>",
            "content_tool_json": "<|content_invoke_tool_json|>",
        }
        ids = {role: self.tokenizer.token_to_id(token) for role, token in names.items()}
        missing = [names[role] for role, token_id in ids.items() if token_id is None]
        if missing:
            raise ValueError("Inkling 2 tokenizer is missing grammar control tokens: " + ", ".join(missing))
        return {role: int(token_id) for role, token_id in ids.items()}

    @property
    def grammar_tokenizer(self):
        cached = getattr(self, "_grammar_tokenizer", None)
        if cached is None:
            from hipengine.generation.grammar import make_tokenizer

            cached = self._grammar_tokenizer = make_tokenizer(self.tokenizer, eos_token=self.eos_token_id)
        return cached

    def _grammar_session(self, request):
        if request.grammar is None:
            return None
        from hipengine.generation.grammar import GrammarSession

        return GrammarSession(self.grammar_tokenizer, request.grammar)

    @staticmethod
    def _select_with_grammar(logits, request, state, grammar):
        """Mask with the request grammar, select, and advance the matcher."""

        if grammar is None:
            return select_token(logits, request, state)
        scores = grammar.mask_logits(logits)
        sampled = select_token(scores, request, state)
        if not np.isfinite(scores[int(sampled.token_id)]):
            raise ValueError("Inkling 2 selected a token outside the output grammar")
        grammar.accept_token(int(sampled.token_id))
        return sampled

    @property
    def chat_tool_parser(self):
        from hipengine.chat.inkling2 import Inkling2ChatParser

        return Inkling2ChatParser()

    def _chat_template(self) -> str:
        cached = getattr(self, "_cached_chat_template", None)
        if cached is not None:
            return cached
        template = str(getattr(self, "_gguf_chat_template", "") or "")
        if not template:
            path = Path(self.model_path) / "chat_template.jinja"
            if path.is_file():
                template = path.read_text(encoding="utf-8")
        self._cached_chat_template = template
        return template

    def reasoning_control_spec(self):
        from hipengine.chat.reasoning import (
            ReasoningControlSpec,
            template_reasoning_spec,
        )
        spec = template_reasoning_spec(self._chat_template())
        return spec or ReasoningControlSpec(
            native_levels=("minimal", "low", "medium", "high", "xhigh", "max"),
            supports_off=True,
            default_level="high",
            off_value="none",
        )

    def render_chat_prompt(
        self,
        messages,
        *,
        tools=None,
        enable_thinking=None,
        add_generation_prompt=True,
        reasoning_effort=None,
    ):
        from hipengine.chat.embedded_template import render_embedded_chat_template

        template = self._chat_template()
        if not template:
            raise NotImplementedError("Inkling 2 requires its chat_template.jinja or embedded template")
        effort = reasoning_effort
        if effort is None and enable_thinking is False:
            effort = "none"
        return render_embedded_chat_template(
            template,
            messages,
            tools=tools,
            reasoning_effort=effort,
            add_generation_prompt=add_generation_prompt,
        )

    def __init__(self, *, model_path, weight_index, model_plugin, max_sequence_length=None):
        self.model = Inkling2TextReference(weight_index.config, Inkling2TextWeights(weight_index))
        self.tokenizer = Tokenizer.from_file(str(weight_index.model_path / "tokenizer.json"))
        self.eos_token_id = int(weight_index.config["eos_token_id"])
        self.supports_vision = "vision_config" in weight_index.config
        self.vision = Inkling2VisionReference(weight_index) if self.supports_vision else None
        self.model_path = weight_index.model_path
        self.draft_path = self.model_path / "mtp.safetensors"
        self.supports_speculative_mtp = "mtp_config" in weight_index.config and self.draft_path.is_file()
        limit = self.model.config["model_max_length"]
        if max_sequence_length is not None and not 0 < max_sequence_length <= limit:
            raise ValueError(f"Inkling 2 reference context must be between 1 and {limit}")
        self.max_sequence_length = limit if max_sequence_length is None else max_sequence_length

    def tokenize(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def detokenize(self, token_ids, *, skip_special=False):
        # Chat parsing reads the message and content markers; see
        # hipengine/chat/inkling2.py.  Callers that want plain text pass
        # skip_special=True.
        return self.tokenizer.decode(list(token_ids), skip_special_tokens=skip_special)

    def count_tokens(self, text):
        # The server counts tokens when it starts and before it admits a request.
        return len(self.tokenize(text))

    def prepare_request_scratch(self, *, max_prompt_tokens, max_new_tokens=0, sampling_params=None,
                                max_batch_size=1, release_after_probe=True):
        """The server's startup probe: prove every slot fits a request of the admitted size.

        Each request owns its session state, so the probe opens one session per slot at the
        requested capacity and releases them when it is only a probe.
        """
        del sampling_params
        required = int(max_prompt_tokens) + max(0, int(max_new_tokens) - 1)
        if int(max_batch_size) < 1 or not 0 < required <= self.max_sequence_length:
            raise ValueError("Inkling 2 request scratch exceeds the sequence capacity")
        sessions = [self.model.session(required) for _ in range(int(max_batch_size))]
        if release_after_probe:
            for session in sessions:
                session.close()
        return {"sequence_capacity": required, "sessions": len(sessions), "released": bool(release_after_probe)}

    def generate(self, request):
        return [item.text for item in self.generate_detailed(request)]

    def generate_detailed(self, request: GenerationRequest):
        return self._generate_batch(request)

    def generate_speculative_mtp_detailed(self, request: GenerationRequest):
        return self._generate_batch(request, drafter=self._load_drafter())

    def _load_drafter(self):
        if not self.supports_speculative_mtp:
            raise NotImplementedError("Inkling 2 DSpark needs mtp_config and mtp.safetensors")
        return Inkling2DSpark.from_safetensors(self.model, self.draft_path)

    def _generate_batch(self, request, *, drafter=None):
        request, rows = self._prepare_text_rows(request, speculative=drafter is not None)
        return tuple(self._generate_row(request, i, ids, drafter=drafter) for i, ids in enumerate(rows))

    def _prepare_text_rows(self, request, *, speculative=False):
        self._validate_request(request, speculative=speculative)
        if request.eos_token_id is None:
            request = replace(request, eos_token_id=self.eos_token_id)
        rows = tuple(request.prompt_token_ids(i, self.tokenize) for i in range(len(request.prompts)))
        for ids in rows:
            if not ids:
                raise ValueError("the Inkling 2 prompt produced no token IDs")
            if len(ids) + request.max_tokens > self.max_sequence_length:
                raise ValueError(f"Inkling 2 prompt and completion exceed the {self.max_sequence_length}-token context")
        return request, rows

    def generate_multimodal_detailed(self, prompt, image, request):
        return self._generate_image(prompt, image, request)

    def generate_multimodal_speculative_mtp_detailed(self, prompt, image, request):
        return self._generate_image(prompt, image, request, drafter=self._load_drafter())

    def _generate_image(self, prompt, image, request, *, drafter=None):
        if self.vision is None:
            raise NotImplementedError("Inkling 2 checkpoint does not declare a vision tower")
        self._validate_request(request, speculative=drafter is not None)
        raise_if_generation_deadline_expired(request)
        processor = json.loads((self.model_path / "processor_config.json").read_text(encoding="utf-8"))
        marker = processor["image_token"]
        marker_id = self.tokenizer.token_to_id(marker)
        if marker_id is None:
            raise ValueError("the Inkling 2 tokenizer has no declared image placeholder")
        if marker not in prompt:
            prompt = self._format_vision_prompt(prompt)
        prompt_ids = self.tokenize(prompt)
        if prompt_ids.count(marker_id) != 1:
            raise ValueError("Inkling 2 single-image generation requires exactly one image placeholder")
        start = prompt_ids.index(marker_id)
        features = self.vision.encode(image, check=lambda: raise_if_generation_deadline_expired(request))
        ids = prompt_ids[:start] + (marker_id,) * len(features) + prompt_ids[start + 1:]
        if len(ids) + request.max_tokens > self.max_sequence_length:
            raise ValueError(f"Inkling 2 image prompt and completion exceed the {self.max_sequence_length}-token context")
        if request.eos_token_id is None:
            request = replace(request, eos_token_id=self.eos_token_id)
        return self._generate_row(request, 0, ids, image_start=start, features=features, drafter=drafter)

    def _format_vision_prompt(self, text):
        source = (self.model_path / "chat_template.jinja").read_text(encoding="utf-8")
        # Hugging Face's generation tags annotate output spans but emit no text.
        source = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", source)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        return env.from_string(source).render(
            messages=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
            tools=(), add_generation_prompt=True,
        )

    @staticmethod
    def _validate_request(request, *, speculative=False):
        unsupported = (
            (speculative and request.grammar is not None, "grammar with speculative decoding"),
            (request.tool_call_constraint is not None, "tool_call_constraint"),
            (request.json_object_close_forcing, "json_object_close_forcing"),
            (request.thinking_hard_token_cap is not None or request.thinking_close_token_ids, "thinking budget"),
            (request.forced_tokens_pending or request.post_thinking_forced_tokens_pending, "forced token queues"),
            (request.force_sequence_completion_token_sequences, "forced sequence completion"),
            (request.logprobs or request.top_logprobs, "logprobs"),
            (request.resident_session_key is not None, "resident session reuse"),
            (not speculative and (request.speculative_mtp_static_eligibility is not None or request.speculative_mtp_automatic), "speculative decoding"),
            (request.kv_storage != "auto", f"kv_storage={request.kv_storage!r} (CPU reference stores FP32)"),
        )
        blockers = [name for active, name in unsupported if active]
        if blockers:
            raise NotImplementedError("Inkling 2 CPU reference does not implement: " + ", ".join(blockers))

    def _generate_row(self, request, row, ids, **options):
        steps = self._iterate_row(request, row, ids, **options)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def _iterate_row(self, request, row, ids, *, image_start=0, features=None, drafter=None):
        raise_if_generation_deadline_expired(request)
        capacity = len(ids) + request.max_tokens - 1
        session = self.model.session(capacity) if request.max_tokens else None
        draft = None
        try:
            if session is not None and drafter is not None:
                draft = drafter.session(capacity)
            output = yield from self._iterate_row_with_session(request, row, ids, session, draft,
                                                               image_start=image_start, features=features, drafter=drafter)
            return self._decorate_output(output, session)
        finally:
            try:
                close = getattr(draft, "close", None)
                if callable(close):
                    close()
            finally:
                close = getattr(session, "close", None)
                if callable(close):
                    close()

    def _decorate_output(self, output, session=None):
        return output

    def _iterate_row_with_session(self, request, row, ids, session, draft, *, image_start, features, drafter):
        generated = []
        ended = FinishDetails(reason="length", length_limit=request.max_tokens, phase="decode")
        proposed = accepted = blocks = 0
        packed = draft is not None and self.packed_verification
        candidates = deque()
        copies = None
        if draft is not None and not packed and features is None:
            copies = CopyDrafts(ids, sampled=request.temperature > 0)
        copy_start = None

        def emit(sampled):
            nonlocal ended
            generated.append(sampled.token_id)
            ended = answer_end(request, generated, None, sampler_mode=str(sampled.mode.value), phase="decode")
            return ended is not None
        if session is not None:
            taps = frozenset(drafter.taps) if draft is not None else ()
            # Verification starts after prefill. Both modes must sample the same first target row.
            resident_taps = (draft is not None and getattr(self.model, 'resident_decode', False)
                             and getattr(self.model, 'resident_block', None))

            def advance(token, **options):
                if draft is None:
                    return session.step(token, **options)
                captured = {}

                def capture(boundary, hidden):
                    if boundary in taps:
                        captured[boundary] = hidden

                if not options and resident_taps and hasattr(self.model, 'decode_with_taps'):
                    if getattr(drafter, 'project_taps', None) is not None:
                        result = self.model.decode_with_taps(session, token, taps, captured, consume=draft.append_resident)
                        if not captured:
                            return result
                    else:
                        result = self.model.decode_with_taps(session, token, taps, captured)
                else:
                    result = session.step(token, capture=capture, **options)
                draft.append(captured)
                return result

            # The text block API accepts token IDs, not image embeddings.
            width = self.prefill_block_width if features is None else 1
            for start in range(0, len(ids), width):
                raise_if_generation_deadline_expired(request)
                block = ids[start:start + width]
                final = start + len(block) == len(ids)
                if len(block) == 1:
                    options = {"logits": final}
                    if features is not None and 0 <= start - image_start < len(features):
                        options["embedding"] = features[start - image_start]
                    logits = advance(block[0], **options)
                elif draft is None:
                    logits = session.prefill_block(block, logits=final)
                else:
                    captured = {}

                    def capture_block(boundary, hidden):
                        if boundary in taps:
                            captured[boundary] = hidden

                    prefill = getattr(self.model, 'prefill_with_taps', None) if resident_taps else None
                    if prefill is not None:
                        logits = prefill(session, block, taps, captured, logits=final)
                    else:
                        logits = session.prefill_block(block, logits=final, capture=capture_block)
                    append_block = getattr(draft, 'append_block', None) if prefill is not None else None
                    if append_block is not None:
                        for offset in range(0, len(block), 128):
                            raise_if_generation_deadline_expired(request)
                            append_block({b: h[offset:offset + 128] for b, h in captured.items()})
                    else:
                        for i in range(len(block)):
                            raise_if_generation_deadline_expired(request)
                            draft.append({boundary: hidden[i] for boundary, hidden in captured.items()})
            state = RowSamplingState(prompt_tokens=ids, seed=row_seed_for_index(request, row), row_index=row)
            grammar = self._grammar_session(request)
            if packed:
                proposed, accepted, blocks = self._verify_packed(
                    session, draft, drafter, request, state, logits, taps, generated, emit,
                )
            for i in range(0 if packed else request.max_tokens):
                raise_if_generation_deadline_expired(request)
                sampled = self._select_with_grammar(logits, request, state, grammar)
                token = sampled.token_id
                if candidates:
                    if candidates.popleft() == token:
                        accepted += 1
                    else:
                        candidates.clear()
                finished = emit(sampled)
                if copy_start is not None and (not candidates or finished):
                    start, previous = copy_start
                    copies.observe(accepted - previous, checked=len(generated) - start)
                    copy_start = None
                if not finished:
                    yield token
                    raise_if_generation_deadline_expired(request)
                else:
                    break
                remaining = request.max_tokens - i - 1
                if remaining:
                    if not i and draft is None and hasattr(self, 'prepare_decode'):
                        self.prepare_decode(session, request.kv_storage)
                    if draft is not None and not candidates:
                        depth = min(remaining, drafter.cfg["block_size"] - 1)
                        # Only replace the prediction. advance() still feeds each
                        # committed target row to DSpark, including corrections.
                        if copies is not None:
                            candidates.extend(copies.propose(generated, depth))
                        if candidates:
                            copy_start = len(generated), accepted
                        else:
                            candidates.extend(draft.propose(token, depth))
                        proposed += len(candidates)
                    logits = advance(token)
        lookup = copies.diagnostics() if copies is not None else None
        telemetry = None if drafter is None else GenerationTelemetry(
            decode_state=DecodeState(prompt_tokens=len(ids), generated_tokens=len(generated)),
            diagnostics={"speculative_mtp": {"provider": "dspark",
                                             "verification": "packed_target" if packed else "serial_target",
                                             "proposed_tokens": proposed, "accepted_tokens": accepted,
                                             **({"prompt_lookup": lookup} if lookup and lookup['calls'] else {}),
                                             **({"target_blocks": blocks} if packed else {})}},
        )
        return GenerationOutput(
            self.detokenize(visible_tokens(generated, ended)), generated_token_ids=tuple(generated), prompt_tokens=len(ids), telemetry=telemetry,
            finish_details=ended,
        )

    @staticmethod
    def _verify_packed(session, draft, drafter, request, state, logits, taps, generated, emit):
        proposed = accepted = blocks = 0
        depth = drafter.cfg["block_size"] - 1

        def sample(scores):
            raise_if_generation_deadline_expired(request)
            return select_token(scores, request, state)

        pending = sample(logits)
        while not emit(pending):
            anchor = pending.token_id
            remaining = request.max_tokens - len(generated)
            candidates = draft.propose(anchor, min(depth, remaining))
            proposed += len(candidates)
            # The last output token does not need to be forwarded into the cache.
            tokens = (anchor, *candidates[:remaining - 1])
            captured = {}

            matched = 0
            done = False
            with session.provisional_block(tokens, boundaries=taps, captured=captured) as (scores, keep):
                blocks += 1
                for i, candidate in enumerate(candidates):
                    pending = sample(scores[i])
                    if pending.token_id != candidate:
                        break
                    matched += 1
                    if emit(pending):
                        done = True
                        break
                else:
                    pending = sample(scores[matched])
                committed = min(len(tokens), 1 + matched)
                keep(committed)
            accepted += matched
            if done:
                break
            for i in range(committed):
                draft.append({boundary: hidden[i] for boundary, hidden in captured.items()})
        return proposed, accepted, blocks


register_text_generator(model=INKLING2_MINI.name, backend="cpu_reference", quant=INKLING2_MINI.default_quant,
                        factory=Inkling2ReferenceGenerator)
