"""Text from a model that reads one prompt at a time.

A model brings its tokenizer and a session. The session says where its K/V cache is, reads tokens and
takes steps. Everything between a request and its text is here: the longest stored beginning of the
prompt, sampling, stops, grammars, log-probabilities, streaming, and what is reported. So a model that
is written this way reuses its prompts without a line about it, and the same is true of the rest.
"""
from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import replace
from threading import RLock

import numpy as np

from hipengine.generation.deadline import raise_if_generation_deadline_expired
from hipengine.generation.finish import answer_end, finish_details_with_sampling_state, held_tokens, hidden_tokens
from hipengine.generation.prompt_images import prompt_images
from hipengine.generation.registry import (
    DecodeState, FinishDetails, GenerationOutput, GenerationStreamChunk, GenerationTelemetry, TokenLogprob,
)
from hipengine.generation.row_scores import RowScores
from hipengine.generation.sampling import greedy_without, row_sampling_state, select_listed_token, select_token, shortlist_temperature
from hipengine.kvcache.prompt_reuse import PromptReuse


class TextSession:
    """The state of one conversation of an ordinary model. A subclass has the ``runtime`` that its memory is from, and

    * ``kv_rows()``, the arrays of its K/V cache, or ``kv_pages``, its pool and the slot in that,
    * ``prefill_chunk(ids, logits, check)``, which reads the next tokens, and returns the logits after the last one if asked,
    * ``step(token)``, which reads one token and returns the logits after it.

    Logits are one array, or a ``RowScores`` that is used before the next call. Both advance ``position``. ``other_state`` is only for an architecture that has more than a K/V cache.
    """

    stays = False  # Whether the next request goes on in this session. Otherwise it is closed at the end.
    prefill_rows = 512  # Tokens of a full prefill step. A prompt can resume where one ends.
    rows = None  # The most tokens of one ``prefill_chunk``, if there is a limit.
    position = 0
    likely_at = None  # Set before a request: the temperature at which a list of likely tokens settles most of its
    # draws, 0 if the likeliest token does, None if it takes whole rows.
    held_tokens = (np.empty(0, np.int64), None)  # Those whose rows are still there. Only if it ``stays``.
    stats = None  # If it drafts by itself, running counts: ``drafts`` checked, ``verified_rows``, ``accepted``.

    def resume(self, tokens, tags):
        """The state after ``tokens`` is in place. Go on from there, also if more has been read."""
        self.position = len(tokens)

    def close(self):
        """Release what belongs to this session."""


class _WholeDecoder:
    """Text of a growing token sequence, for a tokenizer that only decodes whole ones."""

    def __init__(self, decode):
        self._decode, self._tokens, self._first, self._sent = decode, [], 0, 0

    def feed(self, tokens):
        """What ``tokens`` add. Nothing while a character is not complete."""
        self._tokens += tokens
        before = self._decode(self._tokens[self._first:self._sent])
        text = self._decode(self._tokens[self._first:])
        if text.endswith("\ufffd") or not text.startswith(before):
            return ""
        self._first, self._sent = self._sent, len(self._tokens)  # Spaces depend on the tokens before.
        return text[len(before):]


class SessionTextGenerator:
    """``generate`` and ``stream`` for a model with sessions. A subclass has ``vocab_size`` and ``_make_session``."""

    family = "This model"  # Its name in messages.
    supports_stream_many = False
    supports_stream_logprobs = True
    supports_grammar = False  # It takes a tokenizer that ``make_tokenizer`` knows.
    supports_json_object_close_forcing = False
    server_plain_ar_max_active_requests = 1
    vocab_size: int
    _grammar_tokenizer = None

    def __init__(self, tokenizer, max_sequence_length, *, available=None):
        self.tokenizer, self.max_sequence_length = tokenizer, max_sequence_length
        self._lock, self._closed = RLock(), False
        # ``available`` says how much memory stored prompts may take beyond what they have.
        self.reuse = PromptReuse(max_sequence_length, available=available)

    def _make_session(self, needed, prompt_length):
        """A session with room for ``needed`` tokens, whose prompt has ``prompt_length``."""
        raise NotImplementedError

    def prepare(self, *, max_sequence_length=None, sampling_params=None):
        """Load what is not loaded yet, for prompts and answers of up to this length. Returns the length there is."""
        if self._closed:
            raise RuntimeError(f"{self.family} is closed")
        if max_sequence_length is not None:
            self.max_sequence_length = self.reuse.context = max_sequence_length
        return self.max_sequence_length

    def validate_request(self, request):
        """Refuse what this loop cannot do. A subclass adds what its model cannot."""
        if request.tool_call_constraint is not None:
            raise NotImplementedError(f"{self.family} enforces tool calls with its output grammar, not the XML constraint")
        if request.grammar is not None and not self.supports_grammar:
            raise NotImplementedError(f"{self.family} does not implement grammar-constrained decoding")
        if request.resident_session_key is not None:
            raise NotImplementedError(f"{self.family} does not implement reusable resident sessions")

    def validate_length(self, prompt_tokens, max_tokens):
        """Refuse a prompt that does not fit, before anything is loaded or read."""
        # The last sampled token is not evaluated unless the user requests one more.
        needed = prompt_tokens + max(0, max_tokens - 1)
        if needed > self.max_sequence_length:
            raise ValueError(f"{self.family} needs {needed} positions but context is {self.max_sequence_length}")

    def close(self):
        """Release the stored prompts. A subclass that loads something releases that after this."""
        with self._lock:
            self._closed = True
            self.reuse.close()

    def configure_engine_loop(self, config):
        self.reuse.configure(config)

    def tokenize(self, text):
        return tuple(self.tokenizer.encode(text))

    def detokenize(self, token_ids, *, skip_special=False):
        return self.tokenizer.decode(token_ids, skip_special=skip_special)

    @property
    def grammar_tokenizer(self):
        if self._grammar_tokenizer is None:
            from hipengine.generation.grammar import make_tokenizer
            self._grammar_tokenizer = make_tokenizer(self.tokenizer)
        return self._grammar_tokenizer

    def _incremental_decoder(self):
        make = getattr(self.tokenizer, "incremental_decoder", None)
        return _WholeDecoder(self.detokenize) if make is None else make()

    def _token_bytes(self, token):
        decode = getattr(self.tokenizer, "decode_token_bytes", None)
        return self.detokenize((token,)).encode() if decode is None else decode(token)

    def generate(self, request):
        return [out.text for out in self.generate_detailed(request)]

    def generate_detailed(self, request):
        self.validate_request(request)
        if request.eos_token_id is None:
            request = replace(request, eos_token_id=self.tokenizer.eos_token_id)
        with self._lock:
            prompts = [self._prompt_ids(request, i) for i in range(len(request.prompts))]
            return [self._row(request, i, ids) for i, ids in enumerate(prompts)]

    def stream(self, request):
        for chunk in self.stream_detailed(request):
            yield chunk.text

    def stream_detailed(self, request):
        """Yield text as tokens are chosen. The last chunk carries the finish and every token ID."""
        self.validate_request(request)
        if len(request.prompts) != 1:
            raise ValueError(f"{self.family} streaming requires exactly one prompt")
        if request.eos_token_id is None:
            request = replace(request, eos_token_id=self.tokenizer.eos_token_id)
        with self._lock:
            yield from self._stream_row(request)

    def _stream_row(self, request):
        # Text that may still turn out to belong to a stop sequence waits.
        waiting, sent = [], []
        records, told = [], 0  # A log-probability goes with the text that its token completes.
        with closing(self._iterate_row(request, 0)) as steps:
            while True:
                try:
                    waiting.append(next(steps))
                except StopIteration as done:
                    output = done.value
                    break
                ready = len(waiting) - held_tokens([token for token, _, _ in waiting], request.stop_token_sequences)
                text = "".join(piece for _, piece, _ in waiting[:ready])
                complete = 0
                for _, piece, record in waiting[:ready]:
                    records += () if record is None else (record,)
                    complete = len(records) if piece else complete
                del waiting[:ready]
                if text:
                    sent.append(text)
                    yield GenerationStreamChunk(text=text, token_logprobs=tuple(records[:complete]))
                    told += complete
                    del records[:complete]
        sent = "".join(sent)
        if not output.text.startswith(sent):
            raise RuntimeError(f"{self.family} streamed text disagrees with the complete decoding")
        yield GenerationStreamChunk(text=output.text[len(sent):], token_logprobs=output.token_logprobs[told:],
                                    finish_details=output.finish_details,
                                    telemetry=output.telemetry, generated_token_ids=output.generated_token_ids)

    def _open_session(self, needed, prompt_length):
        return self.reuse.with_room(lambda: self._make_session(needed, prompt_length))

    def _prefill_reusing(self, session, ids, media, *, check):
        """``_prefill`` from the longest stored beginning. Returns the logits and what the cache did."""
        tags = None if media is None else media.rows.tags
        with self.reuse.prompt(session, ids, tags) as run:
            if getattr(session, "stays", False) and len(session.held_tokens[0]) != run.start:  # The rest is of the last request.
                session.resume(ids[:run.start], None if tags is None else tags[:run.start])
            return self._prefill(session, ids, check=check, start=run.start, run=run), run

    def _prefill(self, session, ids, *, check, start=0, run=None):
        """Read ``ids`` from ``start`` on. Returns the logits after the last one.

        A model whose prompts have a schedule of their own replaces this, and calls ``run.reading`` as this does.
        """
        most, logits = getattr(session, "rows", None) or len(ids), None
        while start < len(ids):
            if check is not None:
                check()
            left = min(most, len(ids) - start)
            end = start + (left if run is None else run.take(start, left))
            with nullcontext() if run is None else run.reading(start, end):
                logits = session.prefill_chunk(ids[start:end], logits=end == len(ids), check=check)
            start = end
        return logits

    def _row(self, request, row, ids):
        steps = self._iterate_row(request, row, ids)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    def _media(self, prompt, check):
        """What a session needs to read the images of ``prompt``, or None for text."""
        if prompt_images(prompt) is not None:
            raise NotImplementedError(f"this {self.family} checkpoint has no vision tower")
        return None

    def _prompt_ids(self, request, row):
        ids = request.prompt_token_ids(row, self.tokenize)
        if not ids or any(not 0 <= t < self.vocab_size for t in ids):
            raise ValueError(f"{self.family} needs a nonempty prompt with valid token IDs")
        self.validate_length(len(ids), request.max_tokens)
        return ids

    def _iterate_row(self, request, row, ids=None):
        """Yield (token, new text, log-probability or None) for each token that does not end the row.

        Returns its GenerationOutput.
        """
        ids = self._prompt_ids(request, row) if ids is None else ids
        needed = len(ids) + max(0, request.max_tokens - 1)
        raise_if_generation_deadline_expired(request)
        if not request.max_tokens:
            return GenerationOutput("", finish_details=FinishDetails("length", length_limit=0),
                                    generated_token_ids=(), prompt_tokens=len(ids))
        grammar = None
        if request.grammar is not None:
            from hipengine.generation.grammar import GrammarSession
            grammar = GrammarSession(self.grammar_tokenizer, request.grammar)
        self.prepare()

        def check():
            raise_if_generation_deadline_expired(request)

        media = self._media(request.prompts[row], check)
        session = self._open_session(needed, len(ids))
        try:
            if media is not None:
                if not hasattr(session, "set_media"):
                    raise NotImplementedError(f"{self.family} images need the device session; this request uses the host session")
                session.set_media(media)
            session.likely_at = (0.0 if grammar is None and greedy_without(request) is not None
                                 else shortlist_temperature(request))
            before = dict(getattr(session, "stats", None) or {})
            logits, run = self._prefill_reusing(session, ids, media, check=check)
            state = row_sampling_state(request, ids, row_index=row)
            details = FinishDetails("length", length_limit=request.max_tokens)
            logprobs = []
            suppressed = 0
            decode = self.detokenize

            def text_of(token):
                return decode((token,))

            incremental = self._incremental_decoder()
            for i in range(request.max_tokens):
                raise_if_generation_deadline_expired(request)
                sample = allowed = None
                if grammar is not None:
                    allowed = grammar.allowed_tokens()
                    if isinstance(logits, RowScores):
                        sample = select_listed_token(logits.shortlist, request, state, token_text_for_id=text_of,
                                                     allows=allowed.__getitem__)
                if sample is None:
                    sample = select_token(logits if grammar is None else grammar.mask_logits(logits, allowed), request,
                                          state, token_text_for_id=text_of)
                token = sample.token_id
                if grammar is not None:
                    if not allowed[token]:
                        raise ValueError(f"{self.family} selected a token outside the output grammar")
                    grammar.accept_token(token)
                piece = incremental.feed((token,))
                state.observe_selected_token_text(piece, remaining_tokens=request.max_tokens - i - 1,
                                                  encode_text=self.tokenize)
                generated = state.generated_tokens
                if request.logprobs or request.top_logprobs:
                    logprobs.append(TokenLogprob(
                        token, decode((token,)), sample.logprob,
                        tuple((t, decode((t,)), p) for t, p in sample.top_logprobs),
                        tuple(self._token_bytes(token)),
                        tuple(tuple(self._token_bytes(t)) for t, _ in sample.top_logprobs),
                    ))
                if grammar is not None and grammar.done:
                    if token == request.eos_token_id:
                        details, suppressed = FinishDetails("eos", eos_token_id=token), 1
                    else:
                        details = FinishDetails("stop")
                    break
                ended = answer_end(request, generated, None)
                if ended is not None and ended.reason != "length":
                    details, suppressed = ended, hidden_tokens(ended)
                    break
                yield token, piece, logprobs[-1] if logprobs else None
                if i + 1 < request.max_tokens:
                    logits = session.step(token)
        finally:
            close = getattr(session, "close", None)
            if close is not None and not getattr(session, "stays", False):
                close()
        mode = sample.mode.value
        if grammar is not None:
            mode = "grammar_greedy" if request.temperature == 0 else "grammar_host_logits_sample"
        details = finish_details_with_sampling_state(replace(details, sampler_mode=mode), state)
        visible = len(state.generated_tokens) - suppressed
        return GenerationOutput(
            text=decode(state.generated_tokens[:visible]), token_logprobs=tuple(logprobs[:visible]),
            finish_details=details, generated_token_ids=tuple(state.generated_tokens), prompt_tokens=len(ids),
            telemetry=GenerationTelemetry(
                decode_state=DecodeState(prompt_tokens=len(ids), generated_tokens=len(state.generated_tokens),
                                         step_index=len(state.generated_tokens)),
                event="generation_complete",
                diagnostics={"prefix_cache": run.diagnostics(), **_draft_diagnostics(session, before)}),
        )


def _draft_diagnostics(session, before):
    """What the drafts of one request did, for a session that makes them itself and counts them in ``stats``."""
    stats = getattr(session, "stats", None)
    if not stats:
        return {}
    cycles, rows, accepted = (stats[name] - before[name] for name in ("drafts", "verified_rows", "accepted"))
    # Each check of drafts serves one token of its own and the accepted ones.
    return {"specdec2_mtp2": {"cycles": cycles, "generated_draft_tokens": rows - cycles,
                              "accepted_draft_tokens": accepted, "mtp_output_tokens": cycles + accepted}}
