"""Requests that are generators, several at a time on the shared scheduler.

A *frame* writes one answer. It owns what belongs to that request, and yields

* a ``Pass`` where it needs the model, and goes on with the result,
* the number of its prompt tokens that have been read: first 0, when it has the memory it needs, and then after each
  part of the prompt,
* ``Written`` with all its tokens so far, when it has more of them,

and returns the ``GenerationOutput``. ``answer`` and ``chunks`` run one by itself. ``FrameRunner`` serves several. The passes that
frames ask for at the same time reach the model together, which can read its weights once for all of them.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from hipengine.core.generators import drained
from hipengine.generation.batch_scheduler import GeneratedToken
from hipengine.generation.deadline import generation_deadline_expired
from hipengine.generation.engine_loop import GenerationAdmissionRejected
from hipengine.generation.finish import held_tokens, hidden_tokens
from hipengine.generation.registry import FinishDetails, GenerationOutput, GenerationStreamChunk


@dataclass(frozen=True)
class Pass:
    """What a frame wants from the model. Only the model knows what ``work`` is."""

    work: Any


@dataclass(frozen=True)
class Written:
    """All tokens of an answer so far, and a log-probability for each if they are wanted."""

    tokens: Sequence[int]
    logprobs: Sequence[Any] = ()


Frame = Generator["Pass | Written | int", Any, GenerationOutput]


def alone(frame: Frame, run: Callable[[list[Pass]], Sequence[Any]]) -> Generator[Written, None, GenerationOutput]:
    """One frame without others: what it writes, as it writes it. Returns its output."""

    try:
        result = None
        while True:
            try:
                event = frame.send(result)
            except StopIteration as done:
                return done.value
            result = None
            if isinstance(event, Pass):
                result, = run([event])
            elif isinstance(event, Written):
                yield event
    finally:
        frame.close()


def answer(frame: Frame, run: Callable[[list[Pass]], Sequence[Any]]) -> GenerationOutput:
    """Run one frame to its end."""

    return drained(alone(frame, run))


def chunks(frame: Frame, run: Callable[[list[Pass]], Sequence[Any]], text: TextStream) -> Iterator[GenerationStreamChunk]:
    """The text of one frame while it writes. The last chunk tells how it ended and has every token ID."""

    steps = alone(frame, run)
    try:
        while True:
            try:
                written = next(steps)
            except StopIteration as done:
                output = done.value
                break
            chunk = text.take(written.tokens, written.logprobs)
            if chunk.text:
                yield chunk
    finally:
        steps.close()
    yield text.take(output.generated_token_ids or (), output=output)


class TextStream:
    """The text of an answer while its tokens come, in chunks that never have to be taken back."""

    def __init__(self, request: Any, decoder: Any) -> None:
        self._request, self._decoder = request, decoder
        self._decoded = self._told = 0  # Tokens whose text, and whose log-probabilities, have been given.
        self._text = ""

    def take(self, tokens: Sequence[int], logprobs: Sequence[Any] = (), *, end: int | None = None,
             output: GenerationOutput | None = None) -> GenerationStreamChunk:
        """What the first ``end`` tokens add. With the ``output`` that they belong to, also the rest and how it ended."""

        end = len(tokens) if end is None else end
        if output is None:  # Tokens that may still turn out to belong to a stop sequence wait.
            end -= held_tokens(tokens[self._decoded:end], self._request.stop_token_sequences)
        else:
            end -= hidden_tokens(output.finish_details, tokens, self._request)
        piece, told = "", self._told
        for at in range(self._decoded, end):
            found = self._decoder.feed((tokens[at],))
            if found:  # A log-probability goes with the text that its token completes.
                piece, told = piece + found, at + 1
        self._decoded, self._text = max(end, self._decoded), self._text + piece
        if output is not None:
            if not output.text.startswith(self._text):
                raise RuntimeError("the streamed text is not the beginning of the answer")
            return GenerationStreamChunk(
                text=piece + output.text[len(self._text):], token_logprobs=tuple(output.token_logprobs[self._told:]),
                finish_details=output.finish_details, telemetry=output.telemetry, generated_token_ids=tuple(tokens))
        records, self._told = tuple(logprobs[self._told:told]), told
        return GenerationStreamChunk(text=piece, token_logprobs=records)


@dataclass
class _Row:
    request: Any
    prompt: tuple[int, ...]
    index: int
    speculative: bool = False
    frame: Frame | None = None
    waiting: Pass | None = None  # What it has asked for and not got.
    handed: int = 0  # Prompt tokens that the scheduler has handed over.
    read: int = 0
    tokens: Sequence[int] = ()
    logprobs: Sequence[Any] = ()
    output: GenerationOutput | None = None  # Once the frame has returned.
    published: int = 0
    stream: TextStream | None = None
    lifetime: Any = None
    widths: list[int] = field(default_factory=list)

    def close(self) -> None:
        frame, self.frame = self.frame, None
        if frame is not None:
            frame.close()

    @property
    def behind(self) -> bool:
        """Whether nothing is left to publish, and there is more to come."""

        return self.published == len(self.tokens) and self.output is None


class FrameRunner:
    """Scheduler-facing side of a model whose requests are frames.

    The ``model`` has ``open_frame(request, index, prompt, drafts=)`` and ``run_passes(passes)``, which returns one result
    for each. ``frame_allowance`` is how many tokens a row may be ahead of its client and still join a pass: rows
    accept different numbers of drafts, and would otherwise take turns forever. Also ``prepare_request``, which
    refuses what the model cannot do, ``validate_length``, ``tokenize``, ``detokenize`` and ``make_decoder()``, whose
    ``feed(tokens)`` gives the text that tokens complete.
    """

    stream_chunks_are_stop_safe = True
    supports_prefill_decode_same_round = True

    def __init__(self, model: Any, *, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("a runner needs room for at least one request")
        self.model, self.capacity = model, int(capacity)
        self.supports_buffered_speculative_decode = bool(getattr(model, "frames_draft", False))
        self.rows: dict[int, _Row] = {}
        self.outputs: dict[int, GenerationOutput] = {}
        self.pass_widths: dict[int, int] = {}  # How many passes served so many requests.

    # -- requests ----------------------------------------------------------

    def prepare(self, *, max_sequence_length: int | None = None) -> None:
        self.model.prepare(max_sequence_length=max_sequence_length)

    def configure_engine_loop(self, config: Any) -> None:
        configure = getattr(self.model, "configure_engine_loop", None)
        if callable(configure):
            configure(config)

    @property
    def active_request_ids(self) -> tuple[int, ...]:
        return tuple(self.rows)

    def prompt_tokens(self, prompt: Any) -> tuple[int, ...]:
        return tuple(self.model.tokenize(prompt)) if isinstance(prompt, str) else tuple(prompt)

    def scheduler_max_new_tokens(self, request: Any) -> int:
        return int(request.max_tokens)

    def register_batch(self, request_ids: Sequence[int], request: Any, *, prompt_rows: Sequence[Sequence[int]]) -> None:
        request = self.model.prepare_request(request)
        for index, (rid, prompt) in enumerate(zip(request_ids, prompt_rows, strict=True)):
            if rid in self.rows or rid in self.outputs:
                raise ValueError(f"request {rid} is already registered")
            self.model.validate_length(len(prompt), request.max_tokens)
            # The scheduler ends rows whose time is over. An exception in a frame would end its neighbours too.
            self.rows[rid] = _Row(replace(request, cancellation_token=None, deadline_at=None), tuple(prompt), index)

    def register_speculative_request(self, request_id: int, desired: int, *, static_eligibility: Any = None) -> None:
        del desired, static_eligibility
        row = self.rows[request_id]
        refuse = getattr(self.model, "validate_drafts", None)
        if callable(refuse):
            refuse(row.request)
        row.speculative = True

    def bind_request_lifetime(self, request_ids: Sequence[int], request: Any) -> None:
        for rid in request_ids:
            self.rows[rid].lifetime = request

    def request_cancel_reason(self, request_id: int) -> str | None:
        row = self.rows.get(request_id)
        if row is None or row.lifetime is None:
            return None
        token = row.lifetime.cancellation_token
        if token is not None and (token.cancel_requested or token.cancelled):
            details = token.finish_details
            return "timeout" if details.deadline_exceeded else "disconnect" if details.reason == "disconnect" else "cancel"
        return "timeout" if generation_deadline_expired(row.lifetime.deadline_at) else None

    def plan_admission(self, pending: Sequence[Any], *, max_items: int) -> tuple[int, ...]:
        """Open what waits, in order. One that gets no memory waits for the others to end, or is refused if it is alone."""

        opened: list[int] = []
        for request in tuple(pending)[:max_items]:
            try:
                self.reserve_admission(request)
            except MemoryError as error:
                if opened or any(row.frame is not None for row in self.rows.values()):
                    break
                raise GenerationAdmissionRejected(str(error), resource="memory", request_id=request.request_id) from error
            opened.append(request.request_id)
        return tuple(opened)

    def reserve_admission(self, request: Any) -> None:
        row = self.rows[request.request_id]
        if row.request.max_tokens and row.frame is None:
            row.frame = self.model.open_frame(row.request, row.index, row.prompt, drafts=row.speculative)
            try:
                self._resume(row)
            except BaseException:
                row.frame = None  # It has ended, and given back what it had.
                raise

    def rollback_admission(self, request: Any) -> None:
        self.rows[request.request_id].close()

    # -- work --------------------------------------------------------------

    def _resume(self, row: _Row, result: Any = None) -> None:
        """Take a frame to its next event."""

        row.waiting = None
        try:
            event = row.frame.send(result)
        except StopIteration as done:
            row.frame, row.output = None, done.value
            row.tokens, row.logprobs = row.output.generated_token_ids, row.output.token_logprobs
            return
        if isinstance(event, Pass):
            row.waiting = event
        elif isinstance(event, Written):
            row.tokens, row.logprobs = event.tokens, event.logprobs
        else:
            row.read = event

    def prefill_batch(self, work: Any, *, commit: bool) -> None:
        if not commit:
            raise ValueError("a frame can only commit what it reads")
        for rid, chunk in zip(work.request_ids, work.token_rows, strict=True):
            row = self.rows[rid]
            if tuple(chunk) != row.prompt[row.handed:row.handed + len(chunk)]:
                raise RuntimeError(f"the scheduler's prompt of request {rid} is another one")
            row.handed += len(chunk)
            while row.frame is not None and not row.tokens and (
                    row.read < row.handed or row.handed == len(row.prompt)):
                if row.waiting is not None:
                    raise RuntimeError("a frame asked for a pass before its first token")
                self._resume(row)

    def _advance(self, rows: list[_Row]) -> None:
        """Take each frame to a pass that it needs, and run those together."""

        for row in rows:
            written = len(row.tokens)
            while row.frame is not None and row.waiting is None and len(row.tokens) == written:
                self._resume(row)
        asked = [row for row in rows if row.waiting is not None]
        if not asked:
            return
        self.pass_widths[len(asked)] = self.pass_widths.get(len(asked), 0) + 1
        results = self.model.run_passes([row.waiting for row in asked])
        for row, result in zip(asked, results, strict=True):
            row.widths.append(len(asked))
            self._resume(row, result)

    def decode_batch(self, work: Any, *, commit: bool) -> tuple[GeneratedToken, ...]:
        if not commit:
            raise ValueError("a frame can only commit what it writes")
        rows = [self.rows[rid] for rid in work.request_ids]
        for rid, row in zip(work.request_ids, rows, strict=True):
            if row.request.max_tokens and row.output is None and not row.tokens:
                raise RuntimeError(f"request {rid} has not read its prompt")
        allowance = int(getattr(self.model, "frame_allowance", 0))
        while any(row.behind for row in rows):
            self._advance([row for row in rows if row.frame is not None and len(row.tokens) - row.published <= allowance])
        return tuple(self._publish(rid, row) for rid, row in zip(work.request_ids, rows, strict=True))

    def _publish(self, rid: int, row: _Row) -> GeneratedToken:
        token = int(row.tokens[row.published])
        row.published += 1
        if row.published == len(row.tokens) == row.request.max_tokens:
            while row.frame is not None:  # It has its last token, and only has to say so.
                self._resume(row)
                if row.waiting is not None:
                    raise RuntimeError("a frame asked for a pass after its last token")
        last = row.output is not None and row.published == len(row.tokens)
        if row.stream is None:
            row.stream = TextStream(row.request, self.model.make_decoder())
        return GeneratedToken(rid, token, finished=last, stream_chunk=row.stream.take(
            row.tokens, row.logprobs, end=row.published, output=row.output if last else None))

    # -- results -----------------------------------------------------------

    def compact_batch(self, moves: Any) -> None:
        del moves  # A frame does not know the scheduler's slots.

    def reclaim(self, completed: Any) -> None:
        row = self.rows.pop(completed.request_id, None)
        if row is None:
            return
        try:
            finish = completed.finish_details
            if row.output is not None and row.published == len(row.tokens):
                output = row.output
            else:  # It was ended from outside. What was published is the answer.
                if row.request.max_tokens == 0 and finish.reason == "length":
                    finish = FinishDetails(reason="length", length_limit=0)
                tokens = tuple(row.tokens[:row.published])
                output = GenerationOutput(self.model.detokenize(tokens), generated_token_ids=tokens, finish_details=finish,
                                          token_logprobs=tuple(row.logprobs[:row.published]), prompt_tokens=len(row.prompt))
            self.outputs[completed.request_id] = output
        finally:
            row.close()

    def has_outputs(self, request_ids: Sequence[int]) -> bool:
        return not self.missing_outputs(request_ids)

    def missing_outputs(self, request_ids: Sequence[int]) -> list[int]:
        return [rid for rid in request_ids if rid not in self.outputs]

    def take_outputs(self, request_ids: Sequence[int]) -> list[GenerationOutput]:
        return [self.outputs.pop(rid) for rid in request_ids]

    def discard(self, request_ids: Sequence[int]) -> None:
        for rid in request_ids:
            row = self.rows.pop(rid, None)
            if row is not None:
                row.close()
            self.outputs.pop(rid, None)

    def observability_snapshot(self) -> dict[str, Any]:
        return {"active_requests": len(self.rows), "capacity": self.capacity, "passes_by_requests": dict(self.pass_widths)}

    def close(self) -> None:
        self.discard(tuple(self.rows))
        self.outputs.clear()


__all__ = ["Frame", "FrameRunner", "Pass", "TextStream", "Written", "alone", "answer", "chunks"]
