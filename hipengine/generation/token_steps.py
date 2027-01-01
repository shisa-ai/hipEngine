"""One decode loop for whole answers and for streams.

A loop yields its growing list of tokens after every step, and returns the ``GenerationOutput``. Its caller closes it
where a request ends early, which raises ``GeneratorExit`` at the last ``yield``.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator, Sequence
from typing import Any

from hipengine.generation.registry import GenerationOutput, GenerationStreamChunk

TokenSteps = Generator[Sequence[int], None, GenerationOutput]


def run_steps(steps: TokenSteps) -> GenerationOutput:
    """Run a loop to its end."""

    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def stream_steps(steps: TokenSteps, tokenizer: Any) -> Iterator[GenerationStreamChunk]:
    """The text of each step as soon as it is whole characters. The last chunk has the rest and what the output tells.

    A tokenizer that only decodes whole answers gives the text in that last chunk.
    """

    make = getattr(tokenizer, "incremental_decoder", None)
    decoder, sent, text = None if make is None else make(), 0, ""
    try:
        while True:
            try:
                tokens = next(steps)
            except StopIteration as done:
                output = done.value
                break
            piece = "" if decoder is None else decoder.feed(tuple(tokens[sent:]))
            sent, text = len(tokens), text + piece
            if piece:
                yield GenerationStreamChunk(text=piece)
    finally:
        steps.close()
    if not output.text.startswith(text):
        raise RuntimeError("the streamed text is not the beginning of the answer")
    yield GenerationStreamChunk(text=output.text[len(text):], finish_details=output.finish_details,
                                telemetry=output.telemetry, generated_token_ids=output.generated_token_ids)


__all__ = ["TokenSteps", "run_steps", "stream_steps"]
