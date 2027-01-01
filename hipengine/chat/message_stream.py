"""Live text and tool calls of chat formats in which every part of a turn is a message with its own header."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple


class Opened(NamedTuple):
    """The header of a message, which ``length`` characters of the text belong to."""

    length: int
    field: str | None  # "reasoning_content", "content" or "tool". None for a header that is not valid.
    header: str = ""


class MessageStream:
    """What a client can have of a turn while the model still writes it.

    ``feed`` yields ``(field, tool_index, name, text)``. Reasoning and answer text go out at once, without the end that
    may belong to a marker. A call goes out in one piece when its message has ended and is valid. At anything unexpected
    the stream says no more, and ``buffered`` leaves the rest to the parser of the finished output.
    """

    reads_reasoning = True  # It takes the whole turn, not what is left after the reasoning has been split off.
    start: str | None = None  # Begins a header. Without one, a header follows each message, and the prompt's end.
    ends: tuple[str, ...] = ()  # End a message.
    terminal: tuple[str, ...] = ()  # End the turn and are no text.

    def __init__(self) -> None:
        self.pending = ""
        self.index = -1
        self.content = ""
        self._part = "between" if self.start else "header"  # Or "text" and "call".
        self._field = "content"
        self._header = ""
        self._gave_up = False
        self._loose = False  # Whether there has been text since the last message. Blank space beside it is text, too.
        self._framed = False  # Whether there has been any message.

    def open_header(self, text: str) -> Opened | None:
        """Read the header that ``text`` begins with, or return None as long as it may go on."""

        raise NotImplementedError

    def read_call(self, header: str, body: str) -> Any:
        """The call in a finished message, with ``name`` and ``arguments`` in JSON. None if it is not valid."""

        raise NotImplementedError

    @property
    def buffered(self) -> bool:
        return self._gave_up or self.state != "text"

    @property
    def state(self) -> str:
        """"text" wherever the turn may end."""

        unfinished = self._part == "call" or (self._part == "header" and bool(self.pending.strip()))
        return self._part if unfinished else "text"

    def feed(self, text: str) -> Iterator[tuple[str, int, str, str]]:
        self.pending += text
        while self.pending and not self._gave_up:
            if self._part == "header":
                opened = self.open_header(self.pending)
                if opened is None:
                    return
                if opened.field is None:
                    self._gave_up = True
                    return
                self.pending, self._header = self.pending[opened.length:], opened.header
                self._part, self._field = ("call", "") if opened.field == "tool" else ("text", opened.field)
            elif self._part == "call":
                found = self._first(self.ends)
                if found is None:
                    return
                at, end = found
                call = self.read_call(self._header, self.pending[:at])
                if call is None:
                    self._gave_up = True
                    return
                self.index += 1
                self.pending = self.pending[at + len(end):]
                self._close(end)
                yield "tool", self.index, call.name, call.arguments
            else:
                between = self._part == "between"
                markers = (self.start,) if between else (*self.ends, *((self.start,) if self.start else ()))
                found = self._first((*markers, *self.terminal))
                if found is None:
                    settled = len(self.pending) - max(_overlap(self.pending, m) for m in (*markers, *self.terminal))
                    if not between or self._is_text(settled):
                        yield from self._say(settled)
                    return
                at, marker = found
                if not between or self._is_text(at):
                    yield from self._say(at)
                else:
                    self.pending = self.pending[at:]
                self.pending = self.pending[len(marker):]
                self._close(marker)

    def finish(self) -> Iterator[tuple[str, int, str, str]]:
        """Send held-back text."""

        if self._part == "text" or self._is_text(len(self.pending)) or not self._framed:
            yield from self._say(len(self.pending))

    def _is_text(self, length: int) -> bool:
        """Whether what stands between two messages is text. Blank space alone is not."""

        self._loose = self._loose or bool(self.pending[:length].strip())
        return self._loose

    def _close(self, marker: str) -> None:
        self._framed = self._framed or marker not in self.terminal
        self._loose = False
        self._part = "header" if self.start in (None, marker) else "between"
        self._field = "content"

    def _first(self, markers: tuple[str, ...]) -> tuple[int, str] | None:
        return min(((at, marker) for marker in markers if (at := self.pending.find(marker)) >= 0), default=None)

    def _say(self, length: int) -> Iterator[tuple[str, int, str, str]]:
        text, self.pending = self.pending[:length], self.pending[length:]
        if text:
            self.content += text if self._field == "content" else ""
            yield self._field, -1, "", text


def _overlap(text: str, marker: str) -> int:
    """How many last characters of ``text`` could begin ``marker``."""

    return max((n for n in range(1, min(len(marker), len(text) + 1)) if text.endswith(marker[:n])), default=0)


__all__ = ["MessageStream", "Opened"]
