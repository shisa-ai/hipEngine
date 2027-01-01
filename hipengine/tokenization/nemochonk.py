"""Torch-free Tekken v13/v15 tokenizer for Mistral NemoChonk checkpoints.

The vocabulary format stores regular tokens as base64 byte strings with rank
``0..N-1`` and special tokens as ranks ``0..S-1``.  Token IDs place special
tokens first (``0..S-1``) and offset regular tokens by ``S``, matching
``mistral_common.tokens.tokenizers.tekken.Tekkenizer``.
"""

from __future__ import annotations

import base64
import codecs
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar, Sequence

import regex

from hipengine.tokenization.gguf import bytes_to_unicode


class TekkenTokenizerError(ValueError):
    pass


# Split patterns by GGUF ``tokenizer.ggml.pre``; tekken.json files carry the pattern itself.
_GGUF_PATTERNS = {
    "tekken-num3": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
}
_GGUF_CONTROL = 3


class TekkenStreamDecoder:
    """Decode one token at a time in constant time.

    The pieces add up to ``decode`` of all tokens so far with
    ``skip_special=False``. An incomplete UTF-8 tail is withheld until its
    remaining bytes, a special token or ``finish``.
    """

    def __init__(self, tokenizer: "TekkenTokenizer") -> None:
        self._tokenizer = tokenizer
        self._utf8 = codecs.getincrementaldecoder("utf-8")("replace")

    def push(self, token_id: int) -> str:
        tokenizer, token = self._tokenizer, int(token_id)
        if token < 0 or token >= tokenizer.vocab_size:
            raise ValueError(f"token id {token} is outside the vocabulary of {tokenizer.vocab_size}")
        if token < tokenizer.num_special_tokens:
            return self.finish() + tokenizer.special_tokens[token]
        return self._utf8.decode(tokenizer.token_bytes[token - tokenizer.num_special_tokens])

    def finish(self) -> str:
        text = self._utf8.decode(b"", final=True)
        self._utf8.reset()
        return text


@dataclass
class TekkenTokenizer:
    """Byte-level BPE tokenizer loaded from a checkpoint ``tekken.json``."""

    #: Using it changes nothing in it, so a server may while the engine is busy.
    thread_safe: ClassVar[bool] = True

    pattern: str
    vocab_size: int
    num_special_tokens: int
    ranks: dict[bytes, int]
    token_bytes: tuple[bytes, ...]
    special_tokens: tuple[str, ...]
    special_token_ids: dict[str, int]
    version: str = "v15"
    bos_id: int = 1
    eos_id: int = 2
    pad_id: int = 11
    unk_id: int = 0
    image_config: dict[str, Any] = field(default_factory=dict)
    model_settings_builder: dict[str, Any] = field(default_factory=dict)
    _regex: Any = field(init=False, repr=False)
    _encode_piece_cached: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.special_tokens) != self.num_special_tokens:
            raise TekkenTokenizerError(
                f"expected {self.num_special_tokens} special tokens, got {len(self.special_tokens)}"
            )
        if len(self.token_bytes) != self.vocab_size - self.num_special_tokens:
            raise TekkenTokenizerError(
                f"expected {self.vocab_size - self.num_special_tokens} regular tokens, "
                f"got {len(self.token_bytes)}"
            )
        self._regex = regex.compile(self.pattern)
        self._encode_piece_cached = lru_cache(maxsize=65536)(self._encode_piece_uncached)

    @property
    def eos_token_id(self) -> int:
        """``eos_id``, under the name that the server asks a tokenizer for."""

        return self.eos_id

    # -- construction ------------------------------------------------------
    @classmethod
    def from_file(cls, path: str | Path) -> "TekkenTokenizer":
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TekkenTokenizer":
        config = data.get("config")
        if not isinstance(config, dict):
            raise TekkenTokenizerError("tekken.json is missing its config object")
        pattern = config.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise TekkenTokenizerError("tekken.json config.pattern is missing")
        version = str(config.get("version", "v15"))
        num_special = int(config.get("default_num_special_tokens", 0))
        vocab_size = int(config.get("default_vocab_size", 0))
        if num_special <= 0 or vocab_size <= num_special:
            raise TekkenTokenizerError(
                f"invalid Tekken vocabulary sizing: vocab={vocab_size} special={num_special}"
            )
        inner = vocab_size - num_special
        raw_vocab = data.get("vocab")
        if not isinstance(raw_vocab, list) or len(raw_vocab) < inner:
            raise TekkenTokenizerError(
                f"tekken.json vocab has {0 if not isinstance(raw_vocab, list) else len(raw_vocab)} "
                f"entries; expected at least {inner}"
            )
        token_bytes: list[bytes] = []
        ranks: dict[bytes, int] = {}
        for index, entry in enumerate(raw_vocab[:inner]):
            if not isinstance(entry, dict):
                raise TekkenTokenizerError(f"tekken.json vocab entry {index} is not an object")
            if int(entry.get("rank", -1)) != index:
                raise TekkenTokenizerError(
                    f"tekken.json vocab rank mismatch at {index}: {entry.get('rank')!r}"
                )
            encoded = entry.get("token_bytes")
            if not isinstance(encoded, str):
                raise TekkenTokenizerError(f"tekken.json token {index} has no token_bytes")
            payload = base64.b64decode(encoded)
            if index < 256 and payload != bytes([index]):
                raise TekkenTokenizerError(
                    f"tekken.json byte token {index} decodes to {payload!r}"
                )
            if payload in ranks:
                raise TekkenTokenizerError(
                    f"duplicate Tekken token bytes at ranks {ranks[payload]} and {index}"
                )
            ranks[payload] = index
            token_bytes.append(payload)

        raw_special = data.get("special_tokens")
        specials: list[str | None] = [None] * num_special
        if isinstance(raw_special, list):
            for entry in raw_special:
                if not isinstance(entry, dict):
                    continue
                rank = int(entry.get("rank", -1))
                text = entry.get("token_str")
                if 0 <= rank < num_special and isinstance(text, str):
                    specials[rank] = text
        for index, text in enumerate(specials):
            if text is None:
                specials[index] = f"<SPECIAL_{index}>"
        special_strings = tuple(str(text) for text in specials)
        if len(set(special_strings)) != len(special_strings):
            raise TekkenTokenizerError("duplicate Tekken special token strings")
        reverse = {text: index for index, text in enumerate(special_strings)}

        def _special_id(name: str, default: int) -> int:
            return reverse.get(name, default)

        return cls(
            pattern=pattern,
            vocab_size=vocab_size,
            num_special_tokens=num_special,
            ranks=ranks,
            token_bytes=tuple(token_bytes),
            special_tokens=special_strings,
            special_token_ids=reverse,
            version=version,
            bos_id=_special_id("<s>", 1),
            eos_id=_special_id("</s>", 2),
            pad_id=_special_id("<pad>", 11),
            unk_id=_special_id("<unk>", 0),
            image_config=dict(data.get("image") or {}),
            model_settings_builder=dict(data.get("model_settings_builder") or {}),
        )

    @classmethod
    def from_gguf_metadata(cls, metadata: Mapping[str, Any]) -> "TekkenTokenizer":
        """Tokenizer of a GGUF: control tokens first, then byte tokens in rank order."""
        pre = metadata.get("tokenizer.ggml.pre")
        if pre not in _GGUF_PATTERNS:
            raise TekkenTokenizerError(f"unsupported GGUF pre-tokenizer {pre!r}; known: {sorted(_GGUF_PATTERNS)}")
        tokens, types = (metadata.get(f"tokenizer.ggml.{key}") for key in ("tokens", "token_type"))
        if not tokens or not types or len(tokens) != len(types):
            raise TekkenTokenizerError("the GGUF has no matching tokenizer.ggml.tokens and token_type")
        count = next((i for i, kind in enumerate(types) if kind != _GGUF_CONTROL), len(types))
        if any(kind == _GGUF_CONTROL for kind in types[count:]):
            raise TekkenTokenizerError("GGUF control tokens must precede the regular tokens")
        decoder = {char: value for value, char in bytes_to_unicode().items()}
        try:
            token_bytes = tuple(bytes(decoder[char] for char in token) for token in tokens[count:])
        except KeyError as exc:
            raise TekkenTokenizerError(f"GGUF token has a character outside the byte alphabet: {exc}") from exc
        ranks = {token: rank for rank, token in enumerate(token_bytes)}
        if len(ranks) != len(token_bytes) or any(bytes([value]) not in ranks for value in range(256)):
            raise TekkenTokenizerError("GGUF regular tokens must be distinct and cover every byte")
        specials = tuple(tokens[:count])
        ids = {text: index for index, text in enumerate(specials)}
        if len(ids) != count:
            raise TekkenTokenizerError("duplicate GGUF control tokens")

        def _token_id(key: str, default: int) -> int:
            return int(metadata.get(f"tokenizer.ggml.{key}_token_id", default))

        return cls(
            pattern=_GGUF_PATTERNS[pre],
            vocab_size=len(tokens),
            num_special_tokens=count,
            ranks=ranks,
            token_bytes=token_bytes,
            special_tokens=specials,
            special_token_ids=ids,
            bos_id=_token_id("bos", 1),
            eos_id=_token_id("eos", 2),
            pad_id=_token_id("padding", 11),
            unk_id=_token_id("unknown", 0),
            model_settings_builder={"reasoning_effort": {"values": ["low", "high", "max"]}},
        )

    @classmethod
    def from_model_path(cls, model_path: str | Path) -> "TekkenTokenizer":
        directory = Path(model_path)
        path = directory / "tekken.json"
        if not path.is_file():
            raise FileNotFoundError(f"tekken.json not found under {directory}")
        return cls.from_file(path)

    # -- BPE ---------------------------------------------------------------
    def _encode_piece_uncached(self, piece: bytes) -> tuple[int, ...]:
        rank = self.ranks.get(piece)
        if rank is not None:
            return (rank,)
        parts = [bytes([value]) for value in piece]
        ranks = self.ranks
        while len(parts) > 1:
            best_rank: int | None = None
            best_index = -1
            for index in range(len(parts) - 1):
                merged = ranks.get(parts[index] + parts[index + 1])
                if merged is not None and (best_rank is None or merged < best_rank):
                    best_rank = merged
                    best_index = index
            if best_rank is None:
                break
            merged_bytes = parts[best_index] + parts[best_index + 1]
            next_parts: list[bytes] = []
            index = 0
            while index < len(parts):
                if (
                    index + 1 < len(parts)
                    and parts[index] + parts[index + 1] == merged_bytes
                    and ranks.get(merged_bytes) is not None
                ):
                    next_parts.append(merged_bytes)
                    index += 2
                else:
                    next_parts.append(parts[index])
                    index += 1
            parts = next_parts
        return tuple(int(ranks[part]) for part in parts)

    def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> tuple[int, ...]:
        if not isinstance(text, str):
            raise TypeError("TekkenTokenizer.encode expects a string")
        offset = self.num_special_tokens
        tokens: list[int] = []
        for match in self._regex.finditer(text):
            piece = match.group(0).encode("utf-8")
            if not piece:
                continue
            for rank in self._encode_piece_cached(piece):
                tokens.append(rank + offset)
        if bos:
            tokens.insert(0, self.bos_id)
        if eos:
            tokens.append(self.eos_id)
        return tuple(tokens)

    def encode_special(self, text: str) -> tuple[int, ...]:
        """Encode ordinary text, splitting out literal known special tokens."""

        if not text:
            return ()
        names = sorted(self.special_token_ids, key=len, reverse=True)
        if not names:
            return self.encode(text)
        pattern = regex.compile("(" + "|".join(regex.escape(name) for name in names) + ")")
        tokens: list[int] = []
        position = 0
        for match in pattern.finditer(text):
            if match.start() > position:
                tokens.extend(self.encode(text[position:match.start()]))
            tokens.append(self.special_token_ids[match.group(0)])
            position = match.end()
        if position < len(text):
            tokens.extend(self.encode(text[position:]))
        return tuple(tokens)

    # -- decode ------------------------------------------------------------
    def decode(
        self, token_ids: Sequence[int], *, skip_special: bool = False, final: bool = True
    ) -> str:
        """Decode a full prefix, withholding incomplete trailing UTF-8 until final."""
        pieces: list[str] = []
        regular: list[int] = []

        def flush_regular(*, complete: bool = True) -> None:
            if not regular:
                return
            payload = b"".join(self.token_bytes[rank] for rank in regular)
            text, _ = codecs.utf_8_decode(payload, "replace", complete)
            pieces.append(text)
            regular.clear()

        for raw in token_ids:
            token = int(raw)
            if token < 0 or token >= self.vocab_size:
                raise ValueError(f"token id {token} is outside the vocabulary of {self.vocab_size}")
            if token < self.num_special_tokens:
                flush_regular()
                if not skip_special:
                    pieces.append(self.special_tokens[token])
            else:
                regular.append(token - self.num_special_tokens)
        flush_regular(complete=final)
        return "".join(pieces)

    def stream_decoder(self) -> "TekkenStreamDecoder":
        """A decoder that returns the text each new token adds."""
        return TekkenStreamDecoder(self)

    def decode_token(self, token_id: int) -> str:
        return self.decode((int(token_id),), skip_special=False)

    # -- chat --------------------------------------------------------------
    def _encode_settings(self, reasoning_effort: str | None, extra: dict[str, Any] | None = None) -> list[int]:
        settings: dict[str, Any] = {}
        if reasoning_effort is not None:
            allowed = (
                self.model_settings_builder.get("reasoning_effort", {}).get("values")
                if isinstance(self.model_settings_builder, dict)
                else None
            )
            if allowed and reasoning_effort not in allowed:
                raise ValueError(
                    f"reasoning_effort must be one of {list(allowed)}, got {reasoning_effort!r}"
                )
            settings["reasoning_effort"] = str(reasoning_effort)
        if extra:
            settings.update(extra)
        if not settings:
            return []
        ordered = {key: settings[key] for key in sorted(settings)}
        payload = json.dumps(ordered, ensure_ascii=False)
        return [
            self.special_token_ids["[MODEL_SETTINGS]"],
            *self.encode(payload),
            self.special_token_ids["[/MODEL_SETTINGS]"],
        ]

    def _encode_content(self, content: Any) -> tuple[int, ...]:
        """Token IDs of message content: text, or parts with ``{"type": "image"}`` where an image goes.

        Text never becomes a control token, whatever it spells.
        """

        tokens: list[int] = []
        text: list[str] = []
        for part in content if isinstance(content, list) else (content,):
            if not isinstance(part, Mapping):
                text.append("" if part is None else str(part))
            elif part.get("type") == "image":
                tokens.extend(self.encode("".join(text)))
                text.clear()
                tokens.append(self.special_token_ids["[IMG]"])
            else:
                text.append(str(part.get("text", "")))
        tokens.extend(self.encode("".join(text)))
        return tuple(tokens)

    def encode_chat(
        self,
        user: str,
        *,
        system: str | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[int, ...]:
        """Render one-turn v15 chat text to token ids.

        Format: ``<s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][MODEL_SETTINGS]{...}
        [/MODEL_SETTINGS][INST]user[/INST]``.  Reasoning effort is always sent
        in the model settings block; the default is ``high`` when thinking is
        enabled and ``low`` when ``enable_thinking=False``.  An explicit
        ``reasoning_effort`` overrides that default.
        """

        if reasoning_effort is None:
            reasoning_effort = "low" if enable_thinking is False else "high"
        tokens: list[int] = [self.bos_id]
        if system is not None:
            tokens.append(self.special_token_ids["[SYSTEM_PROMPT]"])
            tokens.extend(self._encode_content(system))
            tokens.append(self.special_token_ids["[/SYSTEM_PROMPT]"])
        tokens.extend(self._encode_settings(reasoning_effort))
        tokens.append(self.special_token_ids["[INST]"])
        tokens.extend(self._encode_content(user))
        tokens.append(self.special_token_ids["[/INST]"])
        return tuple(tokens)

    @staticmethod
    def _normalize_tool_definitions(tools: Sequence[Any] | None) -> list[dict[str, Any]]:
        """Normalize OpenAI tool definitions to Mistral v15's JSON shape."""

        normalized: list[dict[str, Any]] = []
        for index, tool in enumerate(tools or ()):
            if hasattr(tool, "model_dump"):
                raw = dict(tool.model_dump())
            elif isinstance(tool, Mapping):
                raw = dict(tool)
            else:
                raise TypeError(f"tool {index} must be a mapping")
            function = raw.get("function", raw)
            if not isinstance(function, Mapping):
                raise ValueError(f"tool {index} function must be a mapping")
            name = function.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"tool {index} function.name must be a non-empty string")
            parameters = function.get("parameters", {"type": "object", "properties": {}})
            if parameters is None:
                parameters = {"type": "object", "properties": {}}
            if not isinstance(parameters, Mapping):
                raise ValueError(f"tool {index} parameters must be a JSON object")
            normalized.append(
                {
                    "type": str(raw.get("type", "function")),
                    "function": {
                        "name": name,
                        "description": str(function.get("description", "")),
                        "parameters": dict(parameters),
                    },
                }
            )
        return normalized

    @staticmethod
    def _normalize_tool_arguments(value: Any, *, tool_name: str) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return {}
            try:
                value = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"tool call {tool_name!r} arguments must be valid JSON"
                ) from exc
        if not isinstance(value, Mapping):
            raise ValueError(f"tool call {tool_name!r} arguments must be an object")
        return dict(value)

    def encode_messages(
        self,
        messages: Sequence[Any],
        *,
        tools: Sequence[Any] | None = None,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        add_generation_prompt: bool = False,
    ) -> tuple[int, ...]:
        """Encode a structured multi-turn v15 chat list as token ids.

        Content is always encoded with the ordinary text tokenizer, never with
        special-token splitting, so literal control-token text in a message
        cannot inject chat structure. Tool definitions use the Mistral v15
        ``[AVAILABLE_TOOLS]`` JSON block at the first user turn; assistant tool
        calls use ``[TOOL_CALLS]name[ARGS]{json}`` and tool results use
        ``[TOOL_RESULTS]content[/TOOL_RESULTS]``.
        """

        if reasoning_effort is None:
            reasoning_effort = "low" if enable_thinking is False else "high"
        normalized_tools = self._normalize_tool_definitions(tools)
        normalized: list[dict[str, Any]] = []
        for message in messages:
            if hasattr(message, "model_dump"):
                item = dict(message.model_dump())
            elif isinstance(message, Mapping):
                item = dict(message)
            else:
                item = dict(message)
            normalized.append(item)
        if not normalized:
            normalized = [{"role": "user", "content": ""}]
        tokens: list[int] = [self.bos_id]
        settings_emitted = False
        tools_emitted = False

        def emit_tools() -> None:
            nonlocal tools_emitted
            if not normalized_tools or tools_emitted:
                return
            payload = json.dumps(normalized_tools, ensure_ascii=False)
            tokens.append(self.special_token_ids["[AVAILABLE_TOOLS]"])
            tokens.extend(self.encode(payload))
            tokens.append(self.special_token_ids["[/AVAILABLE_TOOLS]"])
            tools_emitted = True

        for message in normalized:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if role == "assistant":
                reasoning = message.get("reasoning_content")
                if reasoning:
                    tokens.append(self.special_token_ids["[THINK]"])
                    tokens.extend(self._encode_content(str(reasoning)))
                    tokens.append(self.special_token_ids["[/THINK]"])
                tokens.extend(self._encode_content(content))
                tool_calls = message.get("tool_calls") or ()
                if isinstance(tool_calls, Mapping):
                    tool_calls = (tool_calls,)
                for tool_call in tool_calls:
                    if hasattr(tool_call, "model_dump"):
                        raw_call = dict(tool_call.model_dump())
                    elif isinstance(tool_call, Mapping):
                        raw_call = dict(tool_call)
                    else:
                        raise TypeError("assistant tool_calls entries must be mappings")
                    function = raw_call.get("function", raw_call)
                    if not isinstance(function, Mapping):
                        raise ValueError("tool call function must be a mapping")
                    name = function.get("name")
                    if not isinstance(name, str) or not name:
                        raise ValueError("tool call function.name must be non-empty")
                    arguments = self._normalize_tool_arguments(
                        function.get("arguments", {}), tool_name=name
                    )
                    tokens.append(self.special_token_ids["[TOOL_CALLS]"])
                    tokens.extend(self.encode(name))
                    tokens.append(self.special_token_ids["[ARGS]"])
                    tokens.extend(
                        self.encode(json.dumps(arguments, ensure_ascii=False))
                    )
                tokens.append(self.eos_id)
                continue
            if role == "tool":
                tokens.append(self.special_token_ids["[TOOL_RESULTS]"])
                tokens.extend(self._encode_content(content))
                tokens.append(self.special_token_ids["[/TOOL_RESULTS]"])
                continue
            if role == "system":
                tokens.append(self.special_token_ids["[SYSTEM_PROMPT]"])
                tokens.extend(self._encode_content(content))
                tokens.append(self.special_token_ids["[/SYSTEM_PROMPT]"])
            elif role == "user":
                if not settings_emitted:
                    emit_tools()
                    tokens.extend(self._encode_settings(reasoning_effort))
                    settings_emitted = True
                tokens.append(self.special_token_ids["[INST]"])
                tokens.extend(self._encode_content(content))
                tokens.append(self.special_token_ids["[/INST]"])
            else:
                raise ValueError(f"unsupported chat role {role!r}")
        if normalized_tools and not tools_emitted:
            emit_tools()
        if add_generation_prompt and normalized[-1].get("role") not in {"user", "tool"}:
            tokens.append(self.special_token_ids["[INST]"])
        return tuple(tokens)


__all__ = ["TekkenTokenizer", "TekkenTokenizerError"]
