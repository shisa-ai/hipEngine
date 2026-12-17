"""Torch-free Tekken v13/v15 tokenizer for Mistral NemoChonk checkpoints.

The vocabulary format stores regular tokens as base64 byte strings with rank
``0..N-1`` and special tokens as ranks ``0..S-1``.  Token IDs place special
tokens first (``0..S-1``) and offset regular tokens by ``S``, matching
``mistral_common.tokens.tokenizers.tekken.Tekkenizer``.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import regex


class TekkenTokenizerError(ValueError):
    pass


@dataclass
class TekkenTokenizer:
    """Byte-level BPE tokenizer loaded from a checkpoint ``tekken.json``."""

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
    def decode(self, token_ids: Sequence[int], *, skip_special: bool = False) -> str:
        pieces: list[str] = []
        regular: list[int] = []

        def flush_regular() -> None:
            if not regular:
                return
            payload = b"".join(self.token_bytes[rank] for rank in regular)
            pieces.append(payload.decode("utf-8", errors="replace"))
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
        flush_regular()
        return "".join(pieces)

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

    def encode_chat(
        self,
        user: str,
        *,
        system: str | None = None,
        enable_thinking: bool = True,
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
            reasoning_effort = "high" if enable_thinking else "low"
        tokens: list[int] = [self.bos_id]
        if system is not None:
            tokens.append(self.special_token_ids["[SYSTEM_PROMPT]"])
            tokens.extend(self.encode(str(system)))
            tokens.append(self.special_token_ids["[/SYSTEM_PROMPT]"])
        tokens.extend(self._encode_settings(reasoning_effort))
        tokens.append(self.special_token_ids["[INST]"])
        tokens.extend(self.encode(str(user)))
        tokens.append(self.special_token_ids["[/INST]"])
        return tuple(tokens)

    def encode_messages(
        self,
        messages: Sequence[Any],
        *,
        enable_thinking: bool = True,
        reasoning_effort: str | None = None,
        add_generation_prompt: bool = False,
    ) -> tuple[int, ...]:
        """Encode a structured multi-turn chat list as v15 token ids.

        Content is always encoded with the ordinary text tokenizer, never with
        special-token splitting, so literal control-token text in a message
        cannot inject chat structure.
        """

        if reasoning_effort is None:
            reasoning_effort = "high" if enable_thinking else "low"
        normalized: list[dict[str, Any]] = []
        for message in messages:
            if hasattr(message, "model_dump"):
                item = dict(message.model_dump())
            elif isinstance(message, dict):
                item = dict(message)
            else:
                item = dict(message)
            normalized.append(item)
        if not normalized:
            normalized = [{"role": "user", "content": ""}]
        tokens: list[int] = [self.bos_id]
        settings_emitted = False
        for message in normalized:
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", "")) if isinstance(part, dict) else str(part)
                    for part in content
                )
            content = str(content)
            if role == "system":
                tokens.append(self.special_token_ids["[SYSTEM_PROMPT]"])
                tokens.extend(self.encode(content))
                tokens.append(self.special_token_ids["[/SYSTEM_PROMPT]"])
            elif role == "user":
                if not settings_emitted:
                    tokens.extend(self._encode_settings(reasoning_effort))
                    settings_emitted = True
                tokens.append(self.special_token_ids["[INST]"])
                tokens.extend(self.encode(content))
                tokens.append(self.special_token_ids["[/INST]"])
            elif role == "assistant":
                tokens.extend(self.encode(content))
                tokens.append(self.eos_id)
            else:
                raise ValueError(f"unsupported chat role {role!r}")
        if add_generation_prompt and normalized[-1].get("role") != "user":
            tokens.append(self.special_token_ids["[INST]"])
        return tuple(tokens)


__all__ = ["TekkenTokenizer", "TekkenTokenizerError"]
