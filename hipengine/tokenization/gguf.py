"""Torch-free HF tokenizer wrappers reconstructed from GGUF metadata."""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers
from tokenizers import pre_tokenizers as hf_pre_tokenizers

from hipengine.loading.gguf import GGUFModelInfo
from hipengine.tokenization.piece_cache import PieceTokenCache

_QWEN35_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|"
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
)
_LAGUNA_NEWLINE_SPLIT = r"(?:\r?\n)+(?!\r?\n)"
# llama.cpp maps tokenizer.ggml.pre="llama4" to LLAMA_VOCAB_PRE_TYPE_GPT4O
# (llama-vocab.cpp). This is the exact split expression that build uses, with
# clean_spaces=false and no normalizer.
_MUSE_GLIMMER_GPT4O_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|"
    r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*"
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Muse Glimmer 1.5 uses the Inkling 2 / GPT-4o pre-tokenization split (same
# expression as ``tokenization/inkling2_gguf.py``) with no normalizer.
_MUSE_GLIMMER_INKLING2_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Gemma 4 GGUF tokens are SPM-style: the normalizer turns spaces into U+2581 and
# the merges run on raw UTF-8 with no GPT-2 byte encoding. llama.cpp only splits
# on newlines, because its BPE merge lookup asserts that no token spans one.
_GEMMA4_NEWLINE_SPLIT = r"[^\n]+|[\n]+"
_GEMMA4_SPM_SPACE = "\u2581"
# llama.cpp treats these gemma4 tokens as end-of-generation even when the GGUF
# token type disagrees, and warns that a non-control ``<eos>`` is a model bug.
_GEMMA4_EOG_TOKENS = ("<eos>", "<turn|>", "<|tool_response>")
_LAGUNA_QWEN2_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|"
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
)
_ADDED_TOKEN_TYPES = frozenset({3, 4})
_BASE_TOKEN_TYPES = frozenset({1, 2, 6})
_HY4_SPLITS = (
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|"
    r"[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)
_BYTE_TOKEN = re.compile(r"<0x[0-9A-Fa-f]{2}>")
_GEMMA4_BYTE_TOKEN_TYPE = 6


def bytes_to_unicode() -> dict[int, str]:
    """Return the reversible byte->unicode map used by GPT-2 byte BPE."""

    byte_values = list(range(ord("!"), ord("~") + 1))
    byte_values += list(range(ord("¡"), ord("¬") + 1))
    byte_values += list(range(ord("®"), ord("ÿ") + 1))
    codepoints = byte_values[:]
    next_codepoint = 256
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            codepoints.append(next_codepoint)
            next_codepoint += 1
    return dict(zip(byte_values, (chr(value) for value in codepoints), strict=True))


@dataclass
class Qwen35GGUFTokenizer:
    """HF byte-BPE tokenizer reconstructed entirely from Qwen GGUF metadata."""

    encoder_backend: ClassVar[str] = "huggingface_tokenizers"
    #: Encoding and decoding only read what construction made, or a cache with a
    #: lock of its own, so a server may do both while the engine is busy.
    thread_safe: ClassVar[bool] = True
    _encoder_recipe: ClassVar[str] = "qwen35"

    tokens: Sequence[str]
    merges: Sequence[str]
    token_types: Sequence[int]
    eos_token_id: int | None = None
    padding_token_id: int | None = None
    chat_template: str = ""
    #: Look a whole pre-token up before applying any merge. llama.cpp calls this
    #: ``ignore_merges`` and sets it for ``tokenizer.ggml.pre = "qwen4"``.
    ignore_merges: bool = False
    #: Encoder recipe for this instance; the class default when unset.
    encoder_recipe: str | None = None
    token_to_id: dict[str, int] = field(init=False)
    byte_encoder: dict[int, str] = field(default_factory=bytes_to_unicode, init=False)
    byte_decoder: dict[str, int] = field(init=False)
    encoder: Tokenizer = field(init=False, repr=False)
    _ordinary_encoder: Tokenizer | None = field(default=None, init=False, repr=False)
    _added_token_strings: tuple[str, ...] | None = field(default=None, init=False, repr=False)
    _added_token_pattern: re.Pattern[str] | None = field(default=None, init=False, repr=False)
    _piece_cache: PieceTokenCache = field(
        default_factory=PieceTokenCache, init=False, repr=False, compare=False
    )

    supports_special_segmentation: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if len(self.tokens) != len(self.token_types):
            raise ValueError("token and token_type arrays must have the same length")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("GGUF tokenizer vocabulary contains duplicate token strings")
        self.token_to_id = {token: idx for idx, token in enumerate(self.tokens)}
        self.byte_decoder = {value: key for key, value in self.byte_encoder.items()}
        self.encoder = _build_hf_encoder(
            self.tokens,
            self.merges,
            self.token_types,
            recipe=self.encoder_recipe or self._encoder_recipe,
            ignore_merges=self.ignore_merges,
            extra_special_ids=self._extra_special_ids(),
        )

    def _extra_special_ids(self) -> tuple[int, ...]:
        """Return ids to register as special added tokens beyond the GGUF types."""

        return ()

    @classmethod
    def from_gguf_info(cls, info: GGUFModelInfo) -> "Qwen35GGUFTokenizer":
        metadata = info.metadata
        model = metadata.get("tokenizer.ggml.model")
        pre = metadata.get("tokenizer.ggml.pre")
        if model != "gpt2" or pre != "qwen35":
            raise ValueError(f"unsupported GGUF tokenizer model/pre pair: {model!r}/{pre!r}")
        return cls(
            tokens=tuple(str(token) for token in metadata["tokenizer.ggml.tokens"]),
            merges=tuple(str(merge) for merge in metadata["tokenizer.ggml.merges"]),
            token_types=tuple(int(kind) for kind in metadata["tokenizer.ggml.token_type"]),
            eos_token_id=_optional_int(metadata.get("tokenizer.ggml.eos_token_id")),
            padding_token_id=_optional_int(metadata.get("tokenizer.ggml.padding_token_id")),
            chat_template=str(metadata.get("tokenizer.chat_template", "")),
        )

    def _get_ordinary_encoder(self) -> Tokenizer:
        """Return a tokenizer view that does not match added/special tokens.

        Reuses the already-built BPE model and pre-tokenizer; added tokens live
        on the Tokenizer wrapper, not the model, so a fresh wrapper without them
        encodes literal control-token strings as ordinary text.
        """

        encoder = self._ordinary_encoder
        if encoder is None:
            encoder = Tokenizer(self.encoder.model)
            encoder.normalizer = self.encoder.normalizer
            encoder.pre_tokenizer = self.encoder.pre_tokenizer
            encoder.decoder = self.encoder.decoder
            self._ordinary_encoder = encoder
        return encoder

    def added_token_strings(self) -> tuple[str, ...]:
        """Return the literal added/special token strings, longest first."""

        values = self._added_token_strings
        if values is None:
            values = tuple(
                sorted(
                    {
                        token.content
                        for token in self.encoder.get_added_tokens_decoder().values()
                        if token.content
                    },
                    key=len,
                    reverse=True,
                )
            )
            self._added_token_strings = values
        return values

    def _added_token_regex(self) -> re.Pattern[str] | None:
        pattern = self._added_token_pattern
        if pattern is None:
            values = self.added_token_strings()
            if not values:
                return None
            pattern = re.compile("|".join(re.escape(value) for value in values))
            self._added_token_pattern = pattern
        return pattern

    def has_added_token(self, text: str) -> bool:
        """Whether ordinary text contains any literal added/special token."""

        if not text:
            return False
        pattern = self._added_token_regex()
        return pattern is not None and pattern.search(text) is not None

    def _encode_whole_special(self, text: str) -> list[int]:
        return [
            int(token_id)
            for token_id in self.encoder.encode(
                text,
                add_special_tokens=False,
            ).ids
        ]

    def _encode_special_cached(self, text: str) -> list[int]:
        """Encode with specials, caching pieces split after added tokens.

        Cutting right after each added-token match preserves tokenizer ids:
        added tokens are atomic in the HF encoder and normalization/BPE cannot
        merge across them. Short inputs and inputs without added tokens stay on
        the direct path to avoid cache overhead.
        """
        if len(text) < 256:
            return self._encode_whole_special(text)
        pattern = self._added_token_regex()
        if pattern is None:
            return self._encode_whole_special(text)
        pieces: list[str] = []
        cursor = 0
        for match in pattern.finditer(text):
            end = match.end()
            if end > cursor:
                pieces.append(text[cursor:end])
                cursor = end
        if cursor < len(text):
            pieces.append(text[cursor:])
        if len(pieces) <= 1:
            return self._encode_whole_special(text)

        resolved: dict[str, object] = {}
        missing: list[str] = []
        cache = self._piece_cache
        for piece in pieces:
            if piece in resolved:
                continue
            cached = cache.get(piece)
            if cached is not None:
                resolved[piece] = cached
            else:
                missing.append(piece)
        if missing:
            raw_ids: list[list[int]]
            encode_batch = getattr(self.encoder, "encode_batch", None)
            if callable(encode_batch):
                try:
                    raw_ids = [
                        [int(token_id) for token_id in encoding.ids]
                        for encoding in encode_batch(missing, add_special_tokens=False)
                    ]
                except Exception:  # noqa: BLE001 - fall back to exact single encodes
                    raw_ids = [
                        self._encode_whole_special(piece) for piece in missing
                    ]
            else:
                raw_ids = [self._encode_whole_special(piece) for piece in missing]
            for piece, ids in zip(missing, raw_ids, strict=True):
                cache.put(piece, ids)
                resolved[piece] = ids
        output: list[int] = []
        for piece in pieces:
            output.extend(resolved[piece])
        return output

    def encode(self, text: str, *, allow_special: bool = True) -> list[int]:
        text = str(text)
        if allow_special:
            return self._encode_special_cached(text)
        encoder = self._get_ordinary_encoder()
        return [
            int(token_id)
            for token_id in encoder.encode(
                text,
                add_special_tokens=False,
            ).ids
        ]

    def decode_token_bytes(self, token_id: int) -> bytes:
        """Return a token's original bytes, including incomplete UTF-8 pieces."""
        idx = int(token_id)
        if idx < 0 or idx >= len(self.tokens):
            raise ValueError(f"token id {idx} is outside vocabulary size {len(self.tokens)}")
        token = self.tokens[idx]
        if all(char in self.byte_decoder for char in token):
            return bytes(self.byte_decoder[char] for char in token)
        return token.encode("utf-8")

    def incremental_decoder(self, *, skip_special: bool = False) -> _IncrementalByteDecoder:
        """Create request-owned UTF-8 state with the same policy as ``decode``."""

        return _IncrementalByteDecoder(self, skip_special=skip_special)

    def decode(self, token_ids: Sequence[int], *, skip_special: bool = False) -> str:
        pieces: list[str] = []
        literal: list[str] = []
        for token_id in token_ids:
            idx = int(token_id)
            if idx < 0 or idx >= len(self.tokens):
                raise ValueError(
                    f"token id {idx} is outside vocabulary size {len(self.tokens)}"
                )
            token = self.tokens[idx]
            if skip_special and self.token_types[idx] == 3:
                continue
            if all(char in self.byte_decoder for char in token):
                pieces.append(token)
            else:
                if pieces:
                    literal.append(_decode_byte_pieces(pieces, self.byte_decoder))
                    pieces.clear()
                if not skip_special:
                    literal.append(token)
        if pieces:
            literal.append(_decode_byte_pieces(pieces, self.byte_decoder))
        return "".join(literal)


class _IncrementalByteDecoder:
    """Retain incomplete byte-BPE characters until another token or final flush."""

    def __init__(self, tokenizer: Qwen35GGUFTokenizer, *, skip_special: bool) -> None:
        self.tokenizer = tokenizer
        self.skip_special = skip_special
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, token_ids: Sequence[int], *, final: bool = False) -> str:
        output: list[str] = []
        tokenizer = self.tokenizer
        for token_id in token_ids:
            idx = int(token_id)
            if idx < 0 or idx >= len(tokenizer.tokens):
                raise ValueError(
                    f"token id {idx} is outside vocabulary size {len(tokenizer.tokens)}"
                )
            if self.skip_special and tokenizer.token_types[idx] == 3:
                continue
            token = tokenizer.tokens[idx]
            if all(char in tokenizer.byte_decoder for char in token):
                data = bytes(tokenizer.byte_decoder[char] for char in token)
                output.append(self._decoder.decode(data, final=False))
            else:
                # A literal token is a byte-sequence boundary, just as in decode.
                output.append(self._decoder.decode(b"", final=True))
                self._decoder.reset()
                if not self.skip_special:
                    output.append(token)
        if final:
            output.append(self._decoder.decode(b"", final=True))
        return "".join(output)


@dataclass
class Qwen4ExpGGUFTokenizer(Qwen35GGUFTokenizer):
    """Qwen4Exp byte-BPE plus frozen chat-template ownership."""

    bos_token_id: int | None = None
    add_bos_token: bool = False
    chat_template: str = ""

    @classmethod
    def from_gguf_info(cls, info: GGUFModelInfo) -> "Qwen4ExpGGUFTokenizer":
        metadata = info.metadata
        if metadata.get("general.architecture") != "qwen4exp":
            raise ValueError("Qwen4Exp tokenizer requires general.architecture='qwen4exp'")
        model = metadata.get("tokenizer.ggml.model")
        pre = metadata.get("tokenizer.ggml.pre")
        # Qwen4 hashes like Qwen3.5 but encodes like tiktoken: a pre-token that
        # is itself a vocabulary entry becomes one token without merging.
        if model != "gpt2" or pre not in ("qwen35", "qwen4"):
            raise ValueError(
                "Qwen4Exp GGUF tokenizer expected 'gpt2' with pre 'qwen35' or 'qwen4', "
                f"got {model!r}/{pre!r}"
            )
        return cls(
            tokens=tuple(str(token) for token in metadata["tokenizer.ggml.tokens"]),
            merges=tuple(str(merge) for merge in metadata["tokenizer.ggml.merges"]),
            token_types=tuple(int(kind) for kind in metadata["tokenizer.ggml.token_type"]),
            encoder_recipe=str(pre),
            ignore_merges=pre == "qwen4",
            bos_token_id=_optional_int(metadata.get("tokenizer.ggml.bos_token_id")),
            eos_token_id=_optional_int(metadata.get("tokenizer.ggml.eos_token_id")),
            padding_token_id=_optional_int(metadata.get("tokenizer.ggml.padding_token_id")),
            add_bos_token=bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
            chat_template=str(metadata.get("tokenizer.chat_template", "")),
        )

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return () if self.eos_token_id is None else (int(self.eos_token_id),)

    def encode(self, text: str, *, add_special_tokens: bool = False, allow_special: bool = True) -> list[int]:
        if allow_special:
            ids = super().encode(text)
        else:
            ids = super().encode(text, allow_special=False)
        if add_special_tokens and self.add_bos_token:
            if self.bos_token_id is None:
                raise ValueError(
                    "Qwen4Exp tokenizer requests BOS insertion but has no BOS token ID"
                )
            ids.insert(0, self.bos_token_id)
        return ids


@dataclass
class LagunaGGUFTokenizer(Qwen35GGUFTokenizer):
    """HF byte-BPE tokenizer reconstructed entirely from Laguna GGUF metadata."""

    _encoder_recipe: ClassVar[str] = "laguna"

    bos_token_id: int | None = None
    eot_token_id: int | None = None
    separator_token_id: int | None = None
    mask_token_id: int | None = None
    unknown_token_id: int | None = None
    add_bos_token: bool = False
    chat_template: str = ""

    @classmethod
    def from_gguf_info(cls, info: GGUFModelInfo) -> "LagunaGGUFTokenizer":
        metadata = info.metadata
        model = metadata.get("tokenizer.ggml.model")
        pre = metadata.get("tokenizer.ggml.pre")
        if model != "gpt2" or pre != "laguna":
            raise ValueError(
                "Laguna GGUF tokenizer expected 'gpt2'/'laguna', "
                f"got {model!r}/{pre!r}"
            )
        return cls(
            tokens=tuple(str(token) for token in metadata["tokenizer.ggml.tokens"]),
            merges=tuple(str(merge) for merge in metadata["tokenizer.ggml.merges"]),
            token_types=tuple(int(kind) for kind in metadata["tokenizer.ggml.token_type"]),
            bos_token_id=_optional_int(metadata.get("tokenizer.ggml.bos_token_id")),
            eos_token_id=_optional_int(metadata.get("tokenizer.ggml.eos_token_id")),
            eot_token_id=_optional_int(metadata.get("tokenizer.ggml.eot_token_id")),
            padding_token_id=_optional_int(metadata.get("tokenizer.ggml.padding_token_id")),
            separator_token_id=_optional_int(
                metadata.get("tokenizer.ggml.seperator_token_id")
            ),
            mask_token_id=_optional_int(metadata.get("tokenizer.ggml.mask_token_id")),
            unknown_token_id=_optional_int(metadata.get("tokenizer.ggml.unknown_token_id")),
            add_bos_token=bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
            chat_template=str(metadata.get("tokenizer.chat_template", "")),
        )

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        values = (self.eos_token_id, self.eot_token_id)
        return tuple(dict.fromkeys(int(value) for value in values if value is not None))

    def encode(self, text: str, *, add_special_tokens: bool = False, allow_special: bool = True) -> list[int]:
        if allow_special:
            ids = super().encode(text)
        else:
            ids = super().encode(text, allow_special=False)
        if add_special_tokens and self.add_bos_token:
            if self.bos_token_id is None:
                raise ValueError(
                    "Laguna tokenizer requests BOS insertion but has no BOS token ID"
                )
            ids.insert(0, self.bos_token_id)
        return ids


@dataclass
class MuseGlimmerGGUFTokenizer(Qwen35GGUFTokenizer):
    """GPT-2 byte-BPE with the GPT4O/llama4 split, from Muse Glimmer GGUF metadata.

    The base vocabulary is a contiguous normal-token prefix followed by control
    tokens, like qwen35, but the pre-tokenizer is llama.cpp's GPT4O expression
    and no normalizer runs (clean_spaces=false).
    """

    _encoder_recipe: ClassVar[str] = "muse_glimmer"

    bos_token_id: int | None = None
    eot_token_id: int | None = None
    add_bos_token: bool = False
    chat_template: str = ""

    @classmethod
    def from_gguf_info(cls, info: GGUFModelInfo) -> "MuseGlimmerGGUFTokenizer":
        metadata = info.metadata
        model = metadata.get("tokenizer.ggml.model")
        pre = metadata.get("tokenizer.ggml.pre")
        if model != "gpt2" or pre not in ("llama4", "inkling2"):
            raise ValueError(
                "Muse Glimmer GGUF tokenizer expected 'gpt2'/'llama4' (1.0) or "
                f"'gpt2'/'inkling2' (1.5), got {model!r}/{pre!r}"
            )
        return cls(
            tokens=tuple(str(token) for token in metadata["tokenizer.ggml.tokens"]),
            merges=tuple(str(merge) for merge in metadata["tokenizer.ggml.merges"]),
            token_types=tuple(int(kind) for kind in metadata["tokenizer.ggml.token_type"]),
            bos_token_id=_optional_int(metadata.get("tokenizer.ggml.bos_token_id")),
            eos_token_id=_optional_int(metadata.get("tokenizer.ggml.eos_token_id")),
            eot_token_id=_optional_int(metadata.get("tokenizer.ggml.eot_token_id")),
            padding_token_id=_optional_int(metadata.get("tokenizer.ggml.padding_token_id")),
            add_bos_token=bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
            chat_template=str(metadata.get("tokenizer.chat_template", "")),
            encoder_recipe="muse_glimmer" if pre == "llama4" else "muse_glimmer_inkling2",
        )

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        values = (self.eos_token_id, self.eot_token_id)
        return tuple(dict.fromkeys(int(value) for value in values if value is not None))

    def encode(self, text: str, *, add_special_tokens: bool = False, allow_special: bool = True) -> list[int]:
        if allow_special:
            ids = super().encode(text)
        else:
            ids = super().encode(text, allow_special=False)
        if add_special_tokens and self.add_bos_token:
            if self.bos_token_id is None:
                raise ValueError(
                    "Muse Glimmer tokenizer requests BOS insertion but has no BOS token ID"
                )
            # ATEM chat prompts already include the literal BOS marker.
            if not ids or ids[0] != self.bos_token_id:
                ids.insert(0, self.bos_token_id)
        return ids


@dataclass
class Hy4GGUFTokenizer(Qwen35GGUFTokenizer):
    """Hy4's three sequential splits over a GPT-2 byte BPE vocabulary."""

    _encoder_recipe: ClassVar[str] = "hy4"
    chat_template: str = ""

    @classmethod
    def from_gguf_info(cls, info: GGUFModelInfo) -> "Hy4GGUFTokenizer":
        m = info.metadata
        if (m.get("tokenizer.ggml.model"), m.get("tokenizer.ggml.pre")) != ("gpt2", "hy_v4"):
            raise ValueError("Hy4 requires the GGUF gpt2/hy_v4 tokenizer")
        if m.get("tokenizer.ggml.add_bos_token") or m.get("tokenizer.ggml.add_eos_token"):
            raise ValueError("Hy4 tokenizer does not implement automatic BOS/EOS insertion")
        return cls(
            tokens=tuple(m["tokenizer.ggml.tokens"]), merges=tuple(m["tokenizer.ggml.merges"]),
            token_types=tuple(m["tokenizer.ggml.token_type"]),
            eos_token_id=_optional_int(m.get("tokenizer.ggml.eos_token_id")),
            padding_token_id=_optional_int(m.get("tokenizer.ggml.padding_token_id")),
            chat_template=str(m.get("tokenizer.chat_template", "")),
        )

    @classmethod
    def from_pretrained_files(cls, model_path: Path) -> "Hy4GGUFTokenizer":
        """Load ``tokenizer.json``, ``chat_template.jinja`` and the stop token of an HF checkpoint."""
        data = json.loads((model_path / "tokenizer.json").read_text(encoding="utf-8"))
        # Compare the patterns with newlines escaped and quotes bare, however they were serialized.
        splits = [str(p["pattern"].get("Regex")).replace("\r", r"\r").replace("\n", r"\n")
                  for p in (data.get("pre_tokenizer") or {}).get("pretokenizers", ()) if p["type"] == "Split"]
        if data["model"]["type"] != "BPE" or splits != [p.replace(r'\"', '"') for p in _HY4_SPLITS]:
            raise ValueError("tokenizer.json is not a Hy4 byte-BPE tokenizer")
        by_id = {i: (token, 1) for token, i in data["model"]["vocab"].items()}
        for added in data["added_tokens"]:
            by_id[added["id"]] = added["content"], 3 if added["special"] else 4  # GGUF CONTROL / USER_DEFINED.
        if sorted(by_id) != list(range(len(by_id))):
            raise ValueError("tokenizer.json token IDs are not contiguous")
        merges = [m if isinstance(m, str) else " ".join(m) for m in data["model"]["merges"]]
        generation = json.loads((model_path / "generation_config.json").read_text(encoding="utf-8"))
        eos = generation["eos_token_id"]
        if not isinstance(eos, int):
            raise ValueError("Hy4 needs one eos_token_id in generation_config.json")
        return cls(
            tokens=tuple(by_id[i][0] for i in range(len(by_id))), merges=tuple(merges),
            token_types=tuple(by_id[i][1] for i in range(len(by_id))), eos_token_id=eos,
            padding_token_id=_optional_int(generation.get("pad_token_id")),
            chat_template=(model_path / "chat_template.jinja").read_text(encoding="utf-8"),
        )


@dataclass
class Gemma4GGUFTokenizer(Qwen35GGUFTokenizer):
    """Gemma 4 SPM-style BPE reconstructed from GGUF metadata.

    Gemma 4 is a different tokenizer family from the byte-BPE models hipEngine
    already reconstructs. Three differences matter:

    * The normalizer replaces every space with U+2581 and the merges run on raw
      UTF-8, so there is no GPT-2 byte<->unicode map anywhere in the pipeline.
    * The vocabulary carries ``<0xXX>`` byte tokens (GGUF type ``UNUSED``) and
      the model runs with byte fallback enabled.
    * Control and user-defined tokens are matched literally, exactly as
      llama.cpp overlays its own attribute table. ``USER_DEFINED`` tokens are
      deliberately *not* special so they render in decoded text for the chat
      parser; ``CONTROL`` tokens are.

    ``tokenizer.ggml.model`` is ``gemma4``, which carries its own pre-tokenizer
    and no ``tokenizer.ggml.pre`` key.
    """

    _encoder_recipe: ClassVar[str] = "gemma4"

    bos_token_id: int | None = None
    unknown_token_id: int | None = None
    mask_token_id: int | None = None
    add_bos_token: bool = False
    chat_template: str = ""

    @classmethod
    def from_gguf_info(cls, info: GGUFModelInfo) -> "Gemma4GGUFTokenizer":
        metadata = info.metadata
        model = metadata.get("tokenizer.ggml.model")
        if model != "gemma4":
            raise ValueError(
                f"Gemma 4 GGUF tokenizer expected model 'gemma4', got {model!r}"
            )
        return cls(
            tokens=tuple(str(token) for token in metadata["tokenizer.ggml.tokens"]),
            merges=tuple(str(merge) for merge in metadata["tokenizer.ggml.merges"]),
            token_types=tuple(int(kind) for kind in metadata["tokenizer.ggml.token_type"]),
            bos_token_id=_optional_int(metadata.get("tokenizer.ggml.bos_token_id")),
            eos_token_id=_optional_int(metadata.get("tokenizer.ggml.eos_token_id")),
            padding_token_id=_optional_int(metadata.get("tokenizer.ggml.padding_token_id")),
            unknown_token_id=_optional_int(metadata.get("tokenizer.ggml.unknown_token_id")),
            mask_token_id=_optional_int(metadata.get("tokenizer.ggml.mask_token_id")),
            add_bos_token=bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
            chat_template=str(metadata.get("tokenizer.chat_template", "")),
        )

    def __post_init__(self) -> None:
        super().__post_init__()

    def _extra_special_ids(self) -> tuple[int, ...]:
        # llama.cpp overrides a non-control ``<eos>`` to control for gemma4 and
        # warns that the model file is wrong, and it adds ``<turn|>`` and
        # ``<|tool_response>`` to the end-of-generation set. Match that override
        # so a literal ``<eos>`` in text is never byte-split into ordinary
        # tokens. The end-of-generation tokens the converter already marked
        # control or user-defined are filtered out by the encoder builder, so
        # ``<|tool_response>`` keeps rendering in decoded text.
        candidates = [
            self.bos_token_id,
            self.eos_token_id,
            self.padding_token_id,
            self.unknown_token_id,
            self.mask_token_id,
        ]
        candidates.extend(self.token_to_id.get(token) for token in _GEMMA4_EOG_TOKENS)
        return tuple(
            int(value)
            for value in candidates
            if value is not None and 0 <= int(value) < len(self.tokens)
        )

    @property
    def eog_token_ids(self) -> tuple[int, ...]:
        """Return the end-of-generation ids llama.cpp recognizes for gemma4."""

        ids: list[int] = []
        if self.eos_token_id is not None:
            ids.append(int(self.eos_token_id))
        for token in _GEMMA4_EOG_TOKENS:
            token_id = self.token_to_id.get(token)
            if token_id is not None:
                ids.append(int(token_id))
        return tuple(dict.fromkeys(ids))

    @property
    def stop_token_ids(self) -> tuple[int, ...]:
        return self.eog_token_ids

    def encode(self, text: str, *, add_special_tokens: bool = False, allow_special: bool = True) -> list[int]:
        if allow_special:
            ids = super().encode(text)
        else:
            ids = super().encode(text, allow_special=False)
        if add_special_tokens and self.add_bos_token:
            if self.bos_token_id is None:
                raise ValueError(
                    "Gemma 4 tokenizer requests BOS insertion but has no BOS token ID"
                )
            ids.insert(0, self.bos_token_id)
        return ids

    def incremental_decoder(self, *, skip_special: bool = False) -> _Gemma4IncrementalDecoder:
        return _Gemma4IncrementalDecoder(self, skip_special=skip_special)

    def decode(self, token_ids: Sequence[int], *, skip_special: bool = False) -> str:
        """Decode with U+2581 replacement, byte fallback, and fusion.

        This mirrors the source decoder chain rather than the byte-BPE helper on
        the parent class, because Gemma 4 tokens are raw UTF-8 and the ``<0xXX>``
        tokens are real byte escapes.
        """

        pieces: list[str] = []
        pending = bytearray()

        def flush() -> None:
            if not pending:
                return
            try:
                pieces.append(pending.decode("utf-8"))
            except UnicodeDecodeError:
                # The byte fallback decoder leaves undecodable sequences as
                # their literal ``<0xXX>`` text.
                pieces.extend(f"<0x{byte:02X}>" for byte in pending)
            pending.clear()

        for token_id in token_ids:
            index = int(token_id)
            if index < 0 or index >= len(self.tokens):
                raise ValueError(
                    f"token id {index} is outside vocabulary size {len(self.tokens)}"
                )
            token = self.tokens[index]
            if self.token_types[index] == _GEMMA4_BYTE_TOKEN_TYPE and _BYTE_TOKEN.fullmatch(token):
                pending.append(int(token[3:5], 16))
                continue
            flush()
            if skip_special and self.token_types[index] == 3:
                continue
            pieces.append(token.replace(_GEMMA4_SPM_SPACE, " "))
        flush()
        return "".join(pieces)


class _Gemma4IncrementalDecoder:
    """Stream ``Gemma4GGUFTokenizer.decode``, holding a run of byte tokens until it ends.

    Whether a run is text or literal ``<0xXX>`` tokens depends on all of it.
    """

    def __init__(self, tokenizer: Gemma4GGUFTokenizer, *, skip_special: bool) -> None:
        self.tokenizer = tokenizer
        self.skip_special = skip_special
        self._run: list[int] = []

    def feed(self, token_ids: Sequence[int], *, final: bool = False) -> str:
        tokenizer = self.tokenizer
        output: list[str] = []
        for token_id in token_ids:
            index = int(token_id)
            self._run.append(index)
            in_vocabulary = 0 <= index < len(tokenizer.tokens)
            if in_vocabulary and tokenizer.token_types[index] == _GEMMA4_BYTE_TOKEN_TYPE:
                continue
            output.append(self._flush())
        if final:
            output.append(self._flush())
        return "".join(output)

    def _flush(self) -> str:
        run, self._run = self._run, []
        return self.tokenizer.decode(run, skip_special=self.skip_special)


def _build_hf_encoder(
    tokens: Sequence[str],
    merges: Sequence[str],
    token_types: Sequence[int],
    *,
    recipe: str,
    ignore_merges: bool = False,
    extra_special_ids: Sequence[int] = (),
) -> Tokenizer:
    token_values = tuple(str(token) for token in tokens)
    type_values = tuple(int(kind) for kind in token_types)
    if recipe in ("qwen35", "qwen4", "muse_glimmer", "muse_glimmer_inkling2"):
        vocabulary = {
            token: token_id
            for token_id, (token, kind) in enumerate(
                zip(token_values, type_values, strict=True)
            )
            if kind in _BASE_TOKEN_TYPES
        }
        expected_ids = tuple(range(len(vocabulary)))
        if tuple(vocabulary.values()) != expected_ids:
            raise ValueError(
                "Qwen GGUF base vocabulary must precede added and unused tokens"
            )
    elif recipe in ("laguna", "hy4"):
        # Preserve the IDs of control tokens that occur in the merge table.
        vocabulary = {token: token_id for token_id, token in enumerate(token_values)}
    elif recipe == "gemma4":
        # Gemma 4 keeps every token, including the control ones, in the BPE
        # vocabulary by ID. AddedToken matching is overlaid below from the GGUF
        # token types, exactly as llama.cpp overlays it from its own attribute
        # table.
        vocabulary = {token: token_id for token_id, token in enumerate(token_values)}
    else:  # pragma: no cover - guarded by the concrete tokenizer classes
        raise ValueError(f"unsupported HF GGUF tokenizer recipe: {recipe!r}")

    encoder = Tokenizer(
        models.BPE(
            vocab=vocabulary,
            merges=_parse_merges(merges),
            fuse_unk=False,
            byte_fallback=recipe == "gemma4",
            ignore_merges=ignore_merges,
        )
    )
    if recipe in ("qwen35", "qwen4"):
        # Qwen4's tokenizer.json carries no normalizer; Qwen3.5's normalizes NFC.
        if recipe == "qwen35":
            encoder.normalizer = normalizers.NFC()
        encoder.pre_tokenizer = hf_pre_tokenizers.Sequence(
            [
                hf_pre_tokenizers.Split(
                    Regex(_QWEN35_SPLIT),
                    behavior="isolated",
                    invert=False,
                ),
                hf_pre_tokenizers.ByteLevel(
                    add_prefix_space=False,
                    trim_offsets=False,
                    use_regex=False,
                ),
            ]
        )
        encoder.decoder = decoders.ByteLevel(
            add_prefix_space=False,
            trim_offsets=False,
            use_regex=False,
        )
    elif recipe in ("muse_glimmer", "muse_glimmer_inkling2"):
        # GPT4O split on raw text, then GPT-2 byte encoding; no normalizer.
        split = (
            _MUSE_GLIMMER_GPT4O_SPLIT
            if recipe == "muse_glimmer"
            else _MUSE_GLIMMER_INKLING2_SPLIT
        )
        encoder.pre_tokenizer = hf_pre_tokenizers.Sequence(
            [
                hf_pre_tokenizers.Split(
                    Regex(split),
                    behavior="isolated",
                    invert=False,
                ),
                hf_pre_tokenizers.ByteLevel(
                    add_prefix_space=False,
                    trim_offsets=recipe == "muse_glimmer_inkling2",
                    use_regex=False,
                ),
            ]
        )
        encoder.decoder = decoders.ByteLevel(
            add_prefix_space=False,
            trim_offsets=recipe == "muse_glimmer_inkling2",
            use_regex=False,
        )
    elif recipe == "hy4":
        encoder.pre_tokenizer = hf_pre_tokenizers.Sequence([
            *(hf_pre_tokenizers.Split(Regex(p), behavior="isolated") for p in _HY4_SPLITS),
            hf_pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ])
        encoder.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)
    elif recipe == "gemma4":
        encoder.normalizer = normalizers.Replace(" ", _GEMMA4_SPM_SPACE)
        encoder.pre_tokenizer = hf_pre_tokenizers.Split(
            Regex(_GEMMA4_NEWLINE_SPLIT),
            behavior="isolated",
            invert=False,
        )
        encoder.decoder = decoders.Sequence(
            [
                decoders.Replace(_GEMMA4_SPM_SPACE, " "),
                decoders.ByteFallback(),
                decoders.Fuse(),
            ]
        )
    else:
        encoder.pre_tokenizer = hf_pre_tokenizers.Sequence(
            [
                hf_pre_tokenizers.Split(
                    Regex(_LAGUNA_NEWLINE_SPLIT),
                    behavior="merged_with_next",
                    invert=False,
                ),
                hf_pre_tokenizers.Split(
                    Regex(_LAGUNA_QWEN2_SPLIT),
                    behavior="isolated",
                    invert=False,
                ),
                hf_pre_tokenizers.ByteLevel(
                    add_prefix_space=False,
                    trim_offsets=True,
                    use_regex=False,
                ),
            ]
        )
        encoder.decoder = decoders.ByteLevel(
            add_prefix_space=True,
            trim_offsets=True,
            use_regex=True,
        )

    registered: set[int] = set()
    for token_id, (token, kind) in enumerate(
        zip(token_values, type_values, strict=True)
    ):
        if kind not in _ADDED_TOKEN_TYPES:
            continue
        added = AddedToken(
            token,
            single_word=False,
            lstrip=False,
            rstrip=False,
            normalized=False,
            special=kind == 3,
        )
        if kind == 3:
            encoder.add_special_tokens([added])
        else:
            encoder.add_tokens([added])
        actual_id = encoder.token_to_id(token)
        if actual_id != token_id:
            raise ValueError(
                "HF reconstruction changed GGUF token ID "
                f"for {token!r}: expected {token_id}, got {actual_id}"
            )
        registered.add(token_id)

    for token_id in extra_special_ids:
        index = int(token_id)
        if index in registered or not 0 <= index < len(token_values):
            continue
        token = token_values[index]
        encoder.add_special_tokens(
            [
                AddedToken(
                    token,
                    single_word=False,
                    lstrip=False,
                    rstrip=False,
                    normalized=False,
                    special=True,
                )
            ]
        )
        actual_id = encoder.token_to_id(token)
        if actual_id != index:
            raise ValueError(
                "HF reconstruction changed the configured special token ID "
                f"for {token!r}: expected {index}, got {actual_id}"
            )
    return encoder


def _parse_merges(merges: Sequence[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for merge in merges:
        left, separator, right = str(merge).partition(" ")
        if not separator or not left or not right:
            raise ValueError(f"invalid GGUF BPE merge: {merge!r}")
        parsed.append((left, right))
    return parsed


def _decode_byte_pieces(
    pieces: Sequence[str],
    byte_decoder: Mapping[str, int],
) -> str:
    data = bytearray()
    for piece in pieces:
        for char in piece:
            data.append(byte_decoder[char])
    return data.decode("utf-8", errors="replace")


def _optional_int(value) -> int | None:
    return None if value is None else int(value)


__all__ = [
    "LagunaGGUFTokenizer",
    "Gemma4GGUFTokenizer",
    "Hy4GGUFTokenizer",
    "MuseGlimmerGGUFTokenizer",
    "Qwen35GGUFTokenizer",
    "Qwen4ExpGGUFTokenizer",
    "bytes_to_unicode",
]
