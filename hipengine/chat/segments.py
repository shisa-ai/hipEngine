"""Segment-aware chat tokenization helpers.

A chat template mixes template-owned control-token scaffolding with user and
tool data.  Rendering one flat string and tokenizing it with special tokens
enabled lets literal control-token text inside message content become real
structure.  The helpers here locate the rendered spans of data fields that
contain an added/special token string and tokenize template spans with special
tokens allowed and data spans with them disallowed.  For inputs without such
strings the existing flat rendering and tokenization path is preserved
unchanged, so ordinary prompts keep exact token ids and prefix-cache keys.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

_LOG = logging.getLogger(__name__)

_STRUCTURAL_KEYS = frozenset({"role", "type", "tool_call_id", "id", "end_turn"})


@dataclass(frozen=True)
class ChatSegment:
    """One rendered chat segment and whether added/special tokens may match."""

    text: str
    allow_special: bool = True


class RenderedChatPrompt(str):
    """Rendered chat text carrying its authoritative structured token ids."""

    token_ids: tuple[int, ...]

    def __new__(cls, text: str, token_ids: Sequence[int]) -> "RenderedChatPrompt":
        obj = super().__new__(cls, text)
        obj.token_ids = tuple(int(token) for token in token_ids)
        return obj


def tokenizer_supports_segmentation(tokenizer: Any) -> bool:
    """Whether a tokenizer can encode a segment with specials disabled."""

    return (
        bool(getattr(tokenizer, "supports_special_segmentation", False))
        and callable(getattr(tokenizer, "encode", None))
        and callable(getattr(tokenizer, "has_added_token", None))
    )


def encode_chat_segments(
    tokenizer: Any, segments: Sequence[ChatSegment]
) -> tuple[int, ...]:
    """Encode rendered chat segments, allowing specials only in template spans."""

    token_ids: list[int] = []
    for segment in segments:
        if not segment.text:
            continue
        token_ids.extend(
            int(token)
            for token in tokenizer.encode(
                segment.text, allow_special=segment.allow_special
            )
        )
    return tuple(token_ids)


@dataclass(frozen=True)
class _DataLeaf:
    container: str  # "messages" or "tools"
    path: tuple[Any, ...]
    kind: str  # "plain" or "json_args"
    subpath: tuple[Any, ...]
    value: str


def _message_mapping(message: Any) -> dict[str, Any]:
    if hasattr(message, "model_dump"):
        return dict(message.model_dump())
    if isinstance(message, Mapping):
        return dict(message)
    return dict(message)


def _collect_strings(
    value: Any,
    path: tuple[Any, ...],
    container: str,
    leaves: list[_DataLeaf],
) -> None:
    if isinstance(value, str):
        leaves.append(_DataLeaf(container, path, "plain", (), value))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if key in _STRUCTURAL_KEYS:
                continue
            if isinstance(key, str):
                leaves.append(
                    _DataLeaf(container, path + (key,), "plain_key", (), key)
                )
            _collect_strings(item, path + (key,), container, leaves)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _collect_strings(item, path + (index,), container, leaves)


def _collect_json_strings(
    value: Any,
    subpath: tuple[Any, ...],
    arg_path: tuple[Any, ...],
    leaves: list[_DataLeaf],
) -> None:
    if isinstance(value, str):
        leaves.append(_DataLeaf("messages", arg_path, "json_args", subpath, value))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                leaves.append(
                    _DataLeaf(
                        "messages",
                        arg_path,
                        "json_args_key",
                        subpath + (key,),
                        key,
                    )
                )
            _collect_json_strings(item, subpath + (key,), arg_path, leaves)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _collect_json_strings(item, subpath + (index,), arg_path, leaves)


def _collect_data_leaves(
    messages: Sequence[Any],
    tools: Sequence[Any] | None,
) -> list[_DataLeaf]:
    leaves: list[_DataLeaf] = []
    for index, message in enumerate(messages):
        item = _message_mapping(message)
        for key in ("content", "reasoning_content", "reasoning", "name", "recipient"):
            if key in item:
                _collect_strings(item[key], (index, key), "messages", leaves)
        for call_index, call in enumerate(item.get("tool_calls") or ()):
            if not isinstance(call, Mapping):
                continue
            function = call.get("function")
            has_function = isinstance(function, Mapping)
            body = function if has_function else call
            prefix: tuple[Any, ...] = (
                (index, "tool_calls", call_index, "function")
                if has_function
                else (index, "tool_calls", call_index)
            )
            name = body.get("name")
            if isinstance(name, str):
                leaves.append(
                    _DataLeaf("messages", prefix + ("name",), "plain", (), name)
                )
            arguments = body.get("arguments")
            arg_path = prefix + ("arguments",)
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments)
                except ValueError:
                    parsed = None
                if isinstance(parsed, (Mapping, list)):
                    _collect_json_strings(parsed, (), arg_path, leaves)
                elif isinstance(parsed, str):
                    leaves.append(
                        _DataLeaf("messages", arg_path, "json_args", (), parsed)
                    )
                else:
                    leaves.append(
                        _DataLeaf("messages", arg_path, "plain", (), arguments)
                    )
            elif isinstance(arguments, (Mapping, list)):
                _collect_strings(arguments, arg_path, "messages", leaves)
    for index, tool in enumerate(tools or ()):
        _collect_strings(tool, (index,), "tools", leaves)
    return leaves


def _get_path(container: Any, path: tuple[Any, ...]) -> Any:
    current = container
    for key in path:
        current = current[key]
    return current


def _set_path(container: Any, path: tuple[Any, ...], value: Any) -> None:
    current = container
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value


def _rename_key(mapping: dict[Any, Any], old_key: Any, new_key: Any) -> None:
    items = [
        (new_key if key == old_key else key, value)
        for key, value in mapping.items()
    ]
    mapping.clear()
    mapping.update(items)


def _probe_messages(
    messages: list[dict[str, Any]],
    tools: list[Any] | None,
    leaf: _DataLeaf,
    marker: str,
    *,
    mode: str = "replace",
) -> tuple[list[dict[str, Any]], list[Any] | None]:
    probe_messages = copy.deepcopy(messages)
    probe_tools = copy.deepcopy(tools) if tools is not None else None
    container: Any = probe_messages if leaf.container == "messages" else probe_tools
    if container is None:
        raise ValueError("tool data leaf without tools container")
    if mode == "replace":
        replacement = marker
    elif mode == "append":
        replacement = leaf.value + marker
    elif mode == "prepend":
        replacement = marker + leaf.value
    else:
        raise ValueError(f"unknown probe mode: {mode}")
    if leaf.kind in ("json_args", "json_args_key"):
        raw = _get_path(container, leaf.path)
        parsed = json.loads(raw)
        if leaf.kind == "json_args":
            if leaf.subpath:
                _set_path(parsed, leaf.subpath, replacement)
            else:
                parsed = replacement
        else:
            parent = _get_path(parsed, leaf.subpath[:-1])
            _rename_key(parent, leaf.subpath[-1], replacement)
        _set_path(container, leaf.path, json.dumps(parsed, ensure_ascii=False))
    elif leaf.kind == "plain_key":
        parent = _get_path(container, leaf.path[:-1])
        _rename_key(parent, leaf.path[-1], replacement)
    else:
        _set_path(container, leaf.path, replacement)
    return probe_messages, probe_tools


def _spans_from_probe(
    probe: str, rendered: str, marker: str
) -> list[tuple[int, int]] | None:
    positions: list[int] = []
    cursor = 0
    while True:
        found = probe.find(marker, cursor)
        if found < 0:
            break
        positions.append(found)
        cursor = found + len(marker)
    if not positions:
        return []
    if len(positions) == 1:
        position = positions[0]
        prefix = probe[:position]
        suffix = probe[position + len(marker) :]
        if not rendered.startswith(prefix) or not rendered.endswith(suffix):
            return None
        end = len(rendered) - len(suffix) if suffix else len(rendered)
        if len(prefix) > end:
            return None
        return [(len(prefix), end)] if end > len(prefix) else []
    parts = probe.split(marker)
    if not rendered.startswith(parts[0]) or not rendered.endswith(parts[-1]):
        return None
    spans: list[tuple[int, int]] = []
    cursor = len(parts[0])
    end_limit = len(rendered) - len(parts[-1]) if parts[-1] else len(rendered)
    for between in parts[1:-1]:
        if not between:
            return None
        found = rendered.find(between, cursor, end_limit)
        if found < 0:
            return None
        if found > cursor:
            spans.append((cursor, found))
        cursor = found + len(between)
    if end_limit > cursor:
        spans.append((cursor, end_limit))
    return spans


def _probe_render(
    render: Callable[[Sequence[Any], Sequence[Any] | None], str],
    message_dicts: list[dict[str, Any]],
    tool_dicts: list[Any] | None,
    leaf: _DataLeaf,
    marker: str,
    mode: str,
) -> str | None:
    try:
        probe_messages, probe_tools = _probe_messages(
            message_dicts, tool_dicts, leaf, marker, mode=mode
        )
        probe = render(probe_messages, probe_tools)
        return probe if isinstance(probe, str) else str(probe)
    except Exception as exc:  # noqa: BLE001 - a failed probe falls back to flat
        _LOG.debug("chat segment probe failed for %s (%s): %s", leaf.path, mode, exc)
        return None


def _single_marker_span(
    probe: str,
    rendered: str,
    marker: str,
    leaf: _DataLeaf,
    mode: str,
) -> tuple[int, int] | None:
    position = probe.find(marker)
    if position < 0 or probe.find(marker, position + len(marker)) >= 0:
        return None
    prefix = probe[:position]
    suffix = probe[position + len(marker) :]
    if not rendered.startswith(prefix) or not rendered.endswith(suffix):
        return None
    if mode == "append":
        end = len(prefix)
        if end > len(rendered):
            return None
        start = end - len(leaf.value)
        if start >= 0 and rendered[start:end] == leaf.value:
            return (start, end)
        return None
    if mode == "prepend":
        start = len(prefix)
        end = start + len(leaf.value)
        if end <= len(rendered) and rendered[start:end] == leaf.value:
            return (start, end)
        return None
    return None


def _align_leaf(
    render: Callable[[Sequence[Any], Sequence[Any] | None], str],
    message_dicts: list[dict[str, Any]],
    tool_dicts: list[Any] | None,
    leaf: _DataLeaf,
    marker: str,
    rendered: str,
) -> list[tuple[int, int]] | None:
    probe = _probe_render(render, message_dicts, tool_dicts, leaf, marker, "replace")
    if probe is not None:
        found = _spans_from_probe(probe, rendered, marker)
        if found is not None:
            return found
    # Branching templates can change surrounding scaffolding when the probe
    # replaces the whole field.  Appending or prepending the marker preserves
    # content-triggered branches while keeping a unique alignment point.
    append_span = None
    prepend_span = None
    append_probe = _probe_render(
        render, message_dicts, tool_dicts, leaf, marker, "append"
    )
    if append_probe is not None:
        append_span = _single_marker_span(
            append_probe, rendered, marker, leaf, "append"
        )
    prepend_probe = _probe_render(
        render, message_dicts, tool_dicts, leaf, marker, "prepend"
    )
    if prepend_probe is not None:
        prepend_span = _single_marker_span(
            prepend_probe, rendered, marker, leaf, "prepend"
        )
    if append_span is not None:
        return [append_span]
    if prepend_span is not None:
        return [prepend_span]
    # Escaped renderings (for example JSON string values) do not equal the raw
    # leaf value.  Combine the prepend start with the append end when both
    # boundary checks succeeded.
    if append_probe is not None and prepend_probe is not None:
        append_pos = append_probe.find(marker)
        prepend_pos = prepend_probe.find(marker)
        if (
            append_pos >= 0
            and prepend_pos >= 0
            and append_probe.find(marker, append_pos + len(marker)) < 0
            and prepend_probe.find(marker, prepend_pos + len(marker)) < 0
        ):
            append_prefix = append_probe[:append_pos]
            append_suffix = append_probe[append_pos + len(marker) :]
            prepend_prefix = prepend_probe[:prepend_pos]
            prepend_suffix = prepend_probe[prepend_pos + len(marker) :]
            if (
                rendered.startswith(append_prefix)
                and rendered.endswith(append_suffix)
                and rendered.startswith(prepend_prefix)
                and rendered.endswith(prepend_suffix)
            ):
                start = len(prepend_prefix)
                end = len(append_prefix)
                if end >= start:
                    return [(start, end)]
    return None


def render_chat_prompt_segments(
    render: Callable[[Sequence[Any], Sequence[Any] | None], str],
    messages: Sequence[Any],
    tools: Sequence[Any] | None,
    tokenizer: Any,
    *,
    rendered: str | None = None,
) -> str:
    """Render a chat prompt and isolate data spans that contain special tokens.

    ``render(messages, tools)`` must reproduce the model's ordinary template
    rendering.  Returns the original rendered string when the tokenizer cannot
    segment or when no data field contains an added/special token, preserving
    the exact existing path.  Otherwise returns a :class:`RenderedChatPrompt`
    carrying the authoritative segment-aware token ids.
    """

    if not tokenizer_supports_segmentation(tokenizer):
        if rendered is not None:
            return rendered
        base = render(messages, tools)
        return base if isinstance(base, str) else str(base)
    base = rendered if rendered is not None else render(messages, tools)
    if not isinstance(base, str):
        base = str(base)
    if getattr(base, "token_ids", None) is not None:
        return base
    rendered_text = str(base)
    message_dicts = [_message_mapping(message) for message in messages]
    tool_dicts = [dict(tool) if isinstance(tool, Mapping) else tool for tool in tools] if tools is not None else None
    leaves = _collect_data_leaves(message_dicts, tool_dicts)
    affected = [
        leaf
        for leaf in leaves
        if leaf.value and tokenizer.has_added_token(leaf.value)
    ]
    if not affected:
        return base
    spans: list[tuple[int, int]] = []
    for index, leaf in enumerate(affected):
        marker = f"ZZSEG{index}Z{id(leaf):x}Z"
        while marker in rendered_text:
            marker += "Z"
        found = _align_leaf(
            render, message_dicts, tool_dicts, leaf, marker, rendered_text
        )
        if found is None:
            _LOG.debug("chat segment alignment failed for %s", leaf.path)
            return base
        spans.extend(found)
    if not spans:
        return base
    merged: list[tuple[int, int]] = []
    for start, end in sorted(set(spans)):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    segments: list[ChatSegment] = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            segments.append(ChatSegment(rendered_text[cursor:start], True))
        segments.append(ChatSegment(rendered_text[start:end], False))
        cursor = end
    if cursor < len(rendered_text):
        segments.append(ChatSegment(rendered_text[cursor:], True))
    return RenderedChatPrompt(rendered_text, encode_chat_segments(tokenizer, segments))


__all__ = [
    "ChatSegment",
    "RenderedChatPrompt",
    "encode_chat_segments",
    "render_chat_prompt_segments",
    "tokenizer_supports_segmentation",
]
