"""Draft-model availability and tokenizer compatibility audit.

Torch-free checkpoint metadata inspection for speculative decoding.  The audit
answers two questions before any drafter integration work:

1. Does the target checkpoint carry an MTP/next-n head, or do published
   DFlash/EAGLE/DSpark/draft models exist for the target family?
2. If a separate draft checkpoint is available, does its tokenizer match the
   target field by field (vocab, added tokens, normalizer, pre-tokenizer,
   decoder) so both sides share token ids?

Hugging Face ``tokenizer.json`` files are compared on the five tokenizer
fields.  GGUF files expose tokenizer data through ``tokenizer.ggml.*``
metadata, so those checkpoints compare the available equivalent fields
(tokens, token types, merges, tokenizer model/pre-tokenizer and special token
ids).  Cross-format comparisons (for example a GGUF target against a remote HF
candidate) compare the canonical vocab mapping and merges list.  A checkpoint
without a tokenizer file (common for DFlash2/DSpine drafters, which reuse the
target tokenizer) is reported explicitly together with its config
``vocab_size`` rather than treated as a mismatch.

Results are compact: tokenizer field values are represented by SHA-256
digests and entry counts, never by copying the full vocabulary into the audit
record.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

AUDIT_SCHEMA = "hipengine.draft_compatibility_audit.v1"
HF_TOKENIZER_FIELDS = (
    "vocab",
    "added_tokens",
    "normalizer",
    "pre_tokenizer",
    "decoder",
)
GGUF_TOKENIZER_FIELDS = (
    "vocab",
    "token_type",
    "merges",
    "normalizer",
    "pre_tokenizer",
    "special_tokens",
)
MTP_TENSOR_MARKERS = ("nextn", "next_n", "mtp", "eagle")
DRAFT_TENSOR_MARKERS = ("dflash", "dspark", "dspine", "draft")
DRAFT_ID_MARKERS = (
    "dflash",
    "dflash2",
    "draft",
    "eagle",
    "mtp",
    "dspark",
    "dspine",
)
_SAFETENSORS_HEADER_LIMIT = 128 * 1024 * 1024
_REMOTE_REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _canonical_merges(merges: Any) -> list[Any] | None:
    if not isinstance(merges, list):
        return None
    normalized: list[Any] = []
    for item in merges:
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and all(isinstance(part, str) for part in item)
        ):
            normalized.append(f"{item[0]} {item[1]}")
        else:
            normalized.append(item)
    return normalized


def _snapshot_revision(path: Path) -> str | None:
    parts = path.parts
    for index, part in enumerate(parts[:-1]):
        if part == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", parts[index + 1]):
            return parts[index + 1]
    return None


def _is_gguf(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() == ".gguf"


def _gguf_files(path: Path) -> tuple[Path, ...]:
    if _is_gguf(path):
        return (path,)
    if not path.is_dir():
        return ()
    return tuple(
        sorted(
            candidate
            for candidate in path.glob("*.gguf")
            if not candidate.name.lower().startswith("mmproj")
        )
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        raw_length = handle.read(8)
        if len(raw_length) != 8:
            raise ValueError(f"truncated safetensors header: {path}")
        (length,) = struct.unpack("<Q", raw_length)
        if length > _SAFETENSORS_HEADER_LIMIT:
            raise ValueError(f"safetensors header too large ({length} bytes): {path}")
        raw = handle.read(length)
    if len(raw) != length:
        raise ValueError(f"truncated safetensors header: {path}")
    header = json.loads(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header: {path}")
    return header


def _safetensors_tensor_names(path: Path) -> list[str]:
    if path.is_dir():
        index_path = path / "model.safetensors.index.json"
        if index_path.is_file():
            index = _read_json(index_path)
            weight_map = index.get("weight_map") if isinstance(index, dict) else None
            if isinstance(weight_map, dict):
                return sorted(str(name) for name in weight_map)
        files = sorted(path.glob("*.safetensors"))
    elif path.is_file() and path.suffix == ".safetensors":
        files = [path]
    else:
        files = []
    names: list[str] = []
    for file_path in files:
        header = _read_safetensors_header(file_path)
        names.extend(str(name) for name in header if name != "__metadata__")
    return sorted(set(names))


def _matching_tensor_names(names: Sequence[str], markers: Sequence[str]) -> list[str]:
    matches = []
    for name in names:
        lowered = name.lower()
        if any(marker in lowered for marker in markers):
            matches.append(name)
    return sorted(matches)


def _tensor_record(names: Sequence[str], limit: int = 16) -> tuple[list[str], int]:
    return list(names[:limit]), len(names)


def _config_mtp_layers(config: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "num_nextn_predict_layers",
        "nextn_predict_layers",
        "mtp_num_hidden_layers",
        "num_mtp_layers",
        "mtp_layers",
    )
    result: dict[str, Any] = {}
    for key in keys:
        if key in config:
            result[key] = config[key]
    mtp = config.get("mtp")
    if isinstance(mtp, Mapping):
        result["mtp"] = dict(mtp)
    elif mtp is not None:
        result["mtp"] = mtp
    for key, value in config.items():
        lowered = key.lower()
        if ("mtp" in lowered or "nextn" in lowered) and key not in result:
            result[key] = value
    return result


def _metadata_mtp_keys(metadata: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in metadata.items():
        lowered = key.lower()
        if ("mtp" in lowered or "nextn" in lowered) and not lowered.endswith("tokens"):
            result[key] = value
    return result


def _mtp_value_enabled(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value > 0
    if isinstance(value, Mapping):
        return any(_mtp_value_enabled(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return bool(value)
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in {"none", "false", "0"}
    return bool(value)


def _load_gguf_metadata(path: Path) -> tuple[dict[str, Any], list[str], list[Path]]:
    from hipengine.loading.gguf import scan_gguf

    files = _gguf_files(path)
    if not files:
        raise FileNotFoundError(f"no GGUF files found under {path}")
    metadata: dict[str, Any] = {}
    tensor_names: list[str] = []
    for file_path in files:
        info = scan_gguf(file_path)
        if not metadata:
            metadata = dict(info.metadata)
        tensor_names.extend(tensor.name for tensor in info.tensors)
    return metadata, sorted(set(tensor_names)), list(files)


def _internal_tokenizer_snapshot(
    *,
    format_name: str,
    source_path: str,
    source_filename: str,
    fields: Mapping[str, Any],
    canonical: Mapping[str, Any],
    vocab_entries: int | None,
    padded_vocab_size: int | None,
    tokenizer_sha256: str,
    revision: str | None,
    model_vocab_entries: int | None = None,
    added_token_entries: int | None = None,
) -> dict[str, Any]:
    return {
        "format": format_name,
        "source_path": source_path,
        "source_filename": source_filename,
        "fields": dict(fields),
        "canonical": dict(canonical),
        "vocab_entries": vocab_entries,
        "padded_vocab_size": padded_vocab_size,
        "tokenizer_sha256": tokenizer_sha256,
        "revision": revision,
        "model_vocab_entries": model_vocab_entries,
        "added_token_entries": added_token_entries,
    }


def _public_tokenizer_snapshot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    fields = snapshot.get("fields")
    canonical = snapshot.get("canonical")
    field_hashes: dict[str, str] = {}
    special_hashes: dict[str, str] = {}
    if isinstance(fields, Mapping):
        for name, value in fields.items():
            field_hashes[str(name)] = _canonical_json_sha256(value)
            if name == "special_tokens" and isinstance(value, Mapping):
                special_hashes = {
                    str(key): _canonical_json_sha256(item)
                    for key, item in value.items()
                }
    canonical_hashes: dict[str, str] = {}
    if isinstance(canonical, Mapping):
        for name, value in canonical.items():
            if value is not None:
                canonical_hashes[str(name)] = _canonical_json_sha256(value)
    public: dict[str, Any] = {
        "format": snapshot["format"],
        "source_path": snapshot["source_path"],
        "source_filename": snapshot["source_filename"],
        "field_names": sorted(field_hashes),
        "fields_sha256": field_hashes,
        "canonical_fields_sha256": canonical_hashes,
        "vocab_entries": snapshot.get("vocab_entries"),
        "model_vocab_entries": snapshot.get("model_vocab_entries"),
        "added_token_entries": snapshot.get("added_token_entries"),
        "padded_vocab_size": snapshot.get("padded_vocab_size"),
        "tokenizer_sha256": snapshot.get("tokenizer_sha256"),
        "revision": snapshot.get("revision"),
    }
    if special_hashes:
        public["special_token_hashes"] = special_hashes
    return public


def _gguf_tokenizer_snapshot(
    metadata: Mapping[str, Any], source_path: Path
) -> dict[str, Any] | None:
    tokens = metadata.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        return None
    special_tokens: dict[str, Any] = {}
    for key in sorted(metadata):
        if not key.startswith("tokenizer.ggml."):
            continue
        if key.endswith("_token_id") or key in {
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
            "tokenizer.ggml.add_sep_token",
            "tokenizer.ggml.clean_spaces",
        }:
            special_tokens[key] = metadata[key]
    merges = metadata.get("tokenizer.ggml.merges")
    fields = {
        "vocab": tokens,
        "token_type": metadata.get("tokenizer.ggml.token_type"),
        "merges": merges,
        "normalizer": metadata.get("tokenizer.ggml.model"),
        "pre_tokenizer": metadata.get("tokenizer.ggml.pre"),
        "special_tokens": special_tokens,
    }
    canonical = {
        "vocab_map": {str(token): index for index, token in enumerate(tokens)},
        "merges": _canonical_merges(merges),
    }
    return _internal_tokenizer_snapshot(
        format_name="gguf",
        source_path=str(source_path),
        source_filename="tokenizer.ggml.*",
        fields=fields,
        canonical=canonical,
        vocab_entries=len(tokens),
        padded_vocab_size=None,
        tokenizer_sha256=_canonical_json_sha256(fields),
        revision=_snapshot_revision(source_path),
        model_vocab_entries=len(tokens),
    )


def _hf_tokenizer_snapshot_from_bytes(
    raw: bytes,
    *,
    source_path: str,
    config: Mapping[str, Any] | None,
    revision: str | None,
) -> dict[str, Any]:
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"invalid tokenizer.json: {source_path}")
    model = data.get("model")
    vocab = model.get("vocab") if isinstance(model, Mapping) else None
    merges = model.get("merges") if isinstance(model, Mapping) else None
    fields = {
        "vocab": vocab,
        "added_tokens": data.get("added_tokens"),
        "normalizer": data.get("normalizer"),
        "pre_tokenizer": data.get("pre_tokenizer"),
        "decoder": data.get("decoder"),
    }
    model_vocab_entries = len(vocab) if isinstance(vocab, Mapping) else None
    padded = None
    if isinstance(config, Mapping):
        candidate = config.get("vocab_size")
        if isinstance(candidate, int):
            padded = candidate
    full_vocab = dict(vocab) if isinstance(vocab, Mapping) else None
    added_tokens = data.get("added_tokens")
    added_token_entries = len(added_tokens) if isinstance(added_tokens, list) else None
    if isinstance(added_tokens, list) and full_vocab is not None:
        for item in added_tokens:
            if (
                isinstance(item, Mapping)
                and isinstance(item.get("content"), str)
                and isinstance(item.get("id"), int)
            ):
                full_vocab[item["content"]] = item["id"]
    vocab_entries = len(full_vocab) if full_vocab is not None else None
    canonical = {
        "vocab_map": full_vocab,
        "merges": _canonical_merges(merges),
    }
    return _internal_tokenizer_snapshot(
        format_name="hf_tokenizer_json",
        source_path=source_path,
        source_filename="tokenizer.json",
        fields=fields,
        canonical=canonical,
        vocab_entries=vocab_entries,
        padded_vocab_size=padded,
        tokenizer_sha256=_sha256_bytes(raw),
        revision=revision,
        model_vocab_entries=model_vocab_entries,
        added_token_entries=added_token_entries,
    )


def _hf_tokenizer_snapshot(
    path: Path, config: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    if path.is_dir():
        tokenizer_path = path / "tokenizer.json"
    elif path.is_file() and path.name == "tokenizer.json":
        tokenizer_path = path
    elif path.suffix == ".json":
        tokenizer_path = path
    else:
        tokenizer_path = path / "tokenizer.json"
    if not tokenizer_path.is_file():
        return None
    raw = tokenizer_path.read_bytes()
    return _hf_tokenizer_snapshot_from_bytes(
        raw,
        source_path=str(tokenizer_path),
        config=config,
        revision=_snapshot_revision(path),
    )


def _default_opener(request: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _fetch_optional(
    url: str,
    *,
    timeout: float,
    opener: Callable[[urllib.request.Request, float], bytes] | None,
) -> bytes | None:
    fetch = opener or _default_opener
    try:
        return fetch(urllib.request.Request(url), timeout)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def _fetch_required(
    url: str,
    *,
    timeout: float,
    opener: Callable[[urllib.request.Request, float], bytes] | None,
) -> bytes:
    fetch = opener or _default_opener
    return fetch(urllib.request.Request(url), timeout)


def _remote_hf_audit(
    repo_id: str,
    *,
    revision: str | None,
    timeout: float,
    opener: Callable[[urllib.request.Request, float], bytes] | None,
) -> dict[str, Any]:
    api_url = f"https://huggingface.co/api/models/{repo_id}"
    api_payload = _fetch_optional(api_url, timeout=timeout, opener=opener)
    pinned = revision
    if isinstance(api_payload, bytes):
        try:
            api = json.loads(api_payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            api = {}
        if isinstance(api, Mapping) and isinstance(api.get("sha"), str) and not revision:
            pinned = api["sha"]
    if not pinned:
        pinned = "main"
    base = f"https://huggingface.co/{repo_id}/resolve/{pinned}"
    config_raw = _fetch_optional(f"{base}/config.json", timeout=timeout, opener=opener)
    config_data: Mapping[str, Any] = {}
    if isinstance(config_raw, bytes):
        loaded = json.loads(config_raw.decode("utf-8"))
        if isinstance(loaded, Mapping):
            config_data = loaded
    index_raw = _fetch_optional(
        f"{base}/model.safetensors.index.json", timeout=timeout, opener=opener
    )
    tensor_names: list[str] = []
    if isinstance(index_raw, bytes):
        index = json.loads(index_raw.decode("utf-8"))
        weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
        if isinstance(weight_map, Mapping):
            tensor_names = sorted(str(name) for name in weight_map)
    tokenizer_raw = _fetch_optional(
        f"{base}/tokenizer.json", timeout=timeout, opener=opener
    )
    tokenizer = None
    if isinstance(tokenizer_raw, bytes):
        tokenizer = _public_tokenizer_snapshot(
            _hf_tokenizer_snapshot_from_bytes(
                tokenizer_raw,
                source_path=f"hf://{repo_id}@{pinned}/tokenizer.json",
                config=config_data,
                revision=pinned,
            )
        )
    mtp_tensors = _matching_tensor_names(tensor_names, MTP_TENSOR_MARKERS)
    draft_tensors = _matching_tensor_names(tensor_names, DRAFT_TENSOR_MARKERS)
    mtp_config = _config_mtp_layers(config_data)
    return {
        "path": f"hf://{repo_id}",
        "format": "hf_remote",
        "revision": pinned,
        "config": {
            "format": "hf_remote",
            "architecture": config_data.get("architectures"),
            "model_type": config_data.get("model_type"),
            "vocab_size": config_data.get("vocab_size"),
            "mtp_config": mtp_config,
        },
        "tokenizer": tokenizer,
        "checkpoint_mtp": {
            "format": "hf_remote",
            "files": [f"hf://{repo_id}@{pinned}"],
            "tensor_names_scanned": len(tensor_names),
            "mtp_tensors": _tensor_record(mtp_tensors)[0],
            "mtp_tensor_count": _tensor_record(mtp_tensors)[1],
            "draft_tensors": _tensor_record(draft_tensors)[0],
            "draft_tensor_count": _tensor_record(draft_tensors)[1],
            "mtp_metadata": mtp_config,
            "has_mtp": bool(
                mtp_tensors
                or any(_mtp_value_enabled(value) for value in mtp_config.values())
            ),
        },
    }


def audit_target_checkpoint(
    path: str | Path,
    *,
    revision: str | None = None,
    timeout: float = 15.0,
    opener: Callable[[urllib.request.Request, float], bytes] | None = None,
) -> dict[str, Any]:
    """Inspect a local checkpoint or HF repo id for MTP and tokenizer data."""

    raw_path = str(path)
    resolved = Path(path).expanduser()
    if not resolved.exists():
        if _REMOTE_REPO_PATTERN.fullmatch(raw_path):
            return _remote_hf_audit(
                raw_path, revision=revision, timeout=timeout, opener=opener
            )
        raise FileNotFoundError(f"checkpoint path does not exist: {resolved}")
    resolved = resolved.resolve()
    gguf_files = _gguf_files(resolved)
    if gguf_files:
        metadata, tensor_names, files = _load_gguf_metadata(resolved)
        mtp_tensors = _matching_tensor_names(tensor_names, MTP_TENSOR_MARKERS)
        draft_tensors = _matching_tensor_names(tensor_names, DRAFT_TENSOR_MARKERS)
        mtp_metadata = _metadata_mtp_keys(metadata)
        tokenizer_internal = _gguf_tokenizer_snapshot(metadata, resolved)
        tokenizer = (
            _public_tokenizer_snapshot(tokenizer_internal)
            if tokenizer_internal is not None
            else None
        )
        config = {
            "format": "gguf",
            "architecture": metadata.get("general.architecture"),
            "file_count": len(files),
            "mtp_metadata": mtp_metadata,
            "vocab_entries": tokenizer["vocab_entries"] if tokenizer else None,
        }
        checkpoint_mtp = {
            "format": "gguf",
            "files": [str(file_path) for file_path in files],
            "tensor_names_scanned": len(tensor_names),
            "mtp_tensors": _tensor_record(mtp_tensors)[0],
            "mtp_tensor_count": _tensor_record(mtp_tensors)[1],
            "draft_tensors": _tensor_record(draft_tensors)[0],
            "draft_tensor_count": _tensor_record(draft_tensors)[1],
            "mtp_metadata": mtp_metadata,
            "has_mtp": bool(
                mtp_tensors
                or any(_mtp_value_enabled(value) for value in mtp_metadata.values())
            ),
        }
        source_format = "gguf"
        resolved_for_revision = resolved
    else:
        if resolved.is_file() and resolved.suffix == ".json":
            directory = resolved.parent
        elif resolved.is_dir():
            directory = resolved
        else:
            raise ValueError(
                "unsupported checkpoint path (expected GGUF, safetensors or HF directory): "
                f"{resolved}"
            )
        config_path = directory / "config.json"
        config_data: Mapping[str, Any] = {}
        if config_path.is_file():
            loaded = _read_json(config_path)
            if isinstance(loaded, Mapping):
                config_data = loaded
        tensor_names = _safetensors_tensor_names(directory)
        mtp_tensors = _matching_tensor_names(tensor_names, MTP_TENSOR_MARKERS)
        draft_tensors = _matching_tensor_names(tensor_names, DRAFT_TENSOR_MARKERS)
        mtp_config = _config_mtp_layers(config_data)
        tokenizer_internal = _hf_tokenizer_snapshot(directory, config_data)
        tokenizer = (
            _public_tokenizer_snapshot(tokenizer_internal)
            if tokenizer_internal is not None
            else None
        )
        config = {
            "format": "hf_directory",
            "architecture": config_data.get("architectures"),
            "model_type": config_data.get("model_type"),
            "vocab_size": config_data.get("vocab_size"),
            "mtp_config": mtp_config,
        }
        checkpoint_mtp = {
            "format": "hf_directory",
            "files": [str(directory)],
            "tensor_names_scanned": len(tensor_names),
            "mtp_tensors": _tensor_record(mtp_tensors)[0],
            "mtp_tensor_count": _tensor_record(mtp_tensors)[1],
            "draft_tensors": _tensor_record(draft_tensors)[0],
            "draft_tensor_count": _tensor_record(draft_tensors)[1],
            "mtp_metadata": mtp_config,
            "has_mtp": bool(
                mtp_tensors
                or any(_mtp_value_enabled(value) for value in mtp_config.values())
            ),
        }
        source_format = "hf_directory"
        resolved_for_revision = directory
    return {
        "path": str(resolved),
        "format": source_format,
        "revision": _snapshot_revision(resolved_for_revision),
        "config": config,
        "tokenizer": tokenizer,
        "checkpoint_mtp": checkpoint_mtp,
    }


def compare_tokenizer_snapshots(
    target: Mapping[str, Any] | None,
    draft: Mapping[str, Any] | None,
    *,
    target_config_vocab_size: int | None = None,
    draft_config_vocab_size: int | None = None,
) -> dict[str, Any]:
    """Compare two compact tokenizer snapshots field by field."""

    target_entries = target.get("vocab_entries") if target else None
    draft_entries = draft.get("vocab_entries") if draft else None
    result: dict[str, Any] = {
        "comparable": False,
        "cross_format": False,
        "all_equal": None,
        "fields": {},
        "field_details": {},
        "field_names": [],
        "mismatches": [],
        "notes": [],
        "vocab_entries": {"target": target_entries, "draft": draft_entries},
        "padded_vocab_size": {
            "target": target_config_vocab_size,
            "draft": draft_config_vocab_size,
        },
        "padded_vocab_size_equal": (
            None
            if target_config_vocab_size is None or draft_config_vocab_size is None
            else target_config_vocab_size == draft_config_vocab_size
        ),
        "draft_tokenizer_absent": draft is None,
        "target_tokenizer_absent": target is None,
    }
    if target is None:
        result["mismatches"].append("target tokenizer absent")
        return result
    if draft is None:
        result["notes"].append("draft tokenizer absent (reuses target tokenizer)")
        if (
            draft_config_vocab_size is not None
            and target_entries is not None
            and draft_config_vocab_size != target_entries
            and draft_config_vocab_size != target.get("padded_vocab_size")
        ):
            result["mismatches"].append(
                "draft config vocab_size does not match target tokenizer entries"
            )
        return result
    same_format = target.get("format") == draft.get("format")
    if same_format:
        target_hashes = target.get("fields_sha256")
        draft_hashes = draft.get("fields_sha256")
        if not isinstance(target_hashes, Mapping) or not isinstance(draft_hashes, Mapping):
            result["mismatches"].append("tokenizer fields missing")
            return result
        common = sorted(set(target_hashes) & set(draft_hashes))
        if not common:
            result["mismatches"].append("tokenizer fields missing")
            return result
        result["comparable"] = True
        result["field_names"] = common
        fields: dict[str, bool] = {}
        mismatches: list[str] = []
        field_details: dict[str, Any] = {}
        for name in common:
            if name == "special_tokens":
                target_special = target.get("special_token_hashes")
                draft_special = draft.get("special_token_hashes")
                if isinstance(target_special, Mapping) and isinstance(draft_special, Mapping):
                    target_keys = set(target_special)
                    draft_keys = set(draft_special)
                    common_keys = sorted(target_keys & draft_keys)
                    common_mismatches = [
                        key
                        for key in common_keys
                        if target_special[key] != draft_special[key]
                    ]
                    equal = not common_mismatches
                    if target_keys != draft_keys or common_mismatches:
                        field_details[name] = {
                            "common_mismatches": common_mismatches,
                            "target_only": sorted(target_keys - draft_keys),
                            "draft_only": sorted(draft_keys - target_keys),
                        }
                else:
                    equal = target_hashes[name] == draft_hashes[name]
            else:
                equal = target_hashes[name] == draft_hashes[name]
            fields[name] = equal
            if not equal:
                mismatches.append(name)
        result["fields"] = fields
        result["field_details"] = field_details
        result["all_equal"] = all(fields.values())
        result["mismatches"] = mismatches
        return result
    target_canonical = target.get("canonical_fields_sha256")
    draft_canonical = draft.get("canonical_fields_sha256")
    if isinstance(target_canonical, Mapping) and isinstance(draft_canonical, Mapping):
        common = sorted(set(target_canonical) & set(draft_canonical))
        if common:
            fields = {
                name: target_canonical[name] == draft_canonical[name]
                for name in common
            }
            result["comparable"] = True
            result["cross_format"] = True
            result["field_names"] = common
            result["fields"] = fields
            result["all_equal"] = all(fields.values())
            result["mismatches"] = [name for name, equal in fields.items() if not equal]
            result["notes"].append(
                "cross-format comparison uses canonical vocab_map and merges only"
            )
            return result
    result["mismatches"].append(
        f"tokenizer formats differ: {target.get('format')} vs {draft.get('format')}"
    )
    return result


def audit_draft_compatibility(
    target: str | Path,
    draft: str | Path,
    *,
    hub_search: Mapping[str, Any] | None = None,
    timeout: float = 15.0,
    opener: Callable[[urllib.request.Request, float], bytes] | None = None,
) -> dict[str, Any]:
    """Audit a target/draft checkpoint pair and return a compact record."""

    target_audit = audit_target_checkpoint(target, timeout=timeout, opener=opener)
    draft_audit = audit_target_checkpoint(draft, timeout=timeout, opener=opener)
    target_tokenizer = target_audit.get("tokenizer")
    draft_tokenizer = draft_audit.get("tokenizer")
    target_config = target_audit.get("config", {})
    draft_config = draft_audit.get("config", {})
    target_vocab_size = target_config.get("vocab_size")
    draft_vocab_size = draft_config.get("vocab_size")
    tokenizer = compare_tokenizer_snapshots(
        target_tokenizer,
        draft_tokenizer,
        target_config_vocab_size=(
            target_vocab_size if isinstance(target_vocab_size, int) else None
        ),
        draft_config_vocab_size=(
            draft_vocab_size if isinstance(draft_vocab_size, int) else None
        ),
    )
    if draft_tokenizer is not None:
        revision = draft_tokenizer.get("revision")
        fingerprint = draft_tokenizer.get("tokenizer_sha256")
    else:
        revision = draft_audit.get("revision")
        fingerprint = None
    return {
        "schema": AUDIT_SCHEMA,
        "target": target_audit,
        "draft": draft_audit,
        "tokenizer": tokenizer,
        "draft_revision": revision,
        "draft_tokenizer_sha256": fingerprint,
        "hub_search": dict(hub_search) if hub_search is not None else None,
    }


def search_hub_models(
    query: str,
    *,
    limit: int = 100,
    timeout: float = 15.0,
    opener: Callable[[urllib.request.Request, float], bytes] | None = None,
) -> list[dict[str, Any]]:
    """Query the Hugging Face models API and return compact model records."""

    if not query.strip():
        raise ValueError("query must be non-empty")
    if limit <= 0:
        raise ValueError("limit must be positive")
    url = (
        "https://huggingface.co/api/models?"
        + urllib.parse.urlencode({"search": query, "limit": int(limit), "full": "false"})
    )
    payload = json.loads(
        _fetch_required(url, timeout=timeout, opener=opener).decode("utf-8")
    )
    if not isinstance(payload, list):
        raise ValueError("Hugging Face models API returned a non-list payload")
    records: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, Mapping):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        records.append(
            {
                "id": model_id,
                "downloads": item.get("downloads"),
                "likes": item.get("likes"),
                "pipeline_tag": item.get("pipeline_tag"),
                "tags": list(item.get("tags") or []),
            }
        )
    return records


def find_draft_candidates(
    family: str,
    *,
    limit: int = 100,
    timeout: float = 15.0,
    opener: Callable[[urllib.request.Request, float], bytes] | None = None,
) -> dict[str, Any]:
    """Search the hub for draft/MTP checkpoints for a target family."""

    if not family.strip():
        raise ValueError("family must be non-empty")
    queries = [family.strip(), f"{family.strip()} DFlash"]
    seen: dict[str, dict[str, Any]] = {}
    query_counts: dict[str, int] = {}
    for query in queries:
        records = search_hub_models(
            query, limit=limit, timeout=timeout, opener=opener
        )
        query_counts[query] = len(records)
        for record in records:
            model_id = record["id"]
            lowered = model_id.lower()
            family_key = family.strip().lower()
            family_tokens = [token for token in re.split(r"[-_/]", family_key) if token]
            family_match = family_key in lowered or (
                bool(family_tokens) and family_tokens[0] in lowered
            )
            marker_match = any(marker in lowered for marker in DRAFT_ID_MARKERS)
            if family_match and marker_match:
                seen[model_id] = record
    return {
        "family": family,
        "queries": query_counts,
        "matches": [seen[key] for key in sorted(seen)],
    }


__all__ = [
    "AUDIT_SCHEMA",
    "DRAFT_ID_MARKERS",
    "DRAFT_TENSOR_MARKERS",
    "GGUF_TOKENIZER_FIELDS",
    "HF_TOKENIZER_FIELDS",
    "MTP_TENSOR_MARKERS",
    "audit_draft_compatibility",
    "audit_target_checkpoint",
    "compare_tokenizer_snapshots",
    "find_draft_candidates",
    "search_hub_models",
]
