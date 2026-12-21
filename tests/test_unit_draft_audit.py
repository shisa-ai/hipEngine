import json
import struct
import types
from pathlib import Path

import pytest

from hipengine.speculative import draft_audit as audit


def _write_tokenizer(directory: Path, *, vocab: dict[str, int], added=None, normalizer=None,
                     pre_tokenizer=None, decoder=None, config_vocab_size=None):
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": added if added is not None else [],
        "normalizer": normalizer,
        "pre_tokenizer": pre_tokenizer,
        "decoder": decoder,
    }
    (directory / "tokenizer.json").write_text(json.dumps(payload), encoding="utf-8")
    if config_vocab_size is not None:
        (directory / "config.json").write_text(
            json.dumps({"vocab_size": config_vocab_size}), encoding="utf-8"
        )


def _write_safetensors_header(directory: Path, names: list[str]):
    header = {name: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for name in names}
    raw = json.dumps(header).encode("utf-8")
    (directory / "model.safetensors").write_bytes(
        struct.pack("<Q", len(raw)) + raw + b"\x00\x00"
    )


def test_hf_tokenizer_equal_and_mismatch(tmp_path):
    target = tmp_path / "target"
    draft = tmp_path / "draft"
    vocab = {"a": 0, "b": 1, "c": 2}
    _write_tokenizer(target, vocab=vocab, added=[{"id": 3, "content": "<x>"}],
                     normalizer={"type": "NFKC"}, pre_tokenizer={"type": "ByteLevel"},
                     decoder={"type": "ByteLevel"}, config_vocab_size=8)
    _write_tokenizer(draft, vocab=vocab, added=[{"id": 3, "content": "<x>"}],
                     normalizer={"type": "NFKC"}, pre_tokenizer={"type": "ByteLevel"},
                     decoder={"type": "ByteLevel"}, config_vocab_size=8)
    result = audit.audit_draft_compatibility(target, draft)
    tokenizer = result["tokenizer"]
    assert tokenizer["comparable"] is True
    assert tokenizer["all_equal"] is True
    assert tokenizer["fields"] == {
        "added_tokens": True,
        "decoder": True,
        "normalizer": True,
        "pre_tokenizer": True,
        "vocab": True,
    }
    assert tokenizer["vocab_entries"] == {"target": 4, "draft": 4}
    assert tokenizer["padded_vocab_size"] == {"target": 8, "draft": 8}
    assert tokenizer["padded_vocab_size_equal"] is True
    assert result["draft_revision"] is None
    assert len(result["draft_tokenizer_sha256"]) == 64

    # One field mismatch is enough to reject id sharing.
    (draft / "tokenizer.json").write_text(
        json.dumps({
            "model": {"type": "BPE", "vocab": vocab, "merges": []},
            "added_tokens": [{"id": 3, "content": "<y>"}],
            "normalizer": {"type": "NFKC"},
            "pre_tokenizer": {"type": "ByteLevel"},
            "decoder": {"type": "ByteLevel"},
        }),
        encoding="utf-8",
    )
    mismatch = audit.audit_draft_compatibility(target, draft)["tokenizer"]
    assert mismatch["all_equal"] is False
    assert mismatch["mismatches"] == ["added_tokens"]


def test_padded_vocab_size_is_not_tokenizer_entry_count(tmp_path):
    target = tmp_path / "target"
    draft = tmp_path / "draft"
    vocab = {"a": 0, "b": 1}
    _write_tokenizer(target, vocab=vocab, config_vocab_size=16)
    _write_tokenizer(draft, vocab=vocab, config_vocab_size=16)
    result = audit.audit_draft_compatibility(target, draft)["tokenizer"]
    assert result["vocab_entries"] == {"target": 2, "draft": 2}
    assert result["padded_vocab_size"] == {"target": 16, "draft": 16}
    assert result["all_equal"] is True


def test_draft_without_tokenizer_uses_target_and_checks_config_vocab(tmp_path):
    target = tmp_path / "target"
    vocab = {"a": 0, "b": 1, "c": 2}
    _write_tokenizer(target, vocab=vocab, config_vocab_size=8)
    draft = tmp_path / "snapshots" / ("a" * 40)
    draft.mkdir(parents=True)
    (draft / "config.json").write_text(json.dumps({"vocab_size": 8}), encoding="utf-8")
    result = audit.audit_draft_compatibility(target, draft)
    tokenizer = result["tokenizer"]
    assert tokenizer["comparable"] is False
    assert tokenizer["all_equal"] is None
    assert tokenizer["draft_tokenizer_absent"] is True
    assert tokenizer["mismatches"] == []
    assert tokenizer["notes"] == ["draft tokenizer absent (reuses target tokenizer)"]
    assert result["draft_revision"] == "a" * 40
    assert result["draft_tokenizer_sha256"] is None

    (draft / "config.json").write_text(json.dumps({"vocab_size": 99}), encoding="utf-8")
    mismatch = audit.audit_draft_compatibility(target, draft)["tokenizer"]
    assert "draft config vocab_size does not match target tokenizer entries" in mismatch["mismatches"]


def test_safetensors_and_config_mtp_detection(tmp_path):
    directory = tmp_path / "hf"
    _write_tokenizer(directory, vocab={"a": 0}, config_vocab_size=1)
    (directory / "config.json").write_text(
        json.dumps({"vocab_size": 1, "num_nextn_predict_layers": 1}), encoding="utf-8"
    )
    _write_safetensors_header(
        directory,
        ["model.embed_tokens.weight", "model.layers.0.nextn.eh_proj.weight"],
    )
    result = audit.audit_target_checkpoint(directory)
    mtp = result["checkpoint_mtp"]
    assert mtp["format"] == "hf_directory"
    assert mtp["has_mtp"] is True
    assert mtp["mtp_tensors"] == ["model.layers.0.nextn.eh_proj.weight"]
    assert mtp["mtp_metadata"] == {"num_nextn_predict_layers": 1}
    assert result["tokenizer"]["vocab_entries"] == 1

    (directory / "config.json").write_text(
        json.dumps({"vocab_size": 1, "num_nextn_predict_layers": 0}), encoding="utf-8"
    )
    (directory / "model.safetensors").unlink()
    _write_safetensors_header(directory, ["model.embed_tokens.weight"])
    result = audit.audit_target_checkpoint(directory)
    assert result["checkpoint_mtp"]["has_mtp"] is False


def test_gguf_mtp_detection_and_tokenizer_snapshot(tmp_path, monkeypatch):
    from hipengine.loading import gguf

    gguf_path = tmp_path / "target.gguf"
    gguf_path.write_bytes(b"placeholder")
    info = types.SimpleNamespace(
        metadata={
            "general.architecture": "qwen35moe",
            "qwen35moe.nextn_predict_layers": 1,
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "qwen2",
            "tokenizer.ggml.tokens": ["a", "b", "c"],
            "tokenizer.ggml.token_type": [1, 1, 1],
            "tokenizer.ggml.merges": ["a b"],
            "tokenizer.ggml.eos_token_id": 2,
            "tokenizer.ggml.add_bos_token": False,
        },
        tensors=[
            types.SimpleNamespace(name="blk.0.attn.weight"),
            types.SimpleNamespace(name="blk.40.nextn.eh_proj.weight"),
        ],
    )
    monkeypatch.setattr(gguf, "scan_gguf", lambda path: info)
    result = audit.audit_target_checkpoint(gguf_path)
    mtp = result["checkpoint_mtp"]
    assert mtp["has_mtp"] is True
    assert mtp["mtp_tensors"] == ["blk.40.nextn.eh_proj.weight"]
    assert mtp["mtp_metadata"] == {"qwen35moe.nextn_predict_layers": 1}
    tokenizer = result["tokenizer"]
    assert tokenizer["format"] == "gguf"
    assert tokenizer["vocab_entries"] == 3
    assert tokenizer["field_names"] == sorted(audit.GGUF_TOKENIZER_FIELDS)
    assert set(tokenizer["special_token_hashes"]) == {
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.eos_token_id",
    }
    assert "fields" not in tokenizer
    assert "vocab" not in tokenizer
    internal = audit._gguf_tokenizer_snapshot(info.metadata, gguf_path)
    assert internal["fields"]["vocab"] == ["a", "b", "c"]
    assert internal["fields"]["normalizer"] == "gpt2"
    assert internal["fields"]["pre_tokenizer"] == "qwen2"
    assert internal["fields"]["special_tokens"] == {
        "tokenizer.ggml.add_bos_token": False,
        "tokenizer.ggml.eos_token_id": 2,
    }
    public_same = audit._public_tokenizer_snapshot(internal)
    same = audit.compare_tokenizer_snapshots(public_same, public_same)
    assert same["all_equal"] is True

    info.metadata["qwen35moe.nextn_predict_layers"] = 0
    info.tensors = [types.SimpleNamespace(name="blk.0.attn.weight")]
    assert audit.audit_target_checkpoint(gguf_path)["checkpoint_mtp"]["has_mtp"] is False


def _public_snapshot(format_name, fields, *, entries=1, padded=None):
    internal = audit._internal_tokenizer_snapshot(
        format_name=format_name,
        source_path="test",
        source_filename="test",
        fields=fields,
        canonical={},
        vocab_entries=entries,
        padded_vocab_size=padded,
        tokenizer_sha256="x",
        revision=None,
    )
    return audit._public_tokenizer_snapshot(internal)


def test_compare_tokenizer_snapshots_format_and_missing_fields():
    target = _public_snapshot(
        "gguf",
        {"vocab": ["a"], "merges": ["a b"], "special_tokens": {}},
    )
    draft = _public_snapshot(
        "gguf",
        {"vocab": ["a"], "merges": ["a c"], "special_tokens": {}},
    )
    result = audit.compare_tokenizer_snapshots(target, draft)
    assert result["comparable"] is True
    assert result["all_equal"] is False
    assert result["mismatches"] == ["merges"]

    other_format = audit.compare_tokenizer_snapshots(
        target, {**draft, "format": "hf_tokenizer_json"}
    )
    assert other_format["comparable"] is False
    assert "tokenizer formats differ" in other_format["mismatches"][0]

    absent = audit.compare_tokenizer_snapshots(None, draft)
    assert absent["comparable"] is False
    assert absent["mismatches"] == ["target tokenizer absent"]

    same = _public_snapshot(
        "gguf",
        {"vocab": ["a"], "merges": ["a b"], "special_tokens": {"eos": 2}},
    )
    extra = audit.compare_tokenizer_snapshots(
        same,
        _public_snapshot(
            "gguf",
            {
                "vocab": ["a"],
                "merges": ["a b"],
                "special_tokens": {"eos": 2, "mask": 9},
            },
        ),
    )
    assert extra["all_equal"] is True
    assert extra["field_details"] == {
        "special_tokens": {
            "common_mismatches": [],
            "target_only": [],
            "draft_only": ["mask"],
        }
    }


def test_find_draft_candidates_filters_and_deduplicates():
    calls = []

    def fake_opener(request, timeout):
        calls.append((request.full_url, timeout))
        if "DFlash" in request.full_url or "DFlash" in request.full_url.replace("%20", " "):
            payload = [
                {"id": "z-lab/Qwen3.8-27B-DFlash2", "downloads": 10},
                {"id": "z-lab/Qwen3.8-27B-DFlash2", "downloads": 10},
            ]
        else:
            payload = [
                {"id": "z-lab/Qwen3.8-27B-DFlash2", "downloads": 10},
                {"id": "Qwen/Qwen3.8-27B", "downloads": 999},
                {"id": "other/Qwen3.8-27B-base", "downloads": 5},
            ]
        return json.dumps(payload).encode("utf-8")

    result = audit.find_draft_candidates("Qwen3.8-27B", timeout=3.0, opener=fake_opener)
    assert len(calls) == 2
    assert all(timeout == 3.0 for _, timeout in calls)
    assert result["family"] == "Qwen3.8-27B"
    assert list(result["queries"].values()) == [3, 2]
    assert [item["id"] for item in result["matches"]] == ["z-lab/Qwen3.8-27B-DFlash2"]


def test_search_hub_models_validation_and_bad_payload():
    with pytest.raises(ValueError):
        audit.search_hub_models("")
    with pytest.raises(ValueError):
        audit.search_hub_models("x", limit=0)

    def bad_opener(request, timeout):
        return b"{}"

    with pytest.raises(ValueError):
        audit.search_hub_models("x", opener=bad_opener)


def test_remote_hf_repo_audit_and_cross_format_compare(tmp_path, monkeypatch):
    from hipengine.loading import gguf
    import urllib.error

    gguf_path = tmp_path / "target.gguf"
    gguf_path.write_bytes(b"placeholder")
    info = types.SimpleNamespace(
        metadata={
            "general.architecture": "hy_v4_flash",
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "qwen2",
            "tokenizer.ggml.tokens": ["a", "b", "c"],
            "tokenizer.ggml.token_type": [1, 1, 1],
            "tokenizer.ggml.merges": ["a b"],
        },
        tensors=[types.SimpleNamespace(name="blk.0.attn.weight")],
    )
    monkeypatch.setattr(gguf, "scan_gguf", lambda path: info)
    revision = "b" * 40
    tokenizer_payload = {
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": [["a", "b"]]},
        "added_tokens": [{"id": 2, "content": "c", "special": True}],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel"},
        "decoder": {"type": "ByteLevel"},
    }
    calls = []

    def fake_opener(request, timeout):
        url = request.full_url
        calls.append(url)
        if url.endswith("/api/models/org/draft"):
            return json.dumps({"sha": revision}).encode("utf-8")
        if url.endswith(f"/resolve/{revision}/config.json"):
            return json.dumps({"vocab_size": 3, "architectures": ["Draft"]}).encode("utf-8")
        if url.endswith(f"/resolve/{revision}/model.safetensors.index.json"):
            return json.dumps({"weight_map": {"model.nextn.eh_proj.weight": {}}}).encode(
                "utf-8"
            )
        if url.endswith(f"/resolve/{revision}/tokenizer.json"):
            return json.dumps(tokenizer_payload).encode("utf-8")
        raise urllib.error.HTTPError(url, 404, "not found", {}, None)

    remote = audit.audit_target_checkpoint("org/draft", opener=fake_opener, timeout=2.0)
    assert remote["format"] == "hf_remote"
    assert remote["revision"] == revision
    assert remote["checkpoint_mtp"]["has_mtp"] is True
    assert remote["checkpoint_mtp"]["mtp_tensors"] == ["model.nextn.eh_proj.weight"]
    assert remote["tokenizer"]["vocab_entries"] == 3
    assert remote["tokenizer"]["revision"] == revision
    assert len(calls) >= 4

    result = audit.audit_draft_compatibility(
        gguf_path, "org/draft", opener=fake_opener, timeout=2.0
    )
    tokenizer = result["tokenizer"]
    assert tokenizer["comparable"] is True
    assert tokenizer["cross_format"] is True
    assert tokenizer["all_equal"] is True
    assert tokenizer["field_names"] == ["merges", "vocab_map"]
    assert tokenizer["mismatches"] == []
    assert result["draft_revision"] == revision
    # Public output must stay compact (hashes/counts, not full vocabularies).
    assert len(json.dumps(result)) < 10000
