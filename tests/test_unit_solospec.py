"""Unit tests for the torch-free SoloSpec adapter loader and target mapping."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.loading.qwen35_gguf import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    Qwen35GGUFConfig,
    build_qwen35_gguf_tensor_map,
)
from hipengine.loading.gguf import scan_gguf
from hipengine.loading.solospec import (
    SoloSpecAdapterError,
    inspect_solospec_adapter,
    load_solospec_adapter,
    validate_solospec_layout,
    verify_solospec_hashes,
)

_REAL_ADAPTER = Path("/models/solospec/Qwen3.8-27B-SoloSpec")
_REAL_GGUF = Path("/models/gguf/cross-182329/dense/Qwen3.8-27B-Q4_K_M.gguf")


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], *, dtype: str = "F32") -> None:
    header: dict[str, object] = {}
    payload = bytearray()
    for name, array in tensors.items():
        array = np.ascontiguousarray(array)
        begin = len(payload)
        payload.extend(array.tobytes())
        header[name] = {
            "dtype": dtype,
            "shape": list(array.shape),
            "data_offsets": [begin, len(payload)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_adapter(
    root: Path,
    *,
    block_count: int = 4,
    full_interval: int = 2,
    rank: int = 4,
    alpha: int = 8,
    hidden: int = 8,
    attention_width: int = 8,
    with_manifest: bool = True,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    tensors: dict[str, np.ndarray] = {}
    for layer_id in range(block_count):
        is_full = full_interval > 0 and (layer_id + 1) % full_interval == 0
        module = "self_attn.o_proj" if is_full else "linear_attn.out_proj"
        prefix = f"base_model.model.model.layers.{layer_id}.{module}"
        in_features = attention_width if is_full else hidden
        tensors[f"{prefix}.lora_A.weight"] = rng.standard_normal((rank, in_features)).astype(np.float32)
        tensors[f"{prefix}.lora_B.weight"] = rng.standard_normal((hidden, rank)).astype(np.float32)
    _write_safetensors(root / "adapter_model.safetensors", tensors)
    (root / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": alpha,
                "target_modules": ["o_proj", "out_proj"],
                "bias": "none",
                "use_dora": False,
                "fan_in_fan_out": False,
                "modules_to_save": None,
            }
        ),
        encoding="utf-8",
    )
    core = {
        "adapter_config.json": _sha256(root / "adapter_config.json"),
        "adapter_model.safetensors": _sha256(root / "adapter_model.safetensors"),
    }
    if with_manifest:
        (root / "manifest.json").write_text(
            json.dumps({"files_sha256": core}), encoding="utf-8"
        )
        core["manifest.json"] = _sha256(root / "manifest.json")
    lines = [f"{digest}  {name}" for name, digest in sorted(core.items())]
    lines.append(f"{'0' * 64}  assets/not-present.png")
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tensors


def _config(
    *,
    block_count: int = 4,
    full_interval: int = 2,
    hidden: int = 8,
    attention_width: int = 8,
) -> Qwen35GGUFConfig:
    layer_types = tuple(
        FULL_ATTENTION if full_interval and (layer_id + 1) % full_interval == 0 else LINEAR_ATTENTION
        for layer_id in range(block_count)
    )
    return Qwen35GGUFConfig(
        architecture="qwen35",
        block_count=block_count,
        hidden_size=hidden,
        vocab_size=32,
        feed_forward_length=16,
        context_length=128,
        head_count=2,
        head_count_kv=1,
        key_length=4,
        value_length=attention_width // 2,
        full_attention_interval=full_interval,
        layer_types=layer_types,
        rms_norm_eps=1e-6,
        rope_dimension_count=4,
        rope_dimension_sections=(2, 2),
        rope_freq_base=1e7,
        ssm_inner_size=hidden,
        ssm_group_count=1,
        ssm_state_size=4,
        ssm_conv_kernel=4,
        ssm_time_step_rank=2,
        lm_head_tensor_name="output.weight",
    )


def _target_shapes(config: Qwen35GGUFConfig, *, attention_width: int) -> dict[str, tuple[int, int]]:
    shapes: dict[str, tuple[int, int]] = {}
    for layer_id, layer_type in enumerate(config.layer_types):
        if layer_type == FULL_ATTENTION:
            shapes[f"blk.{layer_id}.attn_output.weight"] = (config.hidden_size, attention_width)
        else:
            shapes[f"blk.{layer_id}.ssm_out.weight"] = (config.hidden_size, config.ssm_inner_size)
    return shapes


def test_load_and_map_synthetic_adapter(tmp_path: Path):
    tensors = _make_adapter(tmp_path)
    layout = inspect_solospec_adapter(tmp_path)
    assert layout.rank == 4
    assert layout.alpha == 8.0
    assert layout.scale == 2.0
    assert layout.layer_ids == (0, 1, 2, 3)
    assert [layer.projection for layer in layout.layers] == [
        "ssm_out",
        "attn_output",
        "ssm_out",
        "attn_output",
    ]

    adapter = load_solospec_adapter(tmp_path)
    assert adapter.scale == 2.0
    for layer in adapter.layers:
        assert np.array_equal(layer.lora_a, tensors[layer.layout.lora_a_name])
        assert np.array_equal(layer.lora_b, tensors[layer.layout.lora_b_name])

    config = _config()
    mapping = validate_solospec_layout(
        adapter.layout, config, _target_shapes(config, attention_width=8)
    )
    assert list(mapping) == [
        "blk.0.ssm_out.weight",
        "blk.1.attn_output.weight",
        "blk.2.ssm_out.weight",
        "blk.3.attn_output.weight",
    ]
    assert set(adapter.by_target_tensor()) == set(mapping)


def test_gdn_lora_a_remap_matches_gguf_tiled_head_order():
    from hipengine.loading.solospec import remap_solospec_lora_a_for_gguf_gdn

    rank, k_heads, v_heads, head_dim = 2, 2, 6, 3
    in_features = v_heads * head_dim
    lora_a = np.arange(rank * in_features, dtype=np.float32).reshape(rank, in_features)
    got = remap_solospec_lora_a_for_gguf_gdn(
        lora_a, num_k_heads=k_heads, num_v_heads=v_heads
    )
    perm = [
        (slot % k_heads) * (v_heads // k_heads) + (slot // k_heads)
        for slot in range(v_heads)
    ]
    expected = lora_a.reshape(rank, v_heads, head_dim)[:, perm, :].reshape(
        rank, in_features
    )
    np.testing.assert_array_equal(got, expected)
    assert np.array_equal(
        remap_solospec_lora_a_for_gguf_gdn(
            lora_a, num_k_heads=v_heads, num_v_heads=v_heads
        ),
        lora_a,
    )
    with pytest.raises(SoloSpecAdapterError, match="invalid GDN head geometry"):
        remap_solospec_lora_a_for_gguf_gdn(
            lora_a, num_k_heads=4, num_v_heads=v_heads
        )
    with pytest.raises(SoloSpecAdapterError, match="not divisible"):
        remap_solospec_lora_a_for_gguf_gdn(
            lora_a, num_k_heads=k_heads, num_v_heads=4
        )


def test_mapping_rejects_wrong_layer_type_shape_and_count(tmp_path: Path):
    _make_adapter(tmp_path)
    layout = inspect_solospec_adapter(tmp_path)

    wrong_interval = _config(full_interval=4)
    with pytest.raises(SoloSpecAdapterError, match="expects ssm_out"):
        validate_solospec_layout(
            layout,
            wrong_interval,
            _target_shapes(wrong_interval, attention_width=8),
        )

    shapes = _target_shapes(_config(), attention_width=8)
    shapes["blk.1.attn_output.weight"] = (8, 4)
    with pytest.raises(SoloSpecAdapterError, match="does not match LoRA projection"):
        validate_solospec_layout(layout, _config(), shapes)

    missing = _config(block_count=5, full_interval=2)
    with pytest.raises(SoloSpecAdapterError, match=r"missing=\[4\]"):
        validate_solospec_layout(
            layout, missing, _target_shapes(missing, attention_width=8)
        )


def test_hash_verification_and_tamper_detection(tmp_path: Path):
    _make_adapter(tmp_path)
    checked = verify_solospec_hashes(tmp_path)
    assert set(checked) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "manifest.json",
    }

    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SoloSpecAdapterError, match="SHA256 mismatch"):
        verify_solospec_hashes(tmp_path)


def test_loader_rejects_malformed_adapter(tmp_path: Path):
    _make_adapter(tmp_path)
    config_path = tmp_path / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["use_dora"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SoloSpecAdapterError, match="DoRA"):
        inspect_solospec_adapter(tmp_path)

    config["use_dora"] = False
    config["r"] = 8
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(SoloSpecAdapterError, match="rank mismatch"):
        inspect_solospec_adapter(tmp_path)


def test_solospec_lora_kernel_registered_for_hip_backends():
    from hipengine.kernels.hip_gfx1100.speculative import solospec as _solospec  # noqa: F401
    from hipengine.kernels.registry import KernelKey, is_registered

    for backend in ("hip_gfx1100", "hip_gfx1151"):
        assert is_registered(KernelKey(backend, "solospec_lora", "bf16_f32w", "delta_add"))


@pytest.mark.skipif(
    not (_REAL_ADAPTER.is_dir() and _REAL_GGUF.is_file()),
    reason="real SoloSpec checkpoint and Qwen3.8-27B GGUF not present",
)
def test_real_solospec_adapter_maps_to_qwen38_gguf():
    info = scan_gguf(_REAL_GGUF)
    model_map = build_qwen35_gguf_tensor_map(info, strict=True)
    layout = inspect_solospec_adapter(_REAL_ADAPTER)
    assert layout.rank == 128
    assert layout.alpha == 256.0
    assert layout.scale == 2.0
    assert len(layout.layers) == 64
    assert layout.layer_ids == tuple(range(64))
    shapes = {
        tensor.name: tensor.shape
        for layer in model_map.layers
        for tensor in layer.tensors.values()
    }
    mapping = validate_solospec_layout(layout, model_map.config, shapes)
    assert len(mapping) == 64
    assert sum("ssm_out" in name for name in mapping) == 48
    assert sum("attn_output" in name for name in mapping) == 16
    for layer in layout.layers:
        expected_in = 6144
        assert layer.in_features == expected_in
        assert layer.out_features == 5120


@pytest.fixture(autouse=True)
def _session_drafts(monkeypatch):
    """Let the fake session stand in for the device draft pass."""
    monkeypatch.setattr(
        "hipengine.speculative.solospec_cycle.propose_draft_block",
        lambda session, *args, **kwargs: session.propose_draft_block(*args, **kwargs))


class _FakeSoloSpecSession:
    """Small CPU stand-in for the cycle's draft/verify/commit contract."""

    def __init__(self, *, prompt_len: int, pending: int, proposals, target_rows_fn):
        self._prompt_len = prompt_len
        self._pending = int(pending)
        self._proposals = list(proposals)
        self._target_rows_fn = target_rows_fn
        self.position = 0
        self.last_native_spec_target_submitted = False
        self.reset_calls = 0
        self.proposal_calls = []
        self.verify_calls = []
        self.commits = []

    def reset(self) -> None:
        self.reset_calls += 1
        self.position = 0

    def prefill(self, prompt_ids, **kwargs):
        self.position = len(prompt_ids)
        return SimpleNamespace(token_id=self._pending)

    def propose_draft_block(self, pending, *, width, mask_token_id, lora_state):
        self.proposal_calls.append(
            (int(pending), int(width), int(mask_token_id), lora_state)
        )
        tokens = self._proposals.pop(0)
        return SimpleNamespace(proposal_token_ids=list(tokens))

    def verify_target_block(self, tokens, **kwargs):
        self.verify_calls.append((list(tokens), dict(kwargs)))
        return SimpleNamespace(token_ids=list(self._target_rows_fn(list(tokens))))

    def commit_verified_prefix(self, rows, *, start):
        self.position = int(start) + int(rows)
        self.commits.append((int(rows) - 1, self.position))


def test_solospec_cycle_full_acceptance_commits_final_row():
    from hipengine.speculative.solospec_cycle import iter_solospec_cycle

    session = _FakeSoloSpecSession(
        prompt_len=3,
        pending=10,
        proposals=[[11, 12, 13, 14]],
        target_rows_fn=lambda tokens: [11, 12, 13, 14, 15],
    )
    lora = object()
    steps = iter_solospec_cycle(
        session, lora, prompt_ids=[1, 2, 3], max_new_tokens=5, width=5, mask_token_id=0
    )
    assert next(steps) is None
    updates = list(steps)
    assert len(updates) == 1
    result = updates[0]
    assert result["finished"] is True
    assert result["output_ids"] == [10, 11, 12, 13, 14]
    assert result["diagnostics"]["accepted_draft_tokens"] == 4
    assert result["diagnostics"]["proposed_draft_tokens"] == 4
    assert result["accepted_per_draft"] == 4.0
    assert result["mean_acceptance"] == 1.0
    assert result["diagnostics"]["draft_s"] >= 0.0
    assert result["diagnostics"]["verify_s"] >= 0.0
    assert result["diagnostics"]["commit_s"] >= 0.0
    assert result["diagnostics"]["draft_s"] + result["diagnostics"]["verify_s"] + result["diagnostics"]["commit_s"] <= result["elapsed_s"]
    assert result["finish_reason"] == "length"
    assert result["eos_token_id"] is None
    assert session.reset_calls == 1
    assert session.proposal_calls == [(10, 5, 0, lora)]
    assert session.verify_calls == [
        (
            [10, 11, 12, 13, 14],
            {
                "bulk_attention_mode": "native",
                "row_lm_head": True,
                "capture_linear_state_rows": True,
                "defer_linear_state_commit": True,
            },
        )
    ]
    assert session.commits == [(4, 8)]
    assert session.position == 8


def test_solospec_cycle_forced_rejection_at_first_and_middle():
    from hipengine.speculative.solospec_cycle import iter_solospec_cycle

    # First-position rejection: every cycle accepts zero drafts and emits only
    # the pending token, so the stream is one token per cycle.
    first = _FakeSoloSpecSession(
        prompt_len=2,
        pending=10,
        proposals=[[99, 0, 0, 0], [99, 0, 0, 0], [99, 0, 0, 0]],
        target_rows_fn=lambda tokens: [
            {10: 11, 11: 12, 12: 13}[tokens[0]],
            0,
            0,
            0,
            0,
        ],
    )
    first_steps = iter_solospec_cycle(
        first, object(), prompt_ids=[1, 2], max_new_tokens=3, width=5, mask_token_id=0
    )
    assert next(first_steps) is None
    first_updates = list(first_steps)
    assert first_updates[-1]["output_ids"] == [10, 11, 12]
    assert first_updates[-1]["diagnostics"]["accepted_draft_tokens"] == 0
    assert first_updates[-1]["draft_forwards"] == 3
    assert first.commits == [(0, 3), (0, 4), (0, 5)]
    assert [update["finished"] for update in first_updates] == [False, False, True]

    # Middle rejection: accept two drafts, reject the third, then emit the
    # corrected bonus token as the next cycle's pending token.
    middle = _FakeSoloSpecSession(
        prompt_len=2,
        pending=10,
        proposals=[[11, 12, 99, 0, 0], [99, 0, 0, 0, 0]],
        target_rows_fn=lambda tokens: (
            [11, 12, 13, 0, 0, 0] if tokens[0] == 10 else [14, 0, 0, 0, 0, 0]
        ),
    )
    middle_steps = iter_solospec_cycle(
        middle, object(), prompt_ids=[1, 2], max_new_tokens=4, width=6, mask_token_id=0
    )
    assert next(middle_steps) is None
    middle_updates = list(middle_steps)
    assert middle_updates[-1]["output_ids"] == [10, 11, 12, 13]
    assert middle_updates[-1]["diagnostics"]["accepted_draft_tokens"] == 2
    assert middle_updates[-1]["draft_forwards"] == 2
    assert middle.commits == [(2, 5), (0, 6)]
    assert [update["finished"] for update in middle_updates] == [False, True]


@pytest.mark.parametrize(
    ("stop_ids", "eos_token_id", "expected_output", "expected_commit"),
    [
        ((), 12, [10, 11, 12], (2, 5)),
        ((10,), None, [10], (0, 3)),
    ],
)
def test_solospec_cycle_stop_inside_accepted_prefix_commits_stop_row(
    stop_ids, eos_token_id, expected_output, expected_commit
):
    from hipengine.speculative.solospec_cycle import iter_solospec_cycle

    session = _FakeSoloSpecSession(
        prompt_len=2,
        pending=10,
        proposals=[[11, 12, 13, 14]],
        target_rows_fn=lambda tokens: [11, 12, 13, 14, 15],
    )
    steps = iter_solospec_cycle(
        session,
        object(),
        prompt_ids=[1, 2],
        max_new_tokens=10,
        width=5,
        mask_token_id=0,
        stop_ids=stop_ids,
        eos_token_id=eos_token_id,
        ignore_eos=False,
    )
    assert next(steps) is None
    result = list(steps)[-1]
    assert result["finished"] is True
    assert result["finish_reason"] == "stop"
    assert result["output_ids"] == expected_output
    assert result["eos_token_id"] == expected_output[-1]
    assert session.commits == [expected_commit]
    assert session.position == expected_commit[1]


def test_run_solospec_cycle_matches_incremental_updates():
    from hipengine.speculative.solospec_cycle import run_solospec_cycle

    session = _FakeSoloSpecSession(
        prompt_len=2,
        pending=10,
        proposals=[[11, 99, 0, 0], [99, 0, 0, 0]],
        target_rows_fn=lambda tokens: (
            [11, 12, 0, 0, 0] if tokens[0] == 10 else [12, 0, 0, 0, 0]
        ),
    )
    result = run_solospec_cycle(
        session, object(), prompt_ids=[1, 2], max_new_tokens=2, width=5, mask_token_id=0
    )
    assert result["finished"] is True
    assert result["output_ids"] == [10, 11]
    assert result["finish_reason"] == "length"


@pytest.mark.parametrize("failure", ["malloc 2", "malloc 3", "copy 1", "copy 2", "resolve 1", None])
def test_a_failed_adapter_upload_frees_every_buffer(monkeypatch, failure):
    from hipengine.speculative import solospec

    live, made, calls = set(), [], {"malloc": 0, "copy": 0, "resolve": 0}

    def step(name):
        calls[name] += 1
        if failure == f"{name} {calls[name]}":
            raise RuntimeError("injected")

    def malloc(nbytes, *, runtime):
        step("malloc")  # the first is the rank workspace
        made.append(SimpleNamespace(ptr=len(made) + 1, nbytes=nbytes))
        live.add(made[-1].ptr)
        return made[-1]

    monkeypatch.setattr(solospec, "malloc", malloc)
    monkeypatch.setattr(solospec, "free", lambda buffer, *, runtime: live.remove(buffer.ptr))
    monkeypatch.setattr(
        solospec, "copy_host_array_to_device", lambda *args, **kwargs: step("copy"))
    monkeypatch.setattr(solospec, "resolve", lambda **kwargs: step("resolve"))
    monkeypatch.setattr(solospec, "validate_solospec_layout", lambda *args: None)
    pair = np.zeros((2, 2), dtype=np.float32)
    layer = SimpleNamespace(
        layer_id=3, projection="attn_output", lora_a=pair, lora_b=pair, layout=object())
    adapter = SimpleNamespace(scale=2.0, rank=2, layout=object(), layers=(layer,))

    def load():
        return solospec.SoloSpecLoRAState(
            adapter, backend="hip_gfx1151", target_config=object(),
            target_tensor_shapes={}, runtime=object())

    if failure is None:
        state = load()
        assert len(live) == 3
        state.close()
    else:
        with pytest.raises(RuntimeError, match="injected"):
            load()
    assert not live


@pytest.mark.parametrize(("stops", "limit", "committed"), [((), 5, 4), ((12,), 5, 2), ((), 3, 2)])
def test_solospec_counts_matched_and_committed_drafts_apart(stops, limit, committed):
    from hipengine.speculative.solospec_cycle import run_solospec_cycle

    session = _FakeSoloSpecSession(
        prompt_len=3, pending=10, proposals=[[11, 12, 13, 14]],
        target_rows_fn=lambda tokens: [11, 12, 13, 14, 15])
    result = run_solospec_cycle(
        session, object(), prompt_ids=[1, 2, 3], max_new_tokens=limit, width=5,
        mask_token_id=0, stop_ids=stops)
    counts = result["diagnostics"]
    assert (counts["matched_draft_tokens"], counts["accepted_draft_tokens"],
            counts["proposed_draft_tokens"]) == (4, committed, 4)
    assert session.position == 3 + committed + 1
