from __future__ import annotations

import ctypes
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.device import Device
from hipengine.core.dtype import DType
from hipengine.core.hip import HipMemcpyKind
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_to_device,
    host_array_ptr,
)
from hipengine.core.tensor import Tensor

from hipengine.runtime import qwen35_gguf_layer_attn as layer_attn
from hipengine.runtime import gguf_native_spec_cycle as native_cycle_mod
from hipengine.runtime.qwen35_gguf_graph_lifetime import Qwen35GGUFGraphLifetime
from hipengine.runtime.qwen35_gguf_state import LinearRowCopies
from hipengine.runtime.gguf_native_spec_cycle import (
    NativeSpecTargetGraphUnsupportedError,
    Qwen35GGUFNativeAcceptCommitResult,
    build_native_b2_target_batch,
    run_qwen35_gguf_native_mtp_cycle,
    verify_qwen35_gguf_native_b2_target,
    verify_qwen35_gguf_native_target_from_device_proposal,
)
from hipengine.speculative.mtp_resident_draft import (
    NativeSpecProposalGraphUnsupportedError,
)


def _capacity_bound_session(position, capacity, backend="hip_gfx1100", file_type="MOSTLY_Q4_K_M"):
    from hipengine.kernels.policy import QWEN35_DENSE_H5120_GEOMETRY

    return SimpleNamespace(
        position=position, backend=backend, kv_storage_dtype=DType.BF16,
        scratch=SimpleNamespace(max_positions=capacity, block_size=256),
        runner=SimpleNamespace(weights=SimpleNamespace(
            geometry=QWEN35_DENSE_H5120_GEOMETRY, file_type_name=file_type,
        )),
    )


@pytest.mark.parametrize(
    "start,extent",
    [(95, 1023), (128, 1023), (512, 1023), (1020, None), (1024, 1280),
     (1278, None), (1280, 1536), (4096, 4352), (8192, 8448)],
)
def test_gfx1100_context_uses_allocated_capacity_and_graph_topology(monkeypatch, start, extent):
    from hipengine.runtime import qwen35_gguf_runner as runner

    monkeypatch.setattr(runner, "_gguf_prefill_device_metadata_enabled", lambda **_kw: True)
    session = _capacity_bound_session(start, 16384)
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) == extent
    session.position = 16384
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) is None


@pytest.mark.parametrize("position", [4096, 8192, 16384, 32768])
def test_native_graph_metadata_is_independent_of_bulk_prefill_policy(monkeypatch, position):
    from hipengine.runtime import qwen35_gguf_runner as runner_module

    monkeypatch.setattr(runner_module, "_gguf_prefill_device_metadata_enabled", lambda **_kw: False)
    session = _capacity_bound_session(position, 65536)
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) == position + 256


def test_dense_ffn_capability_ignores_unfamiliar_quant_stamps_and_admits_moe():
    from hipengine.kernels.policy import QWEN35_MOE_H2048_E256_GEOMETRY

    session = _capacity_bound_session(128, 65536)
    resolve = lambda: native_cycle_mod.native_target_context_limit(
        session.backend, session, default=session.scratch.max_positions,
    )
    assert resolve() == 65536
    # Quant stamps are kernel-dispatch inputs, not native-context admission.
    for stamp in ("MOSTLY_Q4_K_S", "MOSTLY_Q6_K", "", "MOSTLY_Q4_K_M\x00garbage"):
        session.runner.weights.file_type_name = stamp
        assert resolve() == 65536, stamp
    session.runner.weights.file_type_name = "MOSTLY_Q4_K_M"
    session.runner.fp16_recurrent_state = True
    assert resolve() == 95
    session.runner.fp16_recurrent_state = False
    session.kv_storage_dtype = DType.INT8_PER_TOKEN_HEAD
    assert resolve() == 65536
    session.kv_storage_dtype = DType.FP16
    assert resolve() == 95
    session.kv_storage_dtype = DType.BF16
    session.runner.weights.geometry = QWEN35_MOE_H2048_E256_GEOMETRY
    assert resolve() == 65536
    session.backend = "hip_gfx1151"
    for capacity in (4096, 65544, 65545, 131072):
        session.scratch.max_positions = capacity
        assert resolve() == capacity
    session.kv_storage_dtype = DType.FP16
    assert resolve() == 65544


def test_eager_native_row_views_build_short_context_views(monkeypatch):
    """Short-context eager verify uses per-row views for the staged chain."""
    from hipengine.runtime import qwen35_gguf_runner as runner

    calls = []
    bulk = SimpleNamespace(rows=4)
    views = tuple(object() for _ in range(4))

    class BulkScratch:
        rows = 4

        def for_chunk(self, start, rows, *, total_tokens, runtime, stream):
            calls.append((int(start), int(rows), int(total_tokens)))
            return bulk

    session = object.__new__(runner.Qwen35GGUFResidentSession)
    session.kv_storage_dtype = DType.BF16
    session._bulk_prefill_scratch = BulkScratch()
    session.scratch = SimpleNamespace(max_positions=64)
    monkeypatch.setattr(
        runner,
        "_use_gguf_full_attention_split_decode",
        lambda context: int(context) >= 1024,
    )
    monkeypatch.setattr(
        native_cycle_mod,
        "_dynamic_native_decode_row_scratches",
        lambda owner, scratch, *, rows, start_position, context_limit: views,
    )
    got, limit = session._eager_native_row_views(
        rows=4,
        start_position=8,
        span_end=12,
        runtime=object(),
        stream=0,
    )
    assert got is views
    assert limit == 12
    assert calls == [(8, 4, 12)]


def test_allocated_capacity_bounds_native_target_even_when_default_exceeds_it():
    session = _capacity_bound_session(1024, 1024)
    assert native_cycle_mod.native_target_context_limit(
        session.backend, session, default=4096,
    ) == 1024
    assert native_cycle_mod.native_target_context_limit(
        session.backend, session, default=512,
    ) == 512
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) is None


def test_capable_dense_target_without_allocated_capacity_fails_named():
    from hipengine.kernels.policy import QWEN35_DENSE_H5120_GEOMETRY

    session = SimpleNamespace(
        backend="hip_gfx1100",
        kv_storage_dtype=DType.BF16,
        runner=SimpleNamespace(weights=SimpleNamespace(
            geometry=QWEN35_DENSE_H5120_GEOMETRY,
            file_type_name="MOSTLY_Q4_K_M",
        )),
    )
    with pytest.raises(
        native_cycle_mod.NativeSpecTargetContextResourceError,
        match="allocated session capacity",
    ):
        native_cycle_mod.native_target_context_limit(
            session.backend, session, default=4096,
        )


@pytest.mark.parametrize("owner_name,field_name", [
    ("target_layout", "max_sequence_length"),
    ("_target_scratch_owner", "max_positions"),
])
def test_allocated_capacity_falls_back_to_published_owner(owner_name, field_name):
    from hipengine.kernels.policy import QWEN35_DENSE_H5120_GEOMETRY

    session = SimpleNamespace(
        backend="hip_gfx1100",
        kv_storage_dtype=DType.BF16,
        runner=SimpleNamespace(weights=SimpleNamespace(
            geometry=QWEN35_DENSE_H5120_GEOMETRY,
            file_type_name="MOSTLY_Q4_K_S",
        )),
        **{owner_name: SimpleNamespace(**{field_name: 2048})},
    )
    assert native_cycle_mod.native_target_context_limit(
        session.backend, session, default=4096,
    ) == 2048


def test_allocated_capacity_uses_smallest_valid_source():
    session = _capacity_bound_session(1024, 2048)
    session.target_layout = SimpleNamespace(max_sequence_length=1024)
    assert native_cycle_mod.native_target_context_limit(
        session.backend, session, default=4096,
    ) == 1024
    session.target_layout = SimpleNamespace(max_sequence_length=4096)
    assert native_cycle_mod.native_target_context_limit(
        session.backend, session, default=4096,
    ) == 2048


def test_nonpositive_slot_capacity_does_not_fall_back_to_a_stale_layout():
    session = _capacity_bound_session(1024, 0)
    session.target_layout = SimpleNamespace(max_sequence_length=4096)
    session._target_scratch_owner = SimpleNamespace(max_positions=4096)
    with pytest.raises(
        native_cycle_mod.NativeSpecTargetContextResourceError,
        match="allocated session capacity",
    ):
        native_cycle_mod.native_target_context_limit(
            session.backend, session, default=4096,
        )


def test_zero_allocated_capacity_is_not_a_bound():
    from hipengine.kernels.policy import QWEN35_DENSE_H5120_GEOMETRY

    session = SimpleNamespace(
        backend="hip_gfx1100",
        kv_storage_dtype=DType.BF16,
        scratch=SimpleNamespace(max_positions=0),
        target_layout=SimpleNamespace(max_sequence_length=0),
        runner=SimpleNamespace(weights=SimpleNamespace(
            geometry=QWEN35_DENSE_H5120_GEOMETRY,
            file_type_name="MOSTLY_Q4_K_M",
        )),
    )
    with pytest.raises(
        native_cycle_mod.NativeSpecTargetContextResourceError,
        match="allocated session capacity",
    ):
        native_cycle_mod.native_target_context_limit(
            session.backend, session, default=4096,
        )


@pytest.mark.parametrize("capacity", [256, 1024, 4096])
def test_native_graph_extent_never_exceeds_backend_qualification(monkeypatch, capacity) -> None:
    monkeypatch.setattr(native_cycle_mod, "backend_package_capability", lambda *_a: 95)
    session = SimpleNamespace(
        position=25, backend="hip_gfx1100",
        scratch=SimpleNamespace(max_positions=capacity),
    )
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) == 95
    session.position = 93
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=3) is None


def test_split_graph_extent_respects_non_aligned_backend_limit(monkeypatch) -> None:
    from hipengine.runtime import qwen35_gguf_runner as runner_module

    session = SimpleNamespace(
        position=1024, backend="test_backend",
        scratch=SimpleNamespace(max_positions=4096, block_size=256),
    )
    monkeypatch.setattr(native_cycle_mod, "backend_package_capability", lambda *_a: 1030)
    monkeypatch.setattr(runner_module, "_gguf_prefill_device_metadata_enabled", lambda **_kw: True)
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) == 1030


@pytest.mark.parametrize(
    "backend,capacity,extent,has_alias",
    [("hip_gfx1100", 1024, 95, True),
     ("hip_gfx1151", 256, 256, False),
     ("hip_gfx1151", 1024, 1023, True)],
)
def test_qualified_short_graph_is_exposed_to_cached_device_handoff(
    monkeypatch, backend, capacity, extent, has_alias,
) -> None:
    session = SimpleNamespace(
        position=25, backend=backend,
        scratch=SimpleNamespace(max_positions=capacity),
    )
    captures = []

    class Graph:
        def launch(self, *_args, **_kwargs):
            return "result"

    graph = Graph()

    def capture(_session, _tokens, **kwargs):
        captures.append(kwargs["context_limit"])
        return graph

    monkeypatch.setattr(native_cycle_mod, "capture_qwen35_gguf_native_b2_target_graph", capture)
    assert verify_qwen35_gguf_native_b2_target(
        session, (7, 8), device_accept_commit=True, remaining_decode=2,
    ) == "result"
    assert captures == [extent]
    assert hasattr(session, "_native_spec_b1_target_graph_n2") is has_alias
    if has_alias:
        assert session._native_spec_b1_target_graph_n2 is graph


def test_native_verify_owns_conv_handoff_outside_prefill_aliases(monkeypatch) -> None:
    from hipengine.runtime import qwen35_gguf_runner as runner_module

    session = runner_module.Qwen35GGUFResidentSession.__new__(
        runner_module.Qwen35GGUFResidentSession
    )
    session.runner = SimpleNamespace(hidden_size=16, linear_qkv_width=40)
    session._verify_block_rows_capacity = 0
    for name in (
        "_verify_token_counter_i64", "_verify_token_ids_i64", "_verify_hidden_seed_buf",
        "_verify_hidden_f32_a", "_verify_hidden_f32_b", "_verify_conv_out_f32",
    ):
        setattr(session, name, None)
    allocations = []
    freed = []

    def allocate(nbytes, **_kwargs):
        buffer = DeviceBuffer(0x10000 + len(allocations) * 0x10000, nbytes)
        allocations.append(buffer)
        return buffer

    monkeypatch.setattr(runner_module, "malloc", allocate)
    monkeypatch.setattr(runner_module, "free", lambda buffer, **_kw: freed.append(buffer.ptr))
    session._ensure_verify_block_buffers(4, runtime=object())
    conv = session._verify_conv_out_f32
    assert conv is not None
    assert conv.nbytes == 4 * 40 * DType.FP32.itemsize
    session._ensure_verify_block_buffers(2, runtime=object())
    assert session._verify_conv_out_f32 is conv
    session._ensure_verify_block_buffers(8, runtime=object())
    assert session._verify_conv_out_f32.nbytes == 8 * 40 * DType.FP32.itemsize
    assert freed.count(conv.ptr) == 1


def test_native_graph_binding_tracks_conv_handoff_reallocation() -> None:
    session = SimpleNamespace(_verify_conv_out_f32=DeviceBuffer(0x1000, 640))
    initial = native_cycle_mod._native_target_binding_signature(session)
    session._verify_conv_out_f32 = DeviceBuffer(0x2000, 1280)
    assert native_cycle_mod._native_target_binding_signature(session) != initial


def test_native_target_graph_keeps_its_own_linear_commit_tables(
    monkeypatch,
) -> None:
    device = Device("hip", 0)
    next_ptr = iter((0x1000, 0x2000, 0x3000, 0x4000))
    reservations: list[tuple[str, tuple[int, ...], DType]] = []
    staged: list[tuple[int, np.ndarray]] = []

    class Workspace:
        def reserve_tensor(self, name, shape, dtype):
            parsed = DType.parse(dtype)
            reservations.append((str(name), tuple(shape), parsed))
            return Tensor.from_handle(next(next_ptr), shape, parsed, device)

    monkeypatch.setattr(
        native_cycle_mod,
        "_copy_array_to_tensor",
        lambda tensor, values, *, runtime: staged.append(
            (int(tensor.ptr), np.asarray(values).copy())
        ),
    )
    rows = LinearRowCopies.of([(11, 31, 21, 41, 64, 128), (12, 32, 22, 42, 64, 128)])

    tables = native_cycle_mod._allocate_native_linear_state_tables(
        Workspace(), rows, runtime=object()
    )

    assert tuple(table.ptr for table in tables) == (0x1000, 0x2000, 0x3000, 0x4000)
    assert all(shape == (2,) and dtype is DType.INT64 for _name, shape, dtype in reservations)
    assert [name for name, _shape, _dtype in reservations] == [
        f"native_spec_linear_state_{name}_table"
        for name in ("src_conv", "dst_conv", "src_recurrent", "dst_recurrent")
    ]
    assert [values.tolist() for _ptr, values in staged] == [[11, 12], [31, 32], [21, 22], [41, 42]]


def test_k1_f32_override_is_explicit_and_leaves_environment_untouched(
    monkeypatch,
) -> None:
    residual_env = "HIPENGINE_GGUF_VERIFY_F32_RESIDUAL"
    post_norm_env = "HIPENGINE_GGUF_VERIFY_F32_POST_NORM"
    monkeypatch.setenv(residual_env, "1")
    monkeypatch.setenv(post_norm_env, "1")

    class Draft:
        def propose_chain_from_device_seed(self, hidden_seed_ptr, **kwargs):
            del hidden_seed_ptr
            return [201], [[201]], int(kwargs["dense_cache_len"]) + 1

    class Context:
        pending_seed = SimpleNamespace(hidden_ptr=0xA000)

    class Session:
        position = 17
        verifier_prefill_gdn_capture = False

        def verify_target_block_native_cycle(self, input_token_ids, **kwargs):
            del input_token_ids
            assert kwargs["verify_f32_residual"] is False
            assert kwargs["verify_f32_post_norm"] is False
            assert os.environ[residual_env] == "1"
            assert os.environ[post_norm_env] == "1"
            raise RuntimeError("target failure")

    with pytest.raises(RuntimeError, match="target failure"):
        run_qwen35_gguf_native_mtp_cycle(
            Session(),
            Draft(),
            Context(),
            root_token=101,
            root_position=17,
            candidate_budget=1,
            remaining_decode=7,
            rope_cos=np.ones((32, 4), dtype=np.float32),
            rope_sin=np.zeros((32, 4), dtype=np.float32),
            draft_key_cache=DeviceBuffer(0xC000, 4096),
            draft_value_cache=DeviceBuffer(0xD000, 4096),
            draft_cache_len=7,
            k1_disable_f32_verifier=True,
        )

    assert os.environ[residual_env] == "1"
    assert os.environ[post_norm_env] == "1"


def test_compact_n2_result_validates_commit_from_visible_tokens_without_row_ids() -> None:
    kwargs = {
        "input_token_ids": [100, 0, 0],
        "token_ids": [101, 102, 103],
        "accepted_draft_tokens": 2,
        "commit_row": 2,
        "commit_token": 102,
        "commit_position": 7,
        "next_token": 103,
        "full_accept": True,
        "start_position": 5,
        "end_position": 8,
        "hidden_seed_rows_ptr": 0x1000,
        "hidden_seed_row_count": 3,
        "hidden_size": 8,
        "proposal_device_handoff": True,
    }

    with pytest.raises(ValueError, match="commit_token"):
        Qwen35GGUFNativeAcceptCommitResult(**kwargs)

    result = Qwen35GGUFNativeAcceptCommitResult(
        **kwargs,
        compact_result=True,
    )

    assert result.target_top1 == []
    assert result.proposal_top1_values == ()
    assert result.compact_result


def test_n2_result_allows_hidden_rows_only_with_aligned_diagnostic_logits() -> None:
    kwargs = {
        "input_token_ids": [100, 101],
        "token_ids": [200],
        "accepted_draft_tokens": 0,
        "commit_row": 0,
        "commit_token": 100,
        "commit_position": 5,
        "next_token": 200,
        "full_accept": False,
        "start_position": 5,
        "end_position": 6,
        "hidden_seed_rows_ptr": 0x1000,
        "hidden_seed_row_count": 2,
        "hidden_size": 8,
        "target_top1": [200, 201],
        "hidden_seeds": np.zeros((2, 8), dtype=np.float32),
    }

    with pytest.raises(ValueError, match="require aligned finite FP32 logits"):
        Qwen35GGUFNativeAcceptCommitResult(**kwargs)

    result = Qwen35GGUFNativeAcceptCommitResult(
        **kwargs,
        lm_head_logits_f32=np.zeros((2, 16), dtype=np.float32),
    )

    assert result.hidden_seeds.shape == (2, 8)
    assert result.lm_head_logits_f32.shape == (2, 16)


def test_build_native_b2_target_batch_uses_root_prefixed_chain_layout() -> None:
    batch = build_native_b2_target_batch(
        [101, 202, 303],
        start_position=17,
        request_id=9,
    )

    assert batch.request_ids == (9,)
    assert batch.tokens == (101, 202, 303)
    assert batch.positions == (17, 18, 19)
    assert batch.root_rows == (0,)
    assert batch.candidate_rows == (1, 2)
    assert batch.parent_rows == (-1, 0, 1)
    assert batch.draft_depths == (0, 1, 2)
    assert batch.row_to_request == (9, 9, 9)
    assert batch.active_mask == (True, True, True)
    assert batch.mode == "verify_chain"

    b1 = build_native_b2_target_batch([101, 202], start_position=17, request_id=9)
    assert b1.tokens == (101, 202)
    assert b1.positions == (17, 18)
    assert b1.parent_rows == (-1, 0)
    assert b1.draft_depths == (0, 1)
    assert b1.row_to_request == (9, 9)

    b3 = build_native_b2_target_batch([101, 202, 303, 404], start_position=17, request_id=9)
    assert b3.tokens == (101, 202, 303, 404)
    assert b3.positions == (17, 18, 19, 20)
    assert b3.parent_rows == (-1, 0, 1, 2)
    assert b3.draft_depths == (0, 1, 2, 3)
    assert b3.row_to_request == (9, 9, 9, 9)


class _FallbackSession:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], dict[str, object]]] = []
        self._graph_lifetime = Qwen35GGUFGraphLifetime()

    def verify_target_block(self, input_token_ids, **kwargs):
        self.calls.append((tuple(int(token) for token in input_token_ids), dict(kwargs)))
        return SimpleNamespace(token_ids=[7, 8])


def test_native_b2_target_uses_exact_python_fallback_for_unsupported_shape() -> None:
    session = _FallbackSession()

    result = verify_qwen35_gguf_native_b2_target(
        session,
        [1, 2],
        fallback=True,
        bulk_attention_mode="native",
        capture_linear_state_rows=True,
        defer_linear_state_commit=True,
    )

    assert result.token_ids == [7, 8]
    assert session.calls == [
        (
            (1, 2),
            {
                "bulk_attention_mode": "native",
                "use_wmma_prefill": False,
                "capture_linear_state_rows": True,
                "capture_prefill_gdn": False,
                "defer_linear_state_commit": True,
            },
        )
    ]


def test_native_b2_target_can_make_unsupported_shape_a_hard_error() -> None:
    with pytest.raises(NativeSpecTargetGraphUnsupportedError, match="two to eight rows"):
        verify_qwen35_gguf_native_b2_target(
            _FallbackSession(),
            [1],
            fallback=False,
        )


@pytest.mark.parametrize(
    ("native_proposal_graph", "graph_unsupported", "proposal_call"),
    [
        (False, False, "propose"),
        (True, False, "propose_graph"),
        (True, True, "propose"),
    ],
)
def test_native_complete_cycle_owns_propose_accept_mtp_kv_and_reseed(
    native_proposal_graph: bool,
    graph_unsupported: bool,
    proposal_call: str,
) -> None:
    calls: list[tuple[object, ...]] = []

    class Draft:
        hidden_size = 4
        _device_chain_enabled = True

        def propose_chain_from_device_seed(self, hidden_seed_ptr, **kwargs):
            calls.append(("propose", int(hidden_seed_ptr), dict(kwargs)))
            return [201, 202], [[201], [202]], int(kwargs["dense_cache_len"]) + 2

        def propose_chain_from_device_seed_graph(self, hidden_seed_ptr, **kwargs):
            if graph_unsupported:
                raise NativeSpecProposalGraphUnsupportedError("unsupported test graph")
            calls.append(("propose_graph", int(hidden_seed_ptr), dict(kwargs)))
            return [201, 202], [[201], [202]], int(kwargs["dense_cache_len"]) + 2

        def write_kv_rows_from_device_seed_base(self, hidden_seed_ptr, token_ids, **kwargs):
            calls.append(
                (
                    "commit_mtp_kv",
                    int(hidden_seed_ptr),
                    tuple(int(token) for token in token_ids.tolist()),
                    tuple(int(position) for position in kwargs["positions"].tolist()),
                    int(kwargs["dense_cache_len"]),
                )
            )
            return int(kwargs["dense_cache_len"]) + len(token_ids)

    class Context:
        pending_seed = SimpleNamespace(hidden_ptr=0xA000)

        def record_verify_seeds(self, seeds):
            rows = tuple(seeds)
            calls.append(("record_verify_seeds", tuple(int(seed.hidden_ptr) for seed in rows)))
            self.verify_seeds = rows

        def accept(self, accepted):
            calls.append(("accept_seed", int(accepted)))
            self.pending_seed = self.verify_seeds[int(accepted)]
            return self.pending_seed

    class Session:
        position = 17
        backend = "hip_gfx1100"

        def verify_target_block_native_cycle(self, input_token_ids, **kwargs):
            calls.append(("verify", tuple(int(token) for token in input_token_ids), dict(kwargs)))
            self.position = 19
            return SimpleNamespace(
                input_token_ids=[101, 201, 202],
                token_ids=[201, 909],
                accepted_draft_tokens=1,
                commit_row=1,
                commit_token=201,
                commit_position=18,
                next_token=909,
                full_accept=False,
                start_position=17,
                end_position=19,
                hidden_seed_rows_ptr=0xB000,
                hidden_seed_row_count=3,
                hidden_size=4,
                device_accept_commit=True,
            )

        def mtp_verify_seed(self, row, *, token_id, position, **kwargs):
            return SimpleNamespace(
                token_id=int(token_id),
                position=int(position),
                hidden_ptr=int(kwargs["hidden_seed_base_ptr"]) + int(row) * 16,
                hidden_contract=SimpleNamespace(ready_for_mtp=True, rows=1, hidden_size=4),
            )

    rope_cos = np.ones((64, 4), dtype=np.float32)
    rope_sin = np.zeros((64, 4), dtype=np.float32)
    result = run_qwen35_gguf_native_mtp_cycle(
        Session(),
        Draft(),
        Context(),
        root_token=101,
        root_position=17,
        candidate_budget=2,
        remaining_decode=7,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        draft_key_cache=DeviceBuffer(0xC000, 4096),
        draft_value_cache=DeviceBuffer(0xD000, 4096),
        draft_cache_len=7,
        cycle_id=5,
        transaction_id=6,
        native_proposal_graph=native_proposal_graph,
    )

    assert result.draft_token_ids == (201, 202)
    assert result.output_token_ids == (201, 909)
    assert result.accepted_draft_tokens == 1
    assert result.start_position == 17
    assert result.end_position == 19
    assert result.draft_cache_len_before == 7
    assert result.draft_cache_len_after == 9
    assert result.target_result.device_accept_commit is True
    assert result.proposal_native_graph is (native_proposal_graph and not graph_unsupported)
    assert calls[0][0:2] == (proposal_call, 0xA000)
    assert calls[1] == (
        "verify",
        (101, 201, 202),
        {
            "cycle_id": 5,
            "transaction_id": 6,
            "request_id": 0,
            "bulk_attention_mode": "bulk",
            "use_wmma_prefill": False,
            "capture_linear_state_rows": True,
            "capture_prefill_gdn": False,
            "defer_linear_state_commit": True,
            "device_accept_commit": True,
            "remaining_decode": 7,
            "fallback": False,
            # The greedy row must say so explicitly: the sampled accept route
            # is a separate graph and this cycle resolved none for it.
            "sampled_accept": False,
            "sampled_accept_state": None,
        },
    )
    assert calls[2] == ("record_verify_seeds", (0xB000, 0xB010))
    assert calls[3] == ("accept_seed", 1)
    assert calls[4] == ("commit_mtp_kv", 0xB000, (201,), (18,), 8)


def test_device_proposal_handoff_stages_both_token_metadata_columns() -> None:
    calls: list[tuple[object, ...]] = []

    class Runtime:
        def stream_wait_event(self, stream, event):
            calls.append(("wait", int(stream), int(event)))

        def memcpy_async(self, dst, src, nbytes, kind, stream):
            calls.append(
                (
                    "copy",
                    int(dst),
                    int(src),
                    int(nbytes),
                    int(kind),
                    int(stream),
                )
            )

    native_cycle_mod._enqueue_device_proposal_handoff(
        runtime=Runtime(),
        stream=0x1000,
        dynamic_metadata_ptr=0x2000,
        result_payload_ptr=0x3000,
        proposal_result_ptr=0x4000,
        proposal_result_nbytes=24,
        proposal_event=0x5000,
        proposal_budget=3,
        target_rows=4,
    )

    assert calls[0] == ("wait", 0x1000, 0x5000)
    assert calls[1:7] == [
        ("copy", 0x2000 + 40, 0x4000, 4, int(HipMemcpyKind.DEVICE_TO_DEVICE), 0x1000),
        ("copy", 0x2000 + 48, 0x4000, 4, int(HipMemcpyKind.DEVICE_TO_DEVICE), 0x1000),
        ("copy", 0x2000 + 80, 0x4008, 4, int(HipMemcpyKind.DEVICE_TO_DEVICE), 0x1000),
        ("copy", 0x2000 + 88, 0x4008, 4, int(HipMemcpyKind.DEVICE_TO_DEVICE), 0x1000),
        ("copy", 0x2000 + 120, 0x4010, 4, int(HipMemcpyKind.DEVICE_TO_DEVICE), 0x1000),
        ("copy", 0x2000 + 128, 0x4010, 4, int(HipMemcpyKind.DEVICE_TO_DEVICE), 0x1000),
    ]
    payload_start = native_cycle_mod.ACCEPT_PACKED_PAYLOAD_FIELDS + 1 + 8
    assert calls[7] == (
        "copy",
        0x3000 + payload_start * 4,
        0x4000,
        24,
        int(HipMemcpyKind.DEVICE_TO_DEVICE),
        0x1000,
    )


def test_fp16_n2_target_uses_eager_selected_commit_before_graph_capture() -> None:
    session = SimpleNamespace(
        _specdec2_execution_profile_manifest_sha256="production-manifest",
        _specdec2_recurrent_state_dtype="fp16",
        last_native_spec_target_submitted=True,
        last_native_spec_target_fallback_reason=None,
        last_native_spec_target_capture_ms=1.0,
        last_native_spec_target_submit_ms=1.0,
        last_native_spec_target_readback_ms=1.0,
    )
    eager = object()
    session.verify_target_block = lambda tokens, **kwargs: (
        eager
        if tuple(tokens) == (1, 2, 3)
        and kwargs["capture_linear_state_rows"]
        and kwargs["defer_linear_state_commit"]
        else None
    )

    actual = native_cycle_mod.verify_qwen35_gguf_native_b2_target(
        session,
        (1, 2, 3),
        fallback=True,
        capture_linear_state_rows=True,
        defer_linear_state_commit=True,
        device_accept_commit=True,
        remaining_decode=3,
    )

    assert actual is eager
    assert not session.last_native_spec_target_submitted
    assert session.last_native_spec_target_fallback_reason == (
        "FP16 recurrent state keeps target verify on the eager owner"
    )


def test_native_target_graph_key_separates_profile_manifest_and_state_dtype() -> None:
    common = {
        "bulk_attention_mode": "native",
        "use_wmma_prefill": False,
        "capture_linear_state_rows": True,
        "capture_prefill_gdn": False,
        "capture_pre_output_norm_hidden": True,
        "capture_prefill_gdn": False,
        "defer_linear_state_commit": True,
        "device_accept_commit": True,
    }

    strict = native_cycle_mod._native_target_configuration_key(
        **common,
        execution_profile_manifest_sha256="strict-manifest",
        recurrent_state_dtype="fp32",
    )
    production = native_cycle_mod._native_target_configuration_key(
        **common,
        execution_profile_manifest_sha256="production-manifest",
        recurrent_state_dtype="fp16",
    )

    assert strict != production
    assert "strict-manifest" in strict and "fp32" in strict
    assert "production-manifest" in production and "fp16" in production


@pytest.mark.parametrize(
    ("rows", "position", "remaining_decode", "expected_reason"),
    [
        (2, 1021, 2, None),
        (2, 1022, 2, "target_graph_context_bucket_miss"),
        (3, 1020, 3, None),
        (3, 1021, 3, "target_graph_context_bucket_miss"),
        (4, 1019, 4, None),
        (4, 1020, 4, "target_graph_context_bucket_miss"),
        (4, 1019, 3, None),
        (4, 1019, 1, None),
        (4, 1019, 0, "target_graph_output_room_miss"),
    ],
)
def test_native_target_graph_launch_eligibility_covers_live_context_and_output_room(
    monkeypatch,
    rows: int,
    position: int,
    remaining_decode: int,
    expected_reason: str | None,
) -> None:
    session = SimpleNamespace(position=position)
    monkeypatch.setattr(
        native_cycle_mod,
        "_native_target_binding_signature",
        lambda _session: (0xCAFE,),
    )
    graph = native_cycle_mod.Qwen35GGUFNativeB2TargetGraph.__new__(
        native_cycle_mod.Qwen35GGUFNativeB2TargetGraph
    )
    graph.closed = False
    graph.session = session
    graph.rows = rows
    graph.context_limit = 1023
    graph.device_accept_commit = True
    graph.configuration_key = native_cycle_mod._native_target_configuration_key(
        bulk_attention_mode="native",
        use_wmma_prefill=False,
        capture_linear_state_rows=True,
        capture_prefill_gdn=False,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
        device_accept_commit=True,
    )
    graph.binding_signature = (0xCAFE,)

    reason = graph.launch_ineligibility_reason(
        session,
        position=position,
        rows=rows,
        remaining_decode=remaining_decode,
        bulk_attention_mode="native",
        use_wmma_prefill=False,
        capture_linear_state_rows=True,
        capture_prefill_gdn=False,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
        device_accept_commit=True,
    )

    assert reason == expected_reason
    assert graph.can_launch(
        session,
        position=position,
        rows=rows,
        remaining_decode=remaining_decode,
        bulk_attention_mode="native",
        use_wmma_prefill=False,
        capture_linear_state_rows=True,
        capture_prefill_gdn=False,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
        device_accept_commit=True,
    ) is (expected_reason is None)


def test_native_target_graph_rejects_proposal_cursor_drift_before_submit(
    monkeypatch,
) -> None:
    session = SimpleNamespace(position=18)
    monkeypatch.setattr(
        native_cycle_mod,
        "_native_target_binding_signature",
        lambda _session: (0xCAFE,),
    )

    class Launcher:
        def launch(self, *_args, **_kwargs):
            raise AssertionError("cursor drift must fail before target graph submission")

    graph = native_cycle_mod.Qwen35GGUFNativeB2TargetGraph.__new__(
        native_cycle_mod.Qwen35GGUFNativeB2TargetGraph
    )
    graph.closed = False
    graph.session = session
    graph.binding_signature = (0xCAFE,)
    graph.device_accept_commit = True
    graph.rows = 4
    graph.context_limit = 1023
    graph.launcher = Launcher()
    proposal = SimpleNamespace(
        budget=3,
        request_id=7,
        root_token=101,
        root_position=17,
        result_ptr=0x1000,
        result_nbytes=24,
        completion_event=0x2000,
    )

    with pytest.raises(ValueError, match="root position drifted"):
        graph.launch(
            cycle_id=5,
            transaction_id=6,
            request_id=7,
            remaining_decode=4,
            device_proposal=proposal,
        )


def test_native_target_context_miss_falls_back_eager_with_stable_reason() -> None:
    session = _FallbackSession()
    session.position = 1020

    class Graph:
        closed = False

        def compatible_with(self, _session, **_kwargs) -> bool:
            return True

        def launch(self, *_args, **_kwargs):
            raise NativeSpecTargetGraphUnsupportedError(
                "target_graph_context_bucket_miss"
            )

        def close(self) -> None:
            raise AssertionError("a clean context miss must keep the short graph cached")

    session._native_spec_b3_target_graph_n2 = Graph()

    result = verify_qwen35_gguf_native_b2_target(
        session,
        [1, 2, 3, 4],
        fallback=True,
        bulk_attention_mode="native",
        capture_linear_state_rows=True,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
        device_accept_commit=True,
        remaining_decode=4,
    )

    assert result.token_ids == [7, 8]
    assert (
        session.last_native_spec_target_fallback_reason
        == "target_graph_context_bucket_miss"
    )
    assert session._native_spec_b3_target_graph_n2.closed is False
    assert session.calls == [
        (
            (1, 2, 3, 4),
            {
                "bulk_attention_mode": "native",
                "use_wmma_prefill": False,
                "capture_linear_state_rows": True,
                "capture_prefill_gdn": False,
                "defer_linear_state_commit": True,
                "capture_pre_output_norm_hidden": True,
            },
        )
    ]


def test_device_proposal_handoff_rechecks_context_before_target_launch() -> None:
    proposal = SimpleNamespace(budget=3, request_id=7, root_position=1020)
    launches: list[object] = []

    class Graph:
        closed = False

        def compatible_with(self, _session, **_kwargs) -> bool:
            return True

        def launch_ineligibility_reason(self, _session, **_kwargs) -> str:
            return "target_graph_context_bucket_miss"

        def launch(self, **kwargs):
            launches.append(kwargs)
            raise AssertionError("context-ineligible target graph must not launch")

        def close(self) -> None:
            raise AssertionError("a clean context miss must not destroy the cached short graph")

    session = SimpleNamespace(
        position=1020,
        _native_spec_b3_target_graph_n2=Graph(),
        last_native_spec_target_submitted=True,
        last_native_spec_target_fallback_reason=None,
        last_native_spec_target_capture_ms=1.0,
        last_native_spec_target_submit_ms=2.0,
        last_native_spec_target_readback_ms=3.0,
    )

    with pytest.raises(
        NativeSpecTargetGraphUnsupportedError,
        match="target_graph_context_bucket_miss",
    ):
        verify_qwen35_gguf_native_target_from_device_proposal(
            session,
            proposal,
            cycle_id=5,
            transaction_id=6,
            request_id=7,
            remaining_decode=4,
        )

    assert launches == []
    assert session.last_native_spec_target_submitted is False
    assert (
        session.last_native_spec_target_fallback_reason
        == "target_graph_context_bucket_miss"
    )


def test_device_proposal_handoff_requires_and_launches_only_a_cached_n2_graph() -> None:
    proposal = SimpleNamespace(budget=3, request_id=7, root_position=17)
    launches: list[dict[str, object]] = []

    class Graph:
        closed = False

        def compatible_with(self, _session, **kwargs) -> bool:
            assert kwargs["device_accept_commit"] is True
            assert kwargs["bulk_attention_mode"] == "native"
            return True

        def launch_ineligibility_reason(self, _session, **_kwargs):
            return None

        def launch(self, input_token_ids=None, **kwargs):
            assert input_token_ids is None
            launches.append(dict(kwargs))
            return "retired"

    session = SimpleNamespace(
        position=17,
        _native_spec_b3_target_graph_n2=Graph(),
        last_native_spec_target_submitted=True,
        last_native_spec_target_fallback_reason="stale",
        last_native_spec_target_capture_ms=1.0,
        last_native_spec_target_submit_ms=2.0,
        last_native_spec_target_readback_ms=3.0,
    )

    result = verify_qwen35_gguf_native_target_from_device_proposal(
        session,
        proposal,
        cycle_id=5,
        transaction_id=6,
        request_id=7,
        remaining_decode=9,
    )

    assert result == "retired"
    assert launches == [
        {
            "cycle_id": 5,
            "transaction_id": 6,
            "request_id": 7,
            "remaining_decode": 9,
            "device_proposal": proposal,
        }
    ]
    assert session.last_native_spec_target_capture_ms == 0.0
    missing = SimpleNamespace(
        last_native_spec_target_submitted=False,
        last_native_spec_target_fallback_reason=None,
        last_native_spec_target_capture_ms=0.0,
        last_native_spec_target_submit_ms=0.0,
        last_native_spec_target_readback_ms=0.0,
    )
    with pytest.raises(NativeSpecTargetGraphUnsupportedError, match="cached N2"):
        verify_qwen35_gguf_native_target_from_device_proposal(
            missing,
            proposal,
            request_id=7,
            remaining_decode=9,
        )


@pytest.mark.parametrize('budget', [1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize('sampled', [False, True])
def test_native_target_graph_close_unregisters_before_unpin(budget, sampled) -> None:
    events: list[object] = []

    class Pool:
        def pin(self, block_ids) -> None:
            events.append(("pin", tuple(block_ids)))

        def unpin(self, block_ids) -> None:
            events.append(("unpin", tuple(block_ids)))

    allocation = SimpleNamespace(block_ids=(1, 2))
    pool = Pool()
    session = SimpleNamespace(
        runtime=SimpleNamespace(
            graph_exec_destroy=lambda handle: events.append(("graph_exec_destroy", handle)),
            graph_destroy=lambda handle: events.append(("graph_destroy", handle)),
            stream_destroy=lambda handle: events.append(("stream_destroy", handle)),
        ),
        _graph_lifetime=Qwen35GGUFGraphLifetime(),
    )
    session._unpin_device_kv_graph = lambda graph: session._graph_lifetime.unpin(
        graph, allocation=allocation, pool=pool
    )
    graph = object.__new__(native_cycle_mod.Qwen35GGUFNativeB2TargetGraph)
    graph.session = session
    graph.graph_exec = 0xA0
    graph.graph = 0xB0
    graph.stream = 0xC0
    graph.sampled_workspace = None
    graph.workspace = SimpleNamespace(free=lambda: events.append("workspace.free"))
    graph.closed = False
    alias = f'_native_spec_b{budget}_target_graph_n2' + ('_sampled' if sampled else '')
    setattr(session, alias, graph)
    key = (budget, True, 256, sampled)
    session._native_spec_target_graphs = {key: graph}
    session._graph_lifetime.register(graph)
    session._graph_lifetime.pin(graph, allocation=allocation, pool=pool)
    events.clear()

    graph.close()
    graph.close()

    assert getattr(session, alias) is None
    assert session._native_spec_target_graphs == {}
    assert graph.closed is True
    assert session._graph_lifetime.decode_graphs() == ()
    assert session._graph_lifetime.pinned_graphs() == ()
    assert events == [
        ("graph_exec_destroy", 0xA0),
        ("graph_destroy", 0xB0),
        ("stream_destroy", 0xC0),
        "workspace.free",
        ("unpin", (1, 2)),
    ]


@pytest.mark.parametrize("failure", ["graph_launch", "graph_readback"])
def test_rf3_target_graph_failure_closes_owner_without_eager_replay(failure: str) -> None:
    session = _FallbackSession()
    session.position = 17

    class Graph:
        closed = False

        def compatible_with(self, _session, **_kwargs) -> bool:
            return True

        def launch(self, *_args, **_kwargs):
            raise RuntimeError(failure)

        def close(self) -> None:
            self.closed = True

    graph = Graph()
    session._native_spec_b3_target_graph = graph

    with pytest.raises(RuntimeError, match=failure):
        verify_qwen35_gguf_native_b2_target(session, [1, 2, 3, 4])

    assert graph.closed is True
    assert session.calls == []


def test_rf3_target_graph_capture_allocation_failure_has_no_eager_replay(monkeypatch) -> None:
    session = _FallbackSession()
    session.position = 17
    monkeypatch.setattr(
        native_cycle_mod,
        "capture_qwen35_gguf_native_b2_target_graph",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(MemoryError("injected allocation")),
    )

    with pytest.raises(MemoryError, match="injected allocation"):
        verify_qwen35_gguf_native_b2_target(session, [1, 2, 3, 4])

    assert session.calls == []
    assert session._native_spec_target_graphs == {}


def test_native_b2_target_reuses_one_dynamic_graph_across_cycles(monkeypatch) -> None:
    session = _FallbackSession()
    launches: list[tuple[tuple[int, ...], int, int, int]] = []
    captures: list[tuple[int, ...]] = []

    class FakeReusableGraph:
        closed = False

        def compatible_with(self, _session, **_kwargs) -> bool:
            return True

        def launch(
            self,
            input_token_ids,
            *,
            cycle_id: int,
            transaction_id: int,
            request_id: int,
        ):
            launches.append(
                (
                    tuple(int(token) for token in input_token_ids),
                    int(cycle_id),
                    int(transaction_id),
                    int(request_id),
                )
            )
            return SimpleNamespace(token_ids=[7, 8, 9])

    graph = FakeReusableGraph()

    def fake_capture(_session, input_token_ids, **_kwargs):
        captures.append(tuple(int(token) for token in input_token_ids))
        return graph

    monkeypatch.setattr(
        "hipengine.runtime.gguf_native_spec_cycle.capture_qwen35_gguf_native_b2_target_graph",
        fake_capture,
    )

    first = verify_qwen35_gguf_native_b2_target(
        session,
        [1, 2, 3],
        cycle_id=4,
        transaction_id=5,
        request_id=6,
    )
    second = verify_qwen35_gguf_native_b2_target(
        session,
        [4, 5, 6],
        cycle_id=7,
        transaction_id=8,
        request_id=9,
    )
    short = verify_qwen35_gguf_native_b2_target(session, [7])

    assert first.token_ids == second.token_ids == [7, 8, 9]
    assert short.token_ids == [7, 8]
    assert captures == [(1, 2, 3)]
    assert launches == [
        ((1, 2, 3), 4, 5, 6),
        ((4, 5, 6), 7, 8, 9),
    ]
    assert session.calls == [
        (
            (7,),
            {
                "bulk_attention_mode": "bulk",
                "use_wmma_prefill": False,
                "capture_linear_state_rows": False,
                "capture_prefill_gdn": False,
                "defer_linear_state_commit": False,
            },
        )
    ]
    assert session._native_spec_b2_target_graph is graph
    assert graph.closed is False


def test_rf2_context_bucket_selection_is_power_of_two_and_capability_bounded(
    monkeypatch,
) -> None:
    from hipengine.runtime import qwen35_gguf_runner as runner_module

    monkeypatch.setattr(
        runner_module,
        "_gguf_prefill_device_metadata_enabled",
        lambda *, backend, prompt_tokens: backend == "hip_gfx1151"
        and int(prompt_tokens) <= 4096,
    )
    session = SimpleNamespace(
        position=0,
        backend="hip_gfx1151",
        scratch=SimpleNamespace(max_positions=65544),
    )

    assert native_cycle_mod._native_target_graph_context_limit(session, rows=1023) == 1023
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=1024) is None
    session.position = 1020
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) is None
    session.position = 1024
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) == 1280
    session.position = 1278
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) is None
    session.position = 2044
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) == 2048
    session.position = 4092
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) == 4096
    session.position = 4093
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) is None


def test_unknown_model_keeps_existing_context_policy() -> None:
    session = SimpleNamespace(
        position=92,
        backend="hip_gfx1100",
        scratch=SimpleNamespace(max_positions=1024, block_size=256),
    )

    assert native_cycle_mod._native_target_graph_context_limit(session, rows=3) == 95
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) is None


def test_rf2_context_bucket_respects_split_kernel_family_boundary(monkeypatch) -> None:
    from hipengine.runtime import qwen35_gguf_runner as runner_module

    generic = object()
    grouped = object()
    monkeypatch.setattr(
        runner_module,
        "_gguf_prefill_device_metadata_enabled",
        lambda *, backend, prompt_tokens: int(prompt_tokens) <= 4096,
    )
    monkeypatch.setattr(
        runner_module,
        "_gguf_full_attention_split_gate_bf16_fn",
        lambda _config, *, active_context, **_kwargs: (
            generic if int(active_context) < 4096 else grouped
        ),
    )
    session = SimpleNamespace(
        position=4091,
        backend="hip_gfx1151",
        scratch=SimpleNamespace(max_positions=65544, block_size=256),
        runner=SimpleNamespace(weights=SimpleNamespace(config=object())),
    )

    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) == 4095
    session.position = 4092
    assert native_cycle_mod._native_target_graph_context_limit(session, rows=4) is None


def test_rf2_target_graph_cache_separates_short_and_split_k_context_buckets(
    monkeypatch,
) -> None:
    from hipengine.runtime import qwen35_gguf_runner as runner_module

    monkeypatch.setattr(
        runner_module,
        "_gguf_prefill_device_metadata_enabled",
        lambda *, backend, prompt_tokens: int(prompt_tokens) <= 4096,
    )
    session = _FallbackSession()
    session.position = 1019
    session.backend = "hip_gfx1151"
    session.scratch = SimpleNamespace(max_positions=4096)
    captures: list[int] = []
    launches: list[tuple[int, int]] = []

    class Graph:
        closed = False

        def __init__(self, context_limit: int) -> None:
            self.context_limit = int(context_limit)

        def compatible_with(self, _session, *, context_limit, **_kwargs) -> bool:
            return int(context_limit) == self.context_limit

        def launch(self, input_token_ids, **_kwargs):
            launches.append((self.context_limit, int(session.position)))
            session.position += len(tuple(input_token_ids))
            return SimpleNamespace(token_ids=[7, 8, 9, 10])

        def close(self) -> None:
            self.closed = True

    def capture(_session, _tokens, *, context_limit, **_kwargs):
        captures.append(int(context_limit))
        return Graph(int(context_limit))

    monkeypatch.setattr(native_cycle_mod, "capture_qwen35_gguf_native_b2_target_graph", capture)

    first = verify_qwen35_gguf_native_b2_target(
        session,
        [1, 2, 3, 4],
        bulk_attention_mode="native",
        capture_linear_state_rows=True,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
    )
    session.position = 1020
    second = verify_qwen35_gguf_native_b2_target(
        session,
        [5, 6, 7, 8],
        bulk_attention_mode="native",
        capture_linear_state_rows=True,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
    )
    session.position = 1024
    third = verify_qwen35_gguf_native_b2_target(
        session,
        [9, 10, 11, 12],
        bulk_attention_mode="native",
        capture_linear_state_rows=True,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
    )
    session.position = 1100
    fourth = verify_qwen35_gguf_native_b2_target(
        session,
        [13, 14, 15, 16],
        bulk_attention_mode="native",
        capture_linear_state_rows=True,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
    )

    assert first.token_ids == third.token_ids == fourth.token_ids == [7, 8, 9, 10]
    assert second.token_ids == [7, 8]
    assert captures == [1023, 1280]
    assert launches == [(1023, 1019), (1280, 1024), (1280, 1100)]
    # The cache key carries the sampled-accept bit beside the row count, the
    # device accept/commit bit and the context bucket, so a sampled graph can
    # never be handed to a greedy row; these are the greedy entries. The final
    # tuple identifies auxiliary capture layers (empty for these requests).
    assert sorted(session._native_spec_target_graphs) == [
        (3, False, 1023, False, ()),
        (3, False, 1280, False, ()),
    ]
    assert session.last_native_spec_target_fallback_reason is None
    assert session.calls == [
        (
            (5, 6, 7, 8),
            {
                "bulk_attention_mode": "native",
                "use_wmma_prefill": False,
                "capture_linear_state_rows": True,
                "capture_prefill_gdn": False,
                "defer_linear_state_commit": True,
                "capture_pre_output_norm_hidden": True,
            },
        )
    ]


def test_rf2_target_graph_cache_evicts_and_closes_oldest_owner() -> None:
    closed: list[int] = []

    class Graph:
        def __init__(self, index: int) -> None:
            self.index = index

        def close(self) -> None:
            closed.append(self.index)

    session = SimpleNamespace(_native_spec_target_graphs={})
    for index in range(native_cycle_mod._NATIVE_TARGET_GRAPH_CACHE_MAX_ENTRIES + 1):
        native_cycle_mod._cache_native_target_graph(
            session,
            (3, True, 1023 + index),
            Graph(index),
        )

    assert closed == [0]
    assert len(session._native_spec_target_graphs) == native_cycle_mod._NATIVE_TARGET_GRAPH_CACHE_MAX_ENTRIES
    assert (3, True, 1023) not in session._native_spec_target_graphs


def test_native_b3_target_reuses_one_dynamic_native_graph_across_positions(monkeypatch) -> None:
    session = _FallbackSession()
    session.position = 17
    launches: list[tuple[tuple[int, ...], int]] = []
    captures: list[tuple[int, ...]] = []

    class FakeReusableGraph:
        closed = False

        def compatible_with(self, _session, **kwargs) -> bool:
            return (
                kwargs["bulk_attention_mode"] == "native"
                and kwargs["capture_pre_output_norm_hidden"] is True
            )

        def launch(self, input_token_ids, **_kwargs):
            tokens = tuple(int(token) for token in input_token_ids)
            launches.append((tokens, int(session.position)))
            session.position += len(tokens)
            return SimpleNamespace(token_ids=[7, 8, 9, 10])

    graph = FakeReusableGraph()

    def fake_capture(_session, input_token_ids, **kwargs):
        assert kwargs["bulk_attention_mode"] == "native"
        assert kwargs["capture_pre_output_norm_hidden"] is True
        captures.append(tuple(int(token) for token in input_token_ids))
        return graph

    monkeypatch.setattr(
        "hipengine.runtime.gguf_native_spec_cycle.capture_qwen35_gguf_native_b2_target_graph",
        fake_capture,
    )

    first = verify_qwen35_gguf_native_b2_target(
        session,
        [1, 2, 3, 4],
        bulk_attention_mode="native",
        capture_linear_state_rows=True,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
    )
    second = verify_qwen35_gguf_native_b2_target(
        session,
        [5, 6, 7, 8],
        bulk_attention_mode="native",
        capture_linear_state_rows=True,
        capture_pre_output_norm_hidden=True,
        defer_linear_state_commit=True,
    )

    assert first.token_ids == second.token_ids == [7, 8, 9, 10]
    assert captures == [(1, 2, 3, 4)]
    assert launches == [((1, 2, 3, 4), 17), ((5, 6, 7, 8), 21)]
    assert session.calls == []
    assert session._native_spec_b3_target_graph is graph


def test_native_linear_chain_scheduler_stages_all_rows_once(monkeypatch) -> None:
    from hipengine.loading.qwen35_gguf import LINEAR_ATTENTION
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFFullStackRunner

    runner = object.__new__(Qwen35GGUFFullStackRunner)
    runner.weights = SimpleNamespace(
        config=SimpleNamespace(hidden_size=16, is_moe=False)
    )
    runner.runtime = SimpleNamespace()
    calls: list[tuple[object, ...]] = []

    def staged(*args, **kwargs):
        calls.append(("staged", *args, kwargs))

    def scalar(*args, **kwargs):
        calls.append(("scalar", *args, kwargs))

    def ffn(*args, **kwargs):
        calls.append(("ffn", *args, kwargs))

    monkeypatch.setattr(
        runner,
        "_run_linear_attention_attn_chain_rows_exact",
        staged,
        raising=False,
    )
    monkeypatch.setattr(runner, "_run_linear_attention_attn_only", scalar)
    monkeypatch.setattr(runner, "_run_post_attention_ffn_rows", ffn)
    scratch = SimpleNamespace(attn_out=SimpleNamespace(ptr=0x5000))
    decode_scratch = SimpleNamespace()

    runner._run_native_attention_bulk_ffn_layer_rows(
        7,
        LINEAR_ATTENTION,
        0x1000,
        0x2000,
        scratch,
        rows=4,
        decode_scratch=decode_scratch,
        start_position=11,
        commit_final_linear_state=False,
        hidden_f32_ptr=0x3000,
        out_f32_ptr=0x4000,
    )

    assert [call[0] for call in calls] == ["staged", "ffn"]
    staged_call = calls[0]
    assert staged_call[1:5] == (7, 0x1000, 0x5000, scratch)
    assert staged_call[-1]["rows"] == 4
    assert staged_call[-1]["decode_scratch"] is decode_scratch
    assert staged_call[-1]["commit_final_linear_state"] is False
    assert staged_call[-1]["hidden_f32_ptr"] == 0x3000

    calls.clear()
    runner.weights.config.is_moe = True
    runner._run_native_attention_bulk_ffn_layer_rows(
        7,
        LINEAR_ATTENTION,
        0x1000,
        0x2000,
        scratch,
        rows=4,
        decode_scratch=decode_scratch,
    )
    assert [call[0] for call in calls] == ["scalar"] * 4 + ["ffn"]

    calls.clear()
    runner.weights.config.is_moe = False
    runner._run_native_attention_bulk_ffn_layer_rows(
        7,
        LINEAR_ATTENTION,
        0x1000,
        0x2000,
        scratch,
        rows=1,
        decode_scratch=decode_scratch,
    )
    assert [call[0] for call in calls] == ["scalar", "ffn"]


@pytest.mark.parametrize("is_moe,start", [(False, 1020), (True, 128)])
def test_scalarized_native_attention_captures_initial_state_before_mutation(
    monkeypatch, is_moe, start,
):
    from hipengine.loading.qwen35_gguf import LINEAR_ATTENTION
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFFullStackRunner

    runner = object.__new__(Qwen35GGUFFullStackRunner)
    runner.weights = SimpleNamespace(config=SimpleNamespace(hidden_size=16, is_moe=is_moe))
    calls = []
    state = {0x1000: 11, 0x2000: 22}

    def copy(dst, src, nbytes, kind, stream):
        assert kind == HipMemcpyKind.DEVICE_TO_DEVICE
        state[dst] = state[src]
        calls.append(("copy", dst, src, nbytes, stream))

    def mutate(*_args, **_kwargs):
        state[0x1000] += 1
        state[0x2000] += 1
        calls.append(("mutate",))

    runner.runtime = SimpleNamespace(memcpy_async=copy)
    monkeypatch.setattr(runner, "_run_linear_attention_attn_only", mutate)
    monkeypatch.setattr(runner, "_run_post_attention_ffn_rows", lambda *_a, **_kw: None)
    owner = SimpleNamespace(
        layer_conv_states=(DeviceBuffer(0x1000, 64),),
        layer_recurrent_states=(DeviceBuffer(0x2000, 512),),
    )
    runner._run_native_attention_bulk_ffn_layer_rows(
        0, LINEAR_ATTENTION, 0x7000, 0x8000,
        SimpleNamespace(attn_out=SimpleNamespace(ptr=0x9000)),
        rows=4, decode_scratch=owner, start_position=start,
        initial_state_snapshot=(DeviceBuffer(0x3000, 64), DeviceBuffer(0x4000, 512)),
        commit_final_linear_state=False, stream=9,
    )
    assert calls[:2] == [
        ("copy", 0x3000, 0x1000, 64, 9),
        ("copy", 0x4000, 0x2000, 512, 9),
    ]
    assert state == {0x1000: 15, 0x2000: 26, 0x3000: 11, 0x4000: 22}


def test_native_long_context_serializes_dense_ffn_rows(monkeypatch) -> None:
    from hipengine.loading.qwen35_gguf import LINEAR_ATTENTION
    from hipengine.runtime import qwen35_gguf_runner as qgr
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFFullStackRunner

    runner = object.__new__(Qwen35GGUFFullStackRunner)
    runner.weights = SimpleNamespace(
        config=SimpleNamespace(hidden_size=16, is_moe=False)
    )
    runner.runtime = SimpleNamespace()
    calls: list[tuple[object, ...]] = []
    dispatch_states: list[bool] = []

    monkeypatch.setattr(
        runner,
        "_run_linear_attention_attn_chain_rows_exact",
        lambda *args, **kwargs: calls.append(("attention", args, kwargs)),
        raising=False,
    )

    def attention(*args, **kwargs):
        dispatch_states.append(qgr.gguf_native_batch_decode_enabled())
        calls.append(("attention", args, kwargs))

    def ffn(*args, **kwargs):
        dispatch_states.append(qgr.gguf_native_batch_decode_enabled())
        calls.append(("ffn", args, kwargs))

    monkeypatch.setattr(runner, "_run_linear_attention_attn_only", attention)
    monkeypatch.setattr(runner, "_run_post_attention_ffn_rows", ffn)
    monkeypatch.setattr(
        qgr,
        "_use_gguf_full_attention_split_decode",
        lambda context: int(context) >= 1024,
    )
    scratch = SimpleNamespace(attn_out=SimpleNamespace(ptr=0x5000))

    with qgr.native_batch_decode_session(True):
        runner._run_native_attention_bulk_ffn_layer_rows(
            46,
            LINEAR_ATTENTION,
            0x1000,
            0x2000,
            scratch,
            rows=4,
            decode_scratch=SimpleNamespace(),
            start_position=1020,
            hidden_f32_ptr=0x3000,
            out_f32_ptr=0x4000,
        )

    assert [call[0] for call in calls] == [
        "attention",
        "attention",
        "attention",
        "attention",
        "ffn",
        "ffn",
        "ffn",
        "ffn",
    ]
    ffn_calls = calls[4:]
    assert [call[1][1:4] for call in ffn_calls] == [
        (0x1000 + row * 32, 0x5000 + row * 32, 0x2000 + row * 32)
        for row in range(4)
    ]
    assert all(call[2]["rows"] == 1 for call in ffn_calls)
    assert [call[2]["hidden_f32_ptr"] for call in ffn_calls] == [
        0x3000 + row * 64 for row in range(4)
    ]
    assert [call[2]["out_f32_ptr"] for call in ffn_calls] == [
        0x4000 + row * 64 for row in range(4)
    ]
    assert dispatch_states == [False] * 8


def test_native_staged_linear_rows_long_is_env_gated(monkeypatch) -> None:
    """Staged dense linear rows above the split gate need the admission flag.

    Long-context dense linear rows keep the row-wise c1 strict route by
    default, take the staged chain only under
    ``HIPENGINE_GGUF_STAGED_LINEAR_ROWS_LONG``, and never change short-context
    or single-row dispatch.
    """

    from hipengine.loading.qwen35_gguf import LINEAR_ATTENTION
    from hipengine.runtime import qwen35_gguf_runner as qgr
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFFullStackRunner

    runner = object.__new__(Qwen35GGUFFullStackRunner)
    runner.weights = SimpleNamespace(
        config=SimpleNamespace(hidden_size=16, is_moe=False)
    )
    runner.runtime = SimpleNamespace()
    calls: list[tuple[object, ...]] = []

    def staged(*args, **kwargs):
        calls.append(("staged", args, kwargs))

    def scalar(*args, **kwargs):
        calls.append(("scalar", args, kwargs))

    def ffn(*args, **kwargs):
        calls.append(("ffn", args, kwargs))

    monkeypatch.setattr(
        runner,
        "_run_linear_attention_attn_chain_rows_exact",
        staged,
        raising=False,
    )
    monkeypatch.setattr(runner, "_run_linear_attention_attn_only", scalar)
    monkeypatch.setattr(runner, "_run_post_attention_ffn_rows", ffn)
    monkeypatch.setattr(
        qgr,
        "_use_gguf_full_attention_split_decode",
        lambda context: int(context) >= 1024,
    )
    monkeypatch.delenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, raising=False)
    scratch = SimpleNamespace(attn_out=SimpleNamespace(ptr=0x5000))
    decode_scratch = SimpleNamespace()

    def run(rows: int, start_position: int) -> None:
        runner._run_native_attention_bulk_ffn_layer_rows(
            46,
            LINEAR_ATTENTION,
            0x1000,
            0x2000,
            scratch,
            rows=rows,
            decode_scratch=decode_scratch,
            start_position=start_position,
        )

    # Default: one c1 primitive per row, including the FFN.
    run(4, 1020)
    assert [call[0] for call in calls] == ["scalar"] * 4 + ["ffn"] * 4
    assert [call[2]["rows"] for call in calls[4:]] == [1] * 4

    # Admission: one staged chain and one batched FFN across the same rows.
    calls.clear()
    monkeypatch.setenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, "1")
    run(4, 1020)
    assert [call[0] for call in calls] == ["staged", "ffn"]
    assert calls[0][2]["rows"] == 4
    assert calls[0][2]["decode_scratch"] is decode_scratch
    assert calls[1][2]["rows"] == 4

    # Explicit opt-out restores the strict route.
    calls.clear()
    monkeypatch.setenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, "0")
    run(4, 1020)
    assert [call[0] for call in calls] == ["scalar"] * 4 + ["ffn"] * 4

    # Admission never changes short-context rows, which already stage ...
    calls.clear()
    monkeypatch.setenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, "1")
    run(4, 16)
    assert [call[0] for call in calls] == ["staged", "ffn"]

    # ... or single-row decode.
    calls.clear()
    run(1, 1020)
    assert [call[0] for call in calls] == ["scalar", "ffn"]


@pytest.mark.parametrize("end_position", [37, 1023, 1024, 1025, 1536])
@pytest.mark.parametrize("override", [None, "0", "1"])
def test_native_staged_linear_default_and_control_cover_context_transition(
    monkeypatch, end_position, override,
) -> None:
    from hipengine.loading.qwen35_gguf import LINEAR_ATTENTION
    from hipengine.runtime import qwen35_gguf_runner as qgr

    runner = object.__new__(qgr.Qwen35GGUFFullStackRunner)
    runner.backend = "hip_gfx1151"
    runner.weights = SimpleNamespace(
        config=SimpleNamespace(hidden_size=16, is_moe=False),
        file_type_name="MOSTLY_Q4_K_M", artifact_preset_key=None,
    )
    runner.runtime = SimpleNamespace()
    calls = []
    def record(name):
        def call(*args, **kwargs):
            calls.append((name, kwargs))
        return call
    monkeypatch.setattr(runner, "_run_linear_attention_attn_chain_rows_exact", record("staged"))
    monkeypatch.setattr(runner, "_run_linear_attention_attn_only", record("scalar"))
    monkeypatch.setattr(runner, "_run_post_attention_ffn_rows", record("ffn"))
    monkeypatch.setattr(qgr, "_use_gguf_full_attention_split_decode", lambda context: context >= 1024)
    if override is None:
        monkeypatch.delenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, raising=False)
    else:
        monkeypatch.setenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, override)
    runner._run_native_attention_bulk_ffn_layer_rows(
        46, LINEAR_ATTENTION, 0x1000, 0x2000,
        SimpleNamespace(attn_out=SimpleNamespace(ptr=0x5000)),
        rows=4, decode_scratch=SimpleNamespace(), start_position=end_position - 4,
    )
    scalar = end_position >= 1024 and override == "0"
    assert [name for name, _kwargs in calls] == (
        ["scalar"] * 4 + ["ffn"] * 4 if scalar else ["staged", "ffn"]
    )
    assert [kwargs["rows"] for name, kwargs in calls if name == "ffn"] == (
        [1] * 4 if scalar else [4]
    )


def test_native_staged_linear_rows_long_reads_the_backend_capability(monkeypatch) -> None:
    """The admission is a file-type default with an explicit env override.

    A measured default binds only the loader-qualified plain artifact identity
    whose stamp the backend package admits. A preset-bound (UD) or
    unknown-manifest key and an absent stamp keep the row-wise strict route,
    because the default was measured on one pinned plain control.
    """

    from hipengine.runtime import qwen35_gguf_runner as qgr

    monkeypatch.delenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, raising=False)
    monkeypatch.setattr(
        qgr,
        "backend_package_capability",
        lambda backend, name, default=None: (
            frozenset({"mostly_q4_k_m"})
            if name == "GGUF_STAGED_LINEAR_ROWS_LONG_DEFAULT_FILE_TYPES"
            else default
        ),
    )
    enabled = qgr._gguf_staged_linear_rows_long_enabled
    assert enabled("hip_gfx1151", file_type_name="MOSTLY_Q4_K_M") is True
    assert enabled("hip_gfx1151", file_type_name="mostly_q4_k_s") is False
    assert enabled("hip_gfx1151", file_type_name=None) is False
    assert (
        enabled(
            "hip_gfx1151",
            file_type_name="MOSTLY_Q4_K_M",
            artifact_preset_key="ud-q4_k_xl",
        )
        is False
    )

    # An explicit env value wins in either direction, including over the
    # qualification the stamp would otherwise have to satisfy.
    monkeypatch.setenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, "0")
    assert enabled("hip_gfx1151", file_type_name="MOSTLY_Q4_K_M") is False
    monkeypatch.setattr(qgr, "backend_package_capability", lambda *a, **k: ())
    monkeypatch.setenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, "1")
    assert enabled("hip_gfx1151", file_type_name="mostly_q4_k_s") is True


def test_native_staged_linear_rows_long_default_binds_the_measured_artifact(
    monkeypatch,
) -> None:
    """The shipped default admits the measured file type, not every artifact."""

    from hipengine.runtime import qwen35_gguf_runner as qgr

    monkeypatch.delenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, raising=False)
    assert (
        qgr._gguf_staged_linear_rows_long_enabled(
            "hip_gfx1151", file_type_name="MOSTLY_Q4_K_M"
        )
        is True
    )
    assert (
        qgr._gguf_staged_linear_rows_long_enabled(
            "hip_gfx1151", file_type_name="MOSTLY_Q5_K_M"
        )
        is False
    )


def test_native_staged_linear_rows_long_default_admits_the_measured_preset(
    monkeypatch,
) -> None:
    """The shipped default admits the measured UD artifact and nothing wider.

    Plain ``mostly_q4_k_m`` and the UD-Q4_K_M preset on gfx1151 take the staged
    chain. The same stamp with another preset, another stamp with the same
    preset, and every artifact on gfx1100 keep the row-wise strict route.
    """

    from hipengine.runtime import qwen35_gguf_runner as qgr

    monkeypatch.delenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, raising=False)
    enabled = qgr._gguf_staged_linear_rows_long_enabled
    assert (
        enabled(
            "hip_gfx1151",
            file_type_name="MOSTLY_Q4_K_M",
            artifact_preset_key="gguf_ud_q4_k_m",
        )
        is True
    )
    assert (
        enabled(
            "hip_gfx1151",
            file_type_name="MOSTLY_Q4_K_M",
            artifact_preset_key="gguf_ud_q4_k_s",
        )
        is False
    )
    assert (
        enabled(
            "hip_gfx1151",
            file_type_name="MOSTLY_Q4_K_S",
            artifact_preset_key="gguf_ud_q4_k_m",
        )
        is False
    )
    assert (
        enabled(
            "hip_gfx1151", file_type_name=None, artifact_preset_key="gguf_ud_q4_k_m"
        )
        is False
    )
    assert (
        enabled(
            "hip_gfx1100",
            file_type_name="MOSTLY_Q4_K_M",
            artifact_preset_key="gguf_ud_q4_k_m",
        )
        is False
    )
    assert enabled("hip_gfx1100", file_type_name="MOSTLY_Q4_K_M") is False

    # An explicit env value still wins in either direction.
    monkeypatch.setenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, "0")
    assert (
        enabled(
            "hip_gfx1151",
            file_type_name="MOSTLY_Q4_K_M",
            artifact_preset_key="gguf_ud_q4_k_m",
        )
        is False
    )
    monkeypatch.setenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, "1")
    assert (
        enabled(
            "hip_gfx1151",
            file_type_name="MOSTLY_Q4_K_M",
            artifact_preset_key="gguf_ud_q4_k_s",
        )
        is True
    )


def test_native_staged_linear_rows_long_fails_closed_without_a_backend(
    monkeypatch,
) -> None:
    from hipengine.runtime import qwen35_gguf_runner as qgr

    monkeypatch.delenv(qgr._GGUF_STAGED_LINEAR_ROWS_LONG_ENV, raising=False)
    assert (
        qgr._gguf_staged_linear_rows_long_enabled(
            "auto", file_type_name="MOSTLY_Q4_K_M"
        )
        is False
    )


def test_native_full_attention_chain_scheduler_stages_dynamic_dense_rows_once(
    monkeypatch,
) -> None:
    from hipengine.loading.qwen35_gguf import FULL_ATTENTION
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFFullStackRunner

    runner = object.__new__(Qwen35GGUFFullStackRunner)
    runner.weights = SimpleNamespace(
        config=SimpleNamespace(hidden_size=16, is_moe=False)
    )
    runner.runtime = SimpleNamespace()
    calls: list[tuple[object, ...]] = []

    def staged(*args, **kwargs):
        calls.append(("staged", *args, kwargs))

    def scalar(*args, **kwargs):
        calls.append(("scalar", *args, kwargs))

    def ffn(*args, **kwargs):
        calls.append(("ffn", *args, kwargs))

    monkeypatch.setattr(
        runner,
        "_run_full_attention_attn_chain_rows_exact",
        staged,
        raising=False,
    )
    monkeypatch.setattr(runner, "_run_full_attention_attn_only", scalar)
    monkeypatch.setattr(runner, "_run_post_attention_ffn_rows", ffn)
    scratch = SimpleNamespace(
        attn_out=SimpleNamespace(ptr=0x5000), full_attn_split_count=64
    )
    decode_scratch = SimpleNamespace(set_full_attention_position=lambda *_: None)
    row_scratches = tuple(
        SimpleNamespace(
            position_host=np.asarray([11 + row], dtype=np.int64), block_size=256
        )
        for row in range(4)
    )

    runner._run_native_attention_bulk_ffn_layer_rows(
        7,
        FULL_ATTENTION,
        0x1000,
        0x2000,
        scratch,
        rows=4,
        decode_scratch=decode_scratch,
        start_position=11,
        hidden_f32_ptr=0x3000,
        out_f32_ptr=0x4000,
        decode_row_scratches=row_scratches,
        attention_context_limit=768,
    )

    assert [call[0] for call in calls] == ["staged", "ffn"]
    staged_call = calls[0]
    assert staged_call[1:5] == (7, 0x1000, 0x5000, scratch)
    assert staged_call[-1]["rows"] == 4
    assert staged_call[-1]["decode_row_scratches"] is row_scratches
    assert staged_call[-1]["start_position"] == 11
    assert staged_call[-1]["hidden_f32_ptr"] == 0x3000
    assert staged_call[-1]["attention_context_limit"] == 768

    calls.clear()
    runner._run_native_attention_bulk_ffn_layer_rows(
        7,
        FULL_ATTENTION,
        0x1000,
        0x2000,
        scratch,
        rows=4,
        decode_scratch=decode_scratch,
        start_position=11,
    )
    assert [call[0] for call in calls] == ["scalar"] * 4 + ["ffn"]

    calls.clear()
    runner.weights.config.is_moe = True
    runner._run_native_attention_bulk_ffn_layer_rows(
        7,
        FULL_ATTENTION,
        0x1000,
        0x2000,
        scratch,
        rows=4,
        decode_scratch=decode_scratch,
        decode_row_scratches=row_scratches,
    )
    assert [call[0] for call in calls] == ["scalar"] * 4 + ["ffn"]

    calls.clear()
    runner.weights.config.is_moe = False
    runner._run_native_attention_bulk_ffn_layer_rows(
        7,
        FULL_ATTENTION,
        0x1000,
        0x2000,
        scratch,
        rows=1,
        decode_scratch=decode_scratch,
        decode_row_scratches=row_scratches[:1],
    )
    assert [call[0] for call in calls] == ["scalar", "ffn"]


def test_staged_full_attention_batches_shared_cache_only_with_exact_owner(
    monkeypatch,
) -> None:
    from hipengine.core.device import Device
    from hipengine.core.dtype import DType
    from hipengine.core.tensor import Tensor
    from hipengine.kvcache import KVLiveSpans
    from hipengine.runtime import qwen35_gguf_runner as qgr

    class Weight:
        def __init__(self, name: str, ptr: int):
            self.name = name
            self.ptr = ptr
            self.allocations = {
                "qweight": SimpleNamespace(tensor=SimpleNamespace(ptr=ptr + 0x10)),
                "scales": SimpleNamespace(tensor=SimpleNamespace(ptr=ptr + 0x20)),
                "mins": SimpleNamespace(tensor=SimpleNamespace(ptr=ptr + 0x30)),
            }

        def allocation(self, name: str | None = None):
            if name is None:
                return SimpleNamespace(tensor=SimpleNamespace(ptr=self.ptr))
            return self.allocations[name]

        def has_allocation(self, name: str) -> bool:
            return name in self.allocations

    weights = {
        name: Weight(name, 0xA000 + index * 0x100)
        for index, name in enumerate(
            ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output")
        )
    }
    layer = SimpleNamespace(weight=lambda name: weights[name])
    cfg = SimpleNamespace(
        hidden_size=16,
        head_count=2,
        head_count_kv=1,
        key_length=4,
        value_length=4,
        rope_dimension_count=4,
        rms_norm_eps=1.0e-6,
    )
    runner = object.__new__(qgr.Qwen35GGUFFullStackRunner)
    runner.weights = SimpleNamespace(config=cfg, layer=lambda _layer_id: layer)
    runner.runtime = SimpleNamespace()
    runner.backend = "hip_gfx1100"
    runner._gguf_prefill_quant = "gguf_q4_k_m"
    calls: list[tuple[object, ...]] = []

    monkeypatch.setattr(qgr, "resolve", lambda **_kwargs: None)

    monkeypatch.setattr(
        runner,
        "_run_attention_norm_rows",
        lambda **kwargs: calls.append(("norm", kwargs)),
    )
    monkeypatch.setattr(runner, "_cast_library", lambda: "cast-lib")
    monkeypatch.setattr(runner, "_paged_kv_write_library", lambda: "write-lib")
    monkeypatch.setattr(runner, "_paged_attn_decode_library", lambda: "attn-lib")

    def linear(weight, x_ptr, out_ptr, **kwargs):
        calls.append(("linear", weight.name, x_ptr, out_ptr, kwargs["rows"]))

    monkeypatch.setattr(qgr, "launch_gguf_linear", linear)
    monkeypatch.setattr(layer_attn, "launch_gguf_linear", qgr.launch_gguf_linear)
    monkeypatch.setattr(
        qgr,
        "launch_gguf_q4_t16_sidecar_decode",
        lambda *_args, **_kwargs: False,
        raising=False,
    )
    monkeypatch.setattr(
        qgr,
        "qwen35_split_qgate_bf16",
        lambda q, query, gate, rows, *args, **kwargs: calls.append(
            ("split", q, query, gate, rows)
        ),
    )
    monkeypatch.setattr(layer_attn, "qwen35_split_qgate_bf16", qgr.qwen35_split_qgate_bf16)
    monkeypatch.setattr(
        qgr,
        "bf16_to_f32",
        lambda src, dst, count, **kwargs: calls.append(("cast", src, dst, count)),
    )
    monkeypatch.setattr(layer_attn, "bf16_to_f32", qgr.bf16_to_f32)
    monkeypatch.setattr(
        qgr,
        "gguf_qwen35_head_rmsnorm_partial_rotary_positions_f32_weight",
        lambda *args, **kwargs: calls.append(
            ("rotary", args[0], args[1], args[6], args[10], args[15])
        ),
    )
    monkeypatch.setattr(
        qgr,
        "qwen35_write_paged_kv_mixed_value_bf16_spans",
        lambda key, value, key_cache, value_cache, spans, *args, **kwargs: calls.append(
            ("write", key, value, key_cache, value_cache, spans.span_role)
        ),
    )
    monkeypatch.setattr(layer_attn, "qwen35_write_paged_kv_mixed_value_bf16_spans", qgr.qwen35_write_paged_kv_mixed_value_bf16_spans)
    monkeypatch.setattr(
        qgr,
        "qwen35_paged_full_attn_decode_context_bf16_spans",
        lambda query, key_cache, value_cache, context, spans, limit, *args, **kwargs: calls.append(
            ("attn", query, key_cache, value_cache, context, spans.span_role, limit)
        ),
    )
    monkeypatch.setattr(layer_attn, "qwen35_paged_full_attn_decode_context_bf16_spans", qgr.qwen35_paged_full_attn_decode_context_bf16_spans)
    monkeypatch.setattr(
        qgr,
        "qwen35_full_attn_gate_mul_bf16",
        lambda context, gate, gated, width, **kwargs: calls.append(
            ("gate", context, gate, gated, width)
        ),
    )
    monkeypatch.setattr(layer_attn, "qwen35_full_attn_gate_mul_bf16", qgr.qwen35_full_attn_gate_mul_bf16)

    scratch = SimpleNamespace(
        norm=SimpleNamespace(ptr=0x1000),
        full_q=SimpleNamespace(ptr=0x2000),
        full_k=SimpleNamespace(ptr=0x3000),
        full_v=SimpleNamespace(ptr=0x4000),
        full_query_raw=SimpleNamespace(ptr=0x5000),
        full_gate=SimpleNamespace(ptr=0x6000),
        positions_tensor=SimpleNamespace(ptr=0x7000),
        full_key_raw=SimpleNamespace(ptr=0x7800),
        full_query=SimpleNamespace(ptr=0x8000),
        full_key=SimpleNamespace(ptr=0x9000),
        full_gated=SimpleNamespace(ptr=0xA000),
    )
    device = Device("hip", 0)
    block_table = Tensor.from_handle(0xD000, (1,), DType.INT32, device)
    row_scratches = []
    for row in range(4):
        position = Tensor.from_handle(0xD100 + row * 8, (1,), DType.INT64, device)
        context = Tensor.from_handle(0xD200 + row * 8, (1,), DType.INT64, device)
        row_scratches.append(
            SimpleNamespace(
                kv_storage_dtype=DType.BF16,
                position_host=np.asarray([11 + row], dtype=np.int64),
                max_positions=128,
                append_spans=KVLiveSpans.paged_uniform(
                    block_table=block_table,
                    live_counts=position,
                    max_live_count=127,
                    storage_dtype=DType.BF16,
                    row_positions=position,
                    span_role="verify_chain",
                ),
                decode_spans=KVLiveSpans.paged_uniform(
                    block_table=block_table,
                    live_counts=context,
                    max_live_count=128,
                    storage_dtype=DType.BF16,
                    row_positions=position,
                    span_role="verify_chain",
                ),
                block_size=256,
                cos_table=SimpleNamespace(ptr=0xB000),
                sin_table=SimpleNamespace(ptr=0xC000),
                full_cache=lambda _layer_id: (
                    SimpleNamespace(ptr=0xE000),
                    SimpleNamespace(ptr=0xF000),
                ),
            )
        )

    runner._run_full_attention_attn_chain_rows_exact(
        7,
        0xF000,
        0x11000,
        scratch,
        rows=4,
        decode_row_scratches=tuple(row_scratches),
        start_position=11,
        hidden_f32_ptr=0x12000,
        attention_context_limit=128,
    )

    linear_calls = [call for call in calls if call[0] == "linear"]
    assert linear_calls == [
        ("linear", "attn_q", 0x1000, 0x2000, 4),
        ("linear", "attn_k", 0x1000, 0x3000, 1),
        ("linear", "attn_k", 0x1020, 0x3008, 1),
        ("linear", "attn_k", 0x1040, 0x3010, 1),
        ("linear", "attn_k", 0x1060, 0x3018, 1),
        ("linear", "attn_v", 0x1000, 0x4000, 4),
        ("linear", "attn_output", 0xA000, 0x11000, 4),
    ]
    serial_calls = [call for call in calls if call[0] in {"write", "attn", "gate"}]
    assert [call[0] for call in serial_calls] == ["write", "attn", "gate"] * 4
    assert serial_calls[0] == ("write", 0x9000, 0x4000, 0xE000, 0xF000, "verify_chain")
    assert serial_calls[3] == ("write", 0x9010, 0x4008, 0xE000, 0xF000, "verify_chain")
    assert serial_calls[6] == ("write", 0x9020, 0x4010, 0xE000, 0xF000, "verify_chain")
    assert serial_calls[9] == ("write", 0x9030, 0x4018, 0xE000, 0xF000, "verify_chain")
    assert [call[-1] for call in serial_calls if call[0] == "attn"] == [128] * 4

    def batch_attn(
        query,
        key_cache,
        value_cache,
        context,
        spans,
        rows,
        limit,
        *args,
        **kwargs,
    ):
        calls.append(
            (
                "attn_batch",
                query,
                key_cache,
                value_cache,
                context,
                spans.base_offsets.ptr,
                spans.live_counts.ptr,
                rows,
                limit,
            )
        )

    monkeypatch.setattr(
        runner,
        "_full_attn_decode_batch_shared_native_fn",
        lambda: batch_attn,
        raising=False,
    )
    calls.clear()
    runner._run_full_attention_attn_chain_rows_exact(
        7,
        0xF000,
        0x11000,
        scratch,
        rows=4,
        decode_row_scratches=tuple(row_scratches),
        start_position=11,
        hidden_f32_ptr=0x12000,
        attention_context_limit=128,
    )

    cache_calls = [
        call for call in calls if call[0] in {"write", "attn", "attn_batch", "gate"}
    ]
    assert [call[0] for call in cache_calls] == ["write"] * 4 + [
        "attn_batch",
        "gate",
    ]
    assert cache_calls[0] == (
        "write",
        0x9000,
        0x4000,
        0xE000,
        0xF000,
        "verify_chain",
    )
    assert cache_calls[3] == (
        "write",
        0x9030,
        0x4018,
        0xE000,
        0xF000,
        "verify_chain",
    )
    assert cache_calls[4] == (
        "attn_batch",
        0x8000,
        0xE000,
        0xF000,
        0x5000,
        0xD000,
        0xD200,
        4,
        128,
    )
    assert cache_calls[5] == ("gate", 0x5000, 0x6000, 0xA000, 32)

    def sidecar_k(
        weight,
        x,
        out,
        rows,
        in_features,
        out_features,
        **kwargs,
    ):
        calls.append(
            (
                "k_sidecar",
                weight.name,
                x,
                out,
                rows,
                in_features,
                out_features,
                kwargs["backend"],
                kwargs["stream"],
            )
        )
        return True

    monkeypatch.setattr(
        qgr,
        "launch_gguf_q4_t16_sidecar_decode",
        sidecar_k,
        raising=False,
    )
    calls.clear()
    runner._run_full_attention_attn_chain_rows_exact(
        7,
        0xF000,
        0x11000,
        scratch,
        rows=4,
        decode_row_scratches=tuple(row_scratches),
        start_position=11,
        hidden_f32_ptr=0x12000,
        attention_context_limit=128,
    )
    assert [call for call in calls if call[0] == "linear"] == [
        ("linear", "attn_q", 0x1000, 0x2000, 4),
        ("linear", "attn_v", 0x1000, 0x4000, 4),
        ("linear", "attn_output", 0xA000, 0x11000, 4),
    ]
    assert [call for call in calls if call[0] == "k_sidecar"] == [
        (
            "k_sidecar",
            "attn_k",
            0x1000,
            0x3000,
            4,
            16,
            4,
            "hip_gfx1100",
            0,
        )
    ]

    def batch_k(
        x,
        qweight,
        scales,
        mins,
        out,
        rows,
        in_features,
        out_features,
        **kwargs,
    ):
        calls.append(
            (
                "k_batch",
                x,
                qweight,
                scales,
                mins,
                out,
                rows,
                in_features,
                out_features,
                kwargs["stream"],
            )
        )

    monkeypatch.setattr(
        qgr,
        "launch_gguf_q4_t16_sidecar_decode",
        lambda *_args, **_kwargs: False,
        raising=False,
    )
    monkeypatch.setattr(
        runner,
        "_full_attn_k_grid_y_batch_fn",
        lambda: batch_k,
        raising=False,
    )
    calls.clear()
    runner._run_full_attention_attn_chain_rows_exact(
        7,
        0xF000,
        0x11000,
        scratch,
        rows=4,
        decode_row_scratches=tuple(row_scratches),
        start_position=11,
        hidden_f32_ptr=0x12000,
        attention_context_limit=128,
    )
    assert [call for call in calls if call[0] == "linear"] == [
        ("linear", "attn_q", 0x1000, 0x2000, 4),
        ("linear", "attn_v", 0x1000, 0x4000, 4),
        ("linear", "attn_output", 0xA000, 0x11000, 4),
    ]
    assert [call for call in calls if call[0] == "k_batch"] == [
        (
            "k_batch",
            0x1000,
            weights["attn_k"].ptr + 0x10,
            weights["attn_k"].ptr + 0x20,
            weights["attn_k"].ptr + 0x30,
            0x3000,
            4,
            16,
            4,
            0,
        )
    ]
    assert [
        call[0]
        for call in calls
        if call[0] in {"write", "attn", "attn_batch", "gate"}
    ] == ["write"] * 4 + ["attn_batch", "gate"]

    bad_context = Tensor.from_handle(0xD280, (1,), DType.INT64, device)
    row_scratches[1].decode_spans = KVLiveSpans.paged_uniform(
        block_table=block_table,
        live_counts=bad_context,
        max_live_count=128,
        storage_dtype=DType.BF16,
        row_positions=row_scratches[1].append_spans.row_positions,
        span_role="verify_chain",
    )
    calls.clear()
    runner._run_full_attention_attn_chain_rows_exact(
        7,
        0xF000,
        0x11000,
        scratch,
        rows=4,
        decode_row_scratches=tuple(row_scratches),
        start_position=11,
        hidden_f32_ptr=0x12000,
        attention_context_limit=128,
    )
    fallback_calls = [
        call for call in calls if call[0] in {"write", "attn", "attn_batch", "gate"}
    ]
    assert [call[0] for call in fallback_calls] == ["write", "attn", "gate"] * 4


def _staged_full_attention_fixture(
    monkeypatch,
    calls: list[tuple[object, ...]],
    *,
    rows: int = 4,
    start_position: int = 1016,
    shared_cache: bool = True,
):
    """Build a staged full-attention chain whose leaves only record calls.

    Returns ``(runner, scratch, row_scratches)``.  Every leaf the chain can
    reach is replaced, so a test can assert exactly which attention leaf runs at
    which context without a device.
    """

    from hipengine.core.device import Device
    from hipengine.core.dtype import DType
    from hipengine.core.tensor import Tensor
    from hipengine.kvcache import KVLiveSpans
    from hipengine.runtime import qwen35_gguf_runner as qgr

    class Weight:
        def __init__(self, name: str, ptr: int):
            self.name = name
            self.ptr = ptr
            self.allocations = {
                "qweight": SimpleNamespace(tensor=SimpleNamespace(ptr=ptr + 0x10)),
                "scales": SimpleNamespace(tensor=SimpleNamespace(ptr=ptr + 0x20)),
                "mins": SimpleNamespace(tensor=SimpleNamespace(ptr=ptr + 0x30)),
            }

        def allocation(self, name: str | None = None):
            if name is None:
                return SimpleNamespace(tensor=SimpleNamespace(ptr=self.ptr))
            return self.allocations[name]

        def has_allocation(self, name: str) -> bool:
            return name in self.allocations

    weights = {
        name: Weight(name, 0xA000 + index * 0x100)
        for index, name in enumerate(
            ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output")
        )
    }
    layer = SimpleNamespace(weight=lambda name: weights[name])
    cfg = SimpleNamespace(
        hidden_size=16,
        head_count=2,
        head_count_kv=1,
        key_length=4,
        value_length=4,
        rope_dimension_count=4,
        rms_norm_eps=1.0e-6,
    )
    runner = object.__new__(qgr.Qwen35GGUFFullStackRunner)
    runner.weights = SimpleNamespace(config=cfg, layer=lambda _layer_id: layer)
    runner.runtime = SimpleNamespace()
    runner.backend = "hip_gfx1100"
    runner._gguf_prefill_quant = "gguf_q4_k_m"

    monkeypatch.setattr(qgr, "resolve", lambda **_kwargs: None)
    monkeypatch.setattr(
        runner, "_run_attention_norm_rows", lambda **kwargs: calls.append(("norm", kwargs))
    )
    monkeypatch.setattr(runner, "_cast_library", lambda: "cast-lib")
    monkeypatch.setattr(runner, "_paged_kv_write_library", lambda: "write-lib")
    monkeypatch.setattr(runner, "_paged_attn_decode_library", lambda: "attn-lib")
    monkeypatch.setattr(
        qgr,
        "launch_gguf_linear",
        lambda weight, x_ptr, out_ptr, **kwargs: calls.append(
            ("linear", weight.name, x_ptr, out_ptr, kwargs["rows"])
        ),
    )
    monkeypatch.setattr(layer_attn, "launch_gguf_linear", qgr.launch_gguf_linear)
    monkeypatch.setattr(
        qgr,
        "launch_gguf_q4_t16_sidecar_decode",
        lambda *_args, **_kwargs: False,
        raising=False,
    )
    monkeypatch.setattr(
        qgr,
        "qwen35_split_qgate_bf16",
        lambda q, query, gate, rows, *args, **kwargs: calls.append(
            ("split", q, query, gate, rows)
        ),
    )
    monkeypatch.setattr(layer_attn, "qwen35_split_qgate_bf16", qgr.qwen35_split_qgate_bf16)
    monkeypatch.setattr(
        qgr,
        "bf16_to_f32",
        lambda src, dst, count, **kwargs: calls.append(("cast", src, dst, count)),
    )
    monkeypatch.setattr(layer_attn, "bf16_to_f32", qgr.bf16_to_f32)
    monkeypatch.setattr(
        qgr,
        "gguf_qwen35_head_rmsnorm_partial_rotary_positions_f32_weight",
        lambda *args, **kwargs: calls.append(
            ("rotary", args[0], args[1], args[6], args[10], args[15])
        ),
    )
    monkeypatch.setattr(
        qgr,
        "qwen35_write_paged_kv_mixed_value_bf16_spans",
        lambda key, value, key_cache, value_cache, spans, *args, **kwargs: calls.append(
            ("write", key, value, key_cache, value_cache, spans.span_role)
        ),
    )
    monkeypatch.setattr(layer_attn, "qwen35_write_paged_kv_mixed_value_bf16_spans", qgr.qwen35_write_paged_kv_mixed_value_bf16_spans)
    monkeypatch.setattr(
        qgr,
        "qwen35_paged_full_attn_decode_context_bf16_spans",
        lambda query, key_cache, value_cache, context, spans, limit, *args, **kwargs: calls.append(
            ("attn", query, key_cache, value_cache, context, spans.span_role, limit)
        ),
    )
    monkeypatch.setattr(layer_attn, "qwen35_paged_full_attn_decode_context_bf16_spans", qgr.qwen35_paged_full_attn_decode_context_bf16_spans)
    monkeypatch.setattr(
        qgr,
        "qwen35_full_attn_gate_mul_bf16",
        lambda context, gate, gated, width, **kwargs: calls.append(
            ("gate", context, gate, gated, width)
        ),
    )
    monkeypatch.setattr(layer_attn, "qwen35_full_attn_gate_mul_bf16", qgr.qwen35_full_attn_gate_mul_bf16)

    scratch = SimpleNamespace(
        norm=SimpleNamespace(ptr=0x1000),
        full_q=SimpleNamespace(ptr=0x2000),
        full_k=SimpleNamespace(ptr=0x3000),
        full_v=SimpleNamespace(ptr=0x4000),
        full_query_raw=SimpleNamespace(ptr=0x5000),
        full_gate=SimpleNamespace(ptr=0x6000),
        positions_tensor=SimpleNamespace(ptr=0x7000),
        full_key_raw=SimpleNamespace(ptr=0x7800),
        full_query=SimpleNamespace(ptr=0x8000),
        full_key=SimpleNamespace(ptr=0x9000),
        full_gated=SimpleNamespace(ptr=0xA000),
        full_attn_split_partial=SimpleNamespace(ptr=0x13000),
        full_attn_split_m=SimpleNamespace(ptr=0x14000),
        full_attn_split_l=SimpleNamespace(ptr=0x15000),
        full_attn_split_count=64,
        block_size=256,
    )
    device = Device("hip", 0)
    block_table = Tensor.from_handle(0xD000, (1,), DType.INT32, device)
    row_scratches = []
    for row in range(rows):
        position = Tensor.from_handle(0xD100 + row * 8, (1,), DType.INT64, device)
        context = Tensor.from_handle(0xD200 + row * 8, (1,), DType.INT64, device)
        cache_row = 0 if shared_cache else row
        row_scratches.append(
            SimpleNamespace(
                kv_storage_dtype=DType.BF16,
                position_host=np.asarray([start_position + row], dtype=np.int64),
                max_positions=8192,
                append_spans=KVLiveSpans.paged_uniform(
                    block_table=block_table,
                    live_counts=position,
                    max_live_count=8191,
                    storage_dtype=DType.BF16,
                    row_positions=position,
                    span_role="verify_chain",
                ),
                decode_spans=KVLiveSpans.paged_uniform(
                    block_table=block_table,
                    live_counts=context,
                    max_live_count=8192,
                    storage_dtype=DType.BF16,
                    row_positions=position,
                    span_role="verify_chain",
                ),
                block_size=256,
                cos_table=SimpleNamespace(ptr=0xB000),
                sin_table=SimpleNamespace(ptr=0xC000),
                full_cache=lambda _layer_id, row=cache_row: (
                    SimpleNamespace(ptr=0xE000 + row * 0x1000),
                    SimpleNamespace(ptr=0xF000 + row * 0x1000),
                ),
            )
        )
    return runner, scratch, tuple(row_scratches)


def test_staged_full_attention_uses_split_k_rows_across_the_split_boundary(
    monkeypatch,
) -> None:
    """Long-context verifier rows keep batched projections with split-K attention."""

    from hipengine.runtime import qwen35_gguf_runner as qgr

    calls: list[tuple[object, ...]] = []
    runner, scratch, row_scratches = _staged_full_attention_fixture(
        monkeypatch, calls, start_position=1022
    )

    def split_gate(
        query,
        key_cache,
        value_cache,
        gate,
        gated,
        partial_out,
        partial_m,
        partial_l,
        spans,
        chunk_size,
        num_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_dim,
        gate_stride1,
        gate_stride2,
        scale,
        **kwargs,
    ):
        calls.append(
            (
                "split_gate",
                query,
                key_cache,
                value_cache,
                gate,
                gated,
                partial_out,
                partial_m,
                partial_l,
                spans.span_role,
                chunk_size,
                num_splits,
                block_size,
                num_q_heads,
                num_kv_heads,
                head_dim,
                gate_stride1,
                gate_stride2,
                scale,
            )
        )

    resolved: list[dict[str, object]] = []

    def resolve_split(config, **kwargs):
        resolved.append(kwargs)
        return split_gate

    monkeypatch.setattr(qgr, "_gguf_full_attention_split_gate_bf16_fn", resolve_split)

    runner._run_full_attention_attn_chain_rows_exact(
        7,
        0xF000,
        0x11000,
        scratch,
        rows=4,
        decode_row_scratches=row_scratches,
        start_position=1022,
        hidden_f32_ptr=0x12000,
        attention_context_limit=1026,
    )

    # Projections, norms, and the output projection stay batched over all rows.
    assert [call for call in calls if call[0] == "linear"] == [
        ("linear", "attn_q", 0x1000, 0x2000, 4),
        ("linear", "attn_k", 0x1000, 0x3000, 1),
        ("linear", "attn_k", 0x1020, 0x3008, 1),
        ("linear", "attn_k", 0x1040, 0x3010, 1),
        ("linear", "attn_k", 0x1060, 0x3018, 1),
        ("linear", "attn_v", 0x1000, 0x4000, 4),
        ("linear", "attn_output", 0xA000, 0x11000, 4),
    ]
    assert [call for call in calls if call[0] == "split"] == [
        ("split", 0x2000, 0x5000, 0x6000, 4)
    ]
    assert [call for call in calls if call[0] == "cast"] == [
        ("cast", 0x3000, 0x7800, 16)
    ]
    assert [call for call in calls if call[0] == "rotary"] == [
        ("rotary", 0x5000, 0x7800, 0x7000, 4, 8192)
    ]
    # Every row writes its own KV row, then attends with split-K and its own
    # span table; the non-split leaf and the standalone gate multiply are unused.
    cache_calls = [
        call for call in calls if call[0] in {"write", "attn", "split_gate", "gate"}
    ]
    # Row 0 sits at position 1022, so its active context is 1023 and the scalar
    # owner attends it with the non-split leaf. Rows 1-3 cross the split
    # threshold and run the same split-K gate leaf the scalar owner runs, each
    # with its own active-context tiling.
    assert [call[0] for call in cache_calls] == [
        "write",
        "attn",
        "gate",
        "write",
        "split_gate",
        "write",
        "split_gate",
        "write",
        "split_gate",
    ]
    assert [call[-1] for call in cache_calls if call[0] == "split_gate"] == [0.5] * 3
    assert [call[9] for call in cache_calls if call[0] == "split_gate"] == ["verify_chain"] * 3
    assert [call[10] for call in cache_calls if call[0] == "split_gate"] == [256] * 3
    # ceil(1024/256)=4, ceil(1025/256)=5, ceil(1026/256)=5.
    assert [call[11] for call in cache_calls if call[0] == "split_gate"] == [4, 5, 5]
    assert resolved == [
        {
            "backend": "hip_gfx1100",
            "block_size": 256,
            "num_splits": 4,
            "active_context": 1024,
        },
        {
            "backend": "hip_gfx1100",
            "block_size": 256,
            "num_splits": 5,
            "active_context": 1025,
        },
        {
            "backend": "hip_gfx1100",
            "block_size": 256,
            "num_splits": 5,
            "active_context": 1026,
        },
    ]
    # Each row keeps its own slice of the batched stages: FP32 query rows are
    # q_width*4 apart, BF16 gate and gated rows are q_width*2 apart.
    assert [call[1] for call in cache_calls if call[0] == "split_gate"] == [
        0x8020,
        0x8040,
        0x8060,
    ]
    assert [call[4] for call in cache_calls if call[0] == "split_gate"] == [
        0x6010,
        0x6020,
        0x6030,
    ]
    assert [call[5] for call in cache_calls if call[0] == "split_gate"] == [
        0xA010,
        0xA020,
        0xA030,
    ]
    assert [call[6] for call in cache_calls if call[0] == "split_gate"] == [0x13000] * 3
    assert [call[7] for call in cache_calls if call[0] == "split_gate"] == [0x14000] * 3
    assert [call[8] for call in cache_calls if call[0] == "split_gate"] == [0x15000] * 3


def test_staged_full_attention_below_threshold_leaf_follows_the_caller_guarantee(
    monkeypatch,
) -> None:
    """Use exact eager caps or a graph bucket entirely inside the short range.

    Both leaves read live counts from the device. Graph calls must pass the
    bucket bound, not the capture-time row position, and must select the same
    short-context variant as scalar decoding when the bucket fits its range.
    """

    from hipengine.runtime import qwen35_gguf_runner as qgr

    calls: list[tuple[object, ...]] = []
    runner, scratch, row_scratches = _staged_full_attention_fixture(
        monkeypatch, calls, start_position=11, shared_cache=False
    )
    monkeypatch.setattr(
        qgr,
        "backend_package_capability",
        lambda backend, key, default=None: (
            1023 if key == "GGUF_SHORT_C1_BATCH_ATTN_MAX_CONTEXT" else default
        ),
    )
    monkeypatch.setattr(
        runner,
        "_full_attn_decode_short_batch_fn",
        lambda spans: lambda *args, **kwargs: calls.append(
            ("attn_short", args[6])
        ),
        raising=False,
    )

    def run(*, context_limit=8192, **kwargs):
        calls.clear()
        runner._run_full_attention_attn_chain_rows_exact(
            7,
            0xF000,
            0x11000,
            scratch,
            rows=4,
            decode_row_scratches=tuple(row_scratches),
            start_position=11,
            hidden_f32_ptr=0x12000,
            attention_context_limit=context_limit,
            **kwargs,
        )
        return [
            call
            for call in calls
            if call[0] in {"attn", "attn_short", "attn_batch"}
        ]

    # A graph bucket outside the short range retains the span leaf.
    graph_calls = run()
    assert [call[0] for call in graph_calls] == ["attn"] * 4
    assert [call[-1] for call in graph_calls] == [8192] * 4

    for context_limit in (127, 777, 1023):
        graph_calls = run(context_limit=context_limit)
        assert [call[0] for call in graph_calls] == ["attn_short"] * 4
        assert [call[-1] for call in graph_calls] == [context_limit] * 4

    # Eager views: the caller staged the metadata, so the row reproduces the
    # scalar owner's leaf and its own ``position + 1`` cap.
    eager_calls = run(row_views_have_scalar_caps=True)
    assert [call[0] for call in eager_calls] == ["attn_short"] * 4
    assert [call[-1] for call in eager_calls] == [12, 13, 14, 15]


def test_staged_full_attention_uses_split_k_rows_without_a_shared_cache(
    monkeypatch,
) -> None:
    """Rows in separate caches still batch their projections and use split-K."""

    from hipengine.runtime import qwen35_gguf_runner as qgr

    calls: list[tuple[object, ...]] = []
    runner, scratch, row_scratches = _staged_full_attention_fixture(
        monkeypatch, calls, start_position=1022, shared_cache=False
    )

    def split_gate(query, key_cache, value_cache, *args, **kwargs):
        calls.append(("split_gate", query, key_cache, value_cache))

    monkeypatch.setattr(
        qgr, "_gguf_full_attention_split_gate_bf16_fn", lambda *a, **k: split_gate
    )

    runner._run_full_attention_attn_chain_rows_exact(
        7,
        0xF000,
        0x11000,
        scratch,
        rows=4,
        decode_row_scratches=row_scratches,
        start_position=1022,
        hidden_f32_ptr=0x12000,
        attention_context_limit=1026,
    )

    assert [call for call in calls if call[0] == "linear"] == [
        ("linear", "attn_q", 0x1000, 0x2000, 4),
        ("linear", "attn_k", 0x1000, 0x3000, 1),
        ("linear", "attn_k", 0x1020, 0x3008, 1),
        ("linear", "attn_k", 0x1040, 0x3010, 1),
        ("linear", "attn_k", 0x1060, 0x3018, 1),
        ("linear", "attn_v", 0x1000, 0x4000, 4),
        ("linear", "attn_output", 0xA000, 0x11000, 4),
    ]
    assert [call for call in calls if call[0] == "split_gate"] == [
        ("split_gate", 0x8020, 0xF000, 0x10000),
        ("split_gate", 0x8040, 0x10000, 0x11000),
        ("split_gate", 0x8060, 0x11000, 0x12000),
    ]


def test_staged_full_attention_refuses_long_context_without_a_split_leaf(
    monkeypatch,
) -> None:
    """A missing split leaf is a refusal, not a silent slow non-split route."""

    from hipengine.runtime import qwen35_gguf_runner as qgr

    calls: list[tuple[object, ...]] = []
    runner, scratch, row_scratches = _staged_full_attention_fixture(
        monkeypatch, calls, start_position=1022
    )
    monkeypatch.setattr(
        qgr, "_gguf_full_attention_split_gate_bf16_fn", lambda *a, **k: None
    )

    with pytest.raises(ValueError, match="split-K attention leaf"):
        runner._run_full_attention_attn_chain_rows_exact(
            7,
            0xF000,
            0x11000,
            scratch,
            rows=4,
            decode_row_scratches=row_scratches,
            start_position=1022,
            hidden_f32_ptr=0x12000,
            attention_context_limit=1026,
        )


def test_native_long_context_keeps_dense_full_attention_rows_staged(monkeypatch) -> None:
    """Only the staged linear-attention chain keeps the row-wise strict route.

    The documented BF16 divergence at the 1,024 boundary is in the staged
    linear-attention output, so dense full-attention rows may keep their batched
    projections and staged FFN while attention runs split-K per row.
    """

    from hipengine.loading.qwen35_gguf import FULL_ATTENTION, LINEAR_ATTENTION
    from hipengine.runtime import qwen35_gguf_runner as qgr
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFFullStackRunner

    runner = object.__new__(Qwen35GGUFFullStackRunner)
    runner.weights = SimpleNamespace(config=SimpleNamespace(hidden_size=16, is_moe=False))
    runner.runtime = SimpleNamespace()
    calls: list[tuple[object, ...]] = []
    dispatch_states: list[bool] = []

    def staged(*args, **kwargs):
        dispatch_states.append(qgr.gguf_native_batch_decode_enabled())
        calls.append(("staged", args, kwargs))

    def linear_scalar(*args, **kwargs):
        dispatch_states.append(qgr.gguf_native_batch_decode_enabled())
        calls.append(("linear_scalar", args, kwargs))

    def full_scalar(*args, **kwargs):
        dispatch_states.append(qgr.gguf_native_batch_decode_enabled())
        calls.append(("full_scalar", args, kwargs))

    def ffn(*args, **kwargs):
        dispatch_states.append(qgr.gguf_native_batch_decode_enabled())
        calls.append(("ffn", args, kwargs))

    monkeypatch.setattr(
        runner, "_run_full_attention_attn_chain_rows_exact", staged, raising=False
    )
    monkeypatch.setattr(runner, "_run_linear_attention_attn_only", linear_scalar)
    monkeypatch.setattr(runner, "_run_full_attention_attn_only", full_scalar)
    monkeypatch.setattr(runner, "_run_post_attention_ffn_rows", ffn)
    monkeypatch.setattr(
        qgr,
        "_use_gguf_full_attention_split_decode",
        lambda context: int(context) >= 1024,
    )
    monkeypatch.setattr(
        qgr, "_gguf_full_attention_split_gate_bf16_fn", lambda *a, **k: object()
    )
    scratch = SimpleNamespace(
        attn_out=SimpleNamespace(ptr=0x5000), full_attn_split_count=64
    )
    decode_scratch = SimpleNamespace(set_full_attention_position=lambda *_: None)
    row_scratches = tuple(
        SimpleNamespace(
            kv_storage_dtype=qgr.DType.BF16,
            block_size=256,
            position_host=np.asarray([1016 + row], dtype=np.int64),
            max_positions=8192,
            append_spans=SimpleNamespace(scale_metadata=None),
        )
        for row in range(4)
    )

    with qgr.native_batch_decode_session(True):
        runner._run_native_attention_bulk_ffn_layer_rows(
            7,
            FULL_ATTENTION,
            0x1000,
            0x2000,
            scratch,
            rows=4,
            decode_scratch=decode_scratch,
            start_position=1016,
            hidden_f32_ptr=0x3000,
            out_f32_ptr=0x4000,
            decode_row_scratches=row_scratches,
            attention_context_limit=3530,
        )

    assert [call[0] for call in calls] == ["staged", "ffn"]
    assert calls[1][2]["rows"] == 4

    calls.clear()
    dispatch_states.clear()
    with qgr.native_batch_decode_session(True):
        runner._run_native_attention_bulk_ffn_layer_rows(
            46,
            LINEAR_ATTENTION,
            0x1000,
            0x2000,
            scratch,
            rows=4,
            decode_scratch=SimpleNamespace(),
            start_position=1020,
            hidden_f32_ptr=0x3000,
            out_f32_ptr=0x4000,
        )

    assert [call[0] for call in calls] == ["linear_scalar"] * 4 + ["ffn"] * 4
    assert all(call[2]["rows"] == 1 for call in calls if call[0] == "ffn")
    assert dispatch_states == [False] * 8

    calls.clear()
    with qgr.native_batch_decode_session(True):
        runner._run_native_attention_bulk_ffn_layer_rows(
            7,
            FULL_ATTENTION,
            0x1000,
            0x2000,
            scratch,
            rows=4,
            decode_scratch=decode_scratch,
            start_position=1016,
            hidden_f32_ptr=0x3000,
            out_f32_ptr=0x4000,
            decode_row_scratches=row_scratches,
            attention_context_limit=3530,
        )
    assert [call[0] for call in calls] == ["staged", "ffn"]


def test_native_b2_target_falls_back_before_capture_when_provider_key_is_missing(
    monkeypatch,
) -> None:
    session = _FallbackSession()
    session.backend = "hip_gfx1151"
    session.runner = object()
    session.scratch = object()
    session.host_token_embedding_enabled = False
    session.use_expert_sidecar = False
    session.kv_storage_dtype = "bf16"
    session.position = 8
    monkeypatch.setattr(
        "hipengine.runtime.gguf_native_spec_cycle.resolve",
        lambda **_kwargs: None,
    )

    result = verify_qwen35_gguf_native_b2_target(session, [1, 2, 3])

    assert result.token_ids == [7, 8]
    assert session.calls == [
        (
            (1, 2, 3),
            {
                "bulk_attention_mode": "bulk",
                "use_wmma_prefill": False,
                "capture_linear_state_rows": False,
                "capture_prefill_gdn": False,
                "defer_linear_state_commit": False,
            },
        )
    ]
    assert "not registered" in session.last_native_spec_target_fallback_reason


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


def _read_buffer(runtime, buffer) -> np.ndarray:
    host = np.empty(int(buffer.nbytes), dtype=np.uint8)
    copy_device_to_host(
        host_array_ptr(host),
        DeviceBuffer(int(buffer.ptr), int(buffer.nbytes)),
        host.nbytes,
        runtime=runtime,
    )
    return host


def _linear_state_row_buffers(session) -> tuple[object, ...]:
    return tuple(
        buffer
        for pair in zip(
            session._verify_linear_conv_state_rows,
            session._verify_linear_recurrent_state_rows,
            strict=True,
        )
        for buffer in pair
        if buffer is not None
    )


def _read_linear_state_rows(session) -> tuple[np.ndarray, ...]:
    return tuple(
        _read_buffer(session.runtime, buffer)
        for buffer in _linear_state_row_buffers(session)
    )


def _read_linear_state_row_prefix(session, rows: int) -> tuple[np.ndarray, ...]:
    row_buffers = _linear_state_row_buffers(session)
    resident = tuple(
        buffer
        for pair in zip(
            session.scratch.layer_conv_states,
            session.scratch.layer_recurrent_states,
            strict=True,
        )
        for buffer in pair
        if buffer is not None
    )
    assert len(row_buffers) == len(resident)
    values = []
    for row_buffer, state_buffer in zip(row_buffers, resident, strict=True):
        prefix = SimpleNamespace(ptr=row_buffer.ptr, nbytes=rows * int(state_buffer.nbytes))
        values.append(_read_buffer(session.runtime, prefix))
    return tuple(values)


def _read_resident_linear_state(session) -> tuple[np.ndarray, ...]:
    return tuple(
        _read_buffer(session.runtime, buffer)
        for pair in zip(
            session.scratch.layer_conv_states,
            session.scratch.layer_recurrent_states,
            strict=True,
        )
        for buffer in pair
        if buffer is not None
    )


def _full_kv_buffers(session) -> tuple[object, ...]:
    return tuple(
        buffer
        for pair in zip(
            session.scratch.full_key_caches,
            session.scratch.full_value_caches,
            strict=True,
        )
        for buffer in pair
        if buffer is not None
    )


def _read_full_kv(session) -> tuple[np.ndarray, ...]:
    return tuple(
        _read_buffer(session.runtime, buffer)
        for buffer in _full_kv_buffers(session)
    )


def _write_full_kv(session, values: tuple[np.ndarray, ...]) -> None:
    buffers = _full_kv_buffers(session)
    assert len(buffers) == len(values)
    for buffer, value in zip(buffers, values, strict=True):
        restored = np.ascontiguousarray(value, dtype=np.uint8)
        assert restored.nbytes == int(buffer.nbytes)
        copy_host_to_device(
            buffer,
            host_array_ptr(restored),
            restored.nbytes,
            runtime=session.runtime,
        )


_MODEL = Path(os.environ.get("HIPENGINE_QWEN35_MOE_GGUF", "/models/gguf/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"))
_ORNITH = Path("/models/gguf/Ornith-1.5-35B-Q4_K_M.gguf")


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.skipif(not _MODEL.is_file(), reason=f"local GGUF fixture not found: {_MODEL}")
def test_eight_moe_rows_match_greedy_on_both_attention_schedules(hip_test_target_arch, tmp_path):
    """The Q8 small-batch reductions changed a winner on each of these prefixes."""
    if hip_test_target_arch != "gfx1151":
        pytest.skip("gfx1151 MoE verifier")
    import json

    from scripts.qwen38_verifier_width_profile import run

    output = tmp_path / "verify.json"
    assert run(SimpleNamespace(
        model=str(_MODEL), backend="hip_gfx1151", execution_profile="production",
        contexts="300,1024", widths="8", warmups=1, repetitions=1, capture_layers="", output=output,
    )) == 0
    data = json.loads(output.read_text())
    assert data["exact_all"]
    assert [(r["context"], r["attention_mode"], r["graph"]) for r in data["rows"]] == [
        (300, "bulk", True), (1024, "native", True),
    ]


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.skipif(not _MODEL.is_file(), reason=f"local GGUF fixture not found: {_MODEL}")
def test_moe_verify_crossing_and_after_split_preserves_partial_commit(hip_test_target_arch):
    """Check the journal and the next decode after discarding five verified rows."""
    if hip_test_target_arch != "gfx1151":
        pytest.skip("gfx1151 MoE verifier")
    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
    from scripts.qwen38_verifier_width_profile import saved_linear_state

    with Qwen35GGUFResidentSession(
        _MODEL, backend="hip_gfx1151", max_sequence_length=2048,
        use_wmma_prefill=True, use_gemv_decode=True, target_fp16_recurrent_state=False,
    ) as session:
        for context, graphed in ((1019, False), (1024, True), (1511, True)):
            session.reset()
            prompt = [100 + i % 145 for i in range(context)]
            first = session.prefill(prompt, use_bulk=True, return_logits=False)
            inputs = [int(first.token_id), 7, 17, 19, 23, 29, 31, 37]
            with saved_linear_state(session) as before:
                kv = _read_full_kv(session)
                reference = session.verify_target_block_serial_exact(inputs, capture_linear_state_rows=True)
                session._commit_verify_linear_state_row(2, position=context + 3)
                expected = session.step(42, return_logits=False).token_id
                session._restore_linear_state_snapshot(before, position=context)
                _write_full_kv(session, kv)
                result = verify_qwen35_gguf_native_b2_target(
                    session, inputs, bulk_attention_mode="native", capture_linear_state_rows=True,
                    defer_linear_state_commit=True, fallback=not graphed,
                )
                assert bool(session.last_native_spec_target_submitted) == graphed
                assert np.isfinite(result.hidden_seeds).all()
                assert result.token_ids == reference.token_ids
                journal = _read_linear_state_row_prefix(session, len(inputs))
                session._commit_verify_linear_state_row(2, position=context + 3)
                for live, rows in zip(_read_resident_linear_state(session), journal, strict=True):
                    np.testing.assert_array_equal(live, rows.reshape(len(inputs), -1)[2])
                assert session.step(42, return_logits=False).token_id == expected


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.skipif(not _ORNITH.exists(), reason=f"local GGUF fixture not found: {_ORNITH}")
def test_pool_backed_moe_verify_matches_greedy_decode(hip_test_target_arch: str) -> None:
    from contextlib import closing
    from hipengine import LLM, SamplingParams

    if hip_test_target_arch != "gfx1100":
        pytest.skip("gfx1100 MoE production profile")
    with closing(LLM(
        str(_ORNITH), backend="hip_gfx1100", execution_profile="production",
        max_sequence_length=4096, max_active_requests=1, prefix_cache="off",
        speculative_mtp_serving="opt_in",
    )) as llm:
        for length in (64, 511, 512, 513, 1024):
            prompt = list(range(100, 100 + length))
            outputs = []
            for mtp in (False, True, True):
                params = SamplingParams(
                    max_tokens=12, temperature=0, ignore_eos=True, speculative_mtp=mtp
                )
                result, = llm.generate_detailed([prompt], params)
                if mtp:
                    assert result.telemetry.diagnostics["specdec2_mtp2"]["cycles"] > 0
                outputs.append(result.generated_token_ids)
            assert outputs[0] == outputs[1] == outputs[2], length


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.skipif(not _MODEL.exists(), reason=f"local GGUF fixture not found: {_MODEL}")
def test_native_b2_target_graph_matches_eager_hidden_state_and_kv(
    monkeypatch,
    hip_test_target_arch: str,
) -> None:
    if hip_test_target_arch not in {"gfx1100", "gfx1151"}:
        pytest.skip(f"native target graph is not registered for {hip_test_target_arch}")

    from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession

    monkeypatch.setenv("HIPENGINE_GGUF_DECODE_REPACK", "1")
    monkeypatch.setenv("HIPENGINE_GGUF_PREFILL_DEVICE_METADATA", "1")
    monkeypatch.setenv("HIPENGINE_GGUF_VERIFY_CAPTURE_PREFILL_GDN", "1")
    monkeypatch.setenv("HIPENGINE_GGUF_VERIFY_F32_RESIDUAL", "1")
    prompt = [760, 4087, 369, 220, 16, 17, 18, 19]

    with Qwen35GGUFResidentSession(
        _MODEL,
        max_sequence_length=256,
        use_wmma_prefill=True,
        use_gemv_decode=True,
    ) as session:
        first = session.prefill(
            prompt,
            use_bulk=True,
            return_logits=False,
            capture_hidden_seed_fp32=True,
        )
        block_inputs = [int(first.token_id), 1, 2]
        next_inputs = [3, 4, 5]
        start_position = int(session.position)
        snapshot = session._linear_state_snapshot()
        kv_snapshot = _read_full_kv(session)
        try:
            eager = session.verify_target_block(
                block_inputs,
                use_wmma_prefill=False,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
            )
            eager_rows = _read_linear_state_rows(session)
            eager_first_state = _read_resident_linear_state(session)
            eager_first_kv = _read_full_kv(session)
            session._commit_verify_linear_state_row(2, position=start_position + 3)
            eager_next = session.verify_target_block(
                next_inputs,
                use_wmma_prefill=False,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
            )
            eager_next_rows = _read_linear_state_rows(session)
            eager_state = _read_resident_linear_state(session)
            eager_kv = _read_full_kv(session)

            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            assert session._verify_hidden_seed_buf is not None
            session.runtime.memset(
                session._verify_hidden_seed_buf.ptr,
                0xA5,
                session._verify_hidden_seed_buf.nbytes,
            )
            for buffer in _linear_state_row_buffers(session):
                session.runtime.memset(buffer.ptr, 0xA5, buffer.nbytes)
            session.runtime.device_synchronize()
            with session.capture_native_spec_target_graph(
                block_inputs,
                cycle_id=31,
                transaction_id=41,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
            ) as graph:
                native = graph.launch()
                assert graph.launch_count == 1
                assert graph.native_result is not None
                assert graph.native_result.cycle_id == 31
                assert graph.native_result.transaction_id == 41
                native_rows = _read_linear_state_rows(session)
                native_first_state = _read_resident_linear_state(session)
                native_first_kv = _read_full_kv(session)

                session._commit_verify_linear_state_row(2, position=start_position + 3)
                replayed_native = graph.launch(
                    next_inputs,
                    cycle_id=32,
                    transaction_id=42,
                )
                assert graph.launch_count == 2
                assert graph.native_result is not None
                assert graph.native_result.cycle_id == 32
                assert graph.native_result.transaction_id == 42

            native_next_rows = _read_linear_state_rows(session)
            native_state = _read_resident_linear_state(session)
            native_kv = _read_full_kv(session)

            b1_inputs = block_inputs[:2]
            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            eager_b1 = session.verify_target_block(
                b1_inputs,
                use_wmma_prefill=False,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
            )
            eager_b1_rows = _read_linear_state_row_prefix(session, 2)
            eager_b1_state = _read_resident_linear_state(session)
            eager_b1_kv = _read_full_kv(session)

            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            for buffer in _linear_state_row_buffers(session):
                session.runtime.memset(buffer.ptr, 0xA5, buffer.nbytes)
            session.runtime.device_synchronize()
            with session.capture_native_spec_target_graph(
                b1_inputs,
                cycle_id=33,
                transaction_id=43,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
            ) as b1_graph:
                native_b1 = b1_graph.launch()
                assert b1_graph.launch_count == 1
                assert b1_graph.native_result is not None
                assert b1_graph.native_result.cycle_id == 33
                assert b1_graph.native_result.transaction_id == 43
            native_b1_rows = _read_linear_state_row_prefix(session, 2)
            native_b1_state = _read_resident_linear_state(session)
            native_b1_kv = _read_full_kv(session)

            # N2 oracle: target rows stay on device, acceptance selects one
            # captured recurrent/hidden row, and one bounded payload is returned.
            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            eager_n2 = session.verify_target_block(
                block_inputs,
                use_wmma_prefill=False,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
            )
            n2_accepted = 0
            for draft_token, target_token in zip(block_inputs[1:], eager_n2.token_ids, strict=False):
                if int(draft_token) != int(target_token):
                    break
                n2_accepted += 1
            n2_visible_tokens = [int(token) for token in eager_n2.token_ids[:n2_accepted + 1]]
            session._commit_verify_linear_state_row(
                n2_accepted,
                position=start_position + n2_accepted + 1,
            )
            eager_n2_state = _read_resident_linear_state(session)
            eager_n2_kv = _read_full_kv(session)
            eager_n2_hidden = _read_buffer(session.runtime, session.scratch.hidden_seed_fp32)

            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            with session.capture_native_spec_target_graph(
                block_inputs,
                cycle_id=34,
                transaction_id=44,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
                device_accept_commit=True,
            ) as n2_graph:
                native_n2 = n2_graph.launch(remaining_decode=3)
                assert n2_graph.launch_count == 1
                assert n2_graph.native_result is not None
                assert n2_graph.native_result.visible_output_count == n2_accepted + 1
            native_n2_state = _read_resident_linear_state(session)
            native_n2_kv = _read_full_kv(session)
            native_n2_hidden = _read_buffer(session.runtime, session.scratch.hidden_seed_fp32)

            # Construct a guaranteed full-accept B2 chain from target samples,
            # then require dynamic row-2 commit parity as well as reject parity.
            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            full_probe0 = session.verify_target_block(block_inputs, use_wmma_prefill=False)
            full_draft0 = int(full_probe0.token_ids[0])
            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            full_probe1 = session.verify_target_block(
                [block_inputs[0], full_draft0, block_inputs[2]],
                use_wmma_prefill=False,
            )
            full_draft1 = int(full_probe1.token_ids[1])
            full_inputs = [block_inputs[0], full_draft0, full_draft1]

            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            eager_n2_full = session.verify_target_block(
                full_inputs,
                use_wmma_prefill=False,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
            )
            assert eager_n2_full.token_ids[:2] == full_inputs[1:]
            session._commit_verify_linear_state_row(2, position=start_position + 3)
            eager_n2_full_state = _read_resident_linear_state(session)
            eager_n2_full_kv = _read_full_kv(session)
            eager_n2_full_hidden = _read_buffer(session.runtime, session.scratch.hidden_seed_fp32)

            session._restore_linear_state_snapshot(snapshot, position=start_position)
            _write_full_kv(session, kv_snapshot)
            with session.capture_native_spec_target_graph(
                full_inputs,
                cycle_id=35,
                transaction_id=45,
                capture_linear_state_rows=True,
                defer_linear_state_commit=True,
                device_accept_commit=True,
            ) as n2_full_graph:
                native_n2_full = n2_full_graph.launch(remaining_decode=3)
                native_n2_full_hidden_rows = np.empty_like(eager_n2_full.hidden_seeds)
                copy_device_to_host(
                    host_array_ptr(native_n2_full_hidden_rows),
                    DeviceBuffer(
                        int(native_n2_full.hidden_seed_rows_ptr),
                        int(native_n2_full_hidden_rows.nbytes),
                    ),
                    native_n2_full_hidden_rows.nbytes,
                    runtime=session.runtime,
                )
            native_n2_full_state = _read_resident_linear_state(session)
            native_n2_full_kv = _read_full_kv(session)
            native_n2_full_hidden = _read_buffer(session.runtime, session.scratch.hidden_seed_fp32)
        finally:
            session._free_linear_state_snapshot(snapshot)

    assert eager.token_ids == native.token_ids
    assert eager_next.token_ids == replayed_native.token_ids
    assert eager_b1.token_ids == native_b1.token_ids
    assert np.all(np.isfinite(native.hidden_seeds))
    np.testing.assert_array_equal(native.hidden_seeds, eager.hidden_seeds)
    np.testing.assert_array_equal(replayed_native.hidden_seeds, eager_next.hidden_seeds)
    np.testing.assert_array_equal(native_b1.hidden_seeds, eager_b1.hidden_seeds)
    assert len(eager_rows) == len(native_rows) == 60
    assert all(np.array_equal(expected, actual) for expected, actual in zip(eager_rows, native_rows, strict=True))
    assert len(eager_next_rows) == len(native_next_rows) == 60
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_next_rows, native_next_rows, strict=True)
    )
    assert len(eager_b1_rows) == len(native_b1_rows) == 60
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_b1_rows, native_b1_rows, strict=True)
    )
    assert len(eager_first_state) == len(native_first_state) == 60
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_first_state, native_first_state, strict=True)
    )
    assert len(eager_state) == len(native_state) == 60
    assert all(np.array_equal(expected, actual) for expected, actual in zip(eager_state, native_state, strict=True))
    assert len(eager_first_kv) == len(native_first_kv) == 20
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_first_kv, native_first_kv, strict=True)
    )
    assert len(eager_kv) == len(native_kv) == 20
    assert all(np.array_equal(expected, actual) for expected, actual in zip(eager_kv, native_kv, strict=True))
    assert len(eager_b1_state) == len(native_b1_state) == 60
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_b1_state, native_b1_state, strict=True)
    )
    assert len(eager_b1_kv) == len(native_b1_kv) == 20
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_b1_kv, native_b1_kv, strict=True)
    )
    assert native.start_position == start_position
    assert replayed_native.start_position == start_position + 3
    assert native_b1.start_position == start_position
    assert native_n2.device_accept_commit is True
    assert native_n2.token_ids == n2_visible_tokens
    assert native_n2.accepted_draft_tokens == n2_accepted
    assert native_n2.commit_row == n2_accepted
    assert native_n2.end_position == start_position + n2_accepted + 1
    assert native_n2.hidden_seeds.shape == (0, 0)
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_n2_state, native_n2_state, strict=True)
    )
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_n2_kv, native_n2_kv, strict=True)
    )
    np.testing.assert_array_equal(native_n2_hidden, eager_n2_hidden)
    assert native_n2_full.accepted_draft_tokens == 2
    assert native_n2_full.token_ids == [int(token) for token in eager_n2_full.token_ids]
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_n2_full_state, native_n2_full_state, strict=True)
    )
    assert all(
        np.array_equal(expected, actual)
        for expected, actual in zip(eager_n2_full_kv, native_n2_full_kv, strict=True)
    )
    np.testing.assert_array_equal(native_n2_full_hidden, eager_n2_full_hidden)
    np.testing.assert_array_equal(native_n2_full_hidden_rows, eager_n2_full.hidden_seeds)
    assert session.position == start_position + 3
