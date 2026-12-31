"""What a Qwen4 load gives up, and in which order, when memory is short."""

from types import SimpleNamespace

import pytest

from hipengine.generation import qwen4_exp_gguf as generation
from hipengine.loading.qwen4_exp_context import resolve_qwen4_exp_context
from tests.test_unit_qwen4exp_scratch_plan import config

INT8 = "int8_per_token_head"


def order(*args, backend="hip_gfx1100"):
    return [(fit.kv_storage, fit.draft_model)
            for fit in generation._fit_candidates(*args, slots=(8,), backend=backend)]


def test_a_discovered_drafter_is_given_up_before_bf16() -> None:
    assert order(None, "head", False) == [
        ("bf16", "head"), ("bf16", None), (INT8, "head"), (INT8, None)]


def test_what_the_caller_named_never_changes() -> None:
    assert order(INT8, "head", True) == [(INT8, "head")]
    assert order("bf16", "head", True) == [("bf16", "head")]
    assert order("auto", "head", True) == [("bf16", "head"), (INT8, "head")]


def test_request_slots_are_given_up_last() -> None:
    fits = generation._fit_candidates(None, "head", True, slots=(8, 1), backend="hip_gfx1100")
    assert [(fit.slots, fit.kv_storage) for fit in fits] == [
        (8, "bf16"), (8, INT8), (1, "bf16"), (1, INT8)]


def test_a_backend_without_int8_kernels_refuses_it_by_name(monkeypatch) -> None:
    from hipengine.runtime import qwen4_exp_kv

    monkeypatch.setattr(qwen4_exp_kv, "is_registered", lambda key: False)
    assert order(None, None, False) == [("bf16", None)]
    with pytest.raises(NotImplementedError, match="hip_gfx1100 has no INT8"):
        order(INT8, None, False)


def admitted(context):
    return 512, object(), SimpleNamespace(context_tokens=context)


def test_the_first_fit_wins_and_then_the_longest_context() -> None:
    contexts = {"a": MemoryError("a"), "b": 100, "c": 300, "d": 300}

    def admit(fit):
        if isinstance(contexts[fit], Exception):
            raise contexts[fit]
        return admitted(contexts[fit])

    assert generation._select_fit("abcd", admit, wanted=100)[0] == "b"
    assert generation._select_fit("abcd", admit, wanted=500)[0] == "c"
    with pytest.raises(MemoryError, match="a"):
        generation._select_fit("a", admit, wanted=1)


def test_int8_and_the_drafter_change_what_is_admitted() -> None:
    cfg = config()
    residency = SimpleNamespace(config=cfg, device_weight_bytes=1 << 30, alternate_layout_bytes=0, staging_bytes=0)
    kwargs = dict(available_device_bytes=1 << 40, requested_context=65536, prefill_chunk_size=512)
    bf16 = resolve_qwen4_exp_context(residency, **kwargs)
    int8 = resolve_qwen4_exp_context(residency, kv_storage=INT8, **kwargs)
    assert int8.kv_bytes * 512 == bf16.kv_bytes * 260
    assert bf16.required_bytes - int8.required_bytes == bf16.kv_bytes - int8.kv_bytes
    draft = resolve_qwen4_exp_context(residency, extra_device_bytes=lambda n: 7 * n, **kwargs)
    assert draft.required_bytes - bf16.required_bytes == 7 * 65536


def test_one_slot_reserves_no_shared_pool() -> None:
    extra = lambda slots: generation._serving_extra_bytes(
        config(), slots=slots, owners=min(slots, 2), draft_model=None)(65536)
    assert extra(1) == 0
    assert extra(8) > extra(2) > 1 << 30


@pytest.mark.parametrize("at_1024, requested, chunk", [
    (131072, None, 1024),
    (131071, None, 512),
    (200000, 262144, 512),
])
def test_the_smallest_chunk_is_a_last_resort(at_1024, requested, chunk) -> None:
    def admit(plan, *, prefill_chunk_size, **_):
        return SimpleNamespace(context_tokens=262144 if prefill_chunk_size == 512 else at_1024)

    picked = generation._select_prefill_chunk(
        None, ladder=generation._AUTO_PREFILL_CHUNK_LADDER, available_device_bytes=0,
        requested_context=requested, native_context_length=1 << 20, resident_capacity=1,
        plan_fn=lambda *_args, **_kwargs: None, admit_fn=admit)
    assert picked[0] == chunk
