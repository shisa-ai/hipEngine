"""Qwen4 automatic MTP admission and the gfx1100 break-even policy."""

from types import SimpleNamespace

import pytest

from hipengine.generation.qwen4_exp_serving_mtp import Qwen4ExpServingMTP
from hipengine.models.qwen4_exp import Qwen4ExpGGUFModel
from hipengine.speculative.serving import SpeculativeMTPServingKey
from tests._qwen4exp_ar_batch_fixtures import (
    FakeBatchRunner, FakeC1Runner, FakeMTPProvider, make_generator,
)
from tests.test_unit_qwen4exp_ar_batch_decode import _register


def _key(mode: str, *, backend: str = "hip_gfx1100", arch: str = "gfx1100"):
    return SpeculativeMTPServingKey(
        artifact_sha256=None,
        artifact_size_bytes=None,
        content_verified=False,
        backend=backend,
        target_arch=arch,
        weight_quant="gguf_qwen4_35b_a3b_ud_q4_k_xl",
        kv_storage="bf16",
        kv_layout="uniform",
        realized_group_rows=1,
        resident_capacity=1,
        candidate_budget=4,
        sampling_mode=mode,
        memory_fit=True,
    )


def test_gfx1100_automatic_mtp_covers_greedy_and_processed_but_not_sampled() -> None:
    model = Qwen4ExpGGUFModel()
    for mode in ("greedy_fast", "processed_argmax"):
        decision = model.resolve_speculative_mtp_serving_plan(
            key=_key(mode), request_mode="automatic",
        )
        assert decision.admitted and decision.automatic_eligible
        assert decision.implementation_key == "gguf_qwen4exp_mtp_bf16_c1_discrete"
    sampled = model.resolve_speculative_mtp_serving_plan(
        key=_key("sampled"), request_mode="automatic",
    )
    assert sampled.admitted and not sampled.automatic_eligible
    assert sampled.implementation_key == "gguf_qwen4exp_mtp_bf16_c1_discrete_sampled"
    explicit = model.resolve_speculative_mtp_serving_plan(
        key=_key("sampled"), request_mode="explicit",
    )
    assert explicit.admitted and explicit.selected_candidate_count == 4


@pytest.mark.parametrize(
    "backend, prompt, output, worth",
    [
        ("hip_gfx1100", 4096, 16, False),   # 94 ms draft prefill vs 72 ms saved
        ("hip_gfx1100", 4096, 32, True),
        ("hip_gfx1100", 16384, 64, False),  # 377 ms vs 288 ms
        ("hip_gfx1100", 16384, 128, True),
        ("hip_gfx1100", 32768, 128, False), # 753 ms vs 576 ms
        ("hip_gfx1100", 32768, 256, True),
        ("hip_gfx1100", 512, 16, True),
        ("hip_gfx1151", 32768, 16, True),   # other backends keep their policy
    ],
)
def test_automatic_draft_worth_uses_measured_gfx1100_costs(backend, prompt, output, worth) -> None:
    owner = Qwen4ExpServingMTP()
    owner.generator = SimpleNamespace(backend=backend)
    row = SimpleNamespace(
        prompt_ids=tuple(range(prompt)),
        request=SimpleNamespace(max_tokens=output),
    )
    assert Qwen4ExpServingMTP._automatic_draft_worth(owner, row) is worth


def test_automatic_draft_worth_reads_the_backend_capability(monkeypatch) -> None:
    monkeypatch.setattr(
        "hipengine.kernels.hip_gfx1151.GGUF_AUTO_MTP_DRAFT_COSTS",
        {"prefill_us_per_prompt_token": 1000.0, "decode_saving_ms_per_output_token": 0.1},
        raising=False,
    )
    owner = Qwen4ExpServingMTP()
    owner.generator = SimpleNamespace(backend="hip_gfx1151")
    row = SimpleNamespace(
        prompt_ids=(1,) * 4096,
        request=SimpleNamespace(max_tokens=16),
    )
    assert Qwen4ExpServingMTP._automatic_draft_worth(owner, row) is False


@pytest.fixture
def gfx1100_serving(monkeypatch):
    monkeypatch.setattr("hipengine.runtime.qwen4_exp_batch_runner.Qwen4ExpGGUFBatchRunner", FakeBatchRunner)
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.Qwen4ExpGGUFResidentModelRunner",
                        lambda *args, **kwargs: FakeC1Runner(bias=10))
    monkeypatch.setattr("hipengine.generation.qwen4_exp_gguf.check_kernels", lambda *args: ("kernels",))
    monkeypatch.setattr("hipengine.generation.qwen4_exp_serving_mtp.Qwen4ExpGGUFMTPDraftRunner",
                        lambda *args, **kwargs: FakeMTPProvider().draft)
    generator = make_generator()
    generator.backend = "hip_gfx1100"
    generator.runner.max_sequence_length = 8192
    provider = FakeMTPProvider()
    provider.draft.max_sequence_length = 8192
    generator._speculative_provider = provider
    generator._set_resident_capacity(1)
    native = generator.create_resident_model_runner(capacity=1)
    native.prepare()
    yield native
    native.close()


def test_automatic_short_horizon_skips_drafting_but_explicit_keeps_it(gfx1100_serving) -> None:
    native = gfx1100_serving
    prompt = (1,) * 4096
    _register(native, 1, prompt, max_tokens=16, speculative_mtp_automatic=True)
    native.register_speculative_request(1, 2)
    assert native._row(1).mtp_budget == 0

    _register(native, 2, prompt, max_tokens=256, speculative_mtp_automatic=True)
    native.register_speculative_request(2, 2)
    assert native._row(2).mtp_budget == 2

    _register(native, 3, prompt, max_tokens=16, speculative_mtp_automatic=False)
    native.register_speculative_request(3, 2)
    assert native._row(3).mtp_budget == 2


def test_automatic_short_horizon_fallback_keeps_shared_prefix_eligibility(gfx1100_serving) -> None:
    native = gfx1100_serving
    native._prompts.mode = "radix"
    prompt_a = (1,) * 4096 + (2,)
    prompt_b = (1,) * 4096 + (3,)
    _register(native, 1, prompt_a, max_tokens=16, speculative_mtp_automatic=True)
    _register(native, 2, prompt_b, max_tokens=16, speculative_mtp_automatic=True)
    for request_id in (1, 2):
        native.register_speculative_request(request_id, 2)
    rows = [native._row(request_id) for request_id in (1, 2)]
    assert all(row.mtp_budget == 0 and row.draft is None for row in rows)
    assert all(native._cohort_eligible_row(row) for row in rows)
    pending = [SimpleNamespace(request_id=1), SimpleNamespace(request_id=2)]
    target, peers = native._cohort_peer_targets(rows[0], pending, set())
    assert target == 4096 and peers == {2}
