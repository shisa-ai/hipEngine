"""Rows of several requests get the kernels that rows of one draft check get."""

from types import SimpleNamespace

import pytest

from hipengine.generation import qwen4_exp_ar_batch
from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions
from hipengine.runtime import qwen4_exp_batch_gdn as batch_gdn
from hipengine.runtime import qwen4_exp_batch_runner as batch_module
from hipengine.runtime import qwen4_exp_runner as runtime
from tests.test_unit_qwen4exp_batch_expert_down_forwarding import _step
from tests.test_unit_qwen4exp_batch_runner import _fake_runner, _install_step_fakes

SCOPES = ("_SMALL_BLOCK", "_VERIFY_GR_DECODE_ROWS", "_VERIFY_Q5K_GATE", "_LOOM_VERIFY")


def _scopes():
    return {name: getattr(runtime, name).get() for name in SCOPES}


class _Plan(SimpleNamespace):
    """A generator that answers every plan field with a value of its own."""

    def __init__(self):
        super().__init__(_resident=object(), backend="hip_gfx1151",
                         runner=SimpleNamespace(max_sequence_length=4096, runtime=object()))
        # The fields a runner of one request takes over are the ones the plan decides.
        self.asked = names = []

        class Recorder:
            def __getattr__(self, name):
                names.append(name)
                raise AttributeError(name)

        _inherit_lane_decisions(Recorder(), SimpleNamespace())
        for number, name in enumerate(names):
            setattr(self, name, number + 1)


def test_the_batch_runner_receives_every_plan_choice_it_knows(monkeypatch):
    batch = _fake_runner(slots=1)
    monkeypatch.setattr(batch_module, "Qwen4ExpGGUFBatchRunner", lambda *a, **kw: batch)
    plan = _Plan()
    qwen4_exp_ar_batch.make_qwen4_exp_ar_batch_runner(plan, state_slots=1)
    known = [name for name in plan.asked if name in type(batch).__annotations__]
    assert len(known) > 25
    lost = [name for name in known
            if getattr(batch, name) not in (getattr(plan, name), bool(getattr(plan, name)))]
    assert lost == []


@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8, 9, 16, 17])
@pytest.mark.parametrize("rounded", [False, True])
def test_a_small_block_is_two_to_sixteen_rows(rows, rounded):
    owner = SimpleNamespace(verify_gr_decode_rows=True, verify_q5k_gate=True, loom_q8_enabled=True)
    outside = _scopes()
    with pytest.raises(RuntimeError, match="stop"):
        with runtime.small_block_kernels(owner, rows, rounded_gate=rounded):
            assert _scopes() == {
                "_SMALL_BLOCK": 2 <= rows <= 16,
                "_VERIFY_GR_DECODE_ROWS": 2 <= rows <= 16,
                "_VERIFY_Q5K_GATE": rounded and 2 <= rows <= 4,
                "_LOOM_VERIFY": owner if 2 <= rows <= 4 else None,
            }
            raise RuntimeError("stop")
    assert _scopes() == outside


@pytest.mark.parametrize("rows", [1, 3, 9, 16, 32])
def test_a_draft_check_of_any_size_asks_for_them(monkeypatch, rows):
    # Each kernel has a limit of its own; the compact map for one reaches 16 rows.
    cls = runtime.Qwen4ExpGGUFResidentModelRunner
    owner = object.__new__(cls)
    owner.closed, owner.mixed_taps = False, None
    owner.verify_gr_decode_rows = owner.verify_q5k_gate = owner.loom_q8_enabled = True
    monkeypatch.setattr(cls, "_verify_state_rows", lambda self, ids, **kwargs: _scopes())
    narrow = rows == 3
    assert owner.verify_target_block_state_rows(tuple(range(rows))) == {
        "_SMALL_BLOCK": True, "_VERIFY_GR_DECODE_ROWS": True,
        "_VERIFY_Q5K_GATE": narrow, "_LOOM_VERIFY": owner if narrow else None}


def test_a_plan_without_the_rounding_kernels_gets_only_the_exact_ones():
    with runtime.small_block_kernels(SimpleNamespace(), 3, rounded_gate=True):
        assert _scopes() == {"_SMALL_BLOCK": True, "_VERIFY_GR_DECODE_ROWS": False,
                             "_VERIFY_Q5K_GATE": False, "_LOOM_VERIFY": None}


@pytest.mark.parametrize("rows", [1, 2, 3])
def test_a_step_of_several_requests_runs_as_a_small_block(monkeypatch, rows):
    _install_step_fakes(monkeypatch)
    batch = _fake_runner(slots=4)
    batch.verify_gr_decode_rows = batch.verify_q5k_gate = batch.loom_q8_enabled = True
    seen = []

    def layer(residual_ptr, weights, **kwargs):
        seen.append(_scopes())
        return SimpleNamespace(ptr=residual_ptr + 0x10)

    monkeypatch.setattr(batch_module, "run_qwen4_exp_batch_gdn_layer", layer)
    monkeypatch.setattr(batch_module, "run_qwen4_exp_batch_qsa_layer", layer)
    _step(batch, rows)
    several = rows > 1
    assert seen and all(scope == {
        "_SMALL_BLOCK": several, "_VERIFY_GR_DECODE_ROWS": several,
        "_VERIFY_Q5K_GATE": False,  # Only a draft check may skip the exact repair.
        "_LOOM_VERIFY": batch if several else None,
    } for scope in seen)
    assert not runtime._SMALL_BLOCK.get()


@pytest.mark.parametrize("field", ["verify_gr_decode_rows", "loom_q8_enabled"])
def test_a_captured_segment_knows_which_small_block_kernels_it_holds(field):
    batch = _fake_runner(slots=1)
    before = batch._expert_down_policy()
    setattr(batch, field, True)
    assert batch._expert_down_policy() != before


@pytest.mark.parametrize("rows, small, asked", [
    (1, False, None), (2, False, None), (2, True, False), (4, True, False)])
def test_batched_gdn_inputs_use_the_fused_kernel_in_a_small_block(monkeypatch, rows, small, asked):
    calls = []

    def choose(weights, rows, *shape, single_decode):
        calls.append(single_decode)
        return lambda *args, **kwargs: calls.append("ran")

    monkeypatch.setattr(batch_gdn, "_gdn_verify_inputs_kernel", choose)
    monkeypatch.setattr(batch_gdn, "launch_gguf_linear", lambda *a, **kw: None)
    monkeypatch.setattr(batch_gdn, "overlap_next", lambda *a: None)
    monkeypatch.setattr(batch_gdn, "try_qwen4_exp_gdn_coeff_pair", lambda *a, **kw: True)
    buffer = SimpleNamespace(ptr=1)
    weight = SimpleNamespace(allocation=lambda *a: SimpleNamespace(tensor=buffer))
    token = runtime._SMALL_BLOCK.set(small)
    try:
        batch_gdn.run_qwen4_exp_batch_gdn_input_projections(
            SimpleNamespace(rows=rows, qkv_width=8192, core_width=4096, runtime=None), 1,
            dict.fromkeys(("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"), weight),
            state=SimpleNamespace(num_v_heads=32),
            scratch=SimpleNamespace(qkv=buffer, gate=buffer, alpha=buffer, beta=buffer), hidden=2048)
    finally:
        runtime._SMALL_BLOCK.reset(token)
    assert calls == ([] if asked is None else [asked, "ran"])


@pytest.mark.parametrize("rows, parts", [
    (1, [(1, 0)]), (8, [(8, 0)]), (9, [(7, 0), (2, 7)]), (16, [(8, 0), (8, 8)]), (17, [(8, 0), (7, 8), (2, 15)]),
    (64, [(8, first) for first in range(0, 64, 8)])])
def test_the_output_head_runs_in_parts_of_up_to_eight_rows(monkeypatch, rows, parts):
    seen = []
    monkeypatch.setattr(runtime, "launch_gguf_linear", lambda weight, x, out, count, k, n, **kwargs: seen.append(
        (count, (x - 1000) // (2048 * 4), (out - 9000) // (248320 * 4), kwargs["registered_variant"])))
    monkeypatch.setattr(runtime, "qwen4_exp_lm_head_variant", lambda weight, count, k, n: f"for {count}")
    runtime.launch_qwen4_exp_lm_head(None, 1000, 9000, rows, 2048, 248320)
    assert seen == [(count, first, first, f"for {count}") for count, first in parts]
