"""A lone MTP request lengthens a draft chain that is likely to be accepted."""
import ctypes
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.core.tensor import Device, DType, Tensor
from hipengine.generation import qwen35_gguf_mtp2 as mtp2
from hipengine.runtime import qwen35_gguf_nextn as nextn
from hipengine.speculative.frontier import SpecRequestPlan


def _proposal(budget=3):
    hidden = Tensor.from_handle(0x900, (1, 256), DType.BF16, Device("hip", 0))
    return nextn.Qwen35GGUFNextNDeviceProposal(
        request_id=0, root_token=5, root_position=40, budget=budget, result_ptr=0x100,
        result_nbytes=budget * 8, completion_event=1, stream=2, final_hidden=hidden,
        hidden_rows=Tensor.from_handle(0x800, (budget, 256), DType.BF16, Device("hip", 0)),
    )


class _Verifier:
    def __init__(self, reasons):
        self.reasons, self.asked = list(reasons), []

    def device_proposal_ready(self, budget, *, remaining_decode):
        self.asked.append((budget, remaining_decode))
        self.last_device_proposal_fallback_reason = self.reasons.pop(0) if self.reasons else None
        return self.last_device_proposal_fallback_reason is None


def _extend(probability, *, reasons=(), extra=2, planned=3, drafted=3, extendable=True):
    calls = []
    adapter = object.__new__(mtp2.Qwen35GGUFMTP2Adapter)
    adapter.candidate_budget, adapter.confident_extra_drafts = planned, extra

    def extend(proposal, *, last_token, extra):
        calls.append(("extend", last_token, extra))
        return replace(proposal, budget=5, result_nbytes=40, hidden_rows=None) if extendable else None

    executor = SimpleNamespace(
        read_proposal_confidence=lambda p: calls.append(("read",)) or (77, probability),
        extend_device_proposal=extend)
    state = SimpleNamespace(
        request_id=0, verifier=_Verifier(reasons), provider=SimpleNamespace(executor=executor))
    target = SimpleNamespace(
        prepare_native_spec_target_graph=lambda ids, **kw: calls.append(("capture", len(ids))))
    result = adapter._extend_confident_proposal(
        state, target, _proposal(drafted), max_drafts=drafted + extra if drafted == planned else drafted,
        remaining_decode=50)
    return int(result.budget), calls


@pytest.mark.parametrize(("probability", "budget"), [(0.95, 5), (0.6, 5), (0.59, 3), (0.0, 3)])
def test_only_a_likely_chain_grows(probability, budget):
    drafted, calls = _extend(probability)
    assert drafted == budget
    assert (("extend", 77, 2) in calls) is (budget == 5)


def test_the_longer_target_graph_is_captured_on_first_use():
    assert _extend(0.9, reasons=["target_graph_not_cached"]) == (
        5, [("capture", 6), ("read",), ("extend", 77, 2)])


@pytest.mark.parametrize("kwargs", [
    {"extra": 0},                                              # operator-set depth
    {"drafted": 2},                                            # the plan was cut short
    {"reasons": ["remaining_decode"]},                         # no room to verify five
    {"reasons": ["target_graph_not_cached", "capture_failed"]},
])
def test_the_planned_proposal_stands_without_reading_it_back(kwargs):
    drafted, calls = _extend(0.99, **kwargs)
    assert drafted == kwargs.get("drafted", 3)
    assert ("read",) not in calls


def test_a_failed_extension_keeps_the_planned_drafts():
    assert _extend(0.99, extendable=False)[0] == 3


def test_confidence_is_the_probability_of_the_whole_chain():
    tiles = np.full((7, 4), -np.inf, dtype=np.float32)
    # Each row: the winner, one rival tile, and unused capacity that must not count.
    for row, rival in enumerate((-np.inf, 0.0, np.log(1 / 3))):
        tiles[row, :2] = (10.0, 10.0 + rival)
    results = np.zeros(7, dtype=nextn._NEXTN_TOP1_RESULT_DTYPE)
    results["token"], results["value"] = np.arange(7) + 100, 10.0
    log = []

    class Runtime:
        def memcpy_async(self, dst, src, nbytes, kind, stream):
            ctypes.memmove(dst, src, nbytes)
            log.append(stream)

        def stream_synchronize(self, stream):
            log.append("sync")

    executor = object.__new__(nextn.Qwen35GGUFNextNExecutor)
    executor.runtime, executor._slot = Runtime(), lambda request_id: 0
    executor._proposal_results_host = np.empty((1, 7), dtype=nextn._NEXTN_TOP1_RESULT_DTYPE)
    executor._proposal_tile_maxima = DeviceBuffer(tiles.ctypes.data, tiles.nbytes)
    executor._lm_head_top1_block_values = DeviceBuffer(1, 16)
    token, probability = executor.read_proposal_confidence(
        replace(_proposal(), result_ptr=results.ctypes.data))
    assert token == 102 and log == [2, 2, "sync"]
    assert probability == pytest.approx(1.0 * 0.5 * 0.75, rel=1e-5)


def _plan(counts, rows=None, most=()):
    n = len(counts)
    return SpecRequestPlan(
        operation_id="op", cycle_id=1, request_ids=tuple(range(n)), resident_slots=tuple(range(n)),
        candidate_counts=counts, reasons=("speculative_qualified",) * n, k0_classes=("not_k0",) * n,
        mode="verify_chain", capability_key="c", provider_key="p",
        target_transaction_mode="reversible_journal", provider_transaction_mode="reversible_journal",
        proposal_widths=(n,), target_row_decomposition=rows or (n + sum(counts),),
        context_bucket_size=256, execution_route="graph",
        max_candidate_counts=most)


def test_plan_follows_the_drafts_actually_made():
    plan = _plan((3,), most=(5,))
    assert plan.with_candidate_counts((3,)) is plan
    for drafted in (5, 2):
        changed = plan.with_candidate_counts((drafted,))
        assert changed.candidate_counts == (drafted,)
        assert changed.target_row_decomposition == (drafted + 1,)


@pytest.mark.parametrize(("plan", "counts"), [
    (_plan((3,)), (0,)), (_plan((3,)), (3, 3)), (_plan((3, 3), rows=(4, 4), most=(3, 5)), (3, 5)),
    (_plan((3,)), (4,)), (_plan((3,), most=(5,)), (6,)),
])
def test_plan_rejects_rows_it_never_planned(plan, counts):
    with pytest.raises(ValueError):
        plan.with_candidate_counts(counts)


@pytest.mark.parametrize(("default", "budget", "extra", "dms"), [
    (True, 3, 2, False), (False, 3, 0, False), (True, 6, 0, False),
    (True, 3, 0, True), (False, 5, 0, True),
])
def test_only_the_default_depth_may_grow(monkeypatch, default, budget, extra, dms):
    monkeypatch.setattr(mtp2, "validate_staged_target_adapter", lambda adapter: None)
    generator = SimpleNamespace(
        backend="hip_gfx1151", execution_profile="production", physical_target_plan=None,
        physical_target_width_depths=((1, budget),), speculative_candidate_budget_is_default=default,
        dms_metadata_path="sidecar.json" if dms else None)
    adapter = mtp2.Qwen35GGUFMTP2Adapter(
        SimpleNamespace(generator=generator, capacity=1), enabled=True,
        target_verify_mode="native", candidate_budget=budget)
    assert adapter.confident_extra_drafts == extra
    assert adapter.max_singleton_drafts == (7 if default and not dms else budget)


@pytest.mark.parametrize('capacity,expected', [(1, 5), (2, 7), (8, 7)])
def test_dense_copies_fit_the_funded_verifier(monkeypatch, capacity, expected):
    monkeypatch.setattr(mtp2, 'validate_staged_target_adapter', lambda adapter: None)
    generator = SimpleNamespace(
        backend='hip_gfx1151', execution_profile='production', physical_target_plan=None,
        physical_target_width_depths=((1, 3),), speculative_candidate_budget_is_default=True,
        model_plugin=SimpleNamespace(speculative_mtp2_adapter='dense_nextn'))
    adapter = mtp2.Qwen35GGUFMTP2Adapter(
        SimpleNamespace(generator=generator, capacity=capacity), enabled=True,
        target_verify_mode='native', candidate_budget=3)
    assert adapter.copied_drafts == adapter.max_singleton_drafts == expected


@pytest.mark.parametrize(("counts", "most", "rows"), [
    ((3,), (5,), (6, 5)), ((3,), (), (4, 3)), ((3, 3), (), (8, 6)),
])
def test_claims_reserve_the_deepest_admitted_chain(counts, most, rows):
    adapter = object.__new__(mtp2.Qwen35GGUFMTP2Adapter)
    adapter._max_physical_requests = lambda: 4
    claims = adapter.component_claims(_plan(counts, most=most))
    assert claims["target"].units_by_pool() == {"gguf_mtp2.target_rows": rows[0]}
    assert claims["provider"].units_by_pool() == {"gguf_mtp2.provider_rows": rows[1]}


def test_an_outdated_graph_is_captured_again():
    """A graph of another context bucket or of other buffers is replaced, and a place that fits none is skipped."""
    from hipengine.runtime.gguf_native_spec_cycle import NativeSpecTargetGraphUnsupportedError

    for reason in ("target_graph_configuration_miss", "target_graph_context_bucket_miss",
                   "target_graph_binding_generation_miss"):
        assert _extend(0.9, reasons=[reason]) == (5, [("capture", 6), ("read",), ("extend", 77, 2)])
    state = SimpleNamespace(request_id=0, verifier=_Verifier(["target_graph_context_bucket_miss"]))

    def refuse(ids, **kwargs):
        raise NativeSpecTargetGraphUnsupportedError("target_graph_context_bucket_miss")

    target = SimpleNamespace(prepare_native_spec_target_graph=refuse)
    assert not mtp2.Qwen35GGUFMTP2Adapter._checks_depth(state, target, 5, root_token=1, remaining_decode=9)


def _copies(generated, *, limit=7, most=7, reasons=(), sampled=False):
    """What a request copies whose prompt holds 40 tokens that its answer repeats."""
    adapter = object.__new__(mtp2.Qwen35GGUFMTP2Adapter)
    adapter.candidate_budget, adapter.copied_drafts, adapter.generator = 3, most, SimpleNamespace()
    made = []
    executor = SimpleNamespace(copy_device_proposal=lambda *args: made.append(args) or "proposal")
    verifier = _Verifier(reasons)
    ready = verifier.device_proposal_ready
    verifier.device_proposal_ready = lambda budget, *, remaining_decode, sampled=False: ready(
        budget, remaining_decode=remaining_decode)
    state = SimpleNamespace(request_id=4, verifier=verifier, provider=SimpleNamespace(executor=executor),
                            copies=None, copied=(9,))
    row = SimpleNamespace(prompt_ids=tuple(range(100, 140)), slot=SimpleNamespace(generated_ids=list(generated)))
    proposal = adapter._copied_proposal(
        state, row, SimpleNamespace(position=70), max_drafts=limit, remaining_decode=50, sampled=sampled)
    return proposal, state.copied, made


@pytest.mark.parametrize("sampled", [False, True])
def test_a_sure_repeat_is_copied_without_the_draft_layer(sampled):
    copied = tuple(range(130, 137))
    assert _copies(range(100, 130), sampled=sampled) == ("proposal", copied, [(4, 129, 70, copied)])


@pytest.mark.parametrize("kwargs", [
    {"generated": range(100, 115)},                      # 15 matching tokens are not sure enough
    {"generated": range(200, 230)},                      # nothing to copy
    {"generated": range(100, 130), "most": 0},           # a depth the operator set
    {"generated": range(100, 130), "limit": 3},          # the plan was cut short
    {"generated": range(100, 130), "reasons": ["remaining_decode"]},
])
def test_other_cycles_draft_as_before(kwargs):
    assert _copies(kwargs.pop("generated"), **kwargs) == (None, (), [])


def test_copies_and_extensions_need_the_default_depth_and_the_paged_cache():
    free = SimpleNamespace(speculative_candidate_budget_is_default=True)
    assert mtp2.copied_drafts(free, capacity=2, budget=3) == 7
    assert mtp2.confident_extra_drafts(free, 3) == 2
    for bound in (SimpleNamespace(), SimpleNamespace(speculative_candidate_budget_is_default=True, dms_metadata_path="x")):
        assert mtp2.copied_drafts(bound, capacity=1, budget=3) == 0 == mtp2.confident_extra_drafts(bound, 3)


def test_a_backend_may_keep_the_fixed_default_depth(monkeypatch):
    monkeypatch.setattr(
        mtp2, "backend_package_capability",
        lambda backend, name, default: 0 if backend == "hip_gfx1100" else default,
    )
    free = SimpleNamespace(speculative_candidate_budget_is_default=True)
    assert mtp2.confident_extra_drafts(SimpleNamespace(**{**free.__dict__, "backend": "hip_gfx1100"}), 3) == 0
    assert mtp2.confident_extra_drafts(SimpleNamespace(**{**free.__dict__, "backend": "hip_gfx1151"}), 3) == 2


def test_the_hidden_rows_of_a_check_are_those_of_the_route_that_ran():
    from hipengine.runtime.qwen35_gguf_mtp import Qwen35GGUFTransactionalVerifier as Verifier

    verifier = SimpleNamespace(journal=SimpleNamespace(hidden_rows_tensor=lambda rows: ("journal", rows)))
    graph = SimpleNamespace(native_device_accept_commit=True,
                            device_state_commit_buffers=SimpleNamespace(hidden_taps_src="graph"))
    eager = SimpleNamespace(native_device_accept_commit=False, batch=SimpleNamespace(rows=8))
    assert Verifier.checked_hidden_rows(verifier, graph) == "graph"
    assert Verifier.checked_hidden_rows(verifier, eager) == ("journal", 8)
