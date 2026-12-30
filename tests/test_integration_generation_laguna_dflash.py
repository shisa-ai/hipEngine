from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from hipengine.generation.registry import GenerationRequest
from hipengine.speculative.registry import SpeculativeProviderConfig


class _Tokenizer:
    eos_token_id = 2
    eot_token_id = 24
    byte_decoder = {}

    def decode(self, token_ids, *, skip_special: bool = False) -> str:
        pieces = {10: "A", 11: "B", 12: "C", 13: "D", 24: "</assistant>"}
        hidden = {2, 24} if skip_special else set()
        return "".join(pieces.get(int(token), f"T{int(token)}") for token in token_ids if int(token) not in hidden)


class _Runtime:
    def device_synchronize(self) -> None:
        return None


class _TargetSession:
    events: list[str] = []

    def __init__(self) -> None:
        self.runtime = _Runtime()
        self.position = -1
        self.closed = False

    def reset_state(self) -> None:
        self.events.append("target_reset")
        self.position = -1

    def close(self) -> None:
        self.events.append("target_close")
        self.closed = True


class _TargetGenerator:
    def __init__(self, model: Path, cache: Path) -> None:
        self.model_path = model
        self.backend = "hip_gfx1151"
        self.context_length = 4096
        self.tokenizer = _Tokenizer()
        self.repacked_cache_path = cache
        self._lock = threading.RLock()
        self._closed = False
        self.prepared = 0
        self.session = _TargetSession()
        self.last_generation_outputs = ()
        self.last_batch_generation = None
        self.resident_weights = None

    def _prepare_locked(self) -> None:
        self.prepared += 1

    def _open_session_locked(self) -> _TargetSession:
        return self.session

    def _prepare_request(self, request: GenerationRequest) -> tuple[tuple[int, ...], dict]:
        if len(request.prompts) != 1:
            raise ValueError("exactly one prompt")
        prompt = request.prompts[0]
        if isinstance(prompt, str):
            raise TypeError("test target accepts token IDs")
        return tuple(int(token) for token in prompt), {}


class _Drafter:
    events: list[str] = []

    def __init__(self, target_session, drafter_model, *, candidate_budget, **kwargs) -> None:
        del drafter_model, kwargs
        self.target = target_session
        self.candidate_budget = int(candidate_budget)
        self._closed = False
        self.reset_calls = 0

    def reset_state(self) -> None:
        self.events.append("drafter_reset")
        self.reset_calls += 1

    def close(self) -> None:
        self.events.append("drafter_close")
        self._closed = True


class _Cycle:
    prefill_chunk_size = 3
    events: list[str] = []
    sequence = (10, 11, 24, 13)
    max_copied = 7

    def __init__(self, target, drafter) -> None:
        self.target = target
        self.drafter = drafter
        self.closed = False
        self.index = 0

    def prefill(self, token_ids, *, more=0):
        self.events.append("prefill")
        self.more = more
        self.target.position += len(tuple(token_ids))
        self.index = 1
        return SimpleNamespace(next_token_id=self.sequence[0], next_token_logit=1.0)

    def run_cycle(self, root_token_id, *, remaining_decode, stop_token_ids=(), copied=()):
        assert int(root_token_id) == int(self.sequence[self.index - 1])
        stops = set(int(token) for token in stop_token_ids)
        visible = []
        while self.index < len(self.sequence) and len(visible) < min(2, remaining_decode):
            token = int(self.sequence[self.index])
            visible.append(token)
            self.index += 1
            if token in stops:
                break
        next_token = None if not visible or visible[-1] in stops or self.index >= len(self.sequence) else visible[-1]
        self.target.position += len(visible)
        proposal = SimpleNamespace(
            candidate_token_ids=(11, 24, 13, 14),
            topk_values=((1.0,),) * 4,
        )
        target_result = SimpleNamespace(
            accepted_draft_count=max(0, len(visible) - 1),
            target_top1_values=(1.0,) * (len(visible) + 1),
            next_token_id=next_token,
        )
        return SimpleNamespace(
            visible_output_ids=tuple(visible),
            proposal=proposal,
            target_batch=SimpleNamespace(tokens=(root_token_id, *visible)),
            target_result=target_result,
            proposal_seconds=0.001,
            target_verify_seconds=0.002,
            draft_commit_enqueue_seconds=0.0001,
            cycle_host_seconds=0.004,
            verifier_addresses_stable=True,
        )

    def close(self) -> None:
        self.events.append("cycle_close")
        self.closed = True


def _request(**overrides) -> GenerationRequest:
    values = {
        "prompts": ((7, 8),),
        "max_tokens": 3,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": False,
    }
    values.update(overrides)
    return GenerationRequest(**values)


def _model_files(tmp_path: Path):
    """A model without a repacked cache, and a plain drafter directory."""

    tmp_path.mkdir(parents=True, exist_ok=True)
    model = tmp_path / "laguna.gguf"
    model.touch()
    drafter = tmp_path / "laguna-dflash"
    drafter.mkdir()
    return model, None, drafter


def test_laguna_dflash_children_are_private_and_bounded(tmp_path, monkeypatch):
    import hipengine.generation.laguna_dflash as module

    model, cache, snapshot = _model_files(tmp_path)
    target = _TargetGenerator(model, cache)
    sessions = []
    events = []
    _Cycle.events = events
    _Drafter.events = events
    _TargetSession.events = events

    def open_session():
        session = _TargetSession()
        sessions.append(session)
        return session

    target._open_session_locked = open_session
    monkeypatch.setattr(module, "LagunaDFlashResidentDrafter", _Drafter)
    monkeypatch.setattr(module, "LagunaDFlashResidentCycle", _Cycle)
    provider = module.LagunaDFlashTextProvider(
        target, SpeculativeProviderConfig("dflash", snapshot, 4))
    first = provider.create_child(_request(prompts=(tuple(range(11)),)))
    second = provider.create_child(_request(prompts=(tuple(range(5)),)))
    assert target.prepared == 0
    assert not sessions
    assert first.advance() is None
    assert events.count("prefill") == 1
    assert first.prefilled == 3 and first.cycle.more == 8 and not first.generated
    assert second.advance() is None
    assert second.prefilled == 3 and not second.generated
    assert sessions[0] is not sessions[1]
    first.close(reason="cancel")
    assert sessions[0].closed
    assert not sessions[1].closed
    assert second.advance() is None
    assert events.count("prefill") == 3
    output = second.advance()
    assert output.generated_token_ids == (10, 11, 24)
    assert output.text == "AB"
    previous = second.cycle
    second.close(reason="completed")
    second.close(reason="shutdown")
    assert not sessions[1].closed and sessions[1].position == -1
    assert previous.drafter.reset_calls == 1
    third = provider.create_child(_request())
    assert third.advance() is None
    assert third.cycle is previous and len(sessions) == 2
    assert third.prefilled == 2 and third.generated == [10]
    assert third.advance().generated_token_ids == output.generated_token_ids
    third.close(reason="completed")
    provider.close()
    assert events.count("cycle_close") == 2
    assert all(session.closed for session in sessions)


def test_laguna_dflash_bounded_provider_through_service(tmp_path, monkeypatch):
    import hipengine.generation.laguna_dflash as module
    from hipengine.generation.engine_loop import SubmitPollTextGenerator
    from hipengine.generation.engine_service import EngineService
    from hipengine.generation.laguna_gguf import LagunaGGUFGenerator
    from hipengine import LLM, SamplingParams

    class Target(_TargetGenerator):
        supports_speculative = True
        supports_speculative_mtp = False
        create_generic_speculative_child = LagunaGGUFGenerator.create_generic_speculative_child
        generate_speculative_detailed = LagunaGGUFGenerator.generate_speculative_detailed

        def close(self):
            self._speculative_provider.close()
            self._closed = True

    model, cache, snapshot = _model_files(tmp_path)
    target = Target(model, cache)
    threads = []
    sessions = []

    def open_session():
        threads.append(threading.get_ident())
        session = _TargetSession()
        sessions.append(session)
        return session

    target._open_session_locked = open_session
    monkeypatch.setattr(module, "LagunaDFlashResidentDrafter", _Drafter)
    monkeypatch.setattr(module, "LagunaDFlashResidentCycle", _Cycle)
    target._speculative_provider = module.LagunaDFlashTextProvider(
        target, SpeculativeProviderConfig("dflash", snapshot, 4))
    adapter = SubmitPollTextGenerator(target, capacity=2)
    service = EngineService(adapter, idle_wait_seconds=0.001)
    try:
        llm = LLM(str(model), backend="hip_gfx1151", speculative_provider="dflash",
                  draft_model=str(snapshot), speculative_candidate_budget=4)
        llm._text_generator = service
        params = SamplingParams(max_tokens=3, temperature=0.0)
        outputs = llm.generate_speculative_detailed(((7, 8), (9, 8)), params)
        assert [output.generated_token_ids for output in outputs] == [(10, 11, 24)] * 2
        chunks = tuple(llm.stream_speculative_detailed((7, 8), params))
        assert chunks[-1].generated_token_ids == outputs[0].generated_token_ids
        assert set(threads) == {service.driver_thread_id}
        assert len({id(session) for session in sessions}) == 2
        assert sum(not session.closed for session in sessions) == 1
        assert not adapter._generic_speculative_children
    finally:
        service.close()
    assert all(session.closed for session in sessions)


@pytest.mark.parametrize("failure", ["drafter", "cycle", "prefill"])
def test_laguna_dflash_child_setup_failure_releases_private_owners(
    tmp_path, monkeypatch, failure,
):
    import hipengine.generation.laguna_dflash as module

    model, cache, snapshot = _model_files(tmp_path)
    target = _TargetGenerator(model, cache)
    events = []
    _TargetSession.events = events
    _Drafter.events = events
    _Cycle.events = events
    monkeypatch.setattr(module, "LagunaDFlashResidentDrafter", _Drafter)
    monkeypatch.setattr(module, "LagunaDFlashResidentCycle", _Cycle)
    provider = module.LagunaDFlashTextProvider(
        target, SpeculativeProviderConfig("dflash", snapshot, 4))

    def fail(*args, **kwargs):
        raise RuntimeError("injected child failure")

    if failure == "drafter":
        monkeypatch.setattr(module, "LagunaDFlashResidentDrafter", fail)
    elif failure == "cycle":
        monkeypatch.setattr(module, "LagunaDFlashResidentCycle", fail)
    else:
        monkeypatch.setattr(_Cycle, "prefill", fail)
    child = provider.create_child(_request())
    with pytest.raises(RuntimeError, match="injected child failure"):
        child.advance()
    child.close(reason="error")
    assert target.session.closed
    assert events.count("target_close") == 1
    assert events.count("drafter_close") == (failure != "drafter")
    assert events.count("cycle_close") == (failure == "prefill")
    provider.close()


@pytest.mark.parametrize("stage", ["setup", "prefill", "verify"])
def test_laguna_cancel_during_a_tick_discards_the_session(tmp_path, monkeypatch, stage):
    import hipengine.generation.laguna_dflash as module
    from hipengine.generation.deadline import GenerationCancellationToken, GenerationCancelled

    model, cache, snapshot = _model_files(tmp_path)
    target = _TargetGenerator(model, cache)
    token = GenerationCancellationToken()
    # Scheduler-owned requests defer acknowledgement until after reclamation.
    token.set_cancel_dispatch(lambda details: None)
    monkeypatch.setattr(module, "LagunaDFlashResidentDrafter", _Drafter)
    monkeypatch.setattr(module, "LagunaDFlashResidentCycle", _Cycle)
    provider = module.LagunaDFlashTextProvider(
        target, SpeculativeProviderConfig("dflash", snapshot, 4))
    child = provider.create_child(_request(cancellation_token=token))
    if stage == "verify":
        assert child.advance() is None
    if stage == "setup":
        monkeypatch.setattr(target, "_prepare_locked", token.cancel)
    else:
        monkeypatch.setattr(target.session.runtime, "device_synchronize", token.cancel)
    with pytest.raises(GenerationCancelled):
        child.advance()
    assert not token.cancelled and token.cancel_requested
    assert child.generated == ([10] if stage == "verify" else [])
    if stage == "setup":
        assert target.session.position == -1
    child.close(reason="cancel")
    assert target.session.closed and provider._idle is None
    provider.close()


@pytest.mark.parametrize("broken", ["target", "drafter"])
def test_laguna_failed_reset_never_publishes_a_partial_session(tmp_path, monkeypatch, broken):
    import hipengine.generation.laguna_dflash as module

    model, cache, snapshot = _model_files(tmp_path)
    target = _TargetGenerator(model, cache)
    monkeypatch.setattr(module, "LagunaDFlashResidentDrafter", _Drafter)
    monkeypatch.setattr(module, "LagunaDFlashResidentCycle", _Cycle)
    monkeypatch.setattr(target, "_open_session_locked", _TargetSession)
    provider = module.LagunaDFlashTextProvider(
        target, SpeculativeProviderConfig("dflash", snapshot, 4))
    child = provider.create_child(_request(max_tokens=1))
    assert child.advance().generated_token_ids == (10,)
    cycle = child.cycle

    def fail():
        raise RuntimeError("injected reset failure")

    monkeypatch.setattr(getattr(cycle, broken), "reset_state", fail)
    with pytest.raises(RuntimeError, match="injected reset failure"):
        child.close(reason="completed")
    assert cycle.closed and cycle.target.closed and cycle.drafter._closed
    assert provider._idle is None
    assert provider.generate_detailed(_request())[0].generated_token_ids == (10, 11, 24)
    assert provider._idle is not cycle
    provider.close()


def test_laguna_dflash_child_zero_budget_allocates_no_model_state(tmp_path):
    import hipengine.generation.laguna_dflash as module

    model, cache, snapshot = _model_files(tmp_path)
    target = _TargetGenerator(model, cache)
    provider = module.LagunaDFlashTextProvider(
        target, SpeculativeProviderConfig("dflash", snapshot, 4))
    child = provider.create_child(_request(max_tokens=0))
    output = child.advance()
    assert output.generated_token_ids == ()
    assert output.finish_details.reason == "length"
    assert target.prepared == 0
    assert child.cycle is None
    child.close(reason="completed")
    assert not target.session.closed
    provider.close()


def test_laguna_dflash_provider_reports_rejected_economics(
    tmp_path,
) -> None:
    from hipengine.generation.laguna_dflash import (
        LagunaDFlashTextProvider,
    )

    model, cache, snapshot = _model_files(tmp_path)
    target = _TargetGenerator(model, cache)
    provider = LagunaDFlashTextProvider(
        target,
        SpeculativeProviderConfig("dflash", snapshot, 4),
    )

    assert provider.capabilities() == {
        "provider": "dflash",
        "attachment_mode": "independent",
        "supported_modes": ["verify_chain"],
        "tree_supported": False,
        "tree_unsupported_reason": "registered Laguna DFlash provider exposes chain proposals only",
        "transaction_mode": "journal",
        "provider_state_key": "laguna_dflash_state_bf16",
        "provider_kv_key": "laguna_dflash_kv_bf16",
        "resource_ownership": "independent provider state/KV/workspaces",
        "policy": "explicit_only",
        "default_enabled": False,
        "streaming_compatible": True,
        "candidate_budget": 4,
        "exactness_mode": "target_corrected_greedy",
        "processed_target_verification": False,
        "supported_sampling_fields": [
            "stop_token_ids", "stop_token_sequences"],
        "target": {
            "model": "laguna.gguf",
            "quant": "Q4_K_M",
        },
        "drafter": {
            "model": "laguna-dflash",
            "dtype": "bf16",
        },
        "fallback_reason": "d4_full_suite_speedup_0p9469x_below_1p10",
        "performance_claim": False,
        "economics_evidence": "benchmarks/results/2026-07-23-gfx1151-laguna-dflash-category-economics-post-prefill.json",
    }
    assert target.prepared == 0


def test_laguna_dflash_provider_blocking_streaming_stop_and_close_order(
    tmp_path,
    monkeypatch,
) -> None:
    import hipengine.generation.laguna_dflash as module

    model, cache, snapshot = _model_files(tmp_path)
    target = _TargetGenerator(model, cache)
    events: list[str] = []
    _TargetSession.events = events
    _Drafter.events = events
    _Cycle.events = events
    monkeypatch.setattr(module, "LagunaDFlashResidentDrafter", _Drafter)
    monkeypatch.setattr(module, "LagunaDFlashResidentCycle", _Cycle)
    provider = module.LagunaDFlashTextProvider(
        target,
        SpeculativeProviderConfig("dflash", snapshot, 4),
    )

    blocked = provider.generate_detailed(_request())[0]
    chunks = list(provider.stream_detailed(_request()))

    assert blocked.text == "AB"
    assert blocked.generated_token_ids == (10, 11, 24)
    assert blocked.finish_details is not None
    assert blocked.finish_details.reason == "eos"
    assert "".join(chunk.text for chunk in chunks) == "AB"
    assert chunks[-1].generated_token_ids == (10, 11, 24)
    assert chunks[-1].finish_details is not None
    assert chunks[-1].finish_details.reason == "eos"
    assert target.prepared == 1
    # Fresh sessions start empty; reset both cursors before publishing the idle cycle.
    assert events.count("target_reset") == 2
    assert events.count("drafter_reset") == 2
    assert blocked.telemetry is not None
    diagnostics = blocked.telemetry.to_json_dict()["diagnostics"]
    assert diagnostics["provider"] == "dflash"
    assert diagnostics["candidate_budget"] == 4
    assert diagnostics["performance_claim"] is False
    assert target.last_generation_outputs[0].generated_token_ids == (10, 11, 24)
    assert target.last_batch_generation["path"] == "laguna_dflash_b4_c1"
    assert target.last_batch_generation["speculative"] == {
        "provider": "dflash",
        "candidate_budget": 4,
        "cycles": 1,
        "accepted_draft_tokens": 1,
        "draft_tokens_proposed": 4,
        "target_verify_rows": 3,
        "exactness_mode": "target_corrected_greedy",
        "performance_claim": False,
    }

    provider.close()
    assert events[-3:] == ["cycle_close", "drafter_close", "target_close"]


def test_laguna_dflash_provider_rejects_missing_drafter_budget_and_sampling_before_load(
    tmp_path,
) -> None:
    from hipengine.generation.laguna_dflash import LagunaDFlashTextProvider

    model, cache, snapshot = _model_files(tmp_path)
    target = _TargetGenerator(model, cache)
    with pytest.raises(ValueError, match="B4"):
        LagunaDFlashTextProvider(
            target,
            SpeculativeProviderConfig("dflash", snapshot, 2),
        )

    with pytest.raises(FileNotFoundError, match="drafter not found"):
        LagunaDFlashTextProvider(
            target,
            SpeculativeProviderConfig("dflash", tmp_path / "missing", 4),
        )

    _model, cache, snapshot = _model_files(tmp_path / "second")
    target = _TargetGenerator(model, cache)
    provider = LagunaDFlashTextProvider(
        target,
        SpeculativeProviderConfig("dflash", snapshot, 4),
    )
    with pytest.raises(NotImplementedError, match="raw greedy"):
        provider.generate_detailed(_request(temperature=0.2))
    with pytest.raises(NotImplementedError, match="raw greedy"):
        list(provider.stream_detailed(_request(eos_token_id=2)))
    assert target.prepared == 0


@pytest.mark.parametrize("default, adaptive, most", [(True, True, 7), (False, True, 4), (True, False, 4)])
def test_laguna_copies_no_more_tokens_than_were_asked_for(tmp_path, default, adaptive, most):
    from hipengine.generation.laguna_dflash import LagunaDFlashTextProvider
    from hipengine.speculative.draft_policy import CopyDrafts

    model, _, drafter = _model_files(tmp_path)
    target = SimpleNamespace(model_path=model, speculative_candidate_budget_is_default=default)
    provider = LagunaDFlashTextProvider(target, SpeculativeProviderConfig(
        provider="dflash", draft_model=drafter, candidate_budget=4, adaptive_depth=adaptive))
    checked = []

    def run_cycle(root, *, copied, remaining_decode, stop_token_ids):
        checked.append(tuple(copied))
        return SimpleNamespace(target_result=SimpleNamespace(accepted_draft_count=len(copied)))

    cycle = SimpleNamespace(max_copied=7, run_cycle=run_cycle)
    text = tuple(range(100, 160))
    provider._run_cycle(cycle, CopyDrafts(text), text[39], list(text[:40]), 20, ())
    assert checked == [text[40:40 + most]]
