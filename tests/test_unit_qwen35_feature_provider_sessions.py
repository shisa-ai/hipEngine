"""Independent feature drafters borrow the target owner's session and policy."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from hipengine.generation.registry import GenerationRequest
from hipengine.speculative.registry import SpeculativeProviderConfig


@pytest.fixture(params=["eagle4", "dspine", "dflash2"])
def provider_case(request, monkeypatch):
    import importlib
    method = request.param
    module = importlib.import_module(f"hipengine.generation.qwen35_gguf_{method}")
    cls = getattr(module, {"eagle4": "Qwen35EAGLE4TextProvider", "dspine": "Qwen35DSpineTextProvider",
                           "dflash2": "Qwen35DFlash2TextProvider"}[method])
    calls = []
    runner = object()
    session = SimpleNamespace(runtime=object())

    @contextmanager
    def scope(**kwargs):
        calls.append(("scope", kwargs))
        try:
            yield session, len([c for c in calls if c[0] == "scope"]) > 1
        finally:
            calls.append(("release", session))

    target = SimpleNamespace(
        model_path="unused.gguf", backend="hip_gfx1151", target_arch=None,
        _prepared_max_sequence_length=256,
        _prepare_kv_policy=lambda req: calls.append(("kv", req)),
        _get_shared_runner=lambda: runner, _resident_session_scope=scope,
        tokenizer=SimpleNamespace(eos_token_id=99, stop_token_ids=(),
                                  decode=lambda ids, **kw: "".join(map(str, ids))),
        tokenize=lambda text: (1, 2), prefix_cache_mode="off",
    )
    if method == "dflash2":  # These sessions have no state to describe.
        monkeypatch.setattr(module, "DFlash2Prompt", lambda *_: SimpleNamespace())
    obj = cls(target, SpeculativeProviderConfig(provider=method, draft_model="unused", candidate_budget=3))
    obj._loaded = True
    obj._config = SimpleNamespace(block_size=8) if method == "dflash2" else {"block_size": 16}
    obj._weights = {}
    obj._nd = object()
    obj._token_embd = obj._head = object()
    obj._native = SimpleNamespace(max_context_len=256, close=lambda: calls.append(("draft_close",)))

    def cycle(*args, **kwargs):
        assert args[0] is session
        calls.append(("cycle", kwargs))
        yield dict(output_ids=[7, 8], elapsed_s=1.0, draft_forwards=1, finished=True,
                   mean_acceptance=0.5, graph_verify_cycles=1, finish_reason="length", eos_token_id=None)
    monkeypatch.setattr(f"hipengine.speculative.{method}_cycle.iter_{method}_cycle", cycle)

    def forbidden(*args, **kwargs):
        raise AssertionError("provider constructed an unowned target session")
    monkeypatch.setattr("hipengine.runtime.qwen35_gguf_runner.Qwen35GGUFResidentSession", forbidden)
    return obj, calls, runner


def req():
    return GenerationRequest(prompts=((1, 2),), max_tokens=2, temperature=0,
                             top_p=1, ignore_eos=True)


def test_provider_borrows_target_session_on_repeated_requests(provider_case):
    obj, calls, runner = provider_case
    for reused in (False, True):
        output = obj.generate_detailed(req())[0]
        assert output.generated_token_ids == (7, 8)
        assert output.telemetry.diagnostics["target_session_reused"] is reused
        assert output.telemetry.diagnostics["graph_verify_cycles"] == 1
    scopes = [value for name, value in calls if name == "scope"]
    assert all(value["shared_runner"] is runner for value in scopes)
    assert all(value["pool_name"] == f"{obj.provider_name}_target" for value in scopes)
    assert all(value["max_sequence_length"] == 256 for value in scopes)
    assert len([c for c in calls if c[0] == "release"]) == 2
    assert len([c for c in calls if c[0] == "kv"]) == 2


def test_closed_provider_cannot_allocate_again(provider_case):
    obj, calls, _ = provider_case
    obj.close()
    with pytest.raises(RuntimeError, match="closed"):
        obj.generate_detailed(req())
    assert not any(c[0] == "scope" for c in calls)


def test_expired_request_does_not_open_a_session(provider_case):
    from dataclasses import replace
    from hipengine.generation.deadline import GenerationDeadlineExceeded
    obj, calls, _ = provider_case
    with pytest.raises(GenerationDeadlineExceeded):
        obj.generate_detailed(replace(req(), deadline_at=0))
    assert not calls


@pytest.mark.parametrize("failure", [GeneratorExit, RuntimeError, KeyboardInterrupt])
def test_target_session_scope_closes_abandoned_leases(failure):
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator
    owner = object.__new__(Qwen35GGUFBringupGenerator)
    events = []
    session = SimpleNamespace(close=lambda: events.append("closed"))
    owner._acquire_shared_session = lambda *a, **kw: (session, "key", True)
    owner._configure_session = lambda s: None
    owner._release_shared_session = lambda *a: events.append("pooled")
    with pytest.raises(failure):
        with owner._resident_session_scope(shared_runner=object(), pool_name="test"):
            raise failure()
    assert events == ["closed"]


def test_target_session_scope_passes_explicit_capacity_and_releases():
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator
    owner = object.__new__(Qwen35GGUFBringupGenerator)
    events = []
    session = SimpleNamespace(close=lambda: events.append("closed"))
    def acquire(*args, **kwargs):
        events.append(kwargs["max_sequence_length"])
        return session, "key", True
    owner._acquire_shared_session = acquire
    owner._configure_session = lambda s: None
    owner._release_shared_session = lambda *a: events.append("pooled")
    with owner._resident_session_scope(shared_runner=object(), pool_name="test",
                                       max_sequence_length=256):
        pass
    assert events == [256, "pooled"]


def test_generator_closes_attached_provider_before_shared_weights():
    from hipengine.generation.qwen35_gguf import Qwen35GGUFBringupGenerator
    owner = object.__new__(Qwen35GGUFBringupGenerator)
    owner.backend = "hip_gfx1151"
    events = []
    owner._speculative_provider = SimpleNamespace(close=lambda: events.append("provider"))
    owner._shared_runner = SimpleNamespace(close=lambda: events.append("runner"))
    owner.close()
    owner.close()
    assert events == ["provider", "runner"]
    assert owner._speculative_provider is None


def test_unpinned_context_follows_the_provider_policy(provider_case):
    obj, calls, _ = provider_case
    obj.target._prepared_max_sequence_length = None
    obj._native.max_context_len = 1 << 20
    for length in (2, 900, 5000, 9000, 40):
        obj._prepare_request = lambda request, length=length: tuple([1] * length)
        obj.generate_detailed(req())
    sizes = [value["max_sequence_length"] for name, value in calls if name == "scope"]
    if obj.provider_name == "dflash2":
        assert sizes == [8192, 8192, 8192, 16384, 16384]
    else:  # these providers allocate what each request needs
        workspace = obj._workspace_tokens()
        assert sizes == [n + 2 + workspace for n in (2, 900, 5000, 9000, 40)]


def test_request_longer_than_the_pinned_context_is_refused(provider_case):
    obj, calls, _ = provider_case
    obj._prepare_request = lambda request: tuple([1] * 256)
    with pytest.raises(ValueError, match="target context capacity"):
        obj.generate_detailed(req())
    assert not any(name == "scope" for name, _ in calls)


@pytest.mark.parametrize("reason, kept", [("disconnect", True), ("cancel", True), ("error", False)])
def test_abandoned_request_keeps_the_loaded_drafter(provider_case, reason, kept):
    obj, calls, _ = provider_case
    native = obj._native
    child = obj.create_child(req())
    child.advance()
    child.close(reason=reason)
    assert (obj._native is native) is kept
    assert (("draft_close",) in calls) is not kept


def test_cancellation_seen_by_the_child_keeps_the_loaded_drafter(provider_case):
    from dataclasses import replace
    from hipengine.generation.deadline import GenerationCancellationToken, GenerationCancelled
    obj, calls, _ = provider_case
    obj._cycle_steps = lambda *args: (None for _ in range(2))
    native, token = obj._native, GenerationCancellationToken()
    child = obj.create_child(replace(req(), cancellation_token=token))
    child.advance()
    token.cancel()
    with pytest.raises(GenerationCancelled):
        child.advance()
    assert obj._native is native and ("draft_close",) not in calls


def test_a_child_that_failed_to_close_itself_says_so_when_closed_again(provider_case):
    """``advance`` closes on an error, and only the driver's own close tells the engine."""
    obj, _, _ = provider_case

    def failing_step(*args):
        raise ValueError("step failed")
        yield

    def failing_close():
        raise OSError("drafter close failed")

    obj._cycle_steps, obj._native.close = failing_step, failing_close
    child = obj.create_child(req())
    for call in (child.advance, lambda: child.close(reason="error")):
        with pytest.raises(OSError, match="drafter close failed"):
            call()
    assert child not in obj._active_children


_FEATURE_PROVIDERS = [
    ("qwen35_gguf_eagle4", "Qwen35EAGLE4TextProvider", "eagle4"),
    ("qwen35_gguf_dspine", "Qwen35DSpineTextProvider", "dspine"),
]


@pytest.mark.parametrize(("module", "name", "provider"), _FEATURE_PROVIDERS)
@pytest.mark.parametrize(("field", "value"), [
    ("suppress_token_ids", (7,)), ("logit_bias", {7: -5.0}), ("repetition_penalty", 1.1),
    ("presence_penalty", 0.5), ("frequency_penalty", 0.5), ("min_tokens", 2),
    ("forced_tokens_pending", (7,)), ("post_thinking_forced_tokens_pending", (7,)),
    ("force_sequence_completion_token_sequences", ((7, 8),)),
    ("json_object_close_forcing", True), ("logprobs", True), ("top_logprobs", 2),
    ("grammar", {"type": "json_object"}),
    ("stop_token_ids", (7,)), ("stop_token_sequences", ((7, 8),)), ("ignore_eos", True), (None, None),
])
def test_greedy_providers_refuse_controls_they_would_ignore(module, name, provider, field, value):
    import importlib
    from types import SimpleNamespace

    from hipengine.generation.registry import GenerationRequest
    from hipengine.speculative.registry import SpeculativeProviderConfig

    owner = getattr(importlib.import_module(f"hipengine.generation.{module}"), name)(
        SimpleNamespace(tokenize=lambda text: (1, 2)),
        SpeculativeProviderConfig(provider=provider, draft_model="unused", candidate_budget=4))
    values = {"ignore_eos": False, "eos_token_id": 99, **({} if field is None else {field: value})}
    if field == "logprobs" or field == "top_logprobs":
        values["logprobs"] = True
    if field == "post_thinking_forced_tokens_pending":  # needs a thinking budget
        values.update(thinking_close_token_ids=(5,), thinking_hard_token_cap=4)
    request = GenerationRequest(
        prompts=("hi",), max_tokens=8, temperature=0.0, top_p=1.0, **values)
    if field in {None, "stop_token_ids", "stop_token_sequences", "ignore_eos"}:
        assert owner._prepare_request(request) == (1, 2)
    else:
        with pytest.raises(NotImplementedError, match=field):
            owner._prepare_request(request)
