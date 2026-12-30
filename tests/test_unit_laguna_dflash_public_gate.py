from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.laguna_dflash_public_gate import (
    _blocking_result,
    _cancel_and_retry,
    _load_ar_oracle,
    _prompt_checks,
    _provider_state,
    _public_ids_until_stop,
    _state_is_reset,
    _stream_result,
)


def _oracle_row(prompt_id: str, ids: list[int], repetition: int) -> dict:
    return {
        "prompt": {
            "id": prompt_id,
            "category": "code",
            "prompt_tokens": 3,
            "prompt_ids_sha256": f"prompt-{prompt_id}",
        },
        "ar": {"generated_ids": ids},
        "repetition": repetition,
    }


def test_load_ar_oracle_requires_repeat_determinism(tmp_path: Path) -> None:
    path = tmp_path / "oracle.json"
    path.write_text(
        json.dumps(
            {
                "prompt_runs": [
                    _oracle_row("a", [1, 2], 0),
                    _oracle_row("a", [1, 2], 1),
                    _oracle_row("b", [3, 4], 0),
                    _oracle_row("b", [3, 4], 1),
                ]
            }
        ),
        encoding="utf-8",
    )

    oracle = _load_ar_oracle(path, expected_prompt_count=2)

    assert oracle["a"]["fixed_horizon_ids"] == (1, 2)
    assert oracle["a"]["repetitions"] == 2
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["prompt_runs"][1]["ar"]["generated_ids"] = [1, 9]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="nondeterministic"):
        _load_ar_oracle(path, expected_prompt_count=2)


def test_public_ids_include_first_stop_and_discard_suffix() -> None:
    assert _public_ids_until_stop((10, 11, 24, 13), (2, 24)) == (10, 11, 24)
    assert _public_ids_until_stop((10, 11, 12), (2, 24)) == (10, 11, 12)


def test_public_response_parsers_require_exact_cumulative_ids() -> None:
    blocking = _blocking_result(
        SimpleNamespace(
            status_code=200,
            text="unused",
            json=lambda: {
                "choices": [
                    {
                        "text": "AB",
                        "finish_reason": "length",
                        "finish_details": {"reason": "length"},
                        "hipengine": {
                            "generated_token_ids": [10, 11],
                            "decode_state": {
                                "execution_path": "laguna_dflash_b4_c1"
                            },
                            "diagnostics": {"provider": "dflash"},
                        },
                    }
                ],
                "hipengine": {
                    "generation_shape": {"route": "speculative"}
                },
            },
        )
    )
    stream = _stream_result(
        SimpleNamespace(
            status_code=200,
            text=(
                'data: {"choices":[{"text":"A","finish_reason":null}]}\n\n'
                'data: {"choices":[{"text":"B","finish_reason":"length",'
                '"finish_details":{"reason":"length"},"hipengine":{'
                '"generated_token_ids":[10,11],"decode_state":{'
                '"execution_path":"laguna_dflash_b4_c1"},"diagnostics":{'
                '"provider":"dflash"}}}]}\n\ndata: [DONE]\n\n'
            ),
        )
    )

    assert blocking["generated_ids"] == (10, 11)
    assert blocking["generation_shape"] == {"route": "speculative"}
    assert stream["text"] == "AB"
    assert stream["generated_ids"] == (10, 11)
    assert stream["done"] is True


def test_gate_inspects_the_idle_cycle_after_a_request():
    cycle = SimpleNamespace(
        target=SimpleNamespace(position=-1, closed=False),
        drafter=SimpleNamespace(committed_context_tokens=0, _closed=False),
        closed=False,
    )
    provider = SimpleNamespace(_idle=cycle, _closed=False)
    llm = SimpleNamespace(_text_generator=SimpleNamespace(inner=SimpleNamespace(_speculative_provider=provider)))
    state = _provider_state(llm)
    assert _state_is_reset(state)
    assert state['owner_ids'] == dict(target=id(cycle.target), drafter=id(cycle.drafter), cycle=id(cycle))
    cycle.closed = True
    assert not _state_is_reset(_provider_state(llm))
    provider._idle = None
    assert not _state_is_reset(_provider_state(llm))


@pytest.mark.parametrize("cancelled", [False, True])
def test_gate_requires_interrupted_work_and_a_clean_retry(cancelled):
    from hipengine.generation.deadline import GenerationCancelled

    cycle = SimpleNamespace(
        target=SimpleNamespace(position=-1, closed=False),
        drafter=SimpleNamespace(committed_context_tokens=0, _closed=False),
        closed=False,
    )
    provider = SimpleNamespace(_idle=cycle, _closed=False)
    service = SimpleNamespace(inner=SimpleNamespace(_speculative_provider=provider))

    def result():
        if cancelled:
            raise GenerationCancelled()

    def cancel(*, reason):
        assert reason == "disconnect"
        provider._idle = None

    def submit(request, *, streaming):
        assert streaming and request.prompts == ((1, 2),)
        return SimpleNamespace(cancel=cancel, result=result)

    def retry(prompts, params):
        assert provider._idle is None
        provider._idle = cycle
        return [SimpleNamespace(generated_token_ids=(4, 5))]

    service.submit_speculative_child = submit
    llm = SimpleNamespace(_text_generator=service, generate_speculative_detailed=retry)
    outcome = _cancel_and_retry(llm, (1, 2), max_tokens=2, expected_ids=(4, 5))
    assert outcome["pass"] is cancelled
    assert outcome["retry_ids_match"] and outcome["state_reset"]


def _reset_state(owner_id: int = 1) -> dict:
    return {
        "provider_present": True,
        "provider_closed": False,
        "target_present": True,
        "target_position": -1,
        "target_closed": False,
        "drafter_present": True,
        "drafter_context_tokens": 0,
        "drafter_closed": False,
        "cycle_present": True,
        "cycle_closed": False,
        "owner_ids": {"target": owner_id, "drafter": 2, "cycle": 3},
    }


def test_prompt_gate_requires_ar_block_stream_state_and_route_equality() -> None:
    state = _reset_state()
    assert _state_is_reset(state)
    checks = _prompt_checks(
        expected_ids=(10, 11),
        ar={"generated_ids": (10, 11)},
        blocking={
            "generated_ids": (10, 11),
            "text": "AB",
            "generation_shape": {"route": "speculative"},
            "execution_path": "laguna_dflash_b4_c1",
        },
        streaming={
            "generated_ids": (10, 11),
            "text": "AB",
            "execution_path": "laguna_dflash_b4_c1",
            "done": True,
        },
        state_after_blocking=state,
        state_after_streaming=state,
        retained_owner_ids=state["owner_ids"],
    )

    assert all(checks.values())
    bad_state = dict(state, target_position=4)
    assert not _state_is_reset(bad_state)
