"""A new row carries every sampling control its request asks for."""

from __future__ import annotations

from dataclasses import fields

import pytest

from hipengine.generation.batch_scheduler import PerRowSamplingParams
from hipengine.generation.constraints import ToolCallConstraintSpec
from hipengine.generation.registry import GenerationRequest
from hipengine.generation.sampling import RowSamplingState, row_sampling_state, row_seed_for_index
from hipengine.llm import SamplingParams

# Set by the row's own progress or identity, not by the request.
ROW_OWNED = {"prompt_tokens", "seed", "request_id", "row_index", "generated_tokens", "step_index", "rng_draw_count"}

CONTROLS = {
    "stop_token_sequences": ((7, 8),),
    "forced_tokens_pending": (11,),
    "forced_token_reason": "forced",
    "force_sequence_completion_token_sequences": ((9, 10),),
    "force_sequence_completion_reason": "sequence",
    "json_object_close_forcing": True,
}
# These are only valid together with a thinking budget.
THINKING = {"thinking_close_token_ids": (4,), "thinking_hard_token_cap": 2, "thinking_soft_close_window": 1,
            "post_thinking_forced_tokens_pending": (12,), "post_thinking_forced_token_reason": "after"}


def test_the_budget_flag_does_not_shift_positional_sampling_arguments() -> None:
    names = [f.name for f in fields(SamplingParams) if f.init and not f.kw_only]
    assert "thinking_budget_requested" not in names
    assert names[names.index("thinking_soft_close_window") + 1] == "ignore_eos"


def test_every_request_control_reaches_the_row() -> None:
    controls = {f.name for f in fields(RowSamplingState) if f.init} - ROW_OWNED
    # A new field must be classified here, and then carried by the builder.
    assert controls == {*CONTROLS, "tool_call_constraint", "thinking_budget", "post_thinking_forced_tokens_pending",
                        "post_thinking_forced_token_reason"}


@pytest.mark.parametrize("make", [
    lambda **k: GenerationRequest(prompts=("x",), max_tokens=4, temperature=0.0, top_p=1.0, ignore_eos=False, **k),
    PerRowSamplingParams,
    SamplingParams,
])
def test_each_control_is_carried_from_every_request_type(make) -> None:
    state = row_sampling_state(make(**CONTROLS), [1, 2], row_index=3, request_id=5, seed=6)
    assert (state.prompt_tokens, state.row_index, state.request_id, state.seed) == ((1, 2), 3, 5, 6)
    for name, value in CONTROLS.items():
        carried = getattr(state, name)
        assert getattr(carried, "pending_tokens", carried) == value, name

    # A derived seed belongs to the request and the row.
    rows = ((0, 0), (7, 0), (7, 1))
    derived = [row_sampling_state(make(seed=1), [], request_id=r, row_index=i).seed for r, i in rows]
    assert derived == [row_seed_for_index(make(seed=1), i, request_id=r) for r, i in rows]
    assert len(set(derived)) == 3

    limited = row_sampling_state(make(**THINKING), [1])
    budget = limited.thinking_budget
    assert (tuple(budget.close_sequence), budget.hard_token_cap, budget.soft_close_window) == ((4,), 2, 1)
    assert limited.post_thinking_forced_tokens_pending.pending_tokens == (12,)
    assert limited.post_thinking_forced_token_reason == "after"

    spec = ToolCallConstraintSpec(tool_names=("look_up",))
    assert row_sampling_state(make(tool_call_constraint=spec), [1]).tool_call_constraint is spec
