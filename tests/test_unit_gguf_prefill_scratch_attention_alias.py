"""Prefill attention inputs must outlive the gated output written over them.

The native and INT8 prefill kernels read the query and gate and write the gated
output in one launch, in descending row order. When the liveness arena placed
that output over the query, prompts of about 100 rows or more read overwritten
queries and gave a different answer on every run.
"""

from __future__ import annotations

import itertools

import pytest

from hipengine.runtime import qwen35_gguf_prefill_plan as prefill_plan


@pytest.mark.parametrize("lifetimes", [
    prefill_plan._GGUF_PREFILL_SCRATCH_LIFETIMES,
    prefill_plan._GGUF_PREFILL_SCRATCH_DENSE_LIFETIMES,
])
@pytest.mark.parametrize("source", ["full_query", "full_gate", "full_attn_bf16"])
def test_attention_inputs_stay_live_while_gated_output_is_written(lifetimes, source) -> None:
    # native / INT8: (full_query, full_gate) -> full_gated in one launch.
    # WMMA / AOTriton: (full_attn_bf16, full_gate) -> full_gated.
    conflict = any(
        route_a == route_b and start_a < end_b and start_b < end_a
        for (route_a, start_a, end_a), (route_b, start_b, end_b) in itertools.product(
            lifetimes[source], lifetimes["full_gated"]
        )
    )
    assert conflict, f"{source} may share memory with full_gated"
