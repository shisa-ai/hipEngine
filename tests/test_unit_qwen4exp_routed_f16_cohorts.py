"""Row-count cohort planning and capacity bounds for routed F16 MoE tiles."""

import pytest

from hipengine.runtime import qwen4_exp_runner as runtime

ANY = runtime._ROUTED_F16_ANY_ROWS


def test_gate_up_cohorts_split_hot_experts_only_above_mean_threshold() -> None:
    experts = 512
    assert runtime._routed_f16_gate_up_cohorts(
        runtime._ROUTED_F16_COHORT_MIN_RATIO * experts - 1, experts
    ) == ((0, ANY, 64),)
    assert runtime._routed_f16_gate_up_cohorts(
        runtime._ROUTED_F16_COHORT_MIN_RATIO * experts, experts
    ) == ((0, 65, 64), (65, ANY, 128))
    # An unrelated larger compact size keeps the same split.
    assert runtime._routed_f16_gate_up_cohorts(20 * experts, experts) == (
        (0, 65, 64),
        (65, ANY, 128),
    )
    # Small expert counts keep the uniform fallback even at a high ratio.
    assert runtime._routed_f16_gate_up_cohorts(
        10 * (runtime._ROUTED_F16_COHORT_MIN_EXPERTS - 1),
        runtime._ROUTED_F16_COHORT_MIN_EXPERTS - 1,
    ) == ((0, ANY, 64),)


@pytest.mark.parametrize("max_tile_rows", [16, 48, 64])
def test_down_cohorts_respect_quant_tile_cap(max_tile_rows: int) -> None:
    experts = 512
    below = runtime._routed_f16_down_cohorts(
        runtime._ROUTED_F16_COHORT_MIN_RATIO * experts - 1, experts, max_tile_rows
    )
    assert below == (
        (
            0,
            ANY,
            min(max_tile_rows, runtime._routed_f16_down_tile_rows(6 * experts - 1, experts)),
        ),
    )
    above = runtime._routed_f16_down_cohorts(
        runtime._ROUTED_F16_COHORT_MIN_RATIO * experts, experts, max_tile_rows
    )
    if max_tile_rows >= 64:
        assert above == ((0, 49, 48), (49, ANY, 64))
    else:
        assert above == (
            (0, ANY, min(max_tile_rows, runtime._routed_f16_down_tile_rows(6 * experts, experts))),
        )


def test_down_cohorts_cover_hot_and_small_rows_without_overlap() -> None:
    cohorts = runtime._routed_f16_down_cohorts(20 * 512, 512, 64)
    assert cohorts[0][0] == 0
    assert cohorts[0][1] == cohorts[1][0]
    assert cohorts[-1][1] == ANY
    for (_, max_a, _), (min_b, _, _) in zip(cohorts, cohorts[1:]):
        assert max_a == min_b


@pytest.mark.parametrize("compact,experts,tile_rows,min_rows,max_rows", [
    (5120, 512, 64, 0, 65),
    (5120, 512, 128, 65, ANY),
    (5120, 512, 48, 0, 49),
    (5120, 512, 64, 49, ANY),
    (40960, 512, 128, 65, ANY),
    (40960, 512, 64, 49, ANY),
    (1, 1, 16, 0, ANY),
])
def test_cohort_capacity_is_positive_and_covers_worst_case_tiles(
    compact: int, experts: int, tile_rows: int, min_rows: int, max_rows: int
) -> None:
    capacity = runtime._routed_f16_cohort_capacity(
        compact, experts, tile_rows, min_rows, max_rows
    )
    assert capacity >= 1
    assert capacity <= runtime.routed_f16_tile_capacity(compact, experts, tile_rows)
    # Construct an adversarial allocation of `compact` rows across experts in
    # the cohort and verify the bound covers every expert's ceil(rows/w).
    included = min(experts, compact // max(1, min_rows))
    if max_rows - 1 <= tile_rows:
        worst = included
    else:
        # Spread one row to as many experts as possible, then pile the rest on
        # one expert to maximize tile rounding.
        worst = included + max(0, compact - included) // tile_rows
    assert capacity >= min(
        worst, runtime.routed_f16_tile_capacity(compact, experts, tile_rows)
    )
