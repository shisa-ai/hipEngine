#!/usr/bin/env python3
"""Measure the retained halo-box campaign routes in one model residency.

The ``before`` arm restores the two exact owners selected at campaign commit
``0436e138b``. The ``after`` arm selects the current PF-3 Q5_1 M1 owner and
PF-1 grouped Q8_0 down owner. Every case receives three measurements per arm
in a balanced six-slot order. Adjacent cases reverse that order so each arm
occupies every timing slot equally across the four canonical categories.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shlex
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.qwen4exp_canonical_ar_bench import (  # noqa: E402
    DEFAULT_FIXTURE,
    _git_metadata,
    _hipengine_case_sample,
    _host_metadata,
    _write_json,
    load_fixture,
    summarize_samples,
)


BEFORE_COMMIT = "0436e138b5fe6a43b1b1bae5df6c33fff2110148"
#: The PF-1/PF-3 package's two leaves are request-local runner state now
#: (``runner.forkb_grouped_down`` / ``runner.q51_down_m1``), so no process key
#: names them and the ``pf13`` arm binds them on the runner it measures.
FORKB_FIELD = "forkb_grouped_down"
Q5_M1_FIELD = "q51_down_m1"
PF13_FIELDS = (FORKB_FIELD, Q5_M1_FIELD)
Q5K_ROW4_FIELD = "q5k_row4_prefill"
QSA_H256_FIELD = "qsa_h256_prefill_mode"
Q4_BUNDLE_FIELD = "q4_bundle_prefill"
Q4_PAIR_ENV = {}


Q8_WAVE_ENV = {}


GR_WAVE_ENV = {}


def gr_iu8_preemptor_record(runner):
    """The exact GR composites close only the up projection preemptor."""
    from hipengine.runtime.qwen4_exp_runner import resolve_gr_iu8_policy
    policy = resolve_gr_iu8_policy(getattr(runner, 'gr_iu8_policy', None))
    return {'runner_field': 'gr_iu8_policy', 'up': False, 'down': 'preserve',
            'published_value': {'up': policy.up, 'down': policy.down}}

#: The GR-up wide tile is request-local runner state now, so the wave-scale
#: package closes it on the runner it measures rather than through a key.
GR_WIDE_FIELD = "gr_wide"
#: GR-up DPP reduction is request-local runner state too, so the packages that
#: must not measure the sibling close it on the runner they measure.
GR_DPP_FIELD = "gr_dpp_reduction"


def gr_wave_control_record(runner):
    return {
        "runner_field": "gr_wave_scale", "before": False, "after": True,
        "gr_iu8_preemptor": gr_iu8_preemptor_record(runner),
        "published_value": runner.gr_wave_scale,
        "scope": "per measured run; restored on exit",
        "forced_environment": dict(GR_WAVE_ENV),
        "forced_runner_fields": {GR_WIDE_FIELD: False, GR_DPP_FIELD: False},
        "counted_variant": "coltile2_branch4_rowbatch4_wave_scale_f32_exact",
    }


@contextlib.contextmanager
def gr_wave_scope(runner, enabled, *, environment=os.environ):
    """Compare exact GR composites with wide, IU8 and DPP closed on the owner."""
    from hipengine.runtime.qwen4_exp_runner import (
        gr_dpp_reduction, gr_wide, gr_wave_scale)
    with (route_scope('gr-iu8', 'before', runner),
          gr_wide(runner, False), gr_dpp_reduction(runner, False),
          gr_wave_scale(runner, enabled)):
        yield


def gr_dpp_control_record(runner):
    """The arm's effective controls, so the record names what both arms ran."""

    return {
        "runner_field": GR_DPP_FIELD, "before": False, "after": True,
        "gr_iu8_preemptor": gr_iu8_preemptor_record(runner),
        "published_value": bool(getattr(runner, GR_DPP_FIELD, False)),
        "scope": "per measured run; restored on exit",
        "forced_environment": dict(GR_WAVE_ENV),
        # The sibling only runs inside the fused-up branch, so both arms close
        # the wide tile and the iu8 projection that would preempt it, and hold
        # the wave-scale owner on so ``before`` is the parent it replaces.
        "forced_runner_fields": {GR_WIDE_FIELD: False, "gr_wave_scale": True},
        "counted_variant": "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact",
        "counted_variants": [
            "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact",
            "coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32_exact",
        ],
        "counted_parent_variant": "coltile2_branch4_rowbatch4_wave_scale_f32_exact",
    }


@contextlib.contextmanager
def gr_dpp_scope(runner, enabled, *, environment=os.environ):
    """Compare the exact DPP sibling against the wave-scale parent.

    Both arms close the two preemptors of the fused-up branch (the wide tile and
    the iu8 projection) and hold the wave-scale owner on, so the ``before`` arm
    measures the exact parent the sibling replaces rather than the fused exact
    parent below it. Only the owner field differs between the arms.
    """

    from hipengine.runtime.qwen4_exp_runner import (
        gr_dpp_reduction, gr_wide, gr_wave_scale)
    with (route_scope('gr-iu8', 'before', runner),
          gr_wide(runner, False), gr_dpp_reduction(runner, enabled),
          gr_wave_scale(runner, True)):
        yield


def q8_wave_control_record(runner):
    from hipengine.runtime.gguf_linear import Q8DenseWidePolicy, Q8WMMALayerScope
    from hipengine.runtime.qwen4_exp_runner import RawPrefillPolicy

    return {
        "runner_field": "q8_wave_scale_prefill", "before": False, "after": True,
        "published_value": runner.q8_wave_scale_prefill,
        "scope": "per measured run; restored on exit",
        "forced_environment": dict(Q8_WAVE_ENV),
        "forced_runner_fields": {"q8_mmq_prefill_enabled": False,
                                 "q8_dpp_reduction_enabled": False,
                                 "gguf_wmma_prefill_enabled": False},
        "forced_raw_prefill_policy": RawPrefillPolicy().to_report(),
        "forced_wmma_layers": Q8WMMALayerScope.empty().to_report(),
        "forced_dense_wide_policy": Q8DenseWidePolicy(False, None).to_report(),
        "counted_variant": "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out",
    }


def q8_dpp_control_record(runner):
    from hipengine.runtime.qwen4_exp_runner import resolve_q8_dpp_reduction
    record = q8_wave_control_record(runner)
    record.update(runner_field='q8_dpp_reduction_enabled',
                  published_value=resolve_q8_dpp_reduction(runner),
                  counted_variant='coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out',
                  counted_variants=[
                      'coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out',
                      'coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out'])
    record['forced_runner_fields'].pop('q8_dpp_reduction_enabled')
    record['forced_runner_fields']['q8_wave_scale_prefill'] = True
    return record


@contextlib.contextmanager
def q8_wave_scope(runner, enabled, *, environment=os.environ):
    """Compare the raw parent and pipelined wave-scale leaf without DPP."""
    from hipengine.runtime.gguf_linear import (
        Q8DenseWidePolicy, q8_dense_wide_policy,
        Q8WMMALayerScope, q8_wmma_layer_scope,
    )
    from hipengine.runtime.qwen4_exp_runner import (
        gguf_wmma_prefill, q8_mmq_prefill_enabled, q8_wave_scale_prefill,
        RawPrefillPolicy, raw_prefill_policy, q8_dpp_reduction_enabled,
    )
    with (raw_prefill_policy(runner, RawPrefillPolicy()),
          gguf_wmma_prefill(runner, False), q8_mmq_prefill_enabled(runner, False),
          q8_wmma_layer_scope(runner, Q8WMMALayerScope.empty()),
          q8_dense_wide_policy(runner, Q8DenseWidePolicy(False, None)),
          q8_dpp_reduction_enabled(runner, False), q8_wave_scale_prefill(runner, enabled)):
        yield


def q4_pair_control_record(runner):
    from hipengine.runtime.qwen4_exp_runner import ExpertGridPolicy
    return {
        "runner_field": "q4_pair_prefill", "before": False, "after": True,
        "published_value": runner.q4_pair_prefill,
        "scope": "per measured run; restored on exit",
        "forced_environment": dict(Q4_PAIR_ENV),
        "forced_expert_grid_policy": ExpertGridPolicy(True, True).to_report(),
        "forced_runner_fields": {
            "q4_exact_grouped_gate": True, "q4_exact_grouped_all": True,
            "q4_bundle_prefill": True, "routed_f16_enabled": False,
            "production_moe_prefill_enabled": False,
            "q4_iu8_exact_enabled": False,
        },
    }


@contextlib.contextmanager
def q4_pair_scope(runner, enabled, *, environment=os.environ):
    """Compare bundle and pair2 inside the same exact grouped chain."""
    from hipengine.runtime.qwen4_exp_runner import (
        ExpertGridPolicy, expert_grid_policy,
        production_moe_prefill_enabled,
        q4_pair_prefill, q4_bundle_prefill, q4_exact_grouped_gate,
        q4_exact_grouped_all, q4_iu8_exact_enabled, routed_f16_enabled as routed_f16,
    )
    with (expert_grid_policy(runner, ExpertGridPolicy(True, True)),
          q4_iu8_exact_enabled(runner, False), production_moe_prefill_enabled(runner, False),
          routed_f16(runner, False), q4_exact_grouped_gate(runner, True),
          q4_exact_grouped_all(runner, True), q4_bundle_prefill(runner, True),
          q4_pair_prefill(runner, enabled)):
        yield

Q51_PAIR_FIELD = "q51_pair_prefill"
MMQ_PREFILL_ENV = "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREFILL"
MMQ_PREPACK_ENV = "HIPENGINE_QWEN4_EXP_Q8_MMQ_PREPACK"
MMQ_VECTOR_ROUTE_PACKAGES = ("q8-mmq-raw-vector", "q8-mmq-vec4")
_BASE_SEQUENCE = ("before", "after", "after", "before", "before", "after")


def arm_sequence(case_index: int) -> tuple[str, ...]:
    """Return a three-per-arm order, reversed for adjacent cases."""

    if int(case_index) % 2:
        return tuple(reversed(_BASE_SEQUENCE))
    return _BASE_SEQUENCE


def fixture_case_index(cases: Sequence[Mapping[str, Any]], case: Mapping[str, Any]) -> int:
    """Keep the full-fixture counterbalance when running a diagnostic subset."""
    return next(index for index, row in enumerate(cases) if row["id"] == case["id"])


def _weighted_rates(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    prompt_tokens = sum(int(row["prompt_tokens"]) for row in rows)
    prefill_ms = sum(float(row["prefill_ms"]) for row in rows)
    transitions = sum(int(row["decode_transitions"]) for row in rows)
    decode_ms = sum(float(row["decode_ms"]) for row in rows)
    if prefill_ms <= 0.0 or decode_ms <= 0.0:
        raise ValueError("sample timing must be positive")
    return {
        "prefill_tok_s_weighted": 1000.0 * prompt_tokens / prefill_ms,
        "decode_tok_s_weighted": 1000.0 * transitions / decode_ms,
    }


def _comparison(before: Sequence[Mapping[str, Any]], after: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    before_rates = _weighted_rates(before)
    after_rates = _weighted_rates(after)
    return {
        "before_prefill_tok_s_weighted": before_rates["prefill_tok_s_weighted"],
        "after_prefill_tok_s_weighted": after_rates["prefill_tok_s_weighted"],
        "after_over_before_prefill": (
            after_rates["prefill_tok_s_weighted"]
            / before_rates["prefill_tok_s_weighted"]
        ),
        "before_decode_tok_s_weighted": before_rates["decode_tok_s_weighted"],
        "after_decode_tok_s_weighted": after_rates["decode_tok_s_weighted"],
        "after_over_before_decode": (
            after_rates["decode_tok_s_weighted"]
            / before_rates["decode_tok_s_weighted"]
        ),
    }


def staged_slots(case_index: int, stage: int) -> list[tuple[int, str]]:
    if stage not in (0,1):
        raise ValueError("invalid screen stage")
    slots=list(enumerate(arm_sequence(case_index)))
    return slots[:2] if stage==0 else slots[2:]


def clear_screen_losses(samples, wall_increase, *, allow_cross_mode_drift=True):
    if not 0 < wall_increase < 1:
        raise ValueError("invalid screening threshold")
    summary = summarize_campaign_ab(
        samples, repetitions_per_mode=1, allow_cross_mode_drift=allow_cross_mode_drift
    )
    if len(summary["by_case"])!=12:
        raise ValueError("staged screen requires all12 cases")
    losses=[]
    for case in sorted(summary["by_case"]):
        rows={r["mode"]:r for r in samples if r["case_id"]==case}
        before,after=rows["before"],rows["after"]
        if (after["prefill_ms"]>before["prefill_ms"]*(1+wall_increase)
                and after["prefill_ms"]+after["decode_ms"]>
                (before["prefill_ms"]+before["decode_ms"])*(1+wall_increase)):
            losses.append(case)
    return losses if len(losses)>=2 else []


def measurement_sequence(case_index: int, repetitions: int) -> tuple[str, ...]:
    if repetitions not in (1,3):
        raise ValueError("only one-pair screen or three-pair publication supported")
    sequence=arm_sequence(case_index)
    return sequence[:2] if repetitions==1 else sequence


def summarize_campaign_ab(
    samples: Sequence[Mapping[str, Any]], *, repetitions_per_mode: int,
    allow_cross_mode_drift: bool = True,
) -> dict[str, Any]:
    """Validate the balanced A/B packet and summarize complete timing walls."""

    expected = int(repetitions_per_mode)
    if expected <= 0:
        raise ValueError("repetitions_per_mode must be positive")
    by_case: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in samples:
        mode = row.get("mode")
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        by_case[str(row["case_id"])].append(row)
    if not by_case:
        raise ValueError("campaign A/B produced no samples")

    case_summary: dict[str, Any] = {}
    mismatches: list[str] = []
    within_mode_deterministic = True
    for case_id, rows in sorted(by_case.items()):
        modes = {
            mode: [row for row in rows if row["mode"] == mode]
            for mode in ("before", "after")
        }
        counts = {mode: len(mode_rows) for mode, mode_rows in modes.items()}
        if any(count != expected for count in counts.values()):
            raise ValueError(
                f"{case_id}: expected {expected} samples per mode, got {counts}"
            )
        digests = {
            mode: {str(row["output_token_ids_sha256"]) for row in mode_rows}
            for mode, mode_rows in modes.items()
        }
        deterministic = all(len(values) == 1 for values in digests.values())
        within_mode_deterministic = within_mode_deterministic and deterministic
        exact = deterministic and digests["before"] == digests["after"]
        if not exact:
            mismatches.append(case_id)
        case_summary[case_id] = {
            "category": str(rows[0]["category"]),
            "prompt_tokens": int(rows[0]["prompt_tokens"]),
            "samples_per_mode": expected,
            **_comparison(modes["before"], modes["after"]),
            "within_mode_deterministic": deterministic if expected>1 else None,
            "cross_mode_output_exact": exact,
            "output_token_ids_sha256": {
                mode: sorted(values) for mode, values in digests.items()
            },
        }
    if not within_mode_deterministic:
        raise ValueError("within-mode output mismatch in campaign A/B")
    if mismatches and not allow_cross_mode_drift:
        raise ValueError(
            "cross-mode output mismatch in campaign A/B: " + ", ".join(mismatches)
        )
    by_shape: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_mode: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in samples:
        by_shape[int(row["prompt_tokens"])].append(row)
        by_category[str(row["category"])].append(row)
        by_mode[str(row["mode"])].append(row)

    def compare_group(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        before = [row for row in rows if row["mode"] == "before"]
        after = [row for row in rows if row["mode"] == "after"]
        return {
            "case_count": len({str(row["case_id"]) for row in rows}),
            "samples_per_mode": len(before),
            **_comparison(before, after),
        }

    result = {
        "correctness": {
            "within_mode_deterministic": True if expected > 1 else None,
            "cross_mode_output_exact": not mismatches,
            "mismatched_case_ids": mismatches,
        },
        "by_case": case_summary,
        "by_shape": {
            str(shape): compare_group(rows)
            for shape, rows in sorted(by_shape.items())
        },
        "by_category": {
            category: compare_group(rows)
            for category, rows in sorted(by_category.items())
        },
        "before": summarize_samples(by_mode["before"]),
        "after": summarize_samples(by_mode["after"]),
    }
    if expected==1:
        for mode in ("before","after"):
            for case in result[mode]["cases"].values():
                for metric in case.values():
                    if isinstance(metric,dict):
                        for key in ("stddev","stdev","standard_deviation","coefficient_of_variation"):
                            if key in metric:
                                metric[key]=None
        result["uncertainty"]="Within-case repeatability/variance unmeasured; one sample per arm."
    return result


#: The routed expert-down slot suffix the grouped Q5_1 and Q8_0 chains dispatch
#: on. Both chains read the loaded artifact's own quant split
#: (``docs/QWEN4EXP-OPTIMIZATION-LEDGER.md`` records the shipped one); nothing
#: here assumes a layer count.
QWEN4EXP_EXPERT_DOWN_SLOT_SUFFIX = ".expert_down"


def expert_down_layers(runner: Any, quant_key: str) -> int:
    """Count the loaded layers whose routed expert-down weight is ``quant_key``.

    Both grouped expert-down chains dispatch once per layer whose
    ``layers.<n>.expert_down`` resident weight carries that quant, so the layer
    count belongs to the artifact: a different quant split, block count, or
    partially materialized plan counts its own layers instead of inheriting a
    constant. An arm that cannot see the resident weights fails loudly rather
    than reporting zero calls as engagement.
    """

    resident = getattr(runner, "resident", None)
    weights = getattr(resident, "device_weights", None)
    if not isinstance(weights, Mapping):
        raise ValueError(
            "an expert-down arm needs the owning runner's resident weights; "
            f"{type(resident).__name__}.device_weights is "
            f"{type(weights).__name__}")
    layers = 0
    for slot, weight in weights.items():
        if not (slot.startswith("layers.")
                and slot.endswith(QWEN4EXP_EXPERT_DOWN_SLOT_SUFFIX)):
            continue
        spec = getattr(weight, "spec", None)
        if getattr(spec, "quant_key", None) == quant_key:
            layers += 1
    return layers


def _grouped_expert_down_expected_calls(
    runner: Any,
    *,
    quant_key: str,
    layer: str,
    variant: str,
    prompt_tokens: int,
    chunk_size: int,
    min_rows: int,
    in_features: int | None = None,
    max_in_features: int | None = None,
    requires: Sequence[tuple[str, str, str]] = (),
) -> int:
    """Calls one grouped expert-down leaf makes in a measured prefill.

    The layer term is the loaded artifact's own quant split
    (:func:`expert_down_layers`). The chunk term is the dispatch-time guard the
    selector applies: a chunk only dispatches when it has at least ``min_rows``
    rows.

    Everything the count depends on is required and authoritative, because a
    zero here is read as "the arm did not engage" by its caller. A missing
    registry entry (the counted leaf, or any ``requires`` parent the ladder
    selects through), a runner without a backend, a config without
    ``expert_feed_forward_length``, a model whose expert width the leaf does not
    serve, a plan whose chunk cannot clear the leaf's row guard, and an artifact
    with no layer carrying ``quant_key`` all raise with a named reason instead
    of reporting zero calls as a measured zero.
    """

    if prompt_tokens < 1 or chunk_size < 1:
        raise ValueError("positive prompt and chunk sizes required")
    backend = getattr(runner, "backend", None)
    if not isinstance(backend, str) or not backend:
        raise ValueError(
            f"{variant} needs the owning runner's backend; got {backend!r}")
    config = getattr(runner, "config", None)
    ffn = getattr(config, "expert_feed_forward_length", None)
    if not isinstance(ffn, int) or isinstance(ffn, bool) or ffn < 1:
        raise ValueError(
            f"{variant} needs the loaded model's expert_feed_forward_length; "
            f"got {ffn!r} on {type(config).__name__}")
    if in_features is not None and ffn != in_features:
        raise ValueError(
            f"{variant} serves expert K={in_features}; the model has K={ffn}")
    if max_in_features is not None and ffn > max_in_features:
        raise ValueError(
            f"{variant} serves expert K<={max_in_features}; the model has "
            f"K={ffn}")
    if chunk_size < min_rows:
        raise ValueError(
            f"{variant} dispatches only chunks with rows>={min_rows}; the "
            f"measured plan's chunk is {chunk_size}")
    from hipengine.kernels.registry import KernelKey, is_registered

    missing = [
        (req_layer, req_quant, req_variant)
        for req_layer, req_quant, req_variant in (
            (layer, quant_key, variant), *requires)
        if not is_registered(KernelKey(backend, req_layer, req_quant, req_variant))
    ]
    if missing:
        raise ValueError(
            f"{variant} is not registered on {backend}: missing "
            + ", ".join(f"{l}/{q}/{v}" for l, q, v in missing))
    layers = expert_down_layers(runner, quant_key)
    if layers == 0:
        raise ValueError(
            f"{variant} cannot engage: no layers.<n>.expert_down resident "
            f"weight carries {quant_key}")
    full, tail = divmod(prompt_tokens, chunk_size)
    return layers * (full + (tail >= min_rows))


def q8_down_row4_expected_calls(runner: Any, prompt_tokens: int,
                                chunk_size: int) -> int:
    """Row4 Q8_0 down calls: one per Q8_0 expert-down layer per 512+ row chunk."""

    return _grouped_expert_down_expected_calls(
        runner, quant_key="gguf_q8_0", layer="linear",
        variant="selected_grouped_row4_gemv_bf16_bf16_out",
        prompt_tokens=prompt_tokens, chunk_size=chunk_size, min_rows=512)


def q8_down_bundle_expected_calls(runner: Any, prompt_tokens: int,
                                  chunk_size: int) -> int:
    """Bundle Q8_0 down calls: the row4 ladder's rows>=512 sibling."""

    return _grouped_expert_down_expected_calls(
        runner, quant_key="gguf_q8_0", layer="linear",
        variant="selected_grouped_row4_bundle_gemv_bf16_bf16_out",
        prompt_tokens=prompt_tokens, chunk_size=chunk_size, min_rows=512)


def q51_fold128_expected_calls(runner: Any, prompt_tokens: int,
                               chunk_size: int) -> int:
    """Fold128 Q5_1 down calls: one per Q5_1 expert-down layer per 64+ row chunk."""

    return _grouped_expert_down_expected_calls(
        runner, quant_key="gguf_q5_1", layer="moe_linear",
        variant="selected_grouped_prefill_pair2_fold128_bf16_bf16_out",
        prompt_tokens=prompt_tokens, chunk_size=chunk_size, min_rows=64,
        max_in_features=4096,
        requires=(("moe_linear", "gguf_q5_1",
                   "selected_grouped_prefill_pair2_bf16_bf16_out"),))


def q51_fold_pair_expected_calls(runner: Any, prompt_tokens: int,
                                 chunk_size: int) -> int:
    """Fold-pair Q5_1 down calls: the fold128 ladder's rows>=512 sibling."""

    return _grouped_expert_down_expected_calls(
        runner, quant_key="gguf_q5_1", layer="moe_linear",
        variant="selected_grouped_prefill_pair2_fold128_pair_bf16_bf16_out",
        prompt_tokens=prompt_tokens, chunk_size=chunk_size, min_rows=512,
        max_in_features=4096,
        requires=(("moe_linear", "gguf_q5_1",
                   "selected_grouped_prefill_pair2_fold128_bf16_bf16_out"),
                  ("moe_linear", "gguf_q5_1",
                   "selected_grouped_prefill_pair2_bf16_bf16_out")))


def q51_register_cache_expected_calls(runner: Any, prompt_tokens: int,
                                     chunk_size: int) -> int:
    """Register-cache Q5_1 down calls: rows>=512 K640 on the fold-pair parent."""

    return _grouped_expert_down_expected_calls(
        runner, quant_key="gguf_q5_1", layer="moe_linear",
        variant="selected_grouped_prefill_pair2_register_cache_bf16_bf16_out",
        prompt_tokens=prompt_tokens, chunk_size=chunk_size, min_rows=512,
        in_features=640, max_in_features=4096,
        requires=(("moe_linear", "gguf_q5_1",
                   "selected_grouped_prefill_pair2_fold128_pair_bf16_bf16_out"),))


def q51_row_publish_expected_calls(runner: Any, prompt_tokens: int,
                                  chunk_size: int) -> int:
    """Row-publish Q5_1 down calls: rows>=512 K640 on the register-cache parent."""

    return _grouped_expert_down_expected_calls(
        runner, quant_key="gguf_q5_1", layer="moe_linear",
        variant="selected_grouped_prefill_pair2_row_publish_bf16_bf16_out",
        prompt_tokens=prompt_tokens, chunk_size=chunk_size, min_rows=512,
        in_features=640, max_in_features=4096,
        requires=(("moe_linear", "gguf_q5_1",
                   "selected_grouped_prefill_pair2_register_cache_bf16_bf16_out"),))


def q8_mmq_vec4_expected_calls(prompt_tokens: int, chunk_size: int) -> int:
    if prompt_tokens < 1 or chunk_size < 1:
        raise ValueError("positive prompt and chunk sizes required")
    full, tail = divmod(prompt_tokens, chunk_size)
    return 72 * (full * (chunk_size >= 64) + (tail >= 64))


def q8_mmq_raw_vector_expected_calls(prompt_tokens: int, chunk_size: int) -> int:
    if prompt_tokens < 1 or chunk_size < 1:
        raise ValueError("positive prompt and chunk sizes required")
    full,tail = divmod(prompt_tokens,chunk_size)
    return 242*(full*(chunk_size>=64)+(tail>=64))


def q8_bundle_call_in_scope(route_package: str, call_args: Sequence[object]) -> bool:
    if route_package not in {"q8-mapped-down","q8-down-bundle"}:
        return True
    if len(call_args) < 3:
        raise ValueError("Q8 bundle call requires a lane-map argument")
    mapped = bool(call_args[2])
    return mapped if route_package == "q8-mapped-down" else not mapped


def q8_mapped_down_expected_calls(prompt_tokens: int, chunk_size: int) -> int:
    if prompt_tokens < 1 or chunk_size < 1:
        raise ValueError("positive prompt and chunk sizes required")
    full,tail = divmod(prompt_tokens,chunk_size)
    return full*(chunk_size>=512)+(tail>=512)


def q8_down_register_expected_calls(runner: Any, tokens: int, chunk: int) -> int:
    """Register down calls: the grouped ladder's leaf plus the mapped path.

    The grouped term is the register leaf's own rows>=512 K640 scope; the
    mapped term is the token-major path's own count, which this arm does not
    close.
    """

    grouped = _grouped_expert_down_expected_calls(
        runner, quant_key="gguf_q8_0", layer="linear",
        variant="selected_grouped_row4_register_gemv_bf16_bf16_out",
        prompt_tokens=tokens, chunk_size=chunk, min_rows=512, in_features=640)
    return grouped + q8_mapped_down_expected_calls(tokens, chunk)


def require_engaged_expectation(
    route_package: str,
    case: Mapping[str, Any],
    expected: int,
    chunk_size: int,
    *,
    arm_enabled: bool,
) -> None:
    """Refuse a zero expectation for an enabled arm on a measured row.

    These arms verify a row by ``calls == expected``, which passes trivially at
    ``0 == 0``: an enabled arm that expects nothing and observes nothing would
    be recorded as engaged when no leaf ran. The count helpers already raise for
    a missing implementation, a runner without the artifact's config, or a chunk
    that cannot clear the leaf's guard; this closes the remaining case where the
    row itself is too short for the arm's own guard.
    """

    if not arm_enabled or expected > 0:
        return
    raise AssertionError(
        f"{route_package} expects no calls on {case['id']} "
        f"({case['prompt_tokens']} tokens, chunk {chunk_size}); an enabled arm "
        "cannot be verified by a zero expectation")


def gdn_wave_norm_expected_calls(tokens: int, chunk: int) -> int:
    """Serial wave-norm calls: every GDN layer once per chunk of 2+ rows.

    ``route_scope`` closes the tiled GDN branch for both arms of a serial-owner
    package, so all 36 GDN layers dispatch the serial leaf; the 21-layer prefix
    this counted before was the tiled branch's own window, not a serial arm.
    """
    full, tail = divmod(tokens, chunk)
    return 36 * (full * (chunk >= 2) + (tail >= 2))

def mmq_token64_expected_calls(tokens: int, chunk: int) -> int:
    full,tail=divmod(tokens,chunk)
    return 12*(full*(chunk>=512)+(tail>=512))


def gr_dpp_expected_calls(tokens: int, chunk: int) -> int:
    """Two GR reads per layer, only for prefill chunks above 256 rows."""
    if tokens < 1 or chunk < 1:
        raise ValueError("positive token and chunk sizes required")
    full, tail = divmod(tokens, chunk)
    return 96 * (full * (chunk > 256) + (tail > 256))


def gr_dpp_arm_expectations(
    enabled: bool, tokens: int, chunk: int,
) -> tuple[int, int]:
    """The DPP sibling and wave-scale parent counts one measured arm must see.

    The sibling preempts the wave-scale owner only when the arm enables it, so
    an enabled arm runs the sibling and no parent, and a control arm runs the
    parent and no sibling. Both are the same GR-read surface, so one count
    states the pair: an arm that checked only the sibling could not tell the
    wave-scale parent from the fused exact parent below it.
    """

    if not isinstance(enabled, bool):
        raise ValueError("the arm's GR DPP decision must be a bool")
    total = gr_dpp_expected_calls(tokens, chunk)
    return (total, 0) if enabled else (0, total)


def router_dpp_expected_calls(tokens: int, chunk: int) -> int:
    """One router per layer for multirow chunks; single-row decode is excluded."""
    if tokens < 1 or chunk < 1:
        raise ValueError("positive token and chunk sizes required")
    full, tail = divmod(tokens, chunk)
    return 48 * (full * (chunk >= 2) + (tail >= 2))


def apply_chunk_mode(runner: Any, mode: str, *, allocated_chunk_size: int) -> None:
    if mode not in {"before","after"}:
        raise ValueError("invalid chunk mode")
    chunk = 512 if mode=="before" else 1024
    if allocated_chunk_size < chunk:
        raise ValueError("chunk exceeds preallocated capacity")
    runner.prefill_chunk_size = chunk


def validate_chunk_coverage(chunks: Sequence[int], tokens: int, size: int) -> None:
    if tokens < 1 or size < 1:
        raise ValueError("positive token and chunk sizes required")
    expected = [min(size,tokens-start) for start in range(0,tokens,size)]
    if list(chunks) != expected:
        raise ValueError(f"chunk coverage {list(chunks)} != {expected}")


#: Route packages whose arm is request-local runner state rather than an env key.
RUNNER_SCOPED_ROUTE_PACKAGES = frozenset(
    {"mmq-token64", "qsa-head-pair", "qsa-head-quad", "q8-mapped-down"})
#: Route packages whose counted leaf is the scalar sparse-prefill rows owner.
HEAD_ROUTE_PACKAGES = frozenset({"qsa-head-pair", "qsa-head-quad"})


def head_route_configuration(route_package, *, runner):
    """Disable WMMA for a head-grouping arm; return the record that restores it.

    Production enables WMMA and the mixer launches the grouped rows
    owner only when WMMA attention does not own the chunk, so an arm that leaves
    WMMA on counts zero head launches and measures the WMMA kernel instead. Both
    arms disable it, and the profile's own value is restored from the record.
    """

    if route_package not in HEAD_ROUTE_PACKAGES:
        return None
    previous = runner.qsa_wmma_enabled
    runner.qsa_wmma_enabled = False
    return {
        "field": "qsa_wmma_enabled",
        "value": False,
        "previous": previous,
        "arms": "both",
        "reason": (
            "the head-grouped rows owner is the scalar fallback: with "
            "WMMA enabled the mixer launches the WMMA attention kernel and the "
            "counted head leaf never engages"),
    }


def restore_route_configuration(record, *, runner):
    if record is not None:
        runner.qsa_wmma_enabled = record["previous"]


#: Route packages whose counted leaf is the serial GDN recurrence.
GDN_SERIAL_ROUTE_PACKAGES = frozenset({"gdn-narrow", "gdn-wave-norm"})
#: The tiled GDN branch is request-local runner state now
#: (``gdn_colwarps_prefill``); the serial arms bind it on the owning runner and
#: only the layer allowlist stays a process key.
#: Owners that preempt the grouped pair2 Q5_1 down chain - and with it the
#: row-publish selection - on the shipped lane: the routed F16 WMMA down (the
#: actual production owner), the exact iu8-risk+repair down, grouped MoE
#: prefill. A row-publish arm holds every one
#: of them off for both arms; the profile's own values come back on exit.
#: All of these preemptors now bind request-local runner state.
#: The retired ds4-MMQ Q5_1 suffix is not a preemptor: nothing reads it.
Q51_PAIR2_PREEMPTING_ENV = ()
#: The F16 WMMA compact grouped Q5_1 down owner below the chain is also
#: closed explicitly, independent of the production plan's publication.
Q51_PAIR2_PREEMPTING_FIELDS = (
    "q51_wmma_down", "routed_f16_enabled", "production_moe_prefill_enabled",
    "q51_iu8_exact_enabled")
#: The pair2 chain's own gate. It must stay on for the counted leaf to run, so
#: the arm records it instead of forcing it. The gate is request-local runner
#: state, so an arm reads it on the runner it measures, not from the
#: environment.
Q51_PAIR2_GATE_FIELD = "q51_exact_grouped_down"
#: Kept for callers that name the single exact owner.
Q51_IU8_EXACT_ENV = "HIPENGINE_QWEN4_EXP_Q51_IU8_EXACT"
#: ``Q51_PAIR_FIELD`` decides whether the parent variant is the pair2 leaf.
#: Fold arms require and record it rather than forcing it.
#: The two fold rungs are request-local runner state
#: (``runner.q51_fold128_prefill`` / ``runner.q51_fold_pair_prefill``), so no
#: process key names them. ``fold_pair`` replaces ``fold128`` on its rows>=512
#: scope, so each arm pins or requires the other rung on the runner it measures.
Q51_FOLD128_FIELD = "q51_fold128_prefill"
Q51_FOLD_PAIR_FIELD = "q51_fold_pair_prefill"

#: The ordered sparse-decode prerequisite the v2 leaf rides. The prerequisite
#: and the leaf are both request-local runner state now
#: (``qsa_ordered_decode`` / ``qsa_ordered_decode_v2``), so no process key
#: names them: both arms record the prerequisite the plan published on the
#: runner they measure, and it must stay on.
QSA_ORDERED_DECODE_FIELD = "qsa_ordered_decode"


def q51_pair2_control_record(runner=None, *, environment=os.environ):
    """The recorded control: the value both arms force, and what it replaced.

    The forced value is what the scope writes, not what the environment held
    before it, so a reader cannot mistake the production binding for the arm's
    own state. The previous values are recorded beside it. The F16 WMMA down
    owner below the chain is runner state, so it is recorded as a field the
    arm binds off. The pair2 gate is runner state too, so its published value
    is read from the runner the arm measures (``None`` when the record is
    built without one).
    """

    return {
        "preempting_owners_closed": {
            key: "0" for key in Q51_PAIR2_PREEMPTING_ENV
        },
        "preempting_owners_previous": {
            key: environment.get(key) for key in Q51_PAIR2_PREEMPTING_ENV
        },
        "preempting_owner_fields_closed": {
            field: False for field in Q51_PAIR2_PREEMPTING_FIELDS
        },
        "preempting_owner_fields_previous": {
            field: (None if runner is None
                    else getattr(runner, field, None))
            for field in Q51_PAIR2_PREEMPTING_FIELDS
        },
        "pair2_gate": {
            "runner_field": Q51_PAIR2_GATE_FIELD,
            "published_value": (
                None if runner is None
                else getattr(runner, Q51_PAIR2_GATE_FIELD, None)),
        },
    }


def require_published_ladder(runner, fields, *, route_package):
    """Refuse an arm whose counted leaf's parent rung is not published.

    The ladder rungs are request-local runner state. A leaf below them can only
    be reached through its parent's variant, so an arm that rides one has to
    find that parent published on the runner it measures; binding nothing would
    measure the parent and report it as the arm.
    """

    missing = [field for field in fields if not getattr(runner, field, False)]
    if missing:
        raise ValueError(
            f"{route_package} needs the plan to publish "
            f"{', '.join('runner.' + field for field in missing)}; without its "
            "parent rung the counted leaf cannot launch")


@contextlib.contextmanager
def q51_fold_scope(route_package, mode, runner, *, environment=os.environ):
    """Isolate one fold rung inside the grouped pair2 Q5_1 down chain.

    The two folds are a ladder: ``fold_pair`` replaces ``fold128`` on its
    rows>=512 scope, and the published register-cache/row-publish siblings
    replace ``fold_pair`` in turn (the caller binds those runner fields). Both
    rungs are request-local runner state, so an arm binds its own rung on the
    runner it measures - ``after`` selects it, ``before`` keeps the parent - and
    the plan's own values come back on exit. An arm that counts ``fold128`` also
    holds ``fold_pair`` off in both arms; an arm that counts ``fold_pair``
    requires its published ``fold128`` parent, because the fold-pair selector
    keeps the parent when it is not selected and the arm would count zero
    launches. The pair2 selection is recorded from the owning runner,
    never forced.
    """

    from hipengine.runtime.qwen4_exp_runner import (
        q51_fold128_prefill, q51_fold_pair_prefill)

    if mode not in {"before", "after"}:
        raise ValueError(f"invalid campaign A/B mode {mode!r}")
    if route_package == "q51-fold128":
        pinned = Q51_FOLD_PAIR_FIELD
    elif route_package == "q51-fold-pair":
        pinned = None
    else:
        raise ValueError(
            f"not a Q5_1 fold route package: {route_package!r}")
    if not getattr(runner, Q51_PAIR_FIELD, False):
        raise ValueError(
            f"runner.{Q51_PAIR_FIELD} must be on for the grouped pair2 Q5_1 "
            "down chain; without it the parent variant is never the pair2 "
            "leaf and neither fold can launch")
    if pinned is None and not getattr(runner, Q51_FOLD128_FIELD, False):
        raise ValueError(
            f"runner.{Q51_FOLD128_FIELD} must be on for the {route_package} "
            "arm; without its parent rung the counted leaf cannot launch")
    enabled = mode == "after"
    if pinned is None:
        with q51_fold_pair_prefill(runner, enabled):
            yield getattr(runner, Q51_FOLD128_FIELD, None)
        return
    with contextlib.ExitStack() as scope:
        scope.enter_context(q51_fold128_prefill(runner, enabled))
        scope.enter_context(q51_fold_pair_prefill(runner, False))
        yield getattr(runner, Q51_FOLD_PAIR_FIELD, None)


def q51_fold_control_record(route_package, runner=None, *, environment=os.environ):
    """The recorded control for a Q5_1 fold arm.

    The leaf is request-local runner state, so the record carries what the arm
    holds fixed around it: the ladder rung it does not count (bound off, with
    the plan's published value beside it) or the parent rung it rides (required,
    recorded as found), the pair2 selection gate and chain gates, and the two
    runner-local siblings that would replace the leaf. The pair2 gate is runner
    state, so it is recorded from the runner this record names.
    """

    if route_package == "q51-fold128":
        rung = {
            "held_off": Q51_FOLD_PAIR_FIELD,
            "bound_value": False,
            "published_value": (
                None if runner is None
                else getattr(runner, Q51_FOLD_PAIR_FIELD, None)),
        }
    elif route_package == "q51-fold-pair":
        rung = {
            "prerequisite": Q51_FOLD128_FIELD,
            "published_value": (
                None if runner is None
                else getattr(runner, Q51_FOLD128_FIELD, None)),
        }
    else:
        raise ValueError(
            f"not a Q5_1 fold route package: {route_package!r}")
    return {
        "runner_field": (
            Q51_FOLD128_FIELD if route_package == "q51-fold128"
            else Q51_FOLD_PAIR_FIELD),
        "rung": rung,
        "prerequisite": {
            Q51_PAIR_FIELD: getattr(runner, Q51_PAIR_FIELD, None),
        },
        "scope": "per measured run; restored on exit",
        **q51_pair2_control_record(runner, environment=environment),
        "downstream_siblings": {
            "q51_register_cache": {
                "bound_value": False,
                "published_value": (
                    None if runner is None
                    else getattr(runner, "q51_register_cache", None)),
            },
            "q51_row_publish": {
                "bound_value": False,
                "published_value": (
                    None if runner is None
                    else getattr(runner, "q51_row_publish", None)),
            },
        },
        "reason": (
            "the routed F16 WMMA down and the exact iu8, grouped-WMMA/grouped-"
            "MoE and MMQ owners preempt the pair2 chain the fold rides; "
            "both arms close them, hold the ladder rung they do not count (or "
            "require the parent they ride), and bind the published register-"
            "cache and row-publish siblings off because either would replace "
            "the counted leaf"),
    }


def q51_register_cache_control_record(runner=None, *, environment=os.environ):
    """The recorded control for the register-cache arm.

    The arm moves one decision - the register-cache fallback - and holds two
    others fixed: the preempting owners are closed and the downstream
    row-publish sibling is bound off, because that sibling replaces the leaf the
    arm counts. Both are recorded with the value the arm forced and the value it
    replaced, so a reader cannot mistake the production binding for the arm's
    own state.
    """

    return {
        "runner_field": "q51_register_cache",
        "before": False,
        "after": True,
        "scope": "per measured run; restored on exit",
        **q51_pair2_control_record(runner, environment=environment),
        "downstream_row_publish": {
            "runner_field": "q51_row_publish",
            "bound_value": False,
            "published_value": (
                None if runner is None
                else getattr(runner, "q51_row_publish", None)),
            "reason": (
                "the row-publish sibling replaces the register-cache leaf this "
                "arm counts, so both arms hold it off; the plan's value comes "
                "back on exit"),
        },
        "published_value": (
            None if runner is None
            else getattr(runner, "q51_register_cache", None)),
        "reason": (
            "the register-cache leaf is the fallback parent of the row-publish "
            "sibling, and the routed F16 WMMA down plus the exact iu8, "
            "grouped-WMMA/grouped-MoE and MMQ owners preempt the pair2 "
            "chain that contains it; both arms close those owners, hold the "
            "downstream sibling off and record the pair2 gate because it must "
            "stay on"),
    }


def qsa_ordered_decode_v2_control_record(runner=None, *, environment=os.environ):
    """The recorded control for the ordered-v2 sparse decode arm.

    The arm moves one decision - the v2 three-pass leaf - and holds the
    ordered sparse-decode prerequisite fixed: the leaf only exists inside that
    route, so both arms record the prerequisite the plan published on the
    runner they measure instead of forcing it. The value the arm binds is
    recorded beside it, so a reader cannot mistake the production binding for
    the arm's own state.
    """

    return {
        "runner_field": "qsa_ordered_decode_v2",
        "before": False,
        "after": True,
        "scope": "per measured run; restored on exit",
        "prerequisite": {
            QSA_ORDERED_DECODE_FIELD: (
                None if runner is None
                else getattr(runner, QSA_ORDERED_DECODE_FIELD, None)),
        },
        "published_value": (
            None if runner is None
            else getattr(runner, "qsa_ordered_decode_v2", None)),
        "reason": (
            "the v2 leaf is the c1 H256 indexed sparse decode owner inside the "
            "ordered route, so both arms record the ordered prerequisite they "
            "ride; the before arm keeps the registered v1 ordered parent and "
            "the plan's value comes back on exit"),
    }


@contextlib.contextmanager
def q51_pair2_scope(*, runner=None, environment=os.environ):
    """Close the owners that preempt the grouped pair2 Q5_1 down chain.

    The row-publish selection only exists inside that chain, so an arm that
    leaves any preemptor open counts zero launches and measures the other
    owner. The preemptors bind on the runner this arm measures; all prior
    values (including absent fields) come back on exit.
    The pair2 chain's own gate is not one of the preemptors: it is request-local
    runner state and must already be on, so the scope reads it on the runner it
    measures and fails loudly rather than reporting an engagement it cannot
    produce.
    """

    if not getattr(runner, Q51_PAIR2_GATE_FIELD, False):
        raise ValueError(
            f"runner.{Q51_PAIR2_GATE_FIELD} must be on for the grouped pair2 "
            "Q5_1 down chain; without it the counted row-publish leaf cannot "
            "launch")
    from hipengine.runtime.qwen4_exp_runner import (
        production_moe_prefill_enabled, q51_iu8_exact_enabled,
        q51_wmma_down, routed_f16_enabled as routed_f16,
    )

    previous = {key: environment.get(key) for key in Q51_PAIR2_PREEMPTING_ENV}
    for key in Q51_PAIR2_PREEMPTING_ENV:
        environment[key] = "0"
    try:
        with contextlib.ExitStack() as scope:
            for manager in (
                production_moe_prefill_enabled, q51_iu8_exact_enabled,
                q51_wmma_down, routed_f16
            ):
                scope.enter_context(manager(runner, False))
            yield previous
    finally:
        for key, value in previous.items():
            if value is None:
                environment.pop(key, None)
            else:
                environment[key] = value


#: Owners that preempt the Q8_0 expert-down chains - and with them the register
#: selection - on the shipped lane: the routed F16 WMMA down (which owns the
#: grouped chain in production) and the Q8_0 WMMA down, which sits in front of
#: the sorted chain. A down-register arm closes both for both arms; the
#: profile's own values come back on exit.
#: No process keys remain for these two preemptors; scopes bind both owners.
Q8_DOWN_PREEMPTING_ENV = ()
#: Low-level compatibility key; campaign arms bind the selected-down owner gate.
Q8_WMMA_DOWN_GATE = "HIPENGINE_QWEN4_EXP_Q8_0_SELECTED_WMMA_DOWN"
#: The leaf the ``q8-wmma-down`` arm's counter counts. Which owner the dispatch
#: resolves once that gate is open is request-local runner state
#: (``runner.q8_down_variant``), and the plan publishes the guarded block-scale
#: leaf, so both arms bind the counted parent instead of leaving the plan's
#: owner in place and reporting a neutral A/B.
Q8_WMMA_DOWN_VARIANT = "selected_grouped_wmma_prefill_bf16_bf16_out"
#: The sorted chain's own gate and its two ladder rungs. ``bundle`` replaces
#: ``row4`` on its rows>=512 scope, so a row4 arm pins bundle off and a bundle
#: arm requires row4. All three are request-local runner state
#: (``runner.forkb_grouped_down`` / ``runner.q8_down_row4_prefill`` /
#: ``runner.q8_down_bundle_prefill``).
Q8_DOWN_FORKB_FIELD = FORKB_FIELD
Q8_DOWN_ROW4_FIELD = "q8_down_row4_prefill"
Q8_DOWN_BUNDLE_FIELD = "q8_down_bundle_prefill"
#: The chains' own gates. The sorted chain's gate is request-local runner state
#: (``runner.forkb_grouped_down``), required by :func:`q8_down_scope` and
#: recorded in the ladder's control; no process key gates either chain now. The
#: row4/bundle rungs it gates are runner fields recorded in the ladder's
#: control. The token-major mapped path's own admission is the runner's
#: ``q8_mapped_down`` decision, recorded in the mapped arm's control, not an env
#: key.
Q8_DOWN_CHAIN_GATES: tuple[str, ...] = ()
#: The token-major mapped path's own prerequisite: the grouped row4 gate/up map
#: this invocation builds. The arm fails loudly without it instead of measuring
#: a neutral A/B.
Q8_MAPPED_DOWN_MAP_GATE = Q5K_ROW4_FIELD
#: Owners that preempt the token-major mapped path. The routed F16 WMMA down and
#: the Q8_0 WMMA down preempt the expert-down chains the same arm counts; the
#: grouped Q5_K IU8 gate/up owner additionally sets ``grouped_prefill`` and keeps
#: the token-major Q5_K map producer from running, so the mapped arm closes it
#: in both arms too. The register/bundle arms must not: there the grouped chain
#: is the one they count.
Q8_MAPPED_DOWN_PREEMPTING_ENV = Q8_DOWN_PREEMPTING_ENV


def selected_down_preemptor_record(runner):
    """Record the owner gate closed by the expert-down diagnostic scopes."""
    return {"runner_field": "q8_selected_down_enabled", "bound_value": False,
            "published_value": getattr(runner, "q8_selected_down_enabled", None)}


def q8_down_control_record(*, runner=None, environment=os.environ):
    """The recorded control: the value both arms force, and what it replaced.

    The forced value is what the scope writes, not what the environment held
    before it, so a reader cannot mistake the production binding for the arm's
    own state. The previous values are recorded beside it, and the chain's own
    gate - request-local runner state - is recorded as the plan published it.
    """

    return {
        "selected_down_preemptor": selected_down_preemptor_record(runner),
        "preempting_owners_closed": {
            key: "0" for key in Q8_DOWN_PREEMPTING_ENV
        },
        "preempting_owners_previous": {
            key: environment.get(key) for key in Q8_DOWN_PREEMPTING_ENV
        },
        "preempting_fields": {
            "routed_f16_enabled": {"bound_value": False,
                "published_value": getattr(runner, "routed_f16_enabled", None)},
        },
        "chain_gate": {
            "runner_field": Q8_DOWN_FORKB_FIELD,
            "published_value": (
                None if runner is None
                else getattr(runner, Q8_DOWN_FORKB_FIELD, None)),
        },
    }


@contextlib.contextmanager
def q8_down_scope(*, environment=os.environ, runner=None):
    """Close the owners that preempt the Q8_0 expert-down chains.

    The register selection only exists inside those chains, so an arm that
    leaves a preemptor open counts zero launches and measures the other owner.
    Both preemptors are scoped owner fields and come back on exit. The
    chains' own gate is request-local runner state, so it is required through
    ``runner``: without it the counted leaf is skipped entirely, and the scope
    fails loudly rather than reporting an engagement it cannot produce.
    """

    if not getattr(runner, Q8_DOWN_FORKB_FIELD, False):
        raise ValueError(
            f"runner.{Q8_DOWN_FORKB_FIELD} must be on for the Q8_0 "
            "expert-down chain; without it the counted Q8_0 down leaf cannot "
            "launch")
    from hipengine.runtime.qwen4_exp_runner import routed_f16_enabled as routed_f16
    from hipengine.runtime.qwen4_exp_runner import q8_selected_down_enabled
    with routed_f16(runner, False), q8_selected_down_enabled(runner, False):
        yield {}


@contextlib.contextmanager
def q8_down_ladder_scope(route_package, mode, runner, *, environment=os.environ):
    """Isolate one rung of the sorted grouped Q8_0 down ladder.

    ``bundle`` replaces ``row4`` on its rows>=512 scope, and the published
    register decision replaces ``bundle`` in turn (the caller binds that runner
    field off). Both rungs are request-local runner state, so an arm binds its
    own rung on the runner it measures - ``after`` selects it, ``before`` keeps
    the parent - and the plan's own values come back on exit. The row4 arm also
    holds bundle off in both arms; the bundle arm requires its published row4
    parent, because the bundle selector keeps the parent when it is not selected
    and the arm would count zero launches. The chain's own gate is runner state
    too, required by :func:`q8_down_scope`.
    """

    from hipengine.runtime.qwen4_exp_runner import q8_down_bundle_prefill

    if mode not in {"before", "after"}:
        raise ValueError(f"invalid campaign A/B mode {mode!r}")
    if route_package == "q8-down-row4":
        pinned = Q8_DOWN_BUNDLE_FIELD
    elif route_package == "q8-down-bundle":
        pinned = None
    else:
        raise ValueError(
            f"not a sorted Q8_0 down ladder package: {route_package!r}")
    if pinned is None and not getattr(runner, Q8_DOWN_ROW4_FIELD, False):
        raise ValueError(
            f"runner.{Q8_DOWN_ROW4_FIELD} must be on for the {route_package} "
            "arm; without its parent rung the counted leaf cannot launch")
    enabled = mode == "after"
    if pinned is None:
        with q8_down_bundle_prefill(runner, enabled):
            yield getattr(runner, Q8_DOWN_ROW4_FIELD, None)
        return
    from hipengine.runtime.qwen4_exp_runner import q8_down_row4_prefill

    with contextlib.ExitStack() as scope:
        scope.enter_context(q8_down_row4_prefill(runner, enabled))
        scope.enter_context(q8_down_bundle_prefill(runner, False))
        yield getattr(runner, Q8_DOWN_BUNDLE_FIELD, None)


def q8_down_ladder_control_record(route_package, runner=None, *,
                                  environment=os.environ):
    """The recorded control for a row4 or bundle arm.

    The leaf is request-local runner state, so the record carries what the arm
    holds fixed around it: the ladder rung it does not count (bound off, with
    the plan's published value beside it) or the parent rung it rides (required,
    recorded as found), the chain gate, and the published register decision that
    would replace the leaf.
    """

    if route_package == "q8-down-row4":
        rung = {
            "held_off": Q8_DOWN_BUNDLE_FIELD,
            "bound_value": False,
            "published_value": (
                None if runner is None
                else getattr(runner, Q8_DOWN_BUNDLE_FIELD, None)),
        }
    elif route_package == "q8-down-bundle":
        rung = {
            "prerequisite": Q8_DOWN_ROW4_FIELD,
            "published_value": (
                None if runner is None
                else getattr(runner, Q8_DOWN_ROW4_FIELD, None)),
        }
    else:
        raise ValueError(
            f"not a sorted Q8_0 down ladder package: {route_package!r}")
    return {
        "runner_field": (
            Q8_DOWN_ROW4_FIELD if route_package == "q8-down-row4"
            else Q8_DOWN_BUNDLE_FIELD),
        "rung": rung,
        "scope": "per measured run; restored on exit",
        **q8_down_control_record(runner=runner, environment=environment),
        "downstream_siblings": {
            "q8_down_register": {
                "bound_value": False,
                "published_value": (
                    None if runner is None
                    else getattr(runner, "q8_down_register", None)),
            },
        },
        "reason": (
            "the routed F16 WMMA down owns the grouped chain and the Q8_0 "
            "WMMA down sits in front of the sorted chain, so neither arm "
            "reaches its rung in production; both arms close those owners, "
            "hold the ladder rung they do not count (or require the parent "
            "they ride), and bind the published register decision off "
            "because it would replace the counted leaf"),
    }


def q8_mapped_down_control_record(*, runner=None, environment=os.environ):
    """The mapped arm's control: forced preemptors, prior values and gates.

    The forced value is what the scope writes, not what the environment held
    before it, so a reader cannot mistake the production binding for the arm's
    own state. The sorted chain's gate is request-local runner state and is
    recorded as published; the map gate is recorded, never forced.
    """

    from hipengine.runtime.qwen4_exp_runner import resolve_q5k_iu8_exact
    return {
        "selected_down_preemptor": selected_down_preemptor_record(runner),
        "preempting_owners_closed": {
            key: "0" for key in Q8_MAPPED_DOWN_PREEMPTING_ENV
        },
        "preempting_owners_previous": {
            key: environment.get(key) for key in Q8_MAPPED_DOWN_PREEMPTING_ENV
        },
        "preempting_fields": {
            "routed_f16_enabled": {"bound_value": False,
                "published_value": getattr(runner, "routed_f16_enabled", None)},
            "q5k_iu8_exact_enabled": {"bound_value": False,
                "published_value": resolve_q5k_iu8_exact(runner)},
        },
        "chain_gate": {
            "runner_field": Q8_DOWN_FORKB_FIELD,
            "published_value": (
                None if runner is None
                else getattr(runner, Q8_DOWN_FORKB_FIELD, None)),
        },
        "mapped_gate_up_map": {
            "runner_field": Q8_MAPPED_DOWN_MAP_GATE,
            "published_value": getattr(runner, Q8_MAPPED_DOWN_MAP_GATE, None),
        },
    }


#: The two PF-1/PF-3 leaves the package counts. Both are dispatch-time
#: selections inside the grouped expert-down chain, and each is replaced by a
#: downstream sibling when that sibling is published, so the arm binds every
#: sibling off and counts the leaf's own variant.
PF13_M1_VARIANT = (
    "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_m1_"
    "bf16_bf16_out")
PF13_FORKB_VARIANT = "selected_grouped_gemv_bf16_bf16_out"
#: leaf name -> (registry layer, quant, counted variant).
PF13_LEAF_KEYS = {
    "q51_down_m1": ("moe_linear", "gguf_q5_1", PF13_M1_VARIANT),
    "forkb_grouped_down": ("linear", "gguf_q8_0", PF13_FORKB_VARIANT),
}
#: Owners that keep either leaf from being selected. The Q5_1 side closes the
#: pair2 preemptors; the pair2 selection itself is bound through runner state
#: below. The Q8_0 side closes the two owners in front of the sorted chain, so
#: the ``before`` arm falls through to the strict per-expert selected down.
#: Every process key is read per dispatch, so closing it after construction
#: takes effect.
PF13_PREEMPTING_ENV = tuple(dict.fromkeys(
    Q51_PAIR2_PREEMPTING_ENV
    + Q8_DOWN_PREEMPTING_ENV
))
#: The replacement siblings each leaf's ladder applies while published: pair2
#: -> fold128 -> fold_pair -> register_cache -> row_publish on the Q5_1 side, and row4 ->
#: bundle -> register on the Q8_0 side. Both arms hold every one off so the
#: counted variant is the leaf itself and not the sibling that would replace it.
PF13_SIBLING_FIELDS = (
    Q51_PAIR_FIELD,
    Q51_FOLD128_FIELD,
    Q51_FOLD_PAIR_FIELD,
    "q51_register_cache",
    "q51_row_publish",
    Q8_DOWN_ROW4_FIELD,
    Q8_DOWN_BUNDLE_FIELD,
    "q8_down_register",
)
#: The grouped chains' own gates. They decide whether those chains run at all,
#: so the arm records them and refuses to measure with either off: a closed gate
#: makes the counted leaves unreachable and would be reported as a neutral A/B.
#: Both are request-local runner state now, so the arm reads them on the runner
#: it measures. The Q4 gate is required because it also selects the grouped Q5_1
#: down chain's input layout; its `_ALL` joint term is moot here, because the
#: arm requires the exact grouped Q5_1 down chain on and `_ALL` only matters
#: where that chain is off.
PF13_GATE_FIELD = Q51_PAIR2_GATE_FIELD
PF13_GATE_FIELDS = (PF13_GATE_FIELD, "q4_exact_grouped_gate")
#: The exact expert-grid family is resolved from the measured runner. Its
#: Q5_1 parent rung is required by the M1 leaf in both arms.


@contextlib.contextmanager
def pf13_scope(mode: str, runner: Any, *, environment=os.environ):
    """Isolate both PF-1/PF-3 expert-down leaves for one measured arm.

    The package's claim is that the ``after`` arm runs the Q5_1 down M1 leaf and
    the PF-1 fork-b grouped down leaf, and that the ``before`` arm runs neither.
    Neither claim holds while the shipped lane's own owners are published: the
    Q5_1 leaf sits below the exact iu8 chain and the pair2 selection, and the
    Q8_0 leaf sits behind the routed F16 and WMMA down owners, with the row4
    ladder replacing it below. So both arms close every one of those owners and
    bind every replacement sibling off, and only then bind the two leaves - on
    the runner it measures, for the measured window only.

    The grouped chain's gates are prerequisites, never forced: with either off
    no grouped expert-down dispatch happens and both leaves would count zero, so
    the scope raises instead of reporting a neutral A/B. Every forced value is
    recorded with the value it replaced, and all of them come back on exit,
    including on an exception.
    """

    if mode not in {"before", "after"}:
        raise ValueError(f"invalid campaign A/B mode {mode!r}")
    if runner is None:
        raise ValueError(
            "pf13 needs the owning runner; both leaves are request-local state "
            "and binding nothing would measure the plan's own PF-1/PF-3 "
            "decisions")
    closed = {"", "0", "false", "False"}
    for field in PF13_GATE_FIELDS:
        if not getattr(runner, field, False):
            raise ValueError(
                f"runner.{field} must be on for the grouped expert-down "
                "chains; without it the counted leaves cannot be reached")
    from hipengine.runtime.qwen4_exp_runner import (
        expert_grid_policy, resolve_expert_grid_policy,
    )
    grid_policy = resolve_expert_grid_policy(getattr(runner, 'expert_grid_policy', None))
    if not grid_policy.q5:
        raise ValueError(
            "runner.expert_grid_policy.q5 must be on; otherwise the M1 leaf "
            "is never selected and the before arm measures a different parent")
    from hipengine.runtime.qwen4_exp_runner import (
        forkb_grouped_down,
        production_moe_prefill_enabled,
        q51_down_m1,
        q51_pair_prefill,
        q51_fold128_prefill,
        q51_fold_pair_prefill,
        q51_register_cache,
        q51_row_publish,
        q51_wmma_down,
        routed_f16_enabled as routed_f16,
        q8_down_bundle_prefill,
        q8_down_register,
        q8_down_row4_prefill,
    )

    from hipengine.runtime.qwen4_exp_runner import q8_selected_down_enabled, q51_iu8_exact_enabled
    previous_env = {key: environment.get(key) for key in PF13_PREEMPTING_ENV}
    previous_fields = {
        field: getattr(runner, field, None)
        for field in PF13_SIBLING_FIELDS + Q51_PAIR2_PREEMPTING_FIELDS}
    for key in PF13_PREEMPTING_ENV:
        environment[key] = "0"
    try:
        with contextlib.ExitStack() as scope:
            scope.enter_context(expert_grid_policy(runner, grid_policy))
            scope.enter_context(q8_selected_down_enabled(runner, False))
            scope.enter_context(q51_iu8_exact_enabled(runner, False))
            for manager in (routed_f16, q51_pair_prefill, q51_fold128_prefill, q51_fold_pair_prefill,
                            q51_register_cache, q51_row_publish,
                            q8_down_row4_prefill, q8_down_bundle_prefill,
                            q8_down_register):
                scope.enter_context(manager(runner, False))
            for manager in (
                production_moe_prefill_enabled, q51_wmma_down
            ):
                scope.enter_context(manager(runner, False))
            scope.enter_context(q51_down_m1(runner, mode == "after"))
            scope.enter_context(forkb_grouped_down(runner, mode == "after"))
            yield {
                "environment": previous_env,
                "runner_fields": previous_fields,
            }
    finally:
        for key, value in previous_env.items():
            if value is None:
                environment.pop(key, None)
            else:
                environment[key] = value


def pf13_expected_calls(runner: Any, prompt_tokens: int, chunk_size: int) -> dict:
    """Calls each PF-1/PF-3 leaf makes in a measured prefill, per leaf.

    Both leaves are grouped-prefill selectors, so each launches once per layer
    carrying its quant per chunk with at least two rows; the layer term is the
    loaded artifact's own quant split. A missing registration, a runner without
    the model config, or a chunk that cannot clear the grouped guard raises
    through :func:`_grouped_expert_down_expected_calls` instead of returning a
    zero the caller would read as "the arm did not engage".
    """

    return {
        name: _grouped_expert_down_expected_calls(
            runner,
            quant_key=quant,
            layer=layer,
            variant=variant,
            prompt_tokens=prompt_tokens,
            chunk_size=chunk_size,
            min_rows=2,
        )
        for name, (layer, quant, variant) in PF13_LEAF_KEYS.items()
    }


def pf13_control_record(runner=None, *, environment=os.environ):
    """The recorded control for the PF-1/PF-3 package arm.

    Every forced value sits beside the value it replaced, so a reader cannot
    mistake the production binding for the arm's own state: the two leaves are
    bound on the runner, the replacement siblings are held off on the runner,
    and the preempting owners are closed through their respective controls. The
    selected-down gate is owner-local; remaining process controls are recorded
    separately. The grouped chain's gates are recorded as published because the
    scope requires them rather than forcing them.
    """

    from hipengine.runtime.qwen4_exp_runner import resolve_expert_grid_policy
    published_grid = None if runner is None else getattr(runner, 'expert_grid_policy', None)

    def _value(field):
        return None if runner is None else getattr(runner, field, None)

    return {
        "selected_down_preemptor": selected_down_preemptor_record(runner),
        "runner_fields": {field: _value(field) for field in PF13_FIELDS},
        "bound": {"before": False, "after": True},
        "scope": "per measured run; restored on exit",
        "replacement_siblings": {
            "bound_value": False,
            "published_value": {
                field: _value(field) for field in PF13_SIBLING_FIELDS},
        },
        "preempting_owners": {
            "forced_value": "0",
            "previous": {
                key: environment.get(key) for key in PF13_PREEMPTING_ENV},
        },
        "preempting_owner_fields": {
            "bound_value": False,
            "published_value": {
                field: _value(field)
                for field in Q51_PAIR2_PREEMPTING_FIELDS},
        },
        "gates": {
            "runner_fields": {
                field: _value(field) for field in PF13_GATE_FIELDS},
        },
        "expert_grid": {
            "published": None if published_grid is None else published_grid.to_report(),
            "effective": resolve_expert_grid_policy(published_grid).to_report(),
        },
        "counted_leaves": {
            name: {"layer": layer, "quant": quant, "variant": variant}
            for name, (layer, quant, variant) in PF13_LEAF_KEYS.items()
        },
    }

@contextlib.contextmanager
def q8_mapped_down_scope(*, environment=os.environ, runner=None):
    """Close the owners that preempt the token-major mapped path.

    The mapped selector needs the current call's row4 gate/up map, which only
    the token-major path builds. The routed F16 WMMA down, the Q8_0 WMMA down
    and the grouped Q5_K IU8 gate/up owner all keep that path from running, so
    the arm closes them for both arms and restores every prior value on exit.
    The map gate itself is a prerequisite, never forced: without it the arm
    cannot produce the owner it counts, so the scope fails loudly rather than
    reporting a neutral A/B. The sorted chain's own gate is request-local runner
    state and is required through ``runner``.
    """

    if not getattr(runner, Q8_DOWN_FORKB_FIELD, False):
        raise ValueError(
            f"runner.{Q8_DOWN_FORKB_FIELD} must be on for the Q8_0 "
            "expert-down chain; without it the counted Q8_0 down leaf cannot "
            "launch")
    if not getattr(runner, Q8_MAPPED_DOWN_MAP_GATE, False):
        raise ValueError(
            f"{Q8_MAPPED_DOWN_MAP_GATE} must be on for the token-major mapped "
            "down arm; without it the current call builds no row4 map and the "
            "mapped owner cannot engage")
    from hipengine.runtime.qwen4_exp_runner import routed_f16_enabled as routed_f16
    from hipengine.runtime.qwen4_exp_runner import q8_selected_down_enabled, q5k_iu8_exact_enabled
    with (routed_f16(runner, False), q8_selected_down_enabled(runner, False),
          q5k_iu8_exact_enabled(runner, False)):
        yield {}


@contextlib.contextmanager
def mmq_vector_prerequisite(runner, route_package, *, environment=os.environ):
    """Admit the Q8 MMQ parent both vector arms measure inside.

    The child is request-local runner state, but the parent it rides is not on
    the shipped UD lane: the profile binds the parent owner off, and a prefill
    session with no workspace launches nothing. The arm
    therefore admits the parent, provisions its workspace (and, for the vec4
    arm, the prepacked mapping), restores the caller's owner decisions on exit and
    fails loudly when the prerequisite cannot be met - an arm that binds the
    child without the parent measures the scalar owner at zero calls and would
    report it as the candidate.

    The raw arm counts every raw-weight launch, so the prepacked mapping must
    stay unpublished for its window; the vec4 arm counts only the prepared
    weights, so it needs the mapping and its sidecars. The allocations are
    runner-owned and shared by both arms, not an arm difference.
    """

    if route_package not in MMQ_VECTOR_ROUTE_PACKAGES:
        raise ValueError(f"{route_package} is not an MMQ vector arm")
    from hipengine.runtime.qwen4_exp_runner import (
        q8_mmq_prefill_enabled, q8_mmq_prepack_enabled,
    )
    raw = route_package == "q8-mmq-raw-vector"
    prerequisite = {"q8_mmq_prefill_enabled": True,
                    "q8_mmq_prepack_enabled": not raw}
    previous = {key: getattr(runner, key, None) for key in prerequisite}
    configure = getattr(runner, "configure_mmq_prefill_resources", None)
    if not callable(configure):
        raise ValueError(
            f"{route_package} needs the owning runner's MMQ provisioner; "
            "binding the child alone would measure the scalar parent")
    with (q8_mmq_prefill_enabled(runner, True),
          q8_mmq_prepack_enabled(runner, not raw)):
        configure()
        if not getattr(runner, "_q8_mmq_buffers", ()):
            raise ValueError(
                "the Q8 MMQ parent did not provision a workspace, so the "
                "arm would measure the scalar owner at zero calls; bind "
                "q8_mmq_prefill_enabled=True and call "
                "configure_mmq_prefill_resources()")
        if not raw:
            sidecars = getattr(runner, "_q8_mmq_weight_sidecars", None)
            if sidecars is None or not getattr(sidecars, "mapping", None):
                raise ValueError(
                    "the prepacked MMQ mapping did not provision, so the "
                    "vec4 arm would measure the raw owner at zero calls; "
                    "it needs q8_mmq_prepack_enabled=True and prepared sidecars")
        yield {
            "forced": {}, "previous": {},
            "prerequisite_owner": prerequisite,
            "prerequisite_previous_owner": previous,
        }


def mmq_vector_control_record(route_package, runner=None, *, environment=os.environ):
    """The recorded control: the arm's field, and the prerequisite it forces."""

    raw = route_package == "q8-mmq-raw-vector"
    field = "dense_mmq_raw_vector_enabled" if raw else "dense_mmq_vec4_enabled"
    prerequisite = {"q8_mmq_prefill_enabled": True,
                    "q8_mmq_prepack_enabled": not raw}
    record = {
        "runner_field": field,
        "before": False,
        "after": True,
        "scope": "per measured run; restored on exit",
        "prerequisite_environment": {},
        "prerequisite_previous": {},
        "prerequisite_owner": prerequisite,
        "prerequisite_previous_owner": {
            key: getattr(runner, key, None) for key in prerequisite},
        "published_value": (
            None if runner is None else getattr(runner, field, None)),
        "provisioning": (
            "runner.configure_mmq_prefill_resources(); the workspace and any "
            "prepacked sidecars are runner-owned and shared by both arms"),
        "reason": (
            "the child is request-local runner state, but the MMQ parent it "
            "rides is recovery-disabled on the shipped UD lane and the "
            "prepacked mapping decides which arm can count launches, so each "
            "arm admits and provisions its own prerequisite and restores it"),
    }
    if raw:
        # A sibling decision can move this arm's own count, so it is pinned in
        # both arms and recorded next to the field the arm does move.
        record["sibling_pins"] = {
            "dense_mmq_token64_enabled": {
                "bound_value": False,
                "published_value": (
                    None if runner is None
                    else getattr(runner, "dense_mmq_token64_enabled", None)),
                "reason": (
                    "the token64 leg remaps a matching raw-vec4 parent "
                    "(K2560/N12288, rows>=512) onto its own owner, so an "
                    "inherited token64 decision would count the token64 owner "
                    "inside this arm's raw-vec4 window and would replace the "
                    "scalar teacher the before arm measures; both arms pin it "
                    "off"),
            },
        }
    return record


def mmq_token64_control_record(runner=None, *, environment=os.environ):
    """The recorded control for the token64 leg and the parent it rides."""

    prerequisite = {"q8_mmq_prefill_enabled": True,
                    "q8_mmq_prepack_enabled": False}
    return {
        "runner_field": "dense_mmq_token64_enabled",
        "before": False,
        "after": True,
        "scope": "per measured run; restored on exit",
        "parent_field": "dense_mmq_raw_vector_enabled",
        "parent_bound_value": True,
        "prerequisite_environment": {},
        "prerequisite_previous": {},
        "prerequisite_owner": prerequisite,
        "prerequisite_previous_owner": {
            key: getattr(runner, key, None) for key in prerequisite},
        "published_value": (
            None if runner is None
            else getattr(runner, "dense_mmq_token64_enabled", None)),
        "provisioning": (
            "runner.configure_mmq_prefill_resources(); the raw workspace is "
            "runner-owned and shared by both arms"),
        "reason": (
            "the leg only exists on the raw-vec4 parent, and the shipped UD "
            "lane binds the MMQ parent owner off, so an arm that binds the "
            "child alone measures the scalar owner at zero calls"),
    }


def gdn_serial_scope(runner: Any):
    """Close the tiled GDN branch for the measured window of a serial arm.

    Production publishes ``gdn_colwarps_prefill=True`` with the row-split
    recurrence on every GDN layer (``GDN_COLWARPS_LAYERS=0..47``), and that
    owner serves any row count, so the serial wave-norm / narrow leaf these arms
    count never launches while the tiled branch is open. Both arms close it; the
    profile's own value comes back on exit. The gate is request-local runner
    state, so the scope binds it on the owning runner rather than writing a
    process key, and it is read per dispatch, not cached at construction, so
    closing it after the generator exists still takes effect.
    """

    from hipengine.runtime.qwen4_exp_runner import gdn_colwarps_prefill

    return gdn_colwarps_prefill(runner, False)


@contextlib.contextmanager
def _pinned_env(environment, key, value):
    """Hold one process key at ``value`` for the measured window."""

    previous = environment.get(key)
    environment[key] = value
    try:
        yield
    finally:
        if previous is None:
            environment.pop(key, None)
        else:
            environment[key] = previous


@contextlib.contextmanager
def _combined_scope(*scopes):
    """Enter several diagnostic scopes together, and only when entered.

    Building a scope must not change state: the campaign calls ``route_scope``
    once per arm and enters it with ``with``, so an eagerly entered
    ``ExitStack`` would leave the arm bound before the measured run starts and
    would keep it bound if the caller never entered at all.
    """

    with contextlib.ExitStack() as stack:
        for scope in scopes:
            stack.enter_context(scope)
        yield


def mmq_planes_control_record(runner=None):
    """Describe the explicit F32-only plane arm."""
    return {'runner_field': 'q8_mmq_f32_planes', 'before': 3, 'after': 2,
            'effective_f32_planes': getattr(runner, 'q8_mmq_f32_planes', None),
            'scope': 'per measured run; restored on exit'}


def mmq_prepack_control_record(runner=None):
    """Describe the prepack arm and its shared MMQ workspace prerequisite."""
    return {
        "runner_field": "q8_mmq_prepack_enabled",
        "before": False, "after": True,
        "published_value": getattr(runner, "q8_mmq_prepack_enabled", None),
        "scope": "per measured run; restored on exit",
        "prerequisite_owner": {"q8_mmq_prefill_enabled": True},
        "prerequisite_environment": {},
        "provisioning": "Workspace and sidecars prepared before either timing arm",
    }


def gr_iu8_control_record(package, runner):
    """Describe the changed projection and the independent published pair."""
    from hipengine.runtime.qwen4_exp_runner import resolve_gr_iu8_policy
    policy = resolve_gr_iu8_policy(getattr(runner, 'gr_iu8_policy', None))
    return {'runner_field': 'gr_iu8_policy',
            'axis': 'up' if package == 'gr-iu8' else 'down',
            'before': False, 'after': True,
            'published_value': {'up': policy.up, 'down': policy.down},
            'scope': 'per measured run; restored on exit'}


def q4_iu8_control_record(runner):
    """Record the owner choice replaced by each exact-Q4 arm."""
    from hipengine.runtime.qwen4_exp_runner import resolve_q4_iu8_exact
    return {'runner_field': 'q4_iu8_exact_enabled', 'before': False, 'after': True,
            'published_value': resolve_q4_iu8_exact(runner),
            'scope': 'per measured run; restored on exit'}


def q51_iu8_control_record(runner):
    """Record the owner choice replaced by each exact-Q5_1 arm."""
    from hipengine.runtime.qwen4_exp_runner import resolve_q51_iu8_exact
    return {'runner_field': 'q51_iu8_exact_enabled', 'before': False, 'after': True,
            'published_value': resolve_q51_iu8_exact(runner),
            'scope': 'per measured run; restored on exit'}


def q5k_iu8_control_record(runner):
    """Record the owner choice replaced by each exact-Q5_K arm."""
    from hipengine.runtime.qwen4_exp_runner import resolve_q5k_iu8_exact
    return {'runner_field': 'q5k_iu8_exact_enabled', 'before': False, 'after': True,
            'published_value': resolve_q5k_iu8_exact(runner),
            'scope': 'per measured run; restored on exit'}


def route_scope(route_package: str, mode: str, runner: Any = None, *,
                environment: MutableMapping[str, str] = os.environ):
    """The live control a route package needs around its measured run.

    Most packages are selected through profile-owned env keys, which
    ``_apply_mode`` binds before the run. A package whose route is request-local
    state on the runner (the Q8 MMQ lane children, the QSA prefill head
    grouping) is selected here instead, so neither arm writes a process-wide
    switch and the profile's own decision comes back on exit. The Q8 MMQ vector
    arms also admit and provision the parent lane they ride, because the child
    alone measures nothing. The serial GDN arms are the exception that needs
    both: the leaf is runner state, but whether it serves the chunk at all is
    the profile's tiled branch, so the scope closes that branch for the measured
    window and restores it.
    """

    from hipengine.runtime.gguf_linear import q8_mmq_lane_diagnostic
    from hipengine.runtime.qwen4_exp_runner import (
        GDN_PREFILL_NARROW_VARIANT, GDN_PREFILL_WIDE_VARIANT,
        gdn_prefill_variant, qsa_ordered_decode_v2, qsa_prefill_head_mode,
    )

    if route_package == 'q4-iu8-exact':
        if mode not in {'before', 'after'}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError('q4-iu8-exact needs the owning runner')
        from hipengine.runtime.qwen4_exp_runner import q4_iu8_exact_enabled
        return q4_iu8_exact_enabled(runner, mode == 'after')

    if route_package == 'q51-iu8-exact':
        if mode not in {'before', 'after'}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError('q51-iu8-exact needs the owning runner')
        from hipengine.runtime.qwen4_exp_runner import q51_iu8_exact_enabled
        return q51_iu8_exact_enabled(runner, mode == 'after')

    if route_package == 'q5k-iu8-exact':
        if mode not in {'before', 'after'}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError('q5k-iu8-exact needs the owning runner')
        from hipengine.runtime.qwen4_exp_runner import q5k_iu8_exact_enabled
        return q5k_iu8_exact_enabled(runner, mode == 'after')

    if route_package in {'gr-iu8', 'gr-iu8-down'}:
        if mode not in {'before', 'after'}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError(f"{route_package} needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import GRIU8Policy, gr_iu8, resolve_gr_iu8_policy
        prior = resolve_gr_iu8_policy(getattr(runner, 'gr_iu8_policy', None))
        policy = (GRIU8Policy(mode == 'after', prior.down) if route_package == 'gr-iu8'
                  else GRIU8Policy(prior.up, mode == 'after'))
        return gr_iu8(runner, policy)

    if route_package == 'q8-mmq-planes2':
        if mode not in {'before', 'after'}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError('q8-mmq-planes2 needs the owning runner')
        from hipengine.runtime.qwen4_exp_runner import q8_mmq_f32_planes
        return q8_mmq_f32_planes(runner, 2 if mode == 'after' else 3)

    if route_package == "q8-mmq-prepack":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("q8-mmq-prepack needs the owning runner")
        # Only the prerequisite is shared; neither vector child is changed.
        return mmq_vector_prerequisite(
            runner, "q8-mmq-vec4" if mode == "after" else "q8-mmq-raw-vector",
            environment=environment)

    if route_package == "dense-wide-padded":
        if runner is None:
            raise ValueError("dense-wide-padded needs the owning runner")
        from scripts.qwen4exp_dense_wide_padded_gate_support import parent_scope
        return parent_scope(runner)

    if route_package in {"q4-bundle", "prefill-bundle"}:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError(f"{route_package} needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import (
            q4_bundle_prefill, qsa_h256_prefill_mode,
        )
        bundle = q4_bundle_prefill(runner, mode == "after")
        if route_package == "q4-bundle":
            return bundle
        return _combined_scope(bundle, qsa_h256_prefill_mode(
            runner, "page256" if mode == "after" else "parent"))

    if route_package in {"qsa-h256-wave", "qsa-h256-page256"}:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError(f"{route_package} needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import qsa_h256_prefill_mode
        selected = "wave" if route_package == "qsa-h256-wave" else "page256"
        return qsa_h256_prefill_mode(runner, selected if mode == "after" else "parent")

    if route_package == "router-dpp":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("router-dpp needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import router_producer_variant
        return router_producer_variant(
            runner,
            "f32_hidden_token_tile4_dpp_exact" if mode == "after"
            else "f32_hidden_token_tile4_dense_exact",
        )

    if route_package == "q8-wmma-down":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("q8-wmma-down needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import q8_down_variant, q8_selected_down_enabled
        # Both the admission gate and counted leaf follow this measured owner.
        return _combined_scope(
            q8_selected_down_enabled(runner, mode == "after"),
            q8_down_variant(runner, Q8_WMMA_DOWN_VARIANT),
        )

    if route_package == "q5k-row4":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("q5k-row4 needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import q5k_row4_prefill
        return q5k_row4_prefill(runner, mode == "after")

    if route_package == "gdn-register":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("gdn-register needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import (
            gdn_register_prefill, gdn_peer_prefill,
        )
        return _combined_scope(
            gdn_serial_scope(runner),
            gdn_peer_prefill(runner, False),
            gdn_prefill_variant(runner, None),
            gdn_register_prefill(runner, mode == "after"),
        )

    if route_package == "q4-pair":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("q4-pair needs the owning runner")
        return q4_pair_scope(runner, mode == "after", environment=environment)

    if route_package == "gr-wave-scale":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("gr-wave-scale needs the owning runner")
        return gr_wave_scope(runner, mode == "after", environment=environment)

    if route_package == "gr-dpp-reduction":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("gr-dpp-reduction needs the owning runner")
        return gr_dpp_scope(runner, mode == "after", environment=environment)

    if route_package == "q8-dpp-reduction":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("q8-dpp-reduction needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import q8_dpp_reduction_enabled
        # Both arms expose the same wave-scale chain. Only the owner's DPP
        # choice differs, including its complete-row checked sibling.
        return _combined_scope(
            q8_wave_scope(runner, True, environment=environment),
            q8_dpp_reduction_enabled(runner, mode == 'after'),
        )

    if route_package == "q8-wave-scale":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("q8-wave-scale needs the owning runner")
        return q8_wave_scope(runner, mode == "after", environment=environment)

    if route_package == "q51-pair":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            raise ValueError("q51-pair needs the owning runner")
        from hipengine.runtime.qwen4_exp_runner import q51_pair_prefill
        return q51_pair_prefill(runner, mode == "after")

    if route_package == "pf13":
        if runner is None:
            # Binding nothing would measure whatever the plan published and
            # report it as the arm, so the diagnostic must name its runner.
            raise ValueError(
                "pf13 needs the owning runner; both leaves are request-local "
                "state and binding nothing would measure the plan's own "
                "PF-1/PF-3 decisions")
        # The package's claim is an A/B between the two production leaves and
        # their parents, so both arms close the owners that preempt either leaf
        # and hold its replacement siblings off; see :func:`pf13_scope`.
        return pf13_scope(mode, runner, environment=environment)

    if route_package == "mmq-token64":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # The leg only exists on the raw-vec4 parent, which the shipped UD
            # lane does not leave provisioned, so an arm without the owning
            # runner would measure the scalar owner at zero calls.
            raise ValueError(
                "mmq-token64 needs the owning runner; the leg only exists on "
                "the raw-vec4 parent and that parent is recovery-disabled on "
                "the shipped UD lane")
        # The parent the leg rides is not provisioned on the shipped lane: the
        # profile binds the parent owner off, and a prefill session with no
        # workspace launches nothing. Both arms admit the same
        # raw prerequisite the raw-vector package uses - the prepacked mapping
        # must stay unpublished or the raw-vec4 parents the leg remaps never
        # appear - and then move only the token64 decision.
        return _combined_scope(
            mmq_vector_prerequisite(
                runner, "q8-mmq-raw-vector", environment=environment),
            q8_mmq_lane_diagnostic(token64=mode == "after", raw_vector=True))
    if route_package in MMQ_VECTOR_ROUTE_PACKAGES:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # Binding nothing would measure whatever the plan published and
            # report it as the arm, so the diagnostic must name its runner.
            raise ValueError(
                f"{route_package} needs the owning runner; binding no selection "
                "would measure the plan's own MMQ owner")
        raw = route_package == "q8-mmq-raw-vector"
        # The parent and the prepacked mapping decide whether the counted child
        # can launch at all, so the arm admits them and restores the caller's
        # values on exit. The diagnostic moves exactly one decision: the raw arm
        # leaves the prepacked child at the plan's value and the vec4 arm leaves
        # the raw child at it, because the two paths are exclusive per weight.
        # The raw arm additionally pins the token64 leg off in both arms: that
        # leg remaps a matching raw-vec4 parent onto its own owner, which would
        # count a different kernel inside this arm's window and would replace
        # the scalar teacher the before arm measures. The vec4 arm counts the
        # prepared weights, which the token64 leg never remaps, so it keeps the
        # plan's token64 value.
        return _combined_scope(
            mmq_vector_prerequisite(
                runner, route_package, environment=environment),
            q8_mmq_lane_diagnostic(
                token64=False if raw else None,
                raw_vector=(mode == "after") if raw else None,
                vec4=None if raw else (mode == "after")))
    if route_package in {"qsa-head-pair", "qsa-head-quad"}:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # Silently binding nothing would measure the parent and report it
            # as the head arm, so an explicit head diagnostic must name its
            # runner. Non-head packages keep their env-owned scope.
            raise ValueError(
                f"{route_package} needs the owning runner; binding no head mode "
                "would measure the single-head parent")
        return qsa_prefill_head_mode(
            runner,
            ("pair" if route_package == "qsa-head-pair" else "quad")
            if mode == "after"
            else "parent",
        )
    if route_package == "qsa-ordered-v2":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # Binding nothing would measure whatever the plan published and
            # report it as the arm, so the diagnostic must name its runner.
            raise ValueError(
                f"{route_package} needs the owning runner; binding no selection "
                "would measure the plan's own ordered decode route")
        # The v2 leaf only exists inside the ordered route, which the plan
        # publishes on this runner. Both arms record it; an arm whose runner
        # left it off would measure the unordered decode parent at zero
        # counted launches.
        if not getattr(runner, QSA_ORDERED_DECODE_FIELD, False):
            raise ValueError(
                f"{route_package} needs the ordered v1 route the leaf rides; "
                f"{QSA_ORDERED_DECODE_FIELD} is off on this runner, so both "
                "arms would measure the unordered decode parent")
        return qsa_ordered_decode_v2(runner, mode == "after")
    if route_package in {"gdn-narrow", "gdn-wave-norm"}:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # Binding nothing would measure the profile's own GDN owner and
            # report it as the arm, so an explicit GDN diagnostic must name its
            # runner. Non-GDN packages keep their env-owned scope.
            raise ValueError(
                f"{route_package} needs the owning runner; binding no variant "
                "would measure the profile's own GDN owner")
        if route_package == "gdn-narrow":
            # Both arms retain the wave-norm admission; the variant names which
            # index width runs.
            variant = gdn_prefill_variant(
                runner,
                GDN_PREFILL_NARROW_VARIANT if mode == "after"
                else GDN_PREFILL_WIDE_VARIANT,
            )
        else:
            variant = gdn_prefill_variant(
                runner, GDN_PREFILL_WIDE_VARIANT if mode == "after" else None)
        # The variant and tiled admission are request-local runner state.
        # Close admission for both arms so the counted serial leaf runs.
        return _combined_scope(gdn_serial_scope(runner), variant)
    if route_package == "q51-register-cache":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # Binding nothing would measure whatever the plan published and
            # report it as the arm, so the diagnostic must name its runner.
            raise ValueError(
                f"{route_package} needs the owning runner; binding no selection "
                "would measure the plan's own Q5_1 down owner")
        from hipengine.runtime.qwen4_exp_runner import (
            q51_register_cache, q51_row_publish)

        # The register-cache leaf sits below both fold rungs, which are runner
        # state now: without them published the counted leaf cannot launch.
        require_published_ladder(
            runner, (Q51_FOLD128_FIELD, Q51_FOLD_PAIR_FIELD),
            route_package=route_package)
        # The same owners that preempt the pair2 chain preempt this leaf, and
        # the downstream row-publish sibling replaces it outright, so both arms
        # close the preemptors and hold that sibling off; the profile's own
        # values come back on exit. ``Q51_PAIR2_GATE_FIELD`` must stay on and is
        # recorded, not forced.
        return _combined_scope(
            q51_pair2_scope(runner=runner, environment=environment),
            q51_register_cache(runner, mode == "after"),
            q51_row_publish(runner, False))
    if route_package == "q51-row-publish":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # Binding nothing would measure whatever the plan published and
            # report it as the arm, so the diagnostic must name its runner.
            raise ValueError(
                f"{route_package} needs the owning runner; binding no selection "
                "would measure the plan's own Q5_1 down owner")
        from hipengine.runtime.qwen4_exp_runner import q51_row_publish

        # The row-publish leaf sits below both fold rungs and the register-cache
        # sibling, all runner state now.
        require_published_ladder(
            runner, (Q51_FOLD128_FIELD, Q51_FOLD_PAIR_FIELD),
            route_package=route_package)
        # The routed F16 WMMA down, the exact iu8 down and the grouped-WMMA/
        # grouped-MoE/MMQ owners all preempt the pair2 chain the arm counts,
        # so both arms close them and the profile's own values come back on
        # exit. ``Q51_PAIR2_GATE_FIELD`` must stay on and is recorded, not forced.
        return _combined_scope(
            q51_pair2_scope(runner=runner, environment=environment),
            q51_row_publish(runner, mode == "after"))
    if route_package == "q8-down-register":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # Binding nothing would measure whatever the plan published and
            # report it as the arm, so the diagnostic must name its runner.
            raise ValueError(
                f"{route_package} needs the owning runner; binding no selection "
                "would measure the plan's own Q8_0 down owner")
        from hipengine.runtime.qwen4_exp_runner import q8_down_register

        # The register leaf sits below both Q8_0 ladder rungs, which are runner
        # state now: without them published the counted leaf cannot launch.
        require_published_ladder(
            runner, (Q8_DOWN_ROW4_FIELD, Q8_DOWN_BUNDLE_FIELD),
            route_package=route_package)
        # The routed F16 WMMA down and the Q8_0 WMMA down preempt the two chains
        # the arm counts, so both arms close them and the profile's own values
        # come back on exit. The chains' own gates must stay on and are
        # recorded, not forced.
        return _combined_scope(
            q8_down_scope(environment=environment, runner=runner),
            q8_down_register(runner, mode == "after"))
    if route_package == "q8-mapped-down":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # Binding nothing would measure whatever the plan published and
            # report it as the arm, so the diagnostic must name its runner.
            raise ValueError(
                f"{route_package} needs the owning runner; binding no selection "
                "would measure the plan's own token-major Q8_0 down owner")
        from hipengine.runtime.qwen4_exp_runner import q8_mapped_down

        # The routed F16 WMMA down, the Q8_0 WMMA down and the grouped Q5_K IU8
        # gate/up owner all keep the token-major map producer from running, so
        # both arms close them and the profile's own values come back on exit.
        # The map gate is a prerequisite, never forced: the scope fails loudly
        # without it rather than measuring a neutral A/B.
        return _combined_scope(
            q8_mapped_down_scope(environment=environment, runner=runner),
            q8_mapped_down(runner, mode == "after"))
    if route_package in {"q51-fold128", "q51-fold-pair"}:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # The rung the arm does not count and the two downstream siblings
            # are runner/env state; binding none of them would measure whatever
            # the plan published and report it as the arm.
            raise ValueError(
                f"{route_package} needs the owning runner; the downstream "
                "register-cache and row-publish siblings are runner state, and "
                "binding nothing would measure whatever the plan published")
        from hipengine.runtime.qwen4_exp_runner import (
            q51_register_cache, q51_row_publish)

        # Both folds sit inside the grouped pair2 chain, so both arms close the
        # owners that preempt it. The fold128 arm holds its fold-pair rung off
        # and the fold-pair arm requires its fold128 parent; the published
        # register-cache and row-publish siblings would replace either counted
        # leaf, so both arms bind them off. Every forced value comes back on
        # exit and the gates are recorded, not forced.
        return _combined_scope(
            q51_pair2_scope(runner=runner, environment=environment),
            q51_fold_scope(route_package, mode, runner,
                           environment=environment),
            q51_register_cache(runner, False),
            q51_row_publish(runner, False))
    if route_package in {"q8-down-row4", "q8-down-bundle"}:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        if runner is None:
            # The published register decision would replace either counted
            # leaf, and it is runner state, so the diagnostic must name the
            # runner it measures.
            raise ValueError(
                f"{route_package} needs the owning runner; the published "
                "register decision is runner state and would replace the "
                "counted leaf")
        from hipengine.runtime.qwen4_exp_runner import q8_down_register

        # Both rungs sit inside the sorted grouped chain, so both arms close the
        # owners that preempt it and require that chain's own gate. The row4 arm
        # holds its bundle rung off and the bundle arm requires its row4
        # parent; the published register decision replaces either counted leaf,
        # so both arms bind it off. Every forced value comes back on exit.
        return _combined_scope(
            q8_down_scope(environment=environment, runner=runner),
            q8_down_ladder_scope(route_package, mode, runner,
                                 environment=environment),
            q8_down_register(runner, False))
    return contextlib.nullcontext()


def _apply_mode(
    mode: str,
    *,
    environment: MutableMapping[str, str] = os.environ,
    route_package: str = "pf13",
) -> None:
    if route_package in {"qsa-h256-wave", "qsa-h256-page256"}:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        return  # route_scope binds the runner-local H256 choice.
    if route_package == "q5k-row4":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        return  # route_scope binds the runner-local gate/up choice.
    if route_package == "dense-wide-padded":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        # route_scope binds the request-local parent for both registry arms.
        return
    if route_package == "gdn-narrow":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        # Request-local on the runner; ``route_scope`` binds the arm.
        return
    if route_package == "router-dpp":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        return  # route_scope binds the runner-local producer.
    if route_package == "gr-dpp-reduction":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        return  # route_scope binds the runner-local owner.
    if route_package == "chunk1024":
        if mode not in {"before","after"}:
            raise ValueError("invalid chunk mode")
        return
    if route_package == "q8-mmq-planes2":
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        return  # route_scope binds the explicit F32 plane choice.
    if route_package in {"q5k-row4", "qsa-h256-wave", "qsa-h256-page256", "q4-bundle", "q51-pair", "gdn-register", "q4-pair", "q8-wave-scale", "gr-wave-scale", "q8-mmq-prepack", "q8-down-row4", "q51-fold128", "q8-down-bundle", "q51-fold-pair", "q8-mmq-vec4", "q51-register-cache", "q8-mmq-raw-vector", "q8-mapped-down", "q8-down-register", "q51-row-publish", "gdn-wave-norm", "mmq-token64", "qsa-head-pair", "qsa-head-quad", "q4-iu8-exact", "q51-iu8-exact", "q5k-iu8-exact", "qsa-ordered-v2", "gr-iu8", "gr-iu8-down", "q8-wmma-down"}:
        if mode not in {"before", "after"}:
            raise ValueError(f"invalid campaign A/B mode {mode!r}")
        flag = ""
        if route_package == "q4-bundle":
            return  # route_scope binds the owning runner.
        if route_package == "q51-pair":
            return  # route_scope binds the owning runner.
        if route_package == "gdn-register":
            return  # route_scope binds the owning runner.
        if route_package == "gdn-wave-norm":
            # Request-local on the runner; ``route_scope`` binds the arm.
            return
        if route_package == "mmq-token64":
            # Request-local on the runner; ``route_scope`` binds the arm.
            return
        if route_package in MMQ_VECTOR_ROUTE_PACKAGES:
            # Request-local on the runner; ``route_scope`` admits the parent
            # prerequisite and binds the arm.
            return
        if route_package in {"qsa-head-pair", "qsa-head-quad"}:
            # Request-local on the runner; ``route_scope`` binds the arm.
            return
        if route_package == "q4-pair":
            return  # route_scope binds the owning runner.
        if route_package == "q4-iu8-exact":
            return  # route_scope binds the owning runner.
        if route_package == "q51-iu8-exact":
            return  # route_scope binds the owning runner.
        if route_package == "q5k-iu8-exact":
            return  # route_scope binds the owning runner.
        if route_package == "qsa-ordered-v2":
            # Request-local on the runner; ``route_scope`` records the ordered
            # v1 prerequisite and binds the leaf.
            return
        if route_package in {"gr-iu8", "gr-iu8-down"}:
            return  # route_scope binds only the requested projection axis.
        if route_package == "q8-wmma-down":
            return  # route_scope binds the owning runner.
        if route_package == "q8-wave-scale":
            return  # route_scope binds the owning runner.
        if route_package == "gr-wave-scale":
            return  # route_scope binds the owning runner.
        if route_package == "q8-mmq-prepack":
            return  # route_scope binds the owner and admits the MMQ parent.
        if route_package in {"q8-down-row4", "q51-fold128", "q8-down-bundle",
                             "q51-fold-pair"}:
            # Request-local on the runner; ``route_scope`` binds the rung
            # around the measured prefill and restores the plan's value.
            return
        if route_package == "q8-mapped-down":
            # Request-local on the runner; ``route_scope`` binds the arm.
            return
        if route_package == "q8-down-register":
            # Request-local on the runner; ``route_scope`` binds the arm.
            return
        if route_package == "q51-register-cache":
            # Request-local on the runner; ``route_scope`` binds the arm, closes
            # the preemptors and holds the downstream row-publish sibling off.
            return
        if route_package == "q51-row-publish":
            # Request-local on the runner; ``route_scope`` binds the arm.
            return
        assert flag, f"{route_package} has no process key to bind"
        environment[flag] = "1" if mode == "after" else "0"
        return
    if route_package == "pf13":
        # Both leaves are request-local on the runner, so no process key carries
        # either one; ``route_scope`` binds the package around the measured
        # prefill and restores the plan's values.
        return
    raise ValueError(
        f"{route_package!r} has no environment route; the pf13 package and the "
        "runner-owned arms are bound by route_scope")


def validate_row4_engagement(mode: str, calls: int) -> None:
    if (mode == "before" and calls != 0) or (mode == "after" and calls <= 0):
        raise ValueError(f"invalid row4 engagement: {mode} calls={calls}")


#: Packages whose counted leaf is not the single ``row4_key`` wrapper, so the
#: generic before==0/after>0 check cannot speak for them: the runner-local arms
#: and the arms that assert exact per-chunk counts in their own branches. The
#: fold and row4/bundle arms are not exempt - each counts exactly one leaf of
#: its own ladder inside a scope that isolates that leaf.
ROW4_ENGAGEMENT_EXEMPT = frozenset({
    "dense-wide-padded", "gdn-narrow", "mmq-token64",
    "gdn-wave-norm", "q8-down-register", "q8-mapped-down",
    "q8-mmq-raw-vector", "q8-mmq-vec4",
    "q51-register-cache", "q51-row-publish",
    "qsa-ordered-v2", "gr-dpp-reduction", "gr-iu8-down", "gr-iu8",
})


def validate_qsa_h256_engagement(mode: str, calls: int, prompt_tokens: int) -> None:
    if prompt_tokens not in {512, 1024, 4096} or mode not in {"before", "after"}:
        raise ValueError("QSA engagement check requires a canonical shape and arm")
    expected = mode == "after" and prompt_tokens == 4096
    if (calls > 0) != expected:
        raise ValueError(f"invalid QSA engagement: {mode} p{prompt_tokens} calls={calls}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefill-chunk-size", type=int, default=512)
    parser.add_argument("--warmups-per-mode", type=int, default=1)
    parser.add_argument("--repetitions-per-mode", type=int, default=3)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--allow-cross-mode-drift", action="store_true", default=True,
                            help="Report output differences between arms (default)")
    comparison.add_argument("--require-exact-output", dest="allow_cross_mode_drift",
                            action="store_false", help="Enforce an exact rewrite contract")
    parser.add_argument("--screen-only", action="store_true",
                        help="Permit one pair/case; diagnostic only, no promotion evidence")
    parser.add_argument("--staged-screen",action="store_true",
                        help="One full-suite pair, then stop for multiple clear losses or finish remaining pairs in-residency")
    parser.add_argument("--compiler-version-file", type=Path)
    parser.add_argument("--require-cached-build", action="store_true")
    parser.add_argument("--route-package", choices=("pf13", "q5k-row4", "qsa-h256-wave", "qsa-h256-page256", "q4-bundle", "q51-pair", "gdn-register", "q4-pair", "q8-wave-scale", "gr-wave-scale", "q8-mmq-prepack", "q8-down-row4", "q51-fold128", "q8-down-bundle", "q51-fold-pair", "q8-mmq-vec4", "q51-register-cache", "q8-mmq-raw-vector", "q8-mapped-down", "chunk1024", "q8-down-register", "q51-row-publish", "gdn-wave-norm", "mmq-token64", "qsa-head-pair", "qsa-head-quad", "q4-iu8-exact", "q51-iu8-exact", "q5k-iu8-exact", "qsa-ordered-v2", "gr-iu8", "gr-iu8-down", "q8-wmma-down", "q8-mmq-planes2", "gr-dpp-reduction", "router-dpp", "gdn-narrow", "dense-wide-padded"), default="pf13")
    parser.add_argument("--case-id", action="append", help="Diagnostic subset; omitted for full gate")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.warmups_per_mode < 1:
        raise SystemExit("--warmups-per-mode must be at least 1")
    if args.screen_only and args.repetitions_per_mode != 1:
        raise SystemExit("screen-only requires --repetitions-per-mode 1")
    if not args.screen_only and args.repetitions_per_mode != 3:
        raise SystemExit("publication protocol requires --repetitions-per-mode 3")
    if args.staged_screen and (args.screen_only or args.repetitions_per_mode!=3 or args.case_id):
        raise SystemExit("staged-screen requires full suite,three repeats,no screen-only")
    if args.route_package == "chunk1024" and args.prefill_chunk_size != 1024:
        raise SystemExit("chunk1024 requires --prefill-chunk-size1024 for shared allocation")
    if args.compiler_version_file is not None:
        os.environ["HIPENGINE_COMPILER_VERSION_FILE"] = str(
            args.compiler_version_file.resolve()
        )
    if args.require_cached_build:
        os.environ["HIPENGINE_REQUIRE_CACHED_BUILD"] = "1"
    os.environ.setdefault("HIPENGINE_HIP_ARCH", "gfx1151")

    from hipengine.core.memory import memory_stats
    from hipengine.execution_profiles import ExecutionProfile, resolve_runtime_profile
    from hipengine.generation.qwen4_exp_gguf import Qwen4ExpGGUFTextGenerator
    from hipengine.generation.qwen4_exp_profiles import (
        QWEN4_EXP_BACKEND,
        QWEN4_EXP_MODEL,
        QWEN4_EXP_QUANTS,
        register_qwen4_exp_gfx1151_profiles,
    )
    from hipengine.kernels.hip_gfx1151 import register_gfx1151_kernels
    from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill import (
        register_gguf_q5_k_q8_1_selected_prefill_kernels,
    )
    from hipengine.loading.gguf import discover_gguf_files, load_gguf_index
    from hipengine.models import resolve_model

    fixture, fixture_sha256 = load_fixture(args.fixture)
    cases = fixture["cases"]
    if args.case_id:
        cases = [case for case in cases if case["id"] in args.case_id]
        if {case["id"] for case in cases} != set(args.case_id):
            raise SystemExit("unknown --case-id")
    transitions = int(fixture["decode_transitions"])
    model_root = args.model_root.resolve()
    max_sequence_length = max(int(row["prompt_tokens"]) for row in cases) + transitions + 8

    register_gguf_q5_k_q8_1_selected_prefill_kernels(replace=True)
    register_gfx1151_kernels(replace=True)
    register_qwen4_exp_gfx1151_profiles()
    index = load_gguf_index(discover_gguf_files(model_root)[0])
    plugin = resolve_model(index.architecture or "")
    resolved = resolve_runtime_profile(
        model=QWEN4_EXP_MODEL,
        backend=QWEN4_EXP_BACKEND,
        quant=QWEN4_EXP_QUANTS[1],
        profile=ExecutionProfile.PRODUCTION,
    )

    def factory() -> Qwen4ExpGGUFTextGenerator:
        return Qwen4ExpGGUFTextGenerator(
            model_path=model_root,
            weight_index=index,
            model_plugin=plugin,
            backend="hip_gfx1151",
            max_sequence_length=max_sequence_length,
            prefill_chunk_size=args.prefill_chunk_size,
        )

    source = _git_metadata(ROOT)
    if not source or not source.get("tracked_clean"):
        raise SystemExit("campaign publication A/B requires a tracked-clean worktree")
    command = [sys.executable, str(Path(__file__).resolve()), *(argv or sys.argv[1:])]
    artifact: dict[str, Any] = {
        "schema": 1,
        "kind": "qwen4exp_halo_box_campaign_same_residency_ab",
        "status": "running",
        "performance_claim": False,
        "host": _host_metadata(),
        "source": source,
        "commands": {"argv": command, "shell": shlex.join(command)},
        "model_root": str(model_root),
        "model_identity": fixture.get("model"),
        "fixture": str(args.fixture.resolve()),
        "fixture_sha256": fixture_sha256,
        "profile": {
            "requested": "production",
            "manifest_sha256": resolved.manifest_sha256,
            "strict_manifest_sha256": resolved.strict_manifest_sha256,
            "fell_back_to_strict": resolved.fell_back_to_strict,
        },
        "arms": {
            "before": {
                "reference_commit": BEFORE_COMMIT,
                "q5_1_down": "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_bf16_bf16_out",
                "q8_0_down": "selected_gemv_bf16_bf16_out",
            },
            "after": {
                "q5_1_down": "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_m1_bf16_bf16_out",
                "q8_0_down": "selected_grouped_gemv_bf16_bf16_out",
            },
        },
        "protocol": {
            "one_model_residency": True,
            "one_python_process": True,
            "case_ids": [str(row["id"]) for row in cases],
            "case_order": "fixture order",
            "case_counterbalance_indices": {
                str(row["id"]): fixture_case_index(fixture["cases"], row) for row in cases
            },
            "arm_order_even_case": list(measurement_sequence(0,args.repetitions_per_mode)),
            "arm_order_odd_case": list(measurement_sequence(1,args.repetitions_per_mode)),
            "qualification": "screen-one-pair" if args.screen_only else "canonical-three-pair",
            "promotion_eligible_protocol": not args.screen_only,
            "correctness_scope": (
                "Repeat determinism; cross-arm output diagnostic only. "
                "Production arithmetic requires separate operator and model quality checks."
                if args.allow_cross_mode_drift else "Repeat and cross-arm output identity required."
            ),
            "warmups_per_mode_per_case": int(args.warmups_per_mode),
            "measured_repetitions_per_mode_per_case": int(args.repetitions_per_mode),
            "decode_transitions": transitions,
            "visible_output_tokens": transitions + 1,
            "prefill_chunk_size": int(args.prefill_chunk_size),
            "timing_boundary": (
                "synchronized runner.prefill including first greedy output, then "
                "exactly 128 runner.step transitions and a final device synchronize"
            ),
        },
        "warmups": [],
        "samples": [],
    }
    _write_json(args.output, artifact)

    generator = resolved.construct_generator(factory)
    if args.route_package == "q8-wmma-down":
        # Registered after construction: profile construction re-registers
        # the base families and would otherwise clobber the counting hook.
        from hipengine.kernels.registry import KernelKey, register, resolve
        row4_key = KernelKey("hip_gfx1151", "linear", "gguf_q8_0",
                             "selected_grouped_wmma_prefill_bf16_bf16_out")
        q8_wmma_original = resolve(
            backend=row4_key.backend, layer=row4_key.layer,
            quant=row4_key.quant, variant=row4_key.variant)

        def counted_q8_wmma_down(*call_args, **call_kwargs):
            row4_calls[0] += 1
            return q8_wmma_original(*call_args, **call_kwargs)

        register(row4_key, counted_q8_wmma_down, replace=True)
        artifact["arms"] = {
            "before": {"q8_down":
                "selected_grouped_gemv row4 chain (exact grouped)"},
            "after": {"q8_down":
                "selected_grouped_wmma_prefill (T1 f16-WMMA dequant)"},
        }
    observed_chunks = []
    original_chunk = None
    if args.route_package == "chunk1024":
        original_chunk = generator.runner._prefill_chunk
        def counted_chunk(token_ids, **kwargs):
            observed_chunks.append(len(token_ids))
            return original_chunk(token_ids,**kwargs)
        generator.runner._prefill_chunk = counted_chunk
        artifact["arms"] = {"before":{"prefill_chunk_size":512},
                            "after":{"prefill_chunk_size":1024}}
        artifact["protocol"]["allocated_chunk_size"] = args.prefill_chunk_size
        artifact["protocol"]["prefill_chunk_size"] = "arm_specific_512_or_1024"
        artifact["protocol"]["memory_scope"] = (
            "Both arms share1024-capacity PLE/prefill/MMQ scratch, allocated before timing. "
            "Does not measure512-sized allocation vs1024-sized allocation.")
    row4_calls = [0]
    gr_wave_calls = [0]
    gr_wave_original = None
    gr_k320_original = None
    register_mapped_calls = [0]
    mapped_owner_calls = {"bundle": 0, "register": 0}
    original_row4 = None
    original_register = None
    register_key = None
    narrow_original = None
    narrow_key = None
    narrow_enabled = [False]
    #: Per-leaf launch counters for the PF-1/PF-3 package. Each key is counted
    #: on its own: with every replacement sibling bound off, the two variants
    #: are only resolved by their own selector, so a launch of either key is
    #: that leaf's launch and nothing else.
    pf13_calls = {name: 0 for name in PF13_LEAF_KEYS}
    pf13_originals = {}
    if args.route_package == "pf13":
        from hipengine.kernels.registry import KernelKey, register, resolve

        for name, (layer, quant, variant) in PF13_LEAF_KEYS.items():
            key = KernelKey("hip_gfx1151", layer, quant, variant)
            original = resolve(backend=key.backend, layer=key.layer,
                               quant=key.quant, variant=key.variant)
            pf13_originals[name] = (key, original)

            def counted(*call_args, _name=name, _original=original,
                        **call_kwargs):
                pf13_calls[_name] += 1
                return _original(*call_args, **call_kwargs)

            register(key, counted, replace=True)
    if args.route_package == "gdn-narrow":
        from hipengine.kernels.registry import KernelKey, register, resolve
        from scripts.qwen4exp_gdn_narrow_gate_support import expected_calls as gdn_narrow_expected_calls, validate_call
        row4_key = KernelKey("hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state",
                             "qwen4exp_sigmoid_wave_norm_prefill")
        narrow_key = KernelKey(row4_key.backend, row4_key.layer, row4_key.quant,
                               "qwen4exp_sigmoid_wave_norm_narrow_prefill")
        original_row4 = resolve(backend=row4_key.backend, layer=row4_key.layer,
                                quant=row4_key.quant, variant=row4_key.variant)
        narrow_original = resolve(backend=narrow_key.backend, layer=narrow_key.layer,
                                  quant=narrow_key.quant, variant=narrow_key.variant)

        def counted_wide(*call_args, **call_kwargs):
            validate_call(call_args, max_rows=args.prefill_chunk_size)
            return original_row4(*call_args, **call_kwargs)

        def counted_narrow(*call_args, **call_kwargs):
            validate_call(call_args, max_rows=args.prefill_chunk_size)
            row4_calls[0] += 1
            return narrow_original(*call_args, **call_kwargs)

        # The arm selects one leaf through the runner's published variant, so
        # engagement is observed on the leaf that actually ran rather than
        # substituted into the parent's registry slot.
        register(row4_key, counted_wide, replace=True)
        register(narrow_key, counted_narrow, replace=True)
        artifact["arms"] = {
            "before": {"gdn": row4_key.variant},
            "after": {"gdn": narrow_key.variant},
        }
        artifact["diagnostic_registry_substitution"] = False
        artifact["diagnostic_runner_variant"] = True
        artifact["profile"]["scope"] = (
            "named profile; diagnostic arms override its GDN selection on the runner")
    if args.route_package == "dense-wide-padded":
        from hipengine.kernels.registry import KernelKey, register, resolve
        from scripts.qwen4exp_dense_wide_padded_gate_support import (
            PARENT, CANDIDATE, call_in_scope, expected_calls as tail_expected_calls,
        )
        row4_key = KernelKey("hip_gfx1151", "linear", "gguf_q8_0", PARENT)
        original_row4 = resolve(backend=row4_key.backend, layer=row4_key.layer,
                                quant=row4_key.quant, variant=PARENT)
        tail_candidate = resolve(backend=row4_key.backend, layer=row4_key.layer,
                                 quant=row4_key.quant, variant=CANDIDATE)
        def counted_tail(*call_args, **call_kwargs):
            if narrow_enabled[0] and call_in_scope(call_args):
                row4_calls[0] += 1
                return tail_candidate(*call_args, **call_kwargs)
            return original_row4(*call_args, **call_kwargs)
        register(row4_key, counted_tail, replace=True)
        artifact["arms"] = {"before": {"dense_tail": PARENT},
                            "after": {"dense_tail": CANDIDATE}}
        artifact["diagnostic_registry_substitution"] = True
        artifact["profile"]["scope"] = "named profile; diagnostic arms override only scoped HC tail leaf"
    if args.route_package == "router-dpp":
        from hipengine.kernels.registry import KernelKey, register, resolve
        router_key = KernelKey("hip_gfx1151", "router_logits", "f32",
                               "f32_hidden_token_tile4_dpp_exact")
        router_original = resolve(backend=router_key.backend, layer=router_key.layer,
                                  quant=router_key.quant, variant=router_key.variant)
        def counted_router(*call_args, **call_kwargs):
            row4_calls[0] += 1
            return router_original(*call_args, **call_kwargs)
        register(router_key, counted_router, replace=True)
        artifact["arms"] = {
            "before": {"router_logits": "f32_hidden_token_tile4_dense_exact"},
            "after": {"router_logits": router_key.variant},
        }
    if args.route_package == "gr-dpp-reduction":
        from hipengine.kernels.registry import KernelKey, register, resolve
        row4_key = KernelKey("hip_gfx1151", "linear+gr_gated_mean", "gguf_q8_0",
                             "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact")
        original_row4 = resolve(backend=row4_key.backend, layer=row4_key.layer,
                                quant=row4_key.quant, variant=row4_key.variant)

        def counted_gr_dpp(*call_args, **call_kwargs):
            row4_calls[0] += 1
            return original_row4(*call_args, **call_kwargs)

        register(row4_key, counted_gr_dpp, replace=True)
        # The control arm's leaf is the wave-scale parent, so it is counted on
        # the kernel that actually ran. Counting only the sibling leaves the
        # control arm's zero expectation satisfied by any route, including the
        # fused exact parent below the wave-scale owner this package compares
        # against.
        gr_wave_key = KernelKey(
            "hip_gfx1151", "linear+gr_gated_mean", "gguf_q8_0",
            "coltile2_branch4_rowbatch4_wave_scale_f32_exact")
        gr_wave_original = resolve(
            backend=gr_wave_key.backend, layer=gr_wave_key.layer,
            quant=gr_wave_key.quant, variant=gr_wave_key.variant)

        def counted_gr_wave(*call_args, **call_kwargs):
            gr_wave_calls[0] += 1
            return gr_wave_original(*call_args, **call_kwargs)

        register(gr_wave_key, counted_gr_wave, replace=True)
        gr_k320_key = KernelKey(
            row4_key.backend, row4_key.layer, row4_key.quant,
            "coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32_exact")
        gr_k320_original = resolve(
            backend=gr_k320_key.backend, layer=gr_k320_key.layer,
            quant=gr_k320_key.quant, variant=gr_k320_key.variant)

        def counted_gr_k320(*call_args, **call_kwargs):
            row4_calls[0] += 1
            return gr_k320_original(*call_args, **call_kwargs)

        register(gr_k320_key, counted_gr_k320, replace=True)
        artifact["arms"] = {
            "before": {"gr_up": gr_wave_key.variant},
            "after": {"gr_up": [row4_key.variant, gr_k320_key.variant]},
        }
    gr_iu8_module = None
    if args.route_package in {"gr-iu8", "gr-iu8-down"}:
        import hipengine.runtime.qwen4_exp_runner as _gr_runner_module
        gr_iu8_module = _gr_runner_module
        # The up (320->10240) and down (10240->320) legs share one kernel
        # entry; the production profile may already bind the other leg, so
        # each package counts only its own geometry.
        down_leg = args.route_package == "gr-iu8-down"

        def counted_gr_iu8(*call_args, **call_kwargs):
            in_features = call_args[4]
            out_features = call_args[5]
            if (in_features > out_features) == down_leg:
                row4_calls[0] += 1
            return original_row4(*call_args, **call_kwargs)

        original_row4 = _gr_runner_module.gguf_q8_0_iu8_wmma_prefill_f32_f32
        _gr_runner_module.gguf_q8_0_iu8_wmma_prefill_f32_f32 = counted_gr_iu8
        if down_leg:
            artifact["arms"] = {
                "before": {"gr_down":
                    "gguf_k_prefill_out_coltile_rowbatch f32 (exact coltile)"},
                "after": {"gr_down":
                    "q8_0_iu8_wmma_prefill_f32_f32 (T1 3-plane)"},
            }
        else:
            artifact["arms"] = {
                "before": {"gr_up":
                    "q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32 (fused exact)"},
                "after": {"gr_up":
                    "q8_0_iu8_wmma_prefill_f32_f32 + sigmoid + gated_mean (T1 3-plane)"},
            }
    if args.route_package in {"q5k-row4", "qsa-h256-wave", "qsa-h256-page256", "q4-bundle", "q51-pair", "gdn-register", "q4-pair", "q8-wave-scale", "gr-wave-scale", "q8-mmq-prepack", "q8-down-row4", "q51-fold128", "q8-down-bundle", "q51-fold-pair", "q8-mmq-vec4", "q51-register-cache", "q8-mmq-raw-vector", "q8-mapped-down", "q8-down-register", "q51-row-publish", "gdn-wave-norm", "mmq-token64", "qsa-head-pair", "qsa-head-quad", "q4-iu8-exact", "q51-iu8-exact", "q5k-iu8-exact", "qsa-ordered-v2"}:
        from hipengine.kernels.registry import KernelKey, register, resolve
        row4_key = (KernelKey(
            "hip_gfx1151", "linear", "gguf_q5_k",
            "selected_grouped_row4_gemv_bf16_bf16_out")
            if args.route_package == "q5k-row4" else KernelKey(
                "hip_gfx1151", "qsa_sparse_attention", "bf16_kv",
                "strict_h256_page256_wave_rows_spans" if args.route_package == "qsa-h256-page256"
                else "strict_h256_wave_rows_spans"))
        if args.route_package == "q4-bundle":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q4_k",
                "selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out")
        if args.route_package == "q51-pair":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q5_1",
                "selected_grouped_prefill_pair2_bf16_bf16_out")
        if args.route_package == "gdn-register":
            row4_key = KernelKey(
                "hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state",
                "qwen4exp_sigmoid_register_prefill")
        if args.route_package == "q4-pair":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q4_k",
                "selected_dual_grouped_pair2_bf16_bf16_out")
        if args.route_package == "q4-iu8-exact":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q4_k",
                "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out")
        if args.route_package == "q51-iu8-exact":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q5_1",
                "selected_wmma_iu8_risk_prefill_bf16_bf16_out")
        if args.route_package == "q5k-iu8-exact":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q5_k",
                "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out")
        if args.route_package == "qsa-ordered-v2":
            row4_key = KernelKey(
                "hip_gfx1151", "qsa_sparse_attention", "bf16_kv",
                "strict_ordered_three_pass_v2_spans")
        if args.route_package == "q8-wave-scale":
            row4_key = KernelKey(
                "hip_gfx1151", "linear", "gguf_q8_0",
                "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out")
        if args.route_package == "gr-wave-scale":
            row4_key = KernelKey(
                "hip_gfx1151", "linear+gr_gated_mean", "gguf_q8_0",
                "coltile2_branch4_rowbatch4_wave_scale_f32_exact")
        if args.route_package == "q8-mmq-prepack":
            row4_key = KernelKey(
                "hip_gfx1151", "linear", "gguf_q8_0",
                "mmq128_prepacked_q8_1_d4x3_guarded_f32_f32_out")
        if args.route_package == "q8-mmq-vec4":
            row4_key = KernelKey(
                "hip_gfx1151", "linear", "gguf_q8_0",
                "mmq128_prepacked_vec4_q8_1_d4x3_guarded_f32_f32_out")
        if args.route_package == "q8-mmq-raw-vector":
            row4_key = KernelKey("hip_gfx1151","linear","gguf_q8_0",
                                "mmq128_raw_vec4_q8_1_d4x3_guarded_f32_f32_out")
        if args.route_package == "q8-down-row4":
            row4_key = KernelKey(
                "hip_gfx1151", "linear", "gguf_q8_0",
                "selected_grouped_row4_gemv_bf16_bf16_out")
        if args.route_package == "q51-fold128":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q5_1",
                "selected_grouped_prefill_pair2_fold128_bf16_bf16_out")
        if args.route_package in {"q8-down-bundle","q8-mapped-down"}:
            row4_key = KernelKey(
                "hip_gfx1151", "linear", "gguf_q8_0",
                "selected_grouped_row4_bundle_gemv_bf16_bf16_out")
        if args.route_package == "q51-fold-pair":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q5_1",
                "selected_grouped_prefill_pair2_fold128_pair_bf16_bf16_out")
        if args.route_package == "q51-register-cache":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q5_1",
                "selected_grouped_prefill_pair2_register_cache_bf16_bf16_out")
        if args.route_package == "q51-row-publish":
            row4_key = KernelKey(
                "hip_gfx1151", "moe_linear", "gguf_q5_1",
                "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out")
        if args.route_package=="q8-down-register":
            row4_key=KernelKey("hip_gfx1151","linear","gguf_q8_0",
                              "selected_grouped_row4_register_gemv_bf16_bf16_out")
        if args.route_package == "gdn-wave-norm":
            row4_key = KernelKey("hip_gfx1151","gdn_recurrence_norm_gate",
                                "f32_state","qwen4exp_sigmoid_wave_norm_prefill")
        if args.route_package == "mmq-token64":
            row4_key=KernelKey("hip_gfx1151","linear","gguf_q8_0",
                              "mmq128_token64_q8_1_d4x3_guarded_f32_f32_out")
        if args.route_package=="qsa-head-pair":
            row4_key=KernelKey("hip_gfx1151","qsa_sparse_attention","bf16_kv",
                              "strict_h256_head_pair_rows_spans")
        if args.route_package=="qsa-head-quad":
            row4_key=KernelKey("hip_gfx1151","qsa_sparse_attention","bf16_kv",
                              "strict_h256_head_quad_rows_spans")
        original_row4 = resolve(
            backend=row4_key.backend, layer=row4_key.layer,
            quant=row4_key.quant, variant=row4_key.variant)

        def counted_row4(*call_args, **call_kwargs):
            if args.route_package=="q8-down-register" and call_args[2]:
                register_mapped_calls[0]+=1
            if q8_bundle_call_in_scope(args.route_package,call_args):
                row4_calls[0] += 1
            return original_row4(*call_args, **call_kwargs)

        if args.route_package == "q8-mapped-down":
            # The mapped path admits the bundle key and the published register
            # decision may then move the call to the register sibling, so the
            # arm instruments both owners and counts only the mapped path's
            # map-pointer calls. The split is recorded per sample so a reader
            # sees which owner actually served the arm.
            register_key = KernelKey(
                row4_key.backend, row4_key.layer, row4_key.quant,
                "selected_grouped_row4_register_gemv_bf16_bf16_out")
            original_register = resolve(
                backend=register_key.backend, layer=register_key.layer,
                quant=register_key.quant, variant=register_key.variant)

            def counted_bundle(*call_args, **call_kwargs):
                if q8_bundle_call_in_scope("q8-mapped-down", call_args):
                    row4_calls[0] += 1
                    mapped_owner_calls["bundle"] += 1
                return original_row4(*call_args, **call_kwargs)

            def counted_register(*call_args, **call_kwargs):
                if q8_bundle_call_in_scope("q8-mapped-down", call_args):
                    row4_calls[0] += 1
                    mapped_owner_calls["register"] += 1
                return original_register(*call_args, **call_kwargs)

            register(row4_key, counted_bundle, replace=True)
            register(register_key, counted_register, replace=True)
        else:
            register(row4_key, counted_row4, replace=True)
        artifact["arms"] = {
            "before": {"q5_k_gate_up": "selected_gemv_bf16_bf16_out"},
            "after": {"q5_k_gate_up": row4_key.variant},
        }
        if args.route_package.startswith("qsa-h256-"):
            artifact["arms"] = {
                "before": {"sparse_prefill": "strict_rows_spans"},
                "after": {"sparse_prefill": row4_key.variant},
            }
        elif args.route_package == "q4-bundle":
            artifact["arms"] = {
                "before": {"q4_gate_up": "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out"},
                "after": {"q4_gate_up": row4_key.variant},
            }
        elif args.route_package == "q51-pair":
            artifact["arms"] = {
                "before": {"q51_down": "selected_grouped_prefill_compact_rowbatch8_out8_expertgrid64_m1_bf16_bf16_out"},
                "after": {"q51_down": row4_key.variant},
            }
        elif args.route_package == "gdn-register":
            artifact["arms"] = {
                "before": {"serial_gdn": "qwen4exp_sigmoid_strict_prefill"},
                "after": {"serial_gdn": row4_key.variant},
            }
        elif args.route_package == "q4-pair":
            artifact["arms"] = {
                "before": {"q4_gate_up": "selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out"},
                "after": {"q4_gate_up": row4_key.variant},
            }
        elif args.route_package == "q8-wave-scale":
            artifact["arms"] = {
                "before": {"exact_q8_prefill": "coltile8_rowbatch4_f32_f32_out"},
                "after": {"exact_q8_prefill": row4_key.variant},
            }
        elif args.route_package == "gr-wave-scale":
            artifact["arms"] = {
                "before": {"gr_up": "coltile2_branch4_rowbatch4_f32_exact"},
                "after": {"gr_up": row4_key.variant},
            }
        elif args.route_package == "q8-mmq-prepack":
            artifact["arms"] = {
                "before": {"qkv_ssm_mmq": "mmq128_prefill_q8_1_d4x3_guarded_f32_f32_out"},
                "after": {"qkv_ssm_mmq": row4_key.variant},
            }
        elif args.route_package == "q8-mmq-vec4":
            artifact["arms"] = {
                "before": {"qkv_ssm_mmq": "mmq128_prepacked_q8_1_d4x3_guarded_f32_f32_out"},
                "after": {"qkv_ssm_mmq": row4_key.variant},
            }
        elif args.route_package == "q8-mmq-raw-vector":
            artifact["arms"] = {
                "before": {"raw_mmq":"mmq128_prefill_q8_1_d4x3_guarded_f32_f32_out"},
                "after": {"raw_mmq":row4_key.variant},
            }
        elif args.route_package == "q8-down-row4":
            artifact["arms"] = {
                "before": {"grouped_q8_down": "selected_grouped_gemv_bf16_bf16_out"},
                "after": {"grouped_q8_down": row4_key.variant},
            }
        elif args.route_package == "q51-fold128":
            artifact["arms"] = {
                "before": {"q51_down": "selected_grouped_prefill_pair2_bf16_bf16_out"},
                "after": {"q51_down": row4_key.variant},
            }
        elif args.route_package == "q8-down-bundle":
            artifact["arms"] = {
                "before": {"q8_down": "selected_grouped_row4_gemv_bf16_bf16_out"},
                "after": {"q8_down": row4_key.variant},
            }
        elif args.route_package == "q8-mapped-down":
            artifact["arms"] = {
                "before": {"token_major_q8_down":"selected_gemv_bf16_bf16_out"},
                "after": {"token_major_q8_down":row4_key.variant},
            }
        elif args.route_package == "q51-fold-pair":
            artifact["arms"] = {
                "before": {"q51_down": "selected_grouped_prefill_pair2_fold128_bf16_bf16_out"},
                "after": {"q51_down": row4_key.variant},
            }
        elif args.route_package == "q51-register-cache":
            artifact["arms"] = {
                "before": {"q51_down": "selected_grouped_prefill_pair2_fold128_pair_bf16_bf16_out"},
                "after": {"q51_down": row4_key.variant},
            }
    if args.route_package == "gdn-register":
        artifact["selection_control"] = {
            "runner_field": "gdn_register_prefill", "before": False, "after": True,
            "published_value": generator.runner.gdn_register_prefill,
            "scope": "per measured run; restored on exit",
            "isolation": "tiled and peer prefill off; wave-norm variant unset",
        }
    if args.route_package == "gr-wave-scale":
        artifact["selection_control"] = gr_wave_control_record(generator.runner)
    if args.route_package == "gr-dpp-reduction":
        artifact["selection_control"] = gr_dpp_control_record(generator.runner)
    if args.route_package == "q8-dpp-reduction":
        artifact["selection_control"] = q8_dpp_control_record(generator.runner)
    if args.route_package == "q8-wave-scale":
        artifact["selection_control"] = q8_wave_control_record(generator.runner)
    if args.route_package == "q4-pair":
        artifact["selection_control"] = q4_pair_control_record(generator.runner)
    if args.route_package == "q51-pair":
        artifact["selection_control"] = {
            "runner_field": Q51_PAIR_FIELD, "before": False, "after": True,
            "published_value": getattr(generator.runner, Q51_PAIR_FIELD, None),
            "scope": "per measured run; restored on exit",
        }
    artifact["route_package"] = args.route_package
    if args.route_package == "q4-bundle":
        artifact["selection_control"] = {
            "runner_field": Q4_BUNDLE_FIELD, "before": False, "after": True,
            "published_value": getattr(generator.runner, Q4_BUNDLE_FIELD, None),
            "scope": "per measured run; restored on exit",
        }
    if args.route_package in {"qsa-h256-wave", "qsa-h256-page256"}:
        artifact["selection_control"] = {
            "runner_field": QSA_H256_FIELD,
            "before": "parent",
            "after": "wave" if args.route_package == "qsa-h256-wave" else "page256",
            "published_value": getattr(generator.runner, QSA_H256_FIELD, None),
            "scope": "per measured run; restored on exit",
        }
    if args.route_package == "q5k-row4":
        artifact["selection_control"] = {
            "runner_field": Q5K_ROW4_FIELD, "before": False, "after": True,
            "published_value": getattr(generator.runner, Q5K_ROW4_FIELD, None),
            "scope": "per measured run; restored on exit",
        }
    if args.route_package=="q8-down-register":
        artifact["arms"] = {
            "before":{"q8_down":"selected_grouped_row4_bundle_gemv_bf16_bf16_out"},
            "after":{"q8_down":"selected_grouped_row4_register_gemv_bf16_bf16_out"}}
        artifact["selection_control"] = {
            "runner_field": "q8_down_register",
            "before": False,
            "after": True,
            "scope": "per measured run; restored on exit",
            **q8_down_control_record(runner=generator.runner),
            "reason": (
                "the routed F16 WMMA down owns the grouped chain and the Q8_0 "
                "WMMA down sits in front of the sorted chain, so neither "
                "counted path reaches the register leaf in production; both "
                "arms close those owners and the chain gates (FORKB grouped "
                "down, row4/bundle) are recorded because they must stay on"),
            "mapped_owner_runner_field": bool(
                getattr(generator.runner, "q8_mapped_down", False)),
            "published_value": bool(
                getattr(generator.runner, "q8_down_register", False)),
        }
    if args.route_package=="q8-mapped-down":
        artifact["selection_control"] = {
            "runner_field": "q8_mapped_down",
            "before": False,
            "after": True,
            "scope": "per measured run; restored on exit",
            **q8_mapped_down_control_record(runner=generator.runner),
            "counted_owners": ["bundle", "register"],
            "counted_owner_rule": (
                "the mapped path admits the bundle key and the published "
                "register decision may rewrite it; the arm counts the owner "
                "that actually launched, filtered to the map pointer"),
            "published_value": bool(
                getattr(generator.runner, "q8_mapped_down", False)),
            "reason": (
                "the token-major mapped path admits the bundle leaf only from "
                "the grouped row4 gate/up map this invocation builds; the "
                "routed F16 WMMA down, the Q8_0 WMMA down and the grouped "
                "Q5_K IU8 gate/up owner all preempt that map producer, so "
                "both arms close them and the chain gates and map gate are "
                "recorded because they must stay on"),
        }
    artifact["diagnostic_subset"] = bool(args.case_id)
    artifact["screen_only"] = args.screen_only
    if args.route_package in MMQ_VECTOR_ROUTE_PACKAGES:
        artifact["selection_control"] = mmq_vector_control_record(
            args.route_package, generator.runner)
    if args.route_package == "mmq-token64":
        artifact["selection_control"] = mmq_token64_control_record(
            generator.runner)
    if args.route_package=="qsa-head-quad":
        artifact["arms"]={
            "before":{"sparse_attention":"strict_h256_page256_wave_rows_spans"},
            "after":{"sparse_attention":"strict_h256_head_quad_rows_spans"}}
    if args.route_package=="qsa-head-pair":
        artifact["arms"]={
            "before":{"sparse_attention":"strict_h256_page256_wave_rows_spans"},
            "after":{"sparse_attention":"strict_h256_head_pair_rows_spans"}}
    if args.route_package=="qsa-ordered-v2":
        artifact["arms"]={
            "before":{"sparse_decode":"strict_ordered_three_pass_spans"},
            "after":{"sparse_decode":"strict_ordered_three_pass_v2_spans"}}
    if args.staged_screen:
        artifact["protocol"].update(
            qualification="staged-one-then-three",
            case_order="fixture order per stage; warmup once per case in first stage",
            early_stop_wall_increase=0.05,
            early_stop_minimum_cases=2,
            early_promotion=False)
    if args.route_package=="mmq-token64":
        artifact["arms"]={
            "before":{"raw_q":"mmq128_raw_vec4_q8_1_d4x3_guarded_f32_f32_out"},
            "after":{"raw_q":"mmq128_token64_q8_1_d4x3_guarded_f32_f32_out"}}
    if args.route_package == "gdn-wave-norm":
        artifact["arms"] = {
            "before":{"gdn":"qwen4exp_sigmoid_register_prefill"},
            "after":{"gdn":"qwen4exp_sigmoid_wave_norm_prefill"}}
    if args.route_package in GDN_SERIAL_ROUTE_PACKAGES:
        artifact["serial_route_control"] = {
            "runner_field": "gdn_colwarps_prefill",
            "value": False,
            "arms": "both",
            "scope": "per measured run; restored on exit",
            "reason": (
                "production publishes the row-split tiled recurrence on every "
                "GDN layer, so the counted serial leaf only launches with the "
                "tiled branch closed"),
        }
    if args.route_package == "q51-register-cache":
        artifact["selection_control"] = q51_register_cache_control_record(
            generator.runner)
    if args.route_package == "qsa-ordered-v2":
        artifact["arms"] = {
            "before":{"qsa_decode":"strict_ordered_three_pass_spans"},
            "after":{"qsa_decode":"strict_ordered_three_pass_v2_spans"}}
        artifact["selection_control"] = qsa_ordered_decode_v2_control_record(
            generator.runner)
    if args.route_package == "q51-row-publish":
        artifact["arms"] = {
            "before": {"q51_down": "selected_grouped_prefill_pair2_register_cache_bf16_bf16_out"},
            "after": {"q51_down": "selected_grouped_prefill_pair2_row_publish_bf16_bf16_out"}}
        artifact["selection_control"] = {
            "runner_field": "q51_row_publish",
            "before": False,
            "after": True,
            "scope": "per measured run; restored on exit",
            **q51_pair2_control_record(generator.runner),
            "reason": (
                "the routed F16 WMMA down is the production owner of this "
                "scope and, behind it, the exact iu8, grouped-WMMA/grouped-MoE, "
                "MMQ owners also preempt the pair2 chain the arm "
                "counts; both arms close all of them so the counted leaf "
                "engages, and the pair2 gate is recorded because it must stay "
                "on"),
        }
    if args.route_package in {"q51-fold128", "q51-fold-pair"}:
        artifact["selection_control"] = q51_fold_control_record(
            args.route_package, generator.runner)
    if args.route_package in {"q8-down-row4", "q8-down-bundle"}:
        artifact["selection_control"] = q8_down_ladder_control_record(
            args.route_package, generator.runner)
    if args.route_package in {'gr-iu8', 'gr-iu8-down'}:
        artifact['selection_control'] = gr_iu8_control_record(args.route_package, generator.runner)
    if args.route_package == 'q4-iu8-exact':
        artifact['selection_control'] = q4_iu8_control_record(generator.runner)
    if args.route_package == 'q51-iu8-exact':
        artifact['selection_control'] = q51_iu8_control_record(generator.runner)
    if args.route_package == 'q5k-iu8-exact':
        artifact['selection_control'] = q5k_iu8_control_record(generator.runner)
    if args.route_package == "q8-wmma-down":
        artifact["selection_control"] = {
            "runner_field": "q8_selected_down_enabled", "before": False, "after": True,
            "published_value": getattr(generator.runner, "q8_selected_down_enabled", None),
            "counted_variant": Q8_WMMA_DOWN_VARIANT,
            "scope": "per measured run; restored on exit",
        }
    if args.route_package == "pf13":
        artifact["selection_control"] = pf13_control_record(
            generator.runner)

    def sample(mode, case, repetition):
        narrow_enabled[0] = mode == "after"
        _apply_mode(mode, route_package=args.route_package)
        if args.route_package == "chunk1024":
            apply_chunk_mode(generator.runner,mode,allocated_chunk_size=args.prefill_chunk_size)
            observed_chunks.clear()
        start_calls = row4_calls[0]
        start_gr_wave = gr_wave_calls[0]
        start_mapped = register_mapped_calls[0]
        start_owners = dict(mapped_owner_calls)
        start_leaves = dict(pf13_calls)
        with route_scope(args.route_package, mode, generator.runner):
            if args.route_package == 'q8-mmq-planes2':
                artifact['selection_control'] = mmq_planes_control_record(generator.runner)
            row = _hipengine_case_sample(
                generator.runner, case=case, repetition=repetition, transitions=transitions)
            if args.route_package in {'gr-iu8', 'gr-iu8-down'}:
                from hipengine.runtime.qwen4_exp_runner import resolve_gr_iu8_policy
                policy = resolve_gr_iu8_policy(generator.runner.gr_iu8_policy)
                row['gr_iu8_policy'] = {'up': policy.up, 'down': policy.down}
            if args.route_package == 'q4-iu8-exact':
                from hipengine.runtime.qwen4_exp_runner import resolve_q4_iu8_exact
                row['q4_iu8_exact_enabled'] = resolve_q4_iu8_exact(generator.runner)
            if args.route_package == 'q51-iu8-exact':
                from hipengine.runtime.qwen4_exp_runner import resolve_q51_iu8_exact
                row['q51_iu8_exact_enabled'] = resolve_q51_iu8_exact(generator.runner)
            if args.route_package == 'q5k-iu8-exact':
                from hipengine.runtime.qwen4_exp_runner import resolve_q5k_iu8_exact
                row['q5k_iu8_exact_enabled'] = resolve_q5k_iu8_exact(generator.runner)
            if args.route_package == "q8-wmma-down":
                from hipengine.runtime.qwen4_exp_runner import resolve_q8_selected_down
                row["q8_selected_down_enabled"] = resolve_q8_selected_down(generator.runner)
        if args.route_package == "chunk1024":
            validate_chunk_coverage(observed_chunks,int(case["prompt_tokens"]),
                                    generator.runner.prefill_chunk_size)
            row["executed_prefill_chunks"] = list(observed_chunks)
            row["active_chunk_size"] = generator.runner.prefill_chunk_size
        if args.route_package == "router-dpp":
            calls = row4_calls[0] - start_calls
            expected = (router_dpp_expected_calls(int(case["prompt_tokens"]),
                                                   generator.runner.prefill_chunk_size)
                        if mode == "after" else 0)
            if calls != expected:
                raise AssertionError(f"router DPP calls {calls} != {expected}")
            row["candidate_calls"] = calls
        if original_row4 is not None:
            calls = row4_calls[0] - start_calls
            if args.route_package == "dense-wide-padded":
                expected = (tail_expected_calls(int(case["prompt_tokens"]),
                                                args.prefill_chunk_size)
                            if mode == "after" else 0)
                assert calls == expected, (calls, expected)
            elif args.route_package == "gdn-narrow":
                expected = (gdn_narrow_expected_calls(int(case["prompt_tokens"]),
                                                     args.prefill_chunk_size)
                            if mode == "after" else 0)
                assert calls == expected, (calls, expected)
            elif args.route_package=="mmq-token64":
                expected=mmq_token64_expected_calls(
                    int(case["prompt_tokens"]),args.prefill_chunk_size) if mode=="after" else 0
                assert calls==expected,(calls,expected)
            if args.route_package == "gdn-wave-norm":
                expected=gdn_wave_norm_expected_calls(
                    int(case["prompt_tokens"]),args.prefill_chunk_size) if mode=="after" else 0
                assert calls==expected,(calls,expected)
            if args.route_package=="q8-down-register":
                expected=q8_down_register_expected_calls(
                    generator.runner,int(case["prompt_tokens"]),args.prefill_chunk_size) if mode=="after" else 0
                require_engaged_expectation(
                    args.route_package, case, expected, args.prefill_chunk_size,
                    arm_enabled=mode == "after")
                mapped=register_mapped_calls[0]-start_mapped
                assert calls==expected,(calls,expected)
                assert mapped==(q8_mapped_down_expected_calls(int(case["prompt_tokens"]),args.prefill_chunk_size) if mode=="after" else 0)
                row["mapped_candidate_calls"]=mapped
                row["compact_candidate_calls"]=calls-mapped
            elif args.route_package == "q8-mapped-down":
                expected_calls = q8_mapped_down_expected_calls(
                    int(case["prompt_tokens"]),args.prefill_chunk_size) if mode=="after" else 0
                if calls != expected_calls:
                    raise AssertionError(f"Mapped Q8 down calls {calls} != {expected_calls}")
                owners = {name: mapped_owner_calls[name] - start_owners[name]
                          for name in mapped_owner_calls}
                if sum(owners.values()) != calls:
                    raise AssertionError(
                        f"Mapped Q8 down owner split {owners} does not cover "
                        f"{calls} calls")
                row["mapped_owner_calls"] = owners
            elif args.route_package == "q8-mmq-raw-vector":
                expected_calls = q8_mmq_raw_vector_expected_calls(
                    int(case["prompt_tokens"]),args.prefill_chunk_size) if mode=="after" else 0
                if calls != expected_calls:
                    raise AssertionError(f"Raw MMQ vector calls {calls} != {expected_calls}")
            elif args.route_package == "q8-mmq-vec4":
                expected_calls = q8_mmq_vec4_expected_calls(
                    int(case["prompt_tokens"]), args.prefill_chunk_size) if mode == "after" else 0
                if calls != expected_calls:
                    raise AssertionError(f"Q8 MMQ vec4 calls {calls} != {expected_calls}")
            elif args.route_package in {"q8-down-row4", "q8-down-bundle"}:
                count_fn = (q8_down_row4_expected_calls
                            if args.route_package == "q8-down-row4"
                            else q8_down_bundle_expected_calls)
                expected_calls = count_fn(
                    generator.runner, int(case["prompt_tokens"]),
                    args.prefill_chunk_size) if mode == "after" else 0
                require_engaged_expectation(
                    args.route_package, case, expected_calls,
                    args.prefill_chunk_size, arm_enabled=mode == "after")
                if calls != expected_calls:
                    raise AssertionError(
                        f"{args.route_package} calls {calls} != {expected_calls}")
            elif args.route_package == "q51-fold128":
                expected_calls = q51_fold128_expected_calls(
                    generator.runner, int(case["prompt_tokens"]),
                    args.prefill_chunk_size) if mode == "after" else 0
                require_engaged_expectation(
                    args.route_package, case, expected_calls,
                    args.prefill_chunk_size, arm_enabled=mode == "after")
                if calls != expected_calls:
                    raise AssertionError(f"Q51 fold128 calls {calls} != {expected_calls}")
            elif args.route_package in {"q51-fold-pair", "q51-register-cache", "q51-row-publish"}:
                count_fn = {
                    "q51-fold-pair": q51_fold_pair_expected_calls,
                    "q51-register-cache": q51_register_cache_expected_calls,
                    "q51-row-publish": q51_row_publish_expected_calls,
                }[args.route_package]
                expected_calls = count_fn(
                    generator.runner, int(case["prompt_tokens"]),
                    args.prefill_chunk_size) if mode == "after" else 0
                require_engaged_expectation(
                    args.route_package, case, expected_calls,
                    args.prefill_chunk_size, arm_enabled=mode == "after")
                if calls != expected_calls:
                    raise AssertionError(
                        f"{args.route_package} calls {calls} != {expected_calls}")
            elif args.route_package.startswith("qsa-h256-") or args.route_package in {"qsa-head-pair","qsa-head-quad"}:
                validate_qsa_h256_engagement(mode, calls, int(case["prompt_tokens"]))
            elif args.route_package == "qsa-ordered-v2":
                expected = (transitions * 12
                            if mode == "after" and int(case["prompt_tokens"]) == 4096
                            else 0)
                if calls != expected:
                    raise AssertionError(
                        f"ordered v2 decode calls {calls} != {expected}")
            elif args.route_package == "gr-dpp-reduction":
                expected, expected_wave = gr_dpp_arm_expectations(
                    mode == "after", int(case["prompt_tokens"]),
                    args.prefill_chunk_size)
                if calls != expected:
                    raise AssertionError(f"GR DPP calls {calls} != {expected}")
                wave = gr_wave_calls[0] - start_gr_wave
                if wave != expected_wave:
                    raise AssertionError(
                        f"GR wave-scale parent calls {wave} != {expected_wave}")
                row["wave_parent_calls"] = wave
            elif args.route_package == "gr-iu8-down":
                prompt_tokens = int(case["prompt_tokens"])
                full_chunks, tail = divmod(prompt_tokens, args.prefill_chunk_size)
                routed_chunks = full_chunks + (1 if tail > 256 else 0)
                expected = 96 * routed_chunks if mode == "after" else 0
                if calls != expected:
                    raise AssertionError(
                        f"GR iu8 down calls {calls} != {expected}")
            elif args.route_package == "gr-iu8":
                # 96 GR up sites (48 layers x attention+ffn), one call per
                # prefill chunk with rows > 256.
                prompt_tokens = int(case["prompt_tokens"])
                full_chunks, tail = divmod(prompt_tokens, args.prefill_chunk_size)
                routed_chunks = full_chunks + (1 if tail > 256 else 0)
                expected = 96 * routed_chunks if mode == "after" else 0
                if calls != expected:
                    raise AssertionError(
                        f"GR iu8 calls {calls} != {expected}")
            elif args.route_package not in ROW4_ENGAGEMENT_EXEMPT:
                validate_row4_engagement(mode, calls)
            row["candidate_calls"] = calls
        if args.route_package == "pf13":
            # Both leaves are verified independently. The expectation is the
            # artifact's own quant split times the chunks that clear the grouped
            # guard, so a leaf that never launches, or launches in the parent
            # arm, fails here instead of being averaged into the timing.
            observed = {
                name: pf13_calls[name] - start_leaves[name]
                for name in PF13_LEAF_KEYS
            }
            expected = pf13_expected_calls(
                generator.runner, int(case["prompt_tokens"]),
                args.prefill_chunk_size)
            for name in PF13_LEAF_KEYS:
                want = expected[name] if mode == "after" else 0
                if mode == "after":
                    require_engaged_expectation(
                        f"pf13/{name}", case, want, args.prefill_chunk_size,
                        arm_enabled=True)
                if observed[name] != want:
                    raise AssertionError(
                        f"pf13 {name} calls {observed[name]} != {want} "
                        f"({mode} arm)")
            row["leaf_calls"] = observed
            row["candidate_calls"] = sum(observed.values())
        return row

    head_configuration = None
    try:
        # Applied inside the guarded block so the finally restores it even when
        # prefill or validation fails.
        head_configuration = head_route_configuration(args.route_package, runner=generator.runner)
        if head_configuration is not None:
            artifact["qsa_wmma"] = head_configuration
        if args.route_package == "q8-mmq-prepack":
            prepare_start = time.perf_counter()
            with route_scope(args.route_package, "after", generator.runner):
                owner = generator.runner._q8_mmq_weight_sidecars
            artifact["selection_control"] = mmq_prepack_control_record(generator.runner)
            artifact["sidecar"] = {
                "prepare_seconds": time.perf_counter()-prepare_start,
                "bytes": owner.nbytes,
                "count": len(owner.mapping),
                "protocol": "Prepared before either timing arm; raw weights remain resident.",
            }
        stages = (0,1) if args.staged_screen else (None,)
        measured_repetitions=args.repetitions_per_mode
        for stage in stages:
          if stage==1:
            try:
                losses = clear_screen_losses(
                    artifact["samples"], 0.05, allow_cross_mode_drift=args.allow_cross_mode_drift
                )
            except ValueError as error:
                artifact["status"]="failed_correctness_or_protocol"
                artifact["error"]=str(error)
                _write_json(args.output,artifact)
                return 2
            artifact["screen_decision"]={
                "clear_loss_cases":losses,
                "action":"stop_diagnostic" if losses else "continue_same_residency",
                "first_stage_sample_count":len(artifact["samples"])}
            _write_json(args.output,artifact)
            if losses:
                artifact["screen_only"]=True
                artifact["protocol"]["promotion_eligible_protocol"]=False
                artifact["protocol"]["measured_repetitions_per_mode_per_case"]=1
                artifact["protocol"]["arm_order_even_case"]=list(measurement_sequence(0,1))
                artifact["protocol"]["arm_order_odd_case"]=list(measurement_sequence(1,1))
                measured_repetitions=1
                break
          for case in cases:
            case_index = fixture_case_index(fixture["cases"], case)
            warmup_modes = ("before", "after") if case_index % 2 == 0 else ("after", "before")
            for warmup in range(0 if stage==1 else args.warmups_per_mode):
                for mode in warmup_modes:
                    row = sample(mode, case, warmup)
                    artifact["warmups"].append(
                        {"case_id": row["case_id"], "mode": mode}
                    )
                    print(
                        f"[warmup] {mode} {row['case_id']} "
                        f"pp={row['prefill_tok_s']:.3f} tg={row['decode_tok_s']:.3f}",
                        flush=True,
                    )
            mode_counts = {"before": int(stage==1), "after": int(stage==1)}
            sequence = measurement_sequence(case_index,args.repetitions_per_mode)
            slots=staged_slots(case_index,stage) if stage is not None else enumerate(sequence)
            for slot, mode in slots:
                row = sample(mode, case, mode_counts[mode])
                mode_counts[mode] += 1
                row.update(
                    {
                        "mode": mode,
                        "sequence_slot": slot,
                        "case_sequence": list(sequence),
                        "measurement_stage":stage,
                    }
                )
                artifact["samples"].append(row)
                _write_json(args.output, artifact)
                print(
                    f"[measure {mode_counts[mode] - 1}] {mode} {row['case_id']} "
                    f"slot={slot} pp={row['prefill_tok_s']:.3f} "
                    f"tg={row['decode_tok_s']:.3f}",
                    flush=True,
                )
        try:
            artifact["summary"] = summarize_campaign_ab(
                artifact["samples"],
                repetitions_per_mode=measured_repetitions,
                allow_cross_mode_drift=args.allow_cross_mode_drift,
            )
        except ValueError as error:
            artifact["status"] = "failed_correctness_or_protocol"
            artifact["error"] = str(error)
            _write_json(args.output, artifact)
            return 2
        artifact["status"] = "completed"
        artifact["memory_before_close"] = memory_stats()
        _write_json(args.output, artifact)
        return 0
    finally:
        _apply_mode("after", route_package=args.route_package)
        if original_chunk is not None:
            generator.runner._prefill_chunk = original_chunk
            generator.runner.prefill_chunk_size = args.prefill_chunk_size
        if gr_iu8_module is not None:
            gr_iu8_module.gguf_q8_0_iu8_wmma_prefill_f32_f32 = original_row4
        elif original_row4 is not None:
            register(row4_key, original_row4, replace=True)
        if gr_k320_original is not None:
            register(gr_k320_key, gr_k320_original, replace=True)
        if gr_wave_original is not None:
            register(gr_wave_key, gr_wave_original, replace=True)
        if original_register is not None:
            register(register_key, original_register, replace=True)
        if narrow_original is not None:
            register(narrow_key, narrow_original, replace=True)
        if pf13_originals:
            from hipengine.kernels.registry import register as _register_pf13
            for key, original in pf13_originals.values():
                _register_pf13(key, original, replace=True)
        if args.route_package == "router-dpp":
            register(router_key, router_original, replace=True)
            _apply_mode("before", route_package=args.route_package)
        restore_route_configuration(head_configuration, runner=generator.runner)
        generator.close()
        artifact["memory_after_close"] = memory_stats()
        _write_json(args.output, artifact)


if __name__ == "__main__":
    raise SystemExit(main())
