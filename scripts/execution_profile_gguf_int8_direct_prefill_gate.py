#!/usr/bin/env python3
"""Gate the oracle-free direct INT8 prefill attention against the strict route.

The pure-INT8 route's strict prefill arithmetic is the oracle-bridge path:
full-attention prefill reads the write-through BF16 oracle pair via AOTriton
while the retained INT8 store is written. The direct candidate reads the
retained INT8 store through the selected flash or sequential kernel.
The slot-local AOTriton candidate instead compares explicit native rollback
against explicit AOTriton admission over the same BF16 oracle. Both arm
manifests bind their route controls rather than inheriting runtime defaults.

The adapter keeps strict and candidate in one resident session with the
pure-INT8 KV policy, teacher-forces every candidate onto the strict token
trajectory, evaluates all full-vocabulary rows with the calibrated
execution-profile envelope, and requires three bit-stable candidate
repeats plus state-fingerprint stability. The retained INT8 KV bytes are
expected to remain identical between arms (write-through quantization is
unchanged); the linear/GDN states legitimately differ because full-attention
layer outputs feed them. Performance is measured separately so full-logit
D2H traffic cannot contaminate wall claims.
"""

from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hipengine.benchmark.execution_profiles import EvaluationThresholds
from hipengine.benchmark.provenance import collect_artifact_provenance
from scripts.execution_profile_gdn_calibration import (
    PromptCalibrationCapture,
    build_candidate_quality,
    validate_strict_baseline,
)
from scripts.gguf_decode_graph_g5 import _capture_checkpoint, _checkpoint_summary
from scripts.gguf_gdn_semantic_gate import (
    DEFAULT_MODEL,
    DEFAULT_PROMPTS,
    _configure_gate_environment,
    _load_suites,
    _run_teacher_forced_candidate,
)
from scripts.gguf_gdn_trajectory_gate import _gdn_mode, _run_logits_trajectory
from scripts.gguf_mtp_bench import build_chat_prompt
from scripts.gguf_mtp_category_bench import prompt_sha256

KIND = "hipengine_execution_profile_gguf_int8_direct_prefill_gate"
SCHEMA_VERSION = 1
# Above the short-context BF16 mirror threshold so the direct route is
# actually planned (the mirror route is bit-identical to the reference).
_DIRECT_ROUTE_MIN_MAX_POSITIONS = 16_384

PURE_INT8_ENV = {
    "HIPENGINE_GGUF_INT8_KV_ALLOW_UNVERIFIED_LONG": "1",
    "HIPENGINE_GGUF_INT8_KV_BF16_FULL_LAYERS": "none",
}
# Not a variable: selects the BF16 comparison arm for one context.
ORACLE_KEY = "gguf_int8_prefill_oracle"
KERNEL_ENV = "HIPENGINE_GGUF_INT8_PREFILL_KERNEL"
SLOT_LOCAL_AOTRITON_ENV = "HIPENGINE_GGUF_INT8_PREFILL_SLOT_LOCAL_AOTRITON"
ROUTE_ENV_KEYS = (*PURE_INT8_ENV, KERNEL_ENV, SLOT_LOCAL_AOTRITON_ENV)


class GateError(RuntimeError):
    """Raised when the candidate packet cannot be evaluated honestly."""


@dataclass(frozen=True, slots=True)
class Candidate:
    name: str
    classification: str
    mechanism: str
    strict_fallback: str
    strict_environment: Mapping[str, str]
    environment: Mapping[str, str]


def _candidate(kernel: str, kv_layout: str = "per_token_head") -> Candidate:
    base = dict(PURE_INT8_ENV)
    base[ORACLE_KEY] = "0"
    base[KERNEL_ENV] = kernel
    base[SLOT_LOCAL_AOTRITON_ENV] = "1"
    scale_desc = (
        "Hadamard-group32 fp16 scales on the four INT8 tail layers"
        if kv_layout == "tail4_hadamard"
        else "per-token/head fp32 scales"
    )
    kernel_desc = (
        "the GQA-grouped flash kernel (LDS tile staging, online softmax in registers)"
        if kernel == "flash"
        else "the sequential online-softmax kernel"
    )
    return Candidate(
        name=f"int8_direct_prefill_{kernel}",
        classification="T2",
        mechanism=(
            "prefill full-attention reads the retained INT8 K/V store directly "
            f"with {scale_desc} through {kernel_desc}, removing the "
            "BF16 oracle pair and the AOTriton bridge"
        ),
        strict_fallback="pure-INT8 oracle-bridge prefill (BF16 oracle + AOTriton)",
        strict_environment={**PURE_INT8_ENV, ORACLE_KEY: "1", SLOT_LOCAL_AOTRITON_ENV: "1"},
        environment=base,
    )


def _slot_local_aotriton_candidate() -> Candidate:
    """AOTriton admission on the slot-local transient-BF16-oracle prefill route.

    The native rollback uses the split-K paged kernel (16 query rows per batch)
    on oracle-owning layers. The candidate admits AOTriton on those layers,
    matching the shipped default and the scalar bulk parent's oracle attention.
    Both arms keep the BF16 oracle pair, so
    the INT8-read arithmetic the ``int8_direct`` candidate changes is untouched;
    only the attention reduction order over the oracle moves.

    This candidate is only meaningful through ``--prefill-entry
    packed_slot_local``: the flag has no effect on ``session.prefill``.
    """

    base = {**PURE_INT8_ENV, ORACLE_KEY: "1", SLOT_LOCAL_AOTRITON_ENV: "1"}
    return Candidate(
        name="int8_slot_local_aotriton",
        classification="T2",
        mechanism=(
            "slot-local full-attention prefill reads the transient BF16 oracle "
            "pair through AOTriton instead of the native split-K paged kernel; "
            "the retained INT8 write-through store and its scales are unchanged"
        ),
        strict_fallback=(
            "native split-K paged attention over the same BF16 oracle "
            f"({SLOT_LOCAL_AOTRITON_ENV}=0)"
        ),
        strict_environment={**base, SLOT_LOCAL_AOTRITON_ENV: "0"},
        environment=base,
    )


def _packed_slot_local_prefill(session: Any, prompt_ids: Sequence[int]) -> Any:
    """Prefill through the entry point every server request is forced onto.

    ``_gguf_single_row_block_table_prefill_required`` routes every
    ``int8_direct`` session here unconditionally, so a gate over the slot-local
    attention flag must drive this path and not ``session.prefill``.
    """

    tokens = [int(token) for token in prompt_ids]
    results = session.prefill_batch_native(
        [tokens],
        sessions=[session],
        full_prompt_lengths=[len(tokens)],
        return_logits=True,
    )
    if results is None or len(results) != 1 or results[0] is None:
        raise GateError("packed slot-local prefill returned no result row")
    return results[0]


def _packed_trajectory(
    session: Any,
    *,
    prompt_ids: Sequence[int],
    mode: str,
    forced_input_ids: Sequence[int] | None = None,
    decode_steps: int = 0,
) -> list[dict[str, Any]]:
    """Packed-entry twin of ``_run_logits_trajectory`` / the teacher-forced runner.

    Passing ``forced_input_ids`` teacher-forces the candidate onto the strict
    trajectory; otherwise ``decode_steps`` free-running steps are taken.
    """

    session.reset()
    with _gdn_mode(mode):
        result = _packed_slot_local_prefill(session, prompt_ids)
    trajectory = [
        {
            "token_id": int(result.token_id),
            "logits": np.ascontiguousarray(result.logits, dtype=np.float32),
        }
    ]
    if forced_input_ids is None:
        current = int(result.token_id)
        for _ in range(int(decode_steps)):
            result = session.step(current, return_logits=True)
            current = int(result.token_id)
            trajectory.append(
                {
                    "token_id": current,
                    "logits": np.ascontiguousarray(result.logits, dtype=np.float32),
                }
            )
        return trajectory
    for token_id in forced_input_ids:
        result = session.step(int(token_id), return_logits=True)
        trajectory.append(
            {
                "token_id": int(result.token_id),
                "logits": np.ascontiguousarray(result.logits, dtype=np.float32),
            }
        )
    return trajectory


@contextmanager
def route_environment(values: Mapping[str, str]) -> Iterator[None]:
    """Apply a complete route environment and restore the caller exactly."""

    from hipengine.runtime.qwen35_gguf_runner import gguf_int8_prefill_oracle

    unknown = sorted(set(values) - {*ROUTE_ENV_KEYS, ORACLE_KEY})
    if unknown:
        raise ValueError(f"route environment has unknown keys: {unknown}")
    previous = {key: os.environ.get(key) for key in ROUTE_ENV_KEYS}
    try:
        for key in ROUTE_ENV_KEYS:
            if key in values:
                os.environ[key] = str(values[key])
            else:
                os.environ.pop(key, None)
        with gguf_int8_prefill_oracle(values.get(ORACLE_KEY) == "1"):
            yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _rearm_bulk_workspace(session: Any) -> None:
    """Release the bulk prefill workspace so the next arm re-plans its env."""

    release = getattr(session, "_release_bulk_prefill_workspace", None)
    if release is None:
        raise GateError("resident session lacks the bulk prefill workspace release")
    release()
    # The release frees the workspace buffers but keeps the cached INT8 prefill
    # lifetime plan, which was built from the FIRST arm's env. The direct route
    # only engages when the plan mode is ``chunk_outer_direct_int8``, so the plan
    # must be rebuilt under each arm's oracle setting;
    # otherwise the candidate arm reuses the strict arm's oracle-bridge plan and
    # the gate measures the BF16 oracle, not the direct INT8 leaf.
    if hasattr(session, "_int8_prefill_lifetime_plan"):
        session._int8_prefill_lifetime_plan = None


def _state_summary(session: Any, trajectory: Sequence[Mapping[str, Any]], forced_input_ids: Sequence[int]) -> dict[str, Any]:
    if not trajectory:
        raise ValueError("state summary needs a non-empty trajectory")
    input_token_id = (
        int(forced_input_ids[-1])
        if forced_input_ids
        else int(trajectory[0]["token_id"])
    )
    checkpoint = _capture_checkpoint(
        session,
        position=int(session.position),
        input_token_id=input_token_id,
        predicted_token_id=int(trajectory[-1]["token_id"]),
    )
    return _checkpoint_summary(checkpoint)


def build_state_repeat_gate(
    strict_by_prompt: Sequence[Mapping[str, Any]],
    candidate_by_prompt: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Require finite, layout-stable, byte-repeatable candidate state."""

    if len(strict_by_prompt) != len(candidate_by_prompt):
        raise ValueError("strict and candidate state prompt counts differ")
    mismatches: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    for strict, candidate_runs in zip(strict_by_prompt, candidate_by_prompt, strict=True):
        runs = tuple(candidate_runs)
        if len(runs) < 3:
            raise ValueError("state repeat gate requires at least three candidate runs")
        first = runs[0]
        finite = bool(strict.get("finite")) and all(bool(run.get("finite")) for run in runs)
        layout_stable = all(
            run.get("position") == strict.get("position")
            and run.get("linear_state_pairs") == strict.get("linear_state_pairs")
            and run.get("full_attention_kv_pairs") == strict.get("full_attention_kv_pairs")
            for run in runs
        )
        repeatable = all(run.get("state_sha256") == first.get("state_sha256") for run in runs[1:])
        prompt_id = str(strict.get("prompt_id"))
        if not finite or not layout_stable or not repeatable:
            mismatches.append(
                {
                    "prompt_id": prompt_id,
                    "finite": finite,
                    "layout_stable": layout_stable,
                    "repeatable": repeatable,
                }
            )
        prompts.append(
            {
                "prompt_id": prompt_id,
                "strict_state_sha256": strict.get("state_sha256"),
                "candidate_state_sha256": [run.get("state_sha256") for run in runs],
                "strict_and_candidate_bytes_equal": (
                    strict.get("state_sha256") == first.get("state_sha256")
                ),
                "finite": finite,
                "layout_stable": layout_stable,
                "repeatable": repeatable,
            }
        )
    return {"passed": not mismatches, "mismatches": mismatches, "prompts": prompts}


def _capture(
    args: argparse.Namespace,
    *,
    prompt_rows: Sequence[Mapping[str, Any]],
    candidate: Candidate,
) -> tuple[
    tuple[PromptCalibrationCapture, ...],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[list[dict[str, Any]]],
    str,
    str,
]:
    from hipengine.kernels.backends import (
        hip_target_arch_for_backend,
        resolve_backend,
    )
    from hipengine.kvcache import resolve_kv_policy
    from hipengine.loading.gguf import gguf_execution_fingerprint, scan_gguf
    from hipengine.models import resolve_model
    from hipengine.models.kv_capabilities import (
        KVCapabilityKey,
        model_artifact_identity,
        resolve_kv_capability,
    )
    from hipengine.runtime.prefill import PrefillConfig
    from hipengine.runtime.qwen35_gguf_runner import (
        Qwen35GGUFResidentSession,
        _gguf_gdn_prefill_backend_exact_mode,
    )
    from hipengine.tokenization.gguf import Qwen35GGUFTokenizer

    prefill_entry = str(getattr(args, "prefill_entry", "scalar_bulk"))

    compiler_version = (
        None
        if args.compiler_version_file is None
        else args.compiler_version_file.read_text(encoding="utf-8")
    )
    gguf_info = scan_gguf(args.model)
    tokenizer = Qwen35GGUFTokenizer.from_gguf_info(gguf_info)
    prompt_tokens = {
        str(row["id"]): build_chat_prompt(tokenizer, str(row["prompt"]))
        for row in prompt_rows
    }
    # Optional deterministic left padding. AOTriton only engages at or above
    # ``attn_aotriton_min_tokens`` rows, and the category/heldout suite is
    # 39-71 tokens per prompt, so exercising the long-prompt attention regime
    # needs a longer context behind the same final row. Padding goes on the
    # LEFT so the evaluated final-row logits still belong to the real prompt's
    # last token, and both arms consume byte-identical inputs. This makes the
    # run a numerical-envelope gate over the padded shape; it is not a
    # task-quality claim about the padded prompts.
    min_prompt_rows = int(getattr(args, "min_prompt_rows", 0) or 0)
    prompt_pad_rows: dict[str, int] = {pid: 0 for pid in prompt_tokens}
    if min_prompt_rows > 0:
        filler = int(getattr(args, "pad_token_id", 9707))
        for prompt_id, tokens in list(prompt_tokens.items()):
            deficit = min_prompt_rows - len(tokens)
            if deficit > 0:
                prompt_tokens[prompt_id] = [filler] * deficit + list(tokens)
                prompt_pad_rows[prompt_id] = deficit
    # The direct route is only planned when no short-context BF16 mirror
    # exists (max_positions above the 8,192 mirror threshold), so the gate
    # session must exceed that threshold even for short suite prompts or
    # the candidate would silently run the mirror (bit-identical to the
    # reference and the gate would measure nothing).
    max_sequence_length = max(
        _DIRECT_ROUTE_MIN_MAX_POSITIONS,
        max(len(tokens) for tokens in prompt_tokens.values()) + int(args.decode_steps) + 2,
    )
    # Fail closed on the second way this gate can measure nothing. The
    # slot-local candidate only diverges from strict where AOTriton actually
    # engages, which needs a chunk of at least ``attn_aotriton_min_tokens``
    # rows. The category suite is 39-71 tokens per prompt, so at the production
    # 512 threshold both arms would run the identical native kernel and the gate
    # would report a trivially identical pass.
    if str(getattr(args, "candidate", "")) == "slot_local_aotriton":
        threshold = int(args.attn_aotriton_min_tokens)
        lengths = {pid: len(tokens) for pid, tokens in prompt_tokens.items()}
        if not any(length >= threshold for length in lengths.values()):
            raise GateError(
                f"no suite prompt reaches the AOTriton threshold ({threshold} "
                f"rows; longest prompt is {max(lengths.values())}, shortest "
                f"{min(lengths.values())}), so both arms would run the native "
                "kernel and the gate would measure nothing. Lower "
                "--attn-aotriton-min-tokens or supply a long-context suite."
            )
    captures: list[PromptCalibrationCapture] = []
    prompt_manifest: list[dict[str, Any]] = []
    strict_states: list[dict[str, Any]] = []
    candidate_states: list[list[dict[str, Any]]] = []
    kv_layout = str(getattr(args, "kv_layout", "per_token_head"))
    if kv_layout == "tail4_hadamard":
        policy = resolve_kv_policy(
            "tail4_hadamard_group32",
            scale_dtype="fp16",
            scale_granularity="hadamard_group32",
        )
        kv_scale_dtype_arg = "fp16"
        kv_scale_granularity_arg = "hadamard_group32"
    else:
        policy = resolve_kv_policy(
            "int8_per_token_head",
            scale_dtype="fp32",
            scale_granularity="per_token_head",
        )
        kv_scale_dtype_arg = "fp32"
        kv_scale_granularity_arg = "per_token_head"
    # Resolve the INT8 KV capability exactly as the shipping generator does
    # (generation/qwen35_gguf.py::_resolve_int8_kv_capability). The resident
    # session admits mirror-free INT8 only when kv_capability.runtime_action is
    # "admit"; passing None (the prior behavior) fails admission closed to BF16,
    # so both arms ran BF16 and the gate reported a trivial bit-identity. The
    # plugin is resolved from the GGUF architecture so dense and MoE artifacts
    # each use their own declarations/evidence.
    identity = model_artifact_identity(args.model)
    if not identity.content_verified:
        raise GateError(f"model identity unavailable: {identity.error}")
    capability_backend = resolve_backend(str(args.backend), warn=False)
    model_plugin = resolve_model(gguf_info.architecture or "")
    quant_name = str(getattr(gguf_info, "file_type_name", "") or "").strip().lower()
    if quant_name.startswith("mostly_"):
        quant_name = quant_name[len("mostly_"):]
    if not quant_name:
        raise GateError("GGUF metadata does not expose file_type_name")
    capability_key = KVCapabilityKey(
        artifact_sha256=identity.sha256,
        artifact_size_bytes=identity.size_bytes,
        artifact_execution_fingerprint=gguf_execution_fingerprint(gguf_info),
        backend=capability_backend,
        target_arch=hip_target_arch_for_backend(capability_backend),
        weight_quant=f"gguf_{quant_name}",
        kv_storage=policy.storage_dtype.value,
        storage_layout=str(policy.storage_layout),
        scale_dtype=policy.scale_dtype.value,
        scale_granularity=str(policy.scale_granularity),
    )
    plugin_resolver = getattr(model_plugin, "resolve_kv_capability", None)
    if callable(plugin_resolver):
        kv_resolution = plugin_resolver(key=capability_key, artifact=identity)
    else:
        kv_resolution = resolve_kv_capability(
            (),
            key=capability_key,
            artifact=identity,
            declarations=getattr(model_plugin, "kv_capability_declarations", ()),
        )
    if kv_resolution.runtime_action != "admit":
        raise GateError(
            "INT8 KV capability not admitted for this artifact/backend "
            f"(status={kv_resolution.status}): {kv_resolution.reason}; the "
            "direct INT8 prefill route cannot be evaluated on a BF16 fallback"
        )
    kv_capability = copy.deepcopy(kv_resolution.as_dict())
    # The resident session fixes kv_storage_dtype and the BF16 mirror layer set
    # at construction from the ambient env. PURE_INT8_ENV must therefore be live
    # BEFORE the session is built, not only inside the per-arm route blocks;
    # otherwise the session keeps the default 8-layer BF16 prefix and both arms
    # silently run BF16 (a bit-identical pass that measures nothing).
    with route_environment(PURE_INT8_ENV), Qwen35GGUFResidentSession(
        args.model,
        backend=str(args.backend),
        compiler_version=compiler_version,
        require_cached_build=bool(args.require_cached_build),
        max_sequence_length=max_sequence_length,
        prefill_config=PrefillConfig(
            attn_aotriton_min_tokens=int(args.attn_aotriton_min_tokens)
        ),
        kv_policy=policy.create_policy(),
        kv_capability=kv_capability,
        kv_scale_dtype=kv_scale_dtype_arg,
        kv_scale_granularity=kv_scale_granularity_arg,
        # The shipping serving owner sets both selectors on every request; a
        # gate that omits them qualifies a route nobody runs (and absolute
        # rates are ~6x low, see the 2026-09-10 defect entry).
        use_wmma_prefill=bool(args.use_wmma_prefill),
        use_gemv_decode=bool(args.use_gemv_decode),
    ) as session:
        if session.runner is None:
            raise GateError("GGUF resident session closed during setup")
        if kv_layout == "tail4_hadamard":
            # Mixed layout: the BF16 prefix layers are real storage, not a
            # short-context mirror, so the uniform mirror-free predicate does
            # not apply. The four INT8 Hadamard tail layers must carry the
            # hadamard_group32 granularity for the direct Hadamard prefill leaf
            # to engage; otherwise the gate would measure a BF16 bit-identity.
            if (
                str(getattr(session, "kv_storage_layout", "")) != "tail4_hadamard_group32"
                or str(getattr(session, "kv_scale_granularity", "")) != "hadamard_group32"
            ):
                raise GateError(
                    "tail4-Hadamard layout not engaged "
                    f"(layout={getattr(session, 'kv_storage_layout', None)}, "
                    f"granularity={getattr(session, 'kv_scale_granularity', None)}); "
                    "the direct Hadamard prefill leaf would not run and the gate "
                    "would measure a BF16-vs-BF16 bit-identity."
                )
        elif (
            getattr(session, "int8_bf16_full_attention_layer_indices", ())
            or getattr(session, "int8_bf16_prefix_full_attention_layers", 0)
            or not getattr(session, "int8_kv_no_mirror_qualified", False)
        ):
            raise GateError(
                "INT8 KV session will not engage mirror-free INT8 "
                f"(no_mirror_qualified={getattr(session, 'int8_kv_no_mirror_qualified', None)}, "
                f"prefix={getattr(session, 'int8_bf16_prefix_full_attention_layers', None)}, "
                f"indices={getattr(session, 'int8_bf16_full_attention_layer_indices', None)}); "
                "the direct INT8 prefill route would not run and the gate would "
                "measure a BF16-vs-BF16 bit-identity. Construct the session with "
                "PURE_INT8_ENV and a resolved kv_capability whose runtime_action "
                "admits the contract (see generation._resolve_int8_kv_capability)."
            )
        resolved_backend = str(session.runner.backend)
        target_arch = str(session.runner.target_arch)
        if resolved_backend != capability_backend:
            raise GateError(
                f"capability resolved for backend {capability_backend!r} but the "
                f"session runs {resolved_backend!r}; the INT8 admission would "
                "not describe the executed route"
            )
        validate_strict_baseline(
            requested_mode=str(args.baseline_gdn_mode),
            backend_exact_mode=_gguf_gdn_prefill_backend_exact_mode(resolved_backend),
        )
        for index, row in enumerate(prompt_rows):
            prompt_id = str(row["id"])
            tokens = prompt_tokens[prompt_id]
            with route_environment(candidate.strict_environment):
                _rearm_bulk_workspace(session)
                strict = tuple(
                    _packed_trajectory(
                        session,
                        prompt_ids=tokens,
                        mode=str(args.baseline_gdn_mode),
                        decode_steps=int(args.decode_steps),
                    )
                    if prefill_entry == "packed_slot_local"
                    else _run_logits_trajectory(
                        session,
                        prompt_ids=tokens,
                        mode=str(args.baseline_gdn_mode),
                        decode_steps=int(args.decode_steps),
                        bulk_attention_mode=str(args.bulk_attention_mode),
                    )
                )
                forced = [int(step["token_id"]) for step in strict[:-1]]
                strict_state = _state_summary(session, strict, forced)
            strict_state["prompt_id"] = prompt_id
            runs: list[tuple[Mapping[str, object], ...]] = []
            state_runs: list[dict[str, Any]] = []
            for _ in range(int(args.repeat_runs)):
                with route_environment(candidate.environment):
                    _rearm_bulk_workspace(session)
                    run = tuple(
                        _packed_trajectory(
                            session,
                            prompt_ids=tokens,
                            mode=str(args.baseline_gdn_mode),
                            forced_input_ids=forced,
                        )
                        if prefill_entry == "packed_slot_local"
                        else _run_teacher_forced_candidate(
                            session,
                            prompt_ids=tokens,
                            forced_input_ids=forced,
                            mode=str(args.baseline_gdn_mode),
                            bulk_attention_mode=str(args.bulk_attention_mode),
                        )
                    )
                    state = _state_summary(session, run, forced)
                state["prompt_id"] = prompt_id
                runs.append(run)
                state_runs.append(state)
            captures.append(
                PromptCalibrationCapture(
                    prompt_id=prompt_id,
                    category=str(row["category"]),
                    strict=strict,
                    candidate_runs={candidate.name: tuple(runs)},
                )
            )
            strict_states.append(strict_state)
            candidate_states.append(state_runs)
            prompt_manifest.append(
                {
                    "id": prompt_id,
                    "category": str(row["category"]),
                    "suite": str(row["suite"]),
                    "prompt_sha256": prompt_sha256(str(row["prompt"])),
                    "prompt_tokens": len(tokens),
                    "left_pad_rows": int(prompt_pad_rows.get(prompt_id, 0)),
                    "prompt_token_ids_sha256": hashlib.sha256(
                        np.asarray(tokens, dtype="<i8").tobytes()
                    ).hexdigest(),
                }
            )
            print(
                f"{index + 1}/{len(prompt_rows)} {prompt_id}: strict + "
                f"{args.repeat_runs} candidate trajectories/states",
                flush=True,
            )
    return (
        tuple(captures),
        prompt_manifest,
        strict_states,
        candidate_states,
        resolved_backend,
        target_arch,
    )


def run(args: argparse.Namespace, *, command: Sequence[str]) -> dict[str, Any]:
    if not args.model.is_file():
        raise GateError(f"model does not exist: {args.model}")
    if int(args.decode_steps) <= 0 or int(args.repeat_runs) < 3:
        raise GateError("decode steps must be positive and repeat runs must be at least three")
    prefill_entry = str(getattr(args, "prefill_entry", "scalar_bulk"))
    if str(args.candidate) == "slot_local_aotriton":
        if prefill_entry != "packed_slot_local":
            raise GateError(
                "the slot_local_aotriton candidate has no effect on "
                "session.prefill; rerun with --prefill-entry packed_slot_local "
                "or the gate would measure nothing"
            )
        candidate = _slot_local_aotriton_candidate()
    else:
        candidate = _candidate(
            str(args.kernel), kv_layout=str(getattr(args, "kv_layout", "per_token_head")),
        )
    prompt_rows = _load_suites(args.prompts)
    if args.limit is not None:
        prompt_rows = prompt_rows[: max(0, int(args.limit))]
    if not prompt_rows:
        raise GateError("selected prompt suites are empty")
    complete_suite = args.limit is None
    _configure_gate_environment(decode_repack=bool(args.decode_repack))
    (
        captures,
        prompt_manifest,
        strict_states,
        candidate_states,
        resolved_backend,
        target_arch,
    ) = _capture(args, prompt_rows=prompt_rows, candidate=candidate)
    thresholds = EvaluationThresholds()
    evaluated = build_candidate_quality(
        captures,
        candidate_mode=candidate.name,
        scenario_id=f"gguf-{args.model.stem}-int8-direct-prefill-{args.kernel}-{getattr(args, 'kv_layout', 'per_token_head')}",
        thresholds=thresholds,
    )
    state_gate = build_state_repeat_gate(strict_states, candidate_states)
    provenance = collect_artifact_provenance(
        repo_root=REPO_ROOT,
        configured_backend=str(args.backend),
        resolved_backend=resolved_backend,
        target_arch=target_arch,
        model_path=args.model,
        quant="gguf_q4_k_m",
        kv_dtype=(
            "int8_tail4_hadamard_group32_fp16_scale"
            if str(getattr(args, "kv_layout", "per_token_head")) == "tail4_hadamard"
            else "int8_per_token_head_fp32_scale"
        ),
        command=command,
        environment={
            "HIPENGINE_HIP_ARCH": os.environ.get("HIPENGINE_HIP_ARCH"),
            "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
            "HIPENGINE_GGUF_DECODE_REPACK": os.environ.get("HIPENGINE_GGUF_DECODE_REPACK"),
            "strict_route_environment": dict(candidate.strict_environment),
            "candidate_route_environment": dict(candidate.environment),
        },
        build_profile="execution_profile_gguf_int8_direct_prefill_gate",
        timing_protocol="none_full_logits_and_state_only_v1",
        warmups=0,
        repetitions=int(args.repeat_runs),
        profiler={"enabled": False, "kind": None, "command": None},
    )
    measurement_valid = bool(
        not provenance.get("dirty")
        and complete_suite
        and evaluated["repeat_determinism"]["passed"]
        and state_gate["passed"]
    )
    gate_passed = bool(measurement_valid and evaluated['quality']['finite'])
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": KIND,
        "status": "passed" if gate_passed else "failed_or_screen_only",
        'promotion_qualified': False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "measurement_valid": measurement_valid,
        "performance_claim": False,
        "candidate": {
            "name": candidate.name,
            "classification": candidate.classification,
            "mechanism": candidate.mechanism,
            "strict_fallback": candidate.strict_fallback,
            "strict_environment": dict(candidate.strict_environment),
            "candidate_environment": dict(candidate.environment),
        },
        "protocol": {
            "model": str(args.model.resolve()),
            "prompt_suites": [str(path.resolve()) for path in args.prompts],
            "complete_prompt_and_heldout_suite": complete_suite,
            "prompt_count": len(prompt_rows),
            "baseline_gdn_mode": str(args.baseline_gdn_mode),
            "prefill_entry": prefill_entry,
            "attn_aotriton_min_tokens": int(args.attn_aotriton_min_tokens),
            "min_prompt_rows": int(getattr(args, "min_prompt_rows", 0) or 0),
            "prompts_left_padded": bool(
                any(int(entry.get("left_pad_rows", 0)) > 0 for entry in prompt_manifest)
            ),
            "aotriton_engaging_prompts": (
                None
                if str(args.candidate) != "slot_local_aotriton"
                else sorted(
                    str(entry["id"])
                    for entry in prompt_manifest
                    if int(entry["prompt_tokens"]) >= int(args.attn_aotriton_min_tokens)
                )
            ),
            "decode_steps": int(args.decode_steps),
            "teacher_forced_rows": sum(len(capture.strict) for capture in captures),
            "candidate_repeat_runs": int(args.repeat_runs),
            "thresholds": thresholds.to_dict(),
            "kv_policy": (
                "tail4_hadamard_group32 fp16 Hadamard-group32 scales"
                if str(getattr(args, "kv_layout", "per_token_head")) == "tail4_hadamard"
                else "int8_per_token_head fp32 per-token-head scales"
            ),
        },
        "prompts": prompt_manifest,
        "quality": evaluated,
        "state_repeat_gate": state_gate,
        "provenance": provenance,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--kernel", choices=("flash", "sequential"), default="flash")
    parser.add_argument(
        "--kv-layout",
        choices=("per_token_head", "tail4_hadamard"),
        default="per_token_head",
        help=(
            "KV storage layout for the direct INT8 prefill candidate. "
            "per_token_head: uniform mirror-free INT8, fp32 per-token-head scales "
            "(default). tail4_hadamard: the mixed tail4_hadamard_group32 layout "
            "(BF16 prefix + four Hadamard-group32 INT8 tail layers, fp16 scales); "
            "the direct Hadamard prefill leaf reads the retained INT8 tail store."
        ),
    )
    parser.add_argument(
        "--candidate",
        choices=("int8_direct_prefill", "slot_local_aotriton"),
        default="int8_direct_prefill",
        help=(
            "int8_direct_prefill: the retained INT8-read candidate (default). "
            "slot_local_aotriton: admit AOTriton on slot-local oracle layers; "
            "requires --prefill-entry packed_slot_local."
        ),
    )
    parser.add_argument(
        "--prefill-entry",
        choices=("scalar_bulk", "packed_slot_local"),
        default="scalar_bulk",
        help=(
            "Which prefill entry point both arms drive. scalar_bulk is "
            "session.prefill (default, the historical gate shape); "
            "packed_slot_local is prefill_batch_native, the entry every "
            "int8_direct server request is forced onto."
        ),
    )
    parser.add_argument("--prompts", action="append", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--baseline-gdn-mode", default="chain_lds32_direct_nonvolatile")
    parser.add_argument("--decode-steps", type=int, default=24)
    parser.add_argument("--repeat-runs", type=int, default=3)
    parser.add_argument("--decode-repack", action="store_true")
    parser.add_argument(
        "--bulk-attention-mode",
        default="bulk",
        choices=("bulk", "native"),
    )
    parser.add_argument(
        "--attn-aotriton-min-tokens",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--min-prompt-rows",
        type=int,
        default=0,
        help=(
            "Deterministically left-pad every suite prompt to at least this many "
            "rows. Needed to reach the long-prompt attention regime with the "
            "39-71-token category suite; padding is left-side so the evaluated "
            "final row is still the real prompt's last token. Numerical-envelope "
            "gate over the padded shape, not a task-quality claim."
        ),
    )
    parser.add_argument(
        "--pad-token-id",
        type=int,
        default=9707,
        help="Filler token id used by --min-prompt-rows.",
    )
    parser.add_argument("--use-wmma-prefill", action="store_true")
    parser.add_argument("--use-gemv-decode", action="store_true")
    parser.add_argument("--compiler-version-file", type=Path)
    parser.add_argument("--require-cached-build", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # DEFAULT_PROMPTS is the (category, heldout) suite pair, so the no-``--prompts``
    # default has to expand it rather than hand the tuple to Path().
    default_prompts = (
        DEFAULT_PROMPTS
        if isinstance(DEFAULT_PROMPTS, (list, tuple))
        else (DEFAULT_PROMPTS,)
    )
    prompt_paths = (
        list(args.prompts)
        if args.prompts
        else [Path(entry) for entry in default_prompts]
    )
    args.prompts = prompt_paths
    command = ["python3", str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else list(argv))]
    artifact = run(args, command=command)
    payload = json.dumps(artifact, indent=2, ensure_ascii=False)
    print(payload)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload + "\n", encoding="utf-8")
    return 0 if artifact["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
