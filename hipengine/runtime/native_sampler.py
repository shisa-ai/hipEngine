"""Reusable torch-free native sampler workspace over FP32 device logits."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
import hashlib
import json
from typing import Any, Sequence

import numpy as np

from hipengine.core.dtype import DType
from hipengine.core.hip import HipRuntime, MemcpyKind
from hipengine.core.memory import (
    DeviceBuffer,
    copy_device_to_host,
    copy_host_array_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.generation.sampling import (
    DRAW_ROW_FACTOR,
    DRAW_STEP_FACTOR,
    U64_MASK,
    RowSamplingState,
    SampleResult,
    SamplingMode,
    active_processor_names,
    normalize_logit_bias_pairs,
    sampler_fast_path_blockers,
    supports_native_gpu_sampling,
)
from hipengine.kernels.hip_gfx1100.sampling.sampler import (
    fast_sampler_scratch_bytes,
    sample_sorted_f32_rows_i32,
)
from hipengine.kernels.hip_gfx1100.sampling import (
    apply_grammar_mask_f32_rows,
    apply_processors_inplace_f32_rows,
    restore_processors_inplace_f32_rows,
    sample_temperature_f32_rows_i32,
    sample_temperature_top_logprobs_f32_rows_i32,
    sample_top_p_temperature_f32_rows_i32,
    sample_topk_temperature_f32_rows_i32,
    topk_sampler_scratch_bytes,
)


_CACHED_UPLOAD_MAX_ENTRIES = 64
_CACHED_UPLOAD_MAX_BYTES = 1 << 20
_MIN_REUSABLE_BUFFER_BYTES = 256


def native_sampler_provenance(full_vocab_algorithm: str = "sorted") -> dict[str, Any]:
    """Report the sampler arithmetic axis independently of model arithmetic.

    A strict *model* plus the default production sampler is an explicit mixed
    configuration, not a claim that sorted sampling reproduces strict draws.
    The original full-vocabulary variants remain a debugging opt-out. This
    manifest describes selection, not a model/profile qualification certificate.
    Backend identity belongs to the enclosing session; these shared HIP variant
    names resolve through the existing four-axis registry on either gfx11 lane.
    """
    if full_vocab_algorithm not in {"sorted", "strict"}:
        raise ValueError("full_vocab_algorithm must be sorted or strict")
    sorted_path = full_vocab_algorithm == "sorted"
    fallbacks = {
        "full_vocab_filtered": "top_p_temperature_rows_i32",
        "full_vocab_unfiltered": "temperature_rows_i32",
        "full_vocab_top_logprobs": "temperature_top_logprobs_rows_i32",
        "bounded_topk": "topk_temperature_rows_i32",
        "processors": "processors_rows",
    }
    payload: dict[str, Any] = {
        "kind": "hipengine_native_sampler_variant_manifest",
        "schema_version": 1,
        "full_vocab_algorithm": full_vocab_algorithm,
        "sampler_execution_profile": "production" if sorted_path else "strict",
        "arithmetic_class": "T2" if sorted_path else "T0",
        "registry_layer": "sampler",
        "registry_quant": "f32",
        "rng_abi": "splitmix64_seed_step_physical_row_v1",
        "selections": {
            scope: {
                "selected_variant": "sorted_rows_i32" if sorted_path and scope.startswith("full_vocab_") else fallback,
                "strict_fallback_variant": fallback,
            }
            for scope, fallback in fallbacks.items()
        },
    }
    payload["manifest_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return payload


def native_row_seeds(seeds: Sequence[int]) -> np.ndarray:
    """Seeds that make every row of a launch draw as row 0 would.

    The kernels hash the row number into the draw. A request's row depends on who
    shares its batch, so the seed takes the row number back out.
    """
    return np.asarray([
        (int(seed) & U64_MASK) ^ DRAW_ROW_FACTOR ^ (((row + 1) * DRAW_ROW_FACTOR) & U64_MASK)
        for row, seed in enumerate(seeds)
    ], dtype=np.uint64)


def native_chain_seeds(seed: int, step_index: int, rows: int) -> np.ndarray:
    """Seeds for consecutive positions of one request, launched together at step 0."""
    if rows < 1 or step_index < 0 or step_index + rows > 2**64 or not 0 <= seed < 2**64:
        raise ValueError("invalid native chain RNG identity")
    return native_row_seeds([
        seed ^ (((step_index + row + 1) * DRAW_STEP_FACTOR) & U64_MASK) ^ DRAW_STEP_FACTOR
        for row in range(rows)
    ])


class NativeSamplerWorkspace:
    """Own reusable buffers for supported native selection from device logits.

    The model runtime remains responsible for the FP32 logits projection. This
    workspace applies the shared sampler processor order and reads back only the
    selected id/value/logprob plus explicitly requested bounded metadata.
    Unsupported request shapes fail before any row state is mutated.
    """

    def __init__(
        self,
        *,
        runtime: HipRuntime,
        vocab_size: int,
        sampler_library: Any,
        full_vocab_algorithm: str = "sorted",
    ) -> None:
        self._variant_manifest = native_sampler_provenance(full_vocab_algorithm)
        self._full_vocab_algorithm = full_vocab_algorithm
        if int(vocab_size) <= 0:
            raise ValueError("vocab_size must be positive")
        self.runtime = runtime
        self.vocab_size = int(vocab_size)
        self.sampler_library = sampler_library
        self._buffers: list[DeviceBuffer] = []
        self._retired_buffers: list[DeviceBuffer] = []
        self._named_buffers: dict[str, DeviceBuffer] = {}
        self._cached_uploads: dict[tuple[Any, ...], DeviceBuffer] = {}
        self._cached_upload_bytes = 0
        self.closed = False
        self._last_selection: dict[str, Any] | None = None

    @property
    def full_vocab_algorithm(self) -> str:
        return self._full_vocab_algorithm

    @property
    def provenance(self) -> dict[str, Any]:
        """Fresh snapshot; callers cannot mutate the live selection or its hash."""
        payload = deepcopy(self._variant_manifest)
        # The stable manifest describes all eligible routes. Execution metadata
        # separately identifies the scope actually used by the last good call.
        if self._last_selection is not None:
            payload["last_selection"] = dict(self._last_selection)
        return payload

    def sample(
        self,
        logits_f32_ptr: int,
        params: Any,
        state: RowSamplingState,
        *,
        out_index_i64_ptr: int | None = None,
        out_value_f32_ptr: int | None = None,
        grammar_mask_words: Any | None = None,
        stream: int = 0,
    ) -> SampleResult:
        """Select one supported stochastic row with tiny readback only."""

        return self.sample_rows(
            logits_f32_ptr,
            (params,),
            (state,),
            out_indices_i64_ptr=out_index_i64_ptr,
            out_values_f32_ptr=out_value_f32_ptr,
            grammar_masks=None if grammar_mask_words is None else (grammar_mask_words,),
            stream=stream,
        )[0]

    def sample_rows(
        self,
        logits_f32_ptr: int,
        params_rows: Sequence[Any],
        states: Sequence[RowSamplingState],
        *,
        out_indices_i64_ptr: int | None = None,
        out_values_f32_ptr: int | None = None,
        grammar_masks: Sequence[Any] | None = None,
        stream: int = 0,
    ) -> tuple[SampleResult, ...]:
        """Select contiguous rows in one native launch when their shape matches.

        Current sampler kernels use launch-wide ``top_k``, ``top_logprobs``, and
        RNG step index values. Heterogeneous rows fail closed so the caller can
        split them into compatible groups or use the explicit host fallback.
        """

        if self.closed:
            raise RuntimeError("native sampler workspace is closed")
        if int(logits_f32_ptr) == 0:
            raise ValueError("logits_f32_ptr must be non-zero")
        params_tuple = tuple(params_rows)
        state_tuple = tuple(states)
        if not params_tuple:
            raise ValueError("native sampler rows must be non-empty")
        if len(params_tuple) != len(state_tuple):
            raise ValueError("native sampler params and states must align")
        if any(not supports_native_gpu_sampling(params) for params in params_tuple):
            raise NotImplementedError(
                "native sampler request is outside supports_native_gpu_sampling"
            )

        top_ks = {int(getattr(params, "top_k", 0)) for params in params_tuple}
        top_logprobs = {
            int(getattr(params, "top_logprobs", 0)) for params in params_tuple
        }
        step_indices = {int(state.step_index) for state in state_tuple}
        if len(top_ks) != 1 or len(top_logprobs) != 1 or len(step_indices) != 1:
            raise NotImplementedError(
                "native sampler batch requires common top_k, top_logprobs, and step_index"
            )

        for state in state_tuple:
            # Dynamic preparation may mutate a thinking budget or forced queue.
            # Probe on a clone so a rejected/invalid batch leaves request state
            # untouched. Ordinary native rows need no clone (preparation is a no-op).
            prepared = state.clone() if state.thinking_budget is not None else state
            prepared.prepare_for_selection()
            if prepared.has_forced_tokens:
                raise NotImplementedError(
                    "native sampler does not admit dynamic forced-token queues"
                )

        self._prune_cached_uploads()
        self._release_retired()
        restore_logits = None
        try:
            sample_logits_ptr, restore_logits = self._prepare_logits_rows(
                int(logits_f32_ptr),
                params_tuple,
                state_tuple,
                grammar_masks=grammar_masks,
                stream=int(stream),
            )
            results = self._sample_stochastic_rows(
                sample_logits_ptr,
                params_tuple,
                state_tuple,
                top_k=next(iter(top_ks)),
                requested_top=next(iter(top_logprobs)),
                step_index=next(iter(step_indices)),
                out_indices_i64_ptr=out_indices_i64_ptr,
                out_values_f32_ptr=out_values_f32_ptr,
                restore_logits=restore_logits,
                stream=int(stream),
            )
        except BaseException:
            if restore_logits is not None:
                restore_logits()
            self._synchronize(int(stream))
            self._prune_cached_uploads()
            self._release_retired()
            raise
        self._prune_cached_uploads()
        self._release_retired()
        return results

    def close(self) -> None:
        if self.closed:
            return
        for buffer in reversed(self._buffers):
            free(buffer, runtime=self.runtime)
        for buffer in reversed(self._retired_buffers):
            free(buffer, runtime=self.runtime)
        self._buffers.clear()
        self._retired_buffers.clear()
        self._named_buffers.clear()
        self._cached_uploads.clear()
        self._cached_upload_bytes = 0
        self.closed = True

    def _sample_stochastic_rows(
        self,
        logits_ptr: int,
        params_rows: tuple[Any, ...],
        states: tuple[RowSamplingState, ...],
        *,
        top_k: int,
        requested_top: int,
        step_index: int,
        out_indices_i64_ptr: int | None,
        out_values_f32_ptr: int | None,
        restore_logits: Any | None = None,
        stream: int,
    ) -> tuple[SampleResult, ...]:
        rows = len(params_rows)
        temperatures = self._cached_upload(
            (
                "temperatures_f32",
                tuple(float(getattr(params, "temperature", 0.0)) for params in params_rows),
            ),
            np.asarray(
                [float(getattr(params, "temperature", 0.0)) for params in params_rows],
                dtype=np.float32,
            ),
        )
        seeds = self._cached_upload(
            ("row_seeds_u64", tuple(int(state.seed) for state in states)),
            native_row_seeds([state.seed for state in states]),
        )
        out_indices = self._buffer(
            "out_indices_i32",
            rows * DType.INT32.itemsize,
        )
        out_logprobs = self._buffer(
            "out_logprobs_f32",
            rows * DType.FP32.itemsize,
        )
        # Kernels write workspace-owned staging only. A later invalid row must
        # not publish any earlier row into the caller's resident commit buffers.
        committed_indices = self._buffer(
            "out_indices_i64", rows * DType.INT64.itemsize,
        ).ptr
        committed_values = self._buffer(
            "out_values_f32", rows * DType.FP32.itemsize,
        ).ptr

        top_ps = np.asarray(
            [float(getattr(params, "top_p", 1.0)) for params in params_rows],
            dtype=np.float32,
        )
        min_ps = np.asarray(
            [float(getattr(params, "min_p", 0.0)) for params in params_rows],
            dtype=np.float32,
        )
        uses_filter = bool(np.any(top_ps < 1.0) or np.any(min_ps > 0.0))
        top_width = top_k if top_k > 0 else requested_top
        out_top_indices = None
        out_top_logprobs = None
        if requested_top > 0:
            out_top_indices = self._buffer(
                "top_indices_i32",
                rows * top_width * DType.INT32.itemsize,
            )
            out_top_logprobs = self._buffer(
                "top_logprobs_f32",
                rows * top_width * DType.FP32.itemsize,
            )

        retained = None
        if top_k > 0:
            top_p_buf = (
                self._cached_upload(("top_ps_f32", top_ps.tobytes()), top_ps)
                if uses_filter
                else None
            )
            min_p_buf = (
                self._cached_upload(("min_ps_f32", min_ps.tobytes()), min_ps)
                if uses_filter
                else None
            )
            topk_scratch_bytes = topk_sampler_scratch_bytes(rows, self.vocab_size, top_k)
            topk_scratch = (
                self._buffer("topk_sampler_scratch", topk_scratch_bytes)
                if topk_scratch_bytes > 0
                else None
            )
            sample_topk_temperature_f32_rows_i32(
                logits_ptr,
                temperatures.ptr,
                seeds.ptr,
                out_indices.ptr,
                out_logprobs.ptr,
                None if out_top_indices is None else out_top_indices.ptr,
                None if out_top_logprobs is None else out_top_logprobs.ptr,
                rows,
                self.vocab_size,
                top_k,
                top_ps_f32_ptr=None if top_p_buf is None else top_p_buf.ptr,
                min_ps_f32_ptr=None if min_p_buf is None else min_p_buf.ptr,
                out_indices_i64_ptr=committed_indices,
                out_values_f32_ptr=committed_values,
                scratch_ptr=None if topk_scratch is None else topk_scratch.ptr,
                scratch_bytes=0 if topk_scratch is None else topk_scratch.nbytes,
                step_index=step_index,
                threads=128,
                stream=stream,
                library=self.sampler_library,
                runtime=self.runtime,
            )
        elif uses_filter or self.full_vocab_algorithm == "sorted":
            top_p_buf = self._cached_upload(("top_ps_f32", top_ps.tobytes()), top_ps)
            min_p_buf = self._cached_upload(("min_ps_f32", min_ps.tobytes()), min_ps)
            retained = self._buffer(
                "retained_counts_i32",
                rows * DType.INT32.itemsize,
            )
            selector = sample_top_p_temperature_f32_rows_i32
            selection_kwargs: dict[str, Any] = {"threads": 128}
            if self.full_vocab_algorithm == "sorted":
                scratch_bytes = fast_sampler_scratch_bytes(rows, self.vocab_size)
                scratch = self._buffer("sorted_sampler_scratch", scratch_bytes)
                selector = sample_sorted_f32_rows_i32
                selection_kwargs = {"scratch_ptr": scratch.ptr, "scratch_bytes": scratch.nbytes}
            selector(
                logits_ptr,
                temperatures.ptr,
                top_p_buf.ptr,
                min_p_buf.ptr,
                seeds.ptr,
                out_indices.ptr,
                out_logprobs.ptr,
                retained.ptr,
                rows,
                self.vocab_size,
                out_top_indices_i32_ptr=(
                    None if out_top_indices is None else out_top_indices.ptr
                ),
                out_top_logprobs_f32_ptr=(
                    None if out_top_logprobs is None else out_top_logprobs.ptr
                ),
                top_logprobs=requested_top,
                out_indices_i64_ptr=committed_indices,
                out_values_f32_ptr=committed_values,
                step_index=step_index,
                **selection_kwargs,
                stream=stream,
                library=self.sampler_library,
                runtime=self.runtime,
            )
        else:
            sample_temperature_f32_rows_i32(
                logits_ptr,
                temperatures.ptr,
                seeds.ptr,
                out_indices.ptr,
                out_logprobs.ptr,
                rows,
                self.vocab_size,
                out_indices_i64_ptr=committed_indices,
                out_values_f32_ptr=committed_values,
                step_index=step_index,
                threads=128,
                stream=stream,
                library=self.sampler_library,
                runtime=self.runtime,
            )
            if requested_top > 0:
                assert out_top_indices is not None
                assert out_top_logprobs is not None
                sample_temperature_top_logprobs_f32_rows_i32(
                    logits_ptr,
                    temperatures.ptr,
                    out_top_indices.ptr,
                    out_top_logprobs.ptr,
                    rows,
                    self.vocab_size,
                    requested_top,
                    threads=128,
                    stream=stream,
                    library=self.sampler_library,
                    runtime=self.runtime,
                )

        if restore_logits is not None:
            restore_logits()
        self._synchronize(stream)
        selected_ids = self._read_pointer(
            out_indices.ptr,
            np.int32,
            rows,
        )
        selected_logprobs = self._read_pointer(
            out_logprobs.ptr,
            np.float32,
            rows,
        )
        selected_logits = self._read_pointer(
            committed_values,
            np.float32,
            rows,
        )
        retained_counts = (
            None
            if retained is None
            else self._read_pointer(retained.ptr, np.int32, rows)
        )
        top_ids = (
            None
            if out_top_indices is None
            else self._read_pointer(
                out_top_indices.ptr,
                np.int32,
                rows * top_width,
            ).reshape(rows, top_width)
        )
        top_values = (
            None
            if out_top_logprobs is None
            else self._read_pointer(
                out_top_logprobs.ptr,
                np.float32,
                rows * top_width,
            ).reshape(rows, top_width)
        )

        # Validate the complete batch before building any externally visible
        # commit. In particular row 1 cannot advance row 0 and then raise.
        for token_id in selected_ids:
            self._validate_token(int(token_id))

        results: list[SampleResult] = []
        for row, params in enumerate(params_rows):
            token_id = int(selected_ids[row])
            top_pairs: list[tuple[int, float]] = []
            if requested_top > 0:
                assert top_ids is not None and top_values is not None
                for candidate_id, candidate_logprob in zip(
                    top_ids[row],
                    top_values[row],
                    strict=True,
                ):
                    candidate = int(candidate_id)
                    logprob = float(candidate_logprob)
                    if (
                        candidate < 0
                        or candidate >= self.vocab_size
                        or not np.isfinite(logprob)
                    ):
                        continue
                    top_pairs.append((candidate, logprob))
                    if len(top_pairs) >= requested_top:
                        break
            candidate_count = (
                int(retained_counts[row])
                if retained_counts is not None
                else (
                    min(top_k, self.vocab_size)
                    if top_k > 0
                    else self.vocab_size
                )
            )
            results.append(
                SampleResult(
                    token_id=token_id,
                    logit=float(selected_logits[row]),
                    logprob=float(selected_logprobs[row]),
                    mode=SamplingMode.GPU_SAMPLE,
                    candidate_count=max(1, candidate_count),
                    top_logprobs=tuple(top_pairs),
                    active_processors=active_processor_names(params),
                    fast_path_blockers=sampler_fast_path_blockers(params),
                )
            )
        # Publish only after all row validation/result construction succeeds.
        # D2D copies share the selection stream and complete before the staging
        # buffers can be reused or request histories are advanced.
        for destination, source, itemsize in (
            (out_indices_i64_ptr, committed_indices, DType.INT64.itemsize),
            (out_values_f32_ptr, committed_values, DType.FP32.itemsize),
        ):
            if destination is not None:
                self.runtime.memcpy_async(
                    int(destination), source, rows * itemsize,
                    MemcpyKind.DEVICE_TO_DEVICE, stream,
                )
        if out_indices_i64_ptr is not None or out_values_f32_ptr is not None:
            self._synchronize(stream)
        for state, result in zip(states, results, strict=True):
            state.prepare_for_selection()
            state.observe(result.token_id)
        scope = "bounded_topk" if top_k > 0 else (
            "full_vocab_filtered" if uses_filter else (
                "full_vocab_top_logprobs" if requested_top > 0 else "full_vocab_unfiltered"
            )
        )
        selection = self._variant_manifest["selections"][scope]
        self._last_selection = {"scope": scope, **selection, "rows": rows}
        return tuple(results)

    def _prepare_logits_rows(
        self,
        logits_ptr: int,
        params_rows: tuple[Any, ...],
        states: tuple[RowSamplingState, ...],
        *,
        grammar_masks: Sequence[Any] | None = None,
        stream: int,
    ) -> tuple[int, Any | None]:
        rows = len(params_rows)
        needs_processors = any(_needs_processors(params) for params in params_rows)
        grammar_mask_words: np.ndarray | None = None
        grammar_mask_indices: np.ndarray | None = None
        grammar_mask_words_per_row = 0
        if grammar_masks is not None:
            if len(grammar_masks) != rows:
                raise ValueError("grammar_masks must align with sampler rows")
            normalized: list[np.ndarray | None] = []
            for mask in grammar_masks:
                if mask is None:
                    normalized.append(None)
                    continue
                arr = np.ascontiguousarray(np.asarray(mask, dtype=np.uint32))
                if arr.ndim != 1 or arr.size == 0:
                    raise ValueError("grammar mask must be a non-empty 1-D uint32 array")
                if int(arr.size) * 32 < self.vocab_size:
                    raise ValueError("grammar mask words do not cover the vocabulary")
                if grammar_mask_words_per_row == 0:
                    grammar_mask_words_per_row = int(arr.size)
                elif int(arr.size) != grammar_mask_words_per_row:
                    raise ValueError("grammar mask word counts must match across rows")
                normalized.append(arr)
            if grammar_mask_words_per_row > 0:
                grammar_mask_words = np.zeros(
                    (rows, grammar_mask_words_per_row), dtype=np.uint32
                )
                indices = np.full((rows,), -1, dtype=np.int32)
                for row_index, arr in enumerate(normalized):
                    if arr is not None:
                        grammar_mask_words[row_index] = arr
                        indices[row_index] = row_index
                grammar_mask_words = grammar_mask_words.reshape(-1)
                grammar_mask_indices = indices
        if not needs_processors and grammar_mask_words is None:
            return int(logits_ptr), None

        library = self.sampler_library
        runtime = self.runtime
        grammar_mask_words_ptr = (
            None
            if grammar_mask_words is None
            else int(self._upload("grammar_mask_words_u32", grammar_mask_words).ptr)
        )
        grammar_mask_indices_ptr = (
            None
            if grammar_mask_indices is None
            else int(
                self._cached_upload(
                    ("grammar_mask_indices_i32", grammar_mask_indices.tobytes()),
                    grammar_mask_indices,
                ).ptr
            )
        )
        if not needs_processors:
            # Grammar-only rows skip the sparse processor metadata uploads.
            sample_logits = self._buffer(
                "grammar_sample_logits_f32",
                rows * self.vocab_size * DType.FP32.itemsize,
            )
            runtime.memcpy(
                int(sample_logits.ptr),
                int(logits_ptr),
                rows * self.vocab_size * DType.FP32.itemsize,
                MemcpyKind.DEVICE_TO_DEVICE,
            )
            apply_grammar_mask_f32_rows(
                int(sample_logits.ptr),
                grammar_mask_words_ptr,
                rows,
                self.vocab_size,
                grammar_mask_words_per_row,
                grammar_mask_indices_i32_ptr=grammar_mask_indices_ptr,
                threads=128,
                stream=stream,
                library=library,
                runtime=runtime,
            )
            return int(sample_logits.ptr), None

        bias_rows = tuple(
            normalize_logit_bias_pairs(getattr(params, "logit_bias", None))
            for params in params_rows
        )
        history_rows = tuple(
            tuple(
                (int(token), int(count))
                for token, count in sorted(state.history_counts().items())
                if 0 <= int(token) < self.vocab_size
            )
            for state in states
        )
        suppress_rows = tuple(_suppress_token_ids(params) for params in params_rows)
        for bias_pairs in bias_rows:
            for token_id, _bias in bias_pairs:
                self._validate_token(token_id, field="logit_bias token id")
        for suppress_ids in suppress_rows:
            for token_id in suppress_ids:
                self._validate_token(token_id, field="suppress_token_ids token id")

        min_tokens = np.asarray(
            [int(getattr(params, "min_tokens", 0)) for params in params_rows],
            dtype=np.int32,
        )
        eos_token_ids = np.full((rows,), -1, dtype=np.int32)
        for row, (params, minimum) in enumerate(zip(params_rows, min_tokens, strict=True)):
            if int(minimum) <= 0:
                continue
            raw_eos = getattr(params, "eos_token_id", None)
            if raw_eos is None:
                raise ValueError("min_tokens requires eos_token_id")
            eos_token_ids[row] = int(raw_eos)
            self._validate_token(
                int(eos_token_ids[row]),
                field="eos_token_id",
            )

        bias_offsets, bias_ids, bias_values = _flatten_pairs(bias_rows, np.float32)
        history_offsets, history_ids, history_counts = _flatten_pairs(
            history_rows,
            np.int32,
        )
        suppress_offsets, suppress_ids = _flatten_ids(suppress_rows)
        bias_offsets_buf = self._cached_upload(
            ("bias_offsets_i32", bias_offsets.tobytes()),
            bias_offsets,
        )
        history_offsets_buf = self._upload(
            "history_offsets_i32",
            history_offsets,
        )
        suppress_offsets_buf = self._cached_upload(
            ("suppress_offsets_i32", suppress_offsets.tobytes()),
            suppress_offsets,
        )
        bias_ids_buf = (
            None
            if bias_ids.size == 0
            else self._cached_upload(("bias_ids_i32", bias_ids.tobytes()), bias_ids)
        )
        bias_values_buf = (
            None
            if bias_values.size == 0
            else self._cached_upload(
                ("bias_values_f32", bias_values.tobytes()),
                bias_values,
            )
        )
        history_ids_buf = (
            None
            if history_ids.size == 0
            else self._upload("history_ids_i32", history_ids)
        )
        history_counts_buf = (
            None
            if history_counts.size == 0
            else self._upload("history_counts_i32", history_counts)
        )
        suppress_ids_buf = (
            None
            if suppress_ids.size == 0
            else self._cached_upload(
                ("suppress_ids_i32", suppress_ids.tobytes()),
                suppress_ids,
            )
        )
        repetition = np.asarray(
            [float(getattr(params, "repetition_penalty", 1.0)) for params in params_rows],
            dtype=np.float32,
        )
        presence = np.asarray(
            [float(getattr(params, "presence_penalty", 0.0)) for params in params_rows],
            dtype=np.float32,
        )
        frequency = np.asarray(
            [float(getattr(params, "frequency_penalty", 0.0)) for params in params_rows],
            dtype=np.float32,
        )
        repetition_buf = self._cached_upload(
            ("repetition_f32", repetition.tobytes()),
            repetition,
        )
        presence_buf = self._cached_upload(
            ("presence_f32", presence.tobytes()),
            presence,
        )
        frequency_buf = self._cached_upload(
            ("frequency_f32", frequency.tobytes()),
            frequency,
        )
        has_min_tokens = bool(np.any(min_tokens > 0))
        min_tokens_buf = (
            self._cached_upload(("min_tokens_i32", min_tokens.tobytes()), min_tokens)
            if has_min_tokens
            else None
        )
        eos_buf = (
            self._cached_upload(("eos_token_ids_i32", eos_token_ids.tobytes()), eos_token_ids)
            if has_min_tokens
            else None
        )
        step_indices = np.asarray(
            [int(state.step_index) for state in states],
            dtype=np.uint64,
        )
        step_buf = (
            self._upload("step_indices_u64", step_indices)
            if has_min_tokens
            else None
        )
        saved_bias_buf = (
            self._buffer("processor_saved_bias_f32", int(bias_ids.size) * DType.FP32.itemsize)
            if bias_ids.size > 0
            else None
        )
        saved_history_buf = (
            self._buffer(
                "processor_saved_history_f32",
                int(history_ids.size) * DType.FP32.itemsize,
            )
            if history_ids.size > 0
            else None
        )
        saved_suppress_buf = (
            self._buffer(
                "processor_saved_suppress_f32",
                int(suppress_ids.size) * DType.FP32.itemsize,
            )
            if suppress_ids.size > 0
            else None
        )
        saved_eos_buf = (
            self._buffer("processor_saved_eos_f32", rows * DType.FP32.itemsize)
            if has_min_tokens
            else None
        )
        bias_offsets_ptr = int(bias_offsets_buf.ptr)
        bias_ids_ptr = None if bias_ids_buf is None else int(bias_ids_buf.ptr)
        bias_values_ptr = None if bias_values_buf is None else int(bias_values_buf.ptr)
        saved_bias_ptr = None if saved_bias_buf is None else int(saved_bias_buf.ptr)
        history_offsets_ptr = int(history_offsets_buf.ptr)
        history_ids_ptr = None if history_ids_buf is None else int(history_ids_buf.ptr)
        history_counts_ptr = (
            None if history_counts_buf is None else int(history_counts_buf.ptr)
        )
        saved_history_ptr = (
            None if saved_history_buf is None else int(saved_history_buf.ptr)
        )
        suppress_offsets_ptr = int(suppress_offsets_buf.ptr)
        suppress_ids_ptr = None if suppress_ids_buf is None else int(suppress_ids_buf.ptr)
        saved_suppress_ptr = (
            None if saved_suppress_buf is None else int(saved_suppress_buf.ptr)
        )
        min_tokens_ptr = None if min_tokens_buf is None else int(min_tokens_buf.ptr)
        eos_ptr = None if eos_buf is None else int(eos_buf.ptr)
        step_ptr = None if step_buf is None else int(step_buf.ptr)
        saved_eos_ptr = None if saved_eos_buf is None else int(saved_eos_buf.ptr)
        logits_ptr_int = int(logits_ptr)
        # Grammar masks overwrite disallowed logits in place. Sample from a
        # workspace copy so the caller's raw logits stay untouched without
        # having to save every disallowed vocabulary entry.
        copied_for_grammar = grammar_mask_words is not None
        if copied_for_grammar:
            sample_logits = self._buffer(
                "grammar_sample_logits_f32",
                rows * self.vocab_size * DType.FP32.itemsize,
            )
            runtime.memcpy(
                int(sample_logits.ptr),
                logits_ptr_int,
                rows * self.vocab_size * DType.FP32.itemsize,
                MemcpyKind.DEVICE_TO_DEVICE,
            )
            logits_ptr_int = int(sample_logits.ptr)

        apply_processors_inplace_f32_rows(
            logits_ptr_int,
            bias_offsets_ptr,
            bias_ids_ptr,
            bias_values_ptr,
            saved_bias_ptr,
            history_offsets_ptr,
            history_ids_ptr,
            history_counts_ptr,
            saved_history_ptr,
            int(repetition_buf.ptr),
            int(presence_buf.ptr),
            int(frequency_buf.ptr),
            rows,
            self.vocab_size,
            suppress_offsets_i32_ptr=suppress_offsets_ptr,
            suppress_token_ids_i32_ptr=suppress_ids_ptr,
            saved_suppress_values_f32_ptr=saved_suppress_ptr,
            min_tokens_i32_ptr=min_tokens_ptr,
            eos_token_ids_i32_ptr=eos_ptr,
            step_indices_u64_ptr=step_ptr,
            saved_eos_values_f32_ptr=saved_eos_ptr,
            grammar_mask_words_u32_ptr=grammar_mask_words_ptr,
            grammar_mask_indices_i32_ptr=grammar_mask_indices_ptr,
            grammar_mask_words_per_row=grammar_mask_words_per_row,
            threads=128,
            stream=stream,
            library=library,
            runtime=runtime,
        )

        def restore_logits() -> None:
            restore_processors_inplace_f32_rows(
                logits_ptr_int,
                bias_offsets_ptr,
                bias_ids_ptr,
                saved_bias_ptr,
                history_offsets_ptr,
                history_ids_ptr,
                saved_history_ptr,
                rows,
                self.vocab_size,
                suppress_offsets_i32_ptr=suppress_offsets_ptr,
                suppress_token_ids_i32_ptr=suppress_ids_ptr,
                saved_suppress_values_f32_ptr=saved_suppress_ptr,
                min_tokens_i32_ptr=min_tokens_ptr,
                eos_token_ids_i32_ptr=eos_ptr,
                step_indices_u64_ptr=step_ptr,
                saved_eos_values_f32_ptr=saved_eos_ptr,
                threads=128,
                stream=stream,
                library=library,
                runtime=runtime,
            )

        if copied_for_grammar:
            return logits_ptr_int, None
        has_saved_sparse_values = any(
            saved is not None
            for saved in (
                saved_bias_buf,
                saved_history_buf,
                saved_suppress_buf,
                saved_eos_buf,
            )
        )
        return logits_ptr_int, (restore_logits if has_saved_sparse_values else None)

    def _alloc(self, nbytes: int) -> DeviceBuffer:
        buffer = malloc(max(4, int(nbytes)), runtime=self.runtime)
        self._buffers.append(buffer)
        return buffer

    def _retire_buffer(self, buffer: DeviceBuffer) -> None:
        try:
            self._buffers.remove(buffer)
        except ValueError:
            pass
        self._retired_buffers.append(buffer)

    def _release_retired(self) -> None:
        for buffer in self._retired_buffers:
            free(buffer, runtime=self.runtime)
        self._retired_buffers.clear()

    def _buffer(self, name: str, nbytes: int) -> DeviceBuffer:
        required = max(4, int(nbytes))
        current = self._named_buffers.get(name)
        if current is None or int(current.nbytes) < required:
            if current is None:
                capacity = max(required, _MIN_REUSABLE_BUFFER_BYTES)
            else:
                capacity = max(required, int(current.nbytes) * 2)
                self._retire_buffer(current)
            current = self._alloc(capacity)
            self._named_buffers[name] = current
        return current

    def _upload(self, name: str, array: np.ndarray) -> DeviceBuffer:
        host = np.ascontiguousarray(array)
        buffer = self._buffer(name, int(host.nbytes))
        copy_host_array_to_device(
            buffer,
            host,
            int(host.nbytes),
            runtime=self.runtime,
        )
        return buffer

    def _cached_upload(
        self,
        prefix: tuple[Any, ...],
        array: np.ndarray,
    ) -> DeviceBuffer:
        host = np.ascontiguousarray(array)
        key = (
            *prefix,
            str(host.dtype),
            tuple(int(dim) for dim in host.shape),
            host.tobytes(),
        )
        buffer = self._cached_uploads.get(key)
        if buffer is not None:
            # Refresh insertion order so pruning evicts the least recently used.
            del self._cached_uploads[key]
            self._cached_uploads[key] = buffer
            return buffer
        buffer = self._alloc(int(host.nbytes))
        copy_host_array_to_device(
            buffer,
            host,
            int(host.nbytes),
            runtime=self.runtime,
        )
        self._cached_uploads[key] = buffer
        self._cached_upload_bytes += int(buffer.nbytes)
        return buffer

    def _prune_cached_uploads(self) -> None:
        while self._cached_uploads and (
            len(self._cached_uploads) > _CACHED_UPLOAD_MAX_ENTRIES
            or self._cached_upload_bytes > _CACHED_UPLOAD_MAX_BYTES
        ):
            oldest = next(iter(self._cached_uploads))
            buffer = self._cached_uploads.pop(oldest)
            self._cached_upload_bytes -= int(buffer.nbytes)
            self._retire_buffer(buffer)

    def _read_pointer(
        self,
        ptr: int,
        dtype: Any,
        count: int,
    ) -> np.ndarray:
        host = np.empty((int(count),), dtype=dtype)
        copy_device_to_host(
            host_array_ptr(host),
            DeviceBuffer(int(ptr), int(host.nbytes)),
            int(host.nbytes),
            runtime=self.runtime,
        )
        return host

    def _synchronize(self, stream: int) -> None:
        if int(stream):
            self.runtime.stream_synchronize(int(stream))
        else:
            self.runtime.device_synchronize()

    def _validate_token(self, token_id: int, *, field: str = "token id") -> None:
        token = int(token_id)
        if token < 0 or token >= self.vocab_size:
            raise ValueError(
                f"{field} {token} is outside vocab size {self.vocab_size}"
            )


class NativeSamplerChainWorkspace(NativeSamplerWorkspace):
    """Graph-owned target draws using the same sorted sampler as native AR.

    Drafts are deterministic. Comparing each draft with its independently drawn
    target token implements acceptance p(draft); a mismatch already has the
    residual law p(token | token != draft). No second rejection sampler is needed.
    Only committed tokens advance the caller's counter; this owner never mutates
    request state, including for rejected lookahead rows or rolled-back cycles.
    """

    def __init__(self, *, runtime: HipRuntime, vocab_size: int, rows: int, sampler_library: Any):
        super().__init__(runtime=runtime, vocab_size=vocab_size, sampler_library=sampler_library)
        if rows < 1:
            raise ValueError("chain rows must be positive")
        self.rows = int(rows)
        try:
            self._chain_scratch = self._buffer(
                "chain_scratch", fast_sampler_scratch_bytes(self.rows, self.vocab_size),
            )
            self._chain_temperatures = self._buffer("chain_temperatures", self.rows * 4)
            self._chain_top_ps = self._buffer("chain_top_ps", self.rows * 4)
            self._chain_min_ps = self._buffer("chain_min_ps", self.rows * 4)
            self._chain_seeds = self._buffer("chain_seeds", self.rows * 8)
        except Exception:
            self.close()
            raise

    def stage(self, inputs: Any) -> None:
        if self.closed:
            raise RuntimeError("native chain workspace is closed")
        if int(getattr(inputs, "rows", self.rows)) != self.rows:
            raise ValueError("native chain inputs do not match captured rows")
        params = inputs.params
        if (
            not supports_native_gpu_sampling(params)
            or _needs_processors(params)
            or int(getattr(params, "top_k", 0)) != 0
        ):
            raise NotImplementedError("captured native chain needs full-vocabulary sampling without processors")
        seeds = native_chain_seeds(int(inputs.seed), int(inputs.step_index), self.rows)
        for name, value in (
            ("chain_temperatures", params.temperature),
            ("chain_top_ps", getattr(params, "top_p", 1.0)),
            ("chain_min_ps", getattr(params, "min_p", 0.0)),
        ):
            self._upload(name, np.full(self.rows, value, dtype=np.float32))
        self._upload("chain_seeds", seeds)

    def enqueue(self, logits_ptr: int, output_ptr: int, *, stream: int = 0) -> None:
        if self.closed:
            raise RuntimeError("native chain workspace is closed")
        sample_sorted_f32_rows_i32(
            logits_ptr, self._chain_temperatures.ptr, self._chain_top_ps.ptr,
            self._chain_min_ps.ptr, self._chain_seeds.ptr, output_ptr, None, None,
            self.rows, self.vocab_size,
            scratch_ptr=self._chain_scratch.ptr,
            scratch_bytes=self._chain_scratch.nbytes,
            step_index=0, stream=stream, library=self.sampler_library, runtime=self.runtime,
        )


def _flatten_pairs(
    rows: Sequence[Sequence[tuple[int, Any]]],
    value_dtype: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    offsets = [0]
    token_ids: list[int] = []
    values: list[Any] = []
    for pairs in rows:
        token_ids.extend(int(token_id) for token_id, _value in pairs)
        values.extend(value for _token_id, value in pairs)
        offsets.append(len(token_ids))
    return (
        np.asarray(offsets, dtype=np.int32),
        np.asarray(token_ids, dtype=np.int32),
        np.asarray(values, dtype=value_dtype),
    )


def _flatten_ids(
    rows: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray]:
    offsets = [0]
    token_ids: list[int] = []
    for row in rows:
        token_ids.extend(int(token_id) for token_id in row)
        offsets.append(len(token_ids))
    return (
        np.asarray(offsets, dtype=np.int32),
        np.asarray(token_ids, dtype=np.int32),
    )


def _suppress_token_ids(params: Any) -> tuple[int, ...]:
    raw_ids = getattr(params, "suppress_token_ids", None)
    if raw_ids is None:
        raw_ids = getattr(params, "suppress_tokens", ())
    return tuple(int(token) for token in (raw_ids or ()))


def _needs_processors(params: Any) -> bool:
    return bool(
        normalize_logit_bias_pairs(getattr(params, "logit_bias", None))
        or _suppress_token_ids(params)
        or int(getattr(params, "min_tokens", 0)) > 0
        or float(getattr(params, "repetition_penalty", 1.0)) != 1.0
        or float(getattr(params, "presence_penalty", 0.0)) != 0.0
        or float(getattr(params, "frequency_penalty", 0.0)) != 0.0
    )
