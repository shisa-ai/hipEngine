"""Admission-aware Qwen4Exp context capacity, independent of QSA selection budget."""
from collections.abc import Callable
from dataclasses import replace

from hipengine.loading.qwen4_exp_materialize import (
    Qwen4ExpMemoryAdmissionPlan,
    Qwen4ExpResidencyPlan,
    plan_qwen4_exp_memory_admission,
)
from hipengine.loading.qwen4_exp_scratch import (
    dense_unpack_nbytes,
    qwen4_exp_qsa_wmma_nbytes,
    qwen4_exp_scratch_breakdown,
    qwen4_exp_wide_f16_activation_nbytes,
)


#: Device memory left for what the plan does not list: captured command
#: streams, verification and snapshot buffers, and the batch runner's step
#: buffers. Measured at 0.8 GiB for one request and a DFlash2 drafter.
RUNTIME_RESERVE_BYTES = 1024**3
#: Driver state and code objects, in use before a batch pool is sized.
DRIVER_BYTES = 640 * 1024**2
#: What a batch pool leaves free for buffers that the first requests create.
POOL_RESERVE_BYTES = 704 * 1024**2
#: The least K/V pool that several request slots share, above their index state.
SHARED_POOL_BYTES = 1024**3


def qwen4_exp_lazy_scratch_bytes(config, *, context_tokens: int, prefill_chunk_size: int) -> int:
    """Prefill scratch of one runner that its first long prompt allocates."""

    sizes = dict(context_tokens=context_tokens, prefill_chunk_size=prefill_chunk_size)
    return (qwen4_exp_wide_f16_activation_nbytes(config, **sizes)
            + qwen4_exp_qsa_wmma_nbytes(config, **sizes) + dense_unpack_nbytes(config))


def resolve_qwen4_exp_context(
    residency: Qwen4ExpResidencyPlan, *, available_device_bytes: int,
    requested_context: int | None = None, native_context_length: int | None = None,
    resident_capacity: int = 1, scratch_bytes_per_runner: int | None = None,
    reserve_bytes: int = RUNTIME_RESERVE_BYTES,
    prefill_chunk_size: int | None = None,
    kv_storage: str = "bf16",
    extra_device_bytes: Callable[[int], int] | None = None,
) -> Qwen4ExpMemoryAdmissionPlan:
    """Admit ``requested_context``, or find the largest context that fits.

    The scratch is computed from the prefill chunk. Without a chunk it is a
    flat 4 GiB per runner. ``extra_device_bytes`` adds what else the caller
    will load at a given context, such as a drafter.
    """

    if scratch_bytes_per_runner is None:
        scratch_bytes_per_runner = 4 * 1024**3 if prefill_chunk_size is None else 0
    native = min(residency.config.context_length,
                 residency.config.context_length if native_context_length is None else int(native_context_length))
    if native <= 0 or resident_capacity <= 0:
        raise ValueError("native context and resident capacity must be positive")
    minimum = residency.config.qsa_compression_ratio
    if native < minimum:
        raise ValueError("native context must contain one QSA compression block")
    if scratch_bytes_per_runner < 0 or (prefill_chunk_size is not None and prefill_chunk_size <= 0):
        raise ValueError("scratch floor must be nonnegative and chunk size positive")

    def admission(context):
        scratch = scratch_bytes_per_runner
        if prefill_chunk_size is not None:
            mandatory = sum(qwen4_exp_scratch_breakdown(
                residency.config, context_tokens=context,
                prefill_chunk_size=prefill_chunk_size).values())
            # Reserve the lazy owners even when a later profile disables them.
            scratch = max(scratch, mandatory + qwen4_exp_lazy_scratch_bytes(
                residency.config, context_tokens=context,
                prefill_chunk_size=prefill_chunk_size))
        extra = 0 if extra_device_bytes is None else int(extra_device_bytes(context))
        plan = plan_qwen4_exp_memory_admission(
            residency,available_device_bytes=available_device_bytes,
            context_tokens=context,resident_capacity=resident_capacity,
            scratch_bytes=scratch*resident_capacity,reserve_bytes=reserve_bytes+extra)
        # The logical memory planner omits the runner's physical 256-token KV page tail.
        kv = ((context+255)//256*256)*residency.config.kv_bytes_per_token(kv_storage)*resident_capacity
        return replace(plan,kv_bytes=kv,required_bytes=plan.required_bytes+kv-plan.kv_bytes)

    if requested_context is not None:
        requested = int(requested_context)
        if not minimum <= requested <= native:
            raise ValueError(f"Qwen4Exp allocated context must be within {minimum}..{native}")
        plan = admission(requested)
        if not plan.passed:
            raise MemoryError(
                f"Qwen4Exp context {requested} at c{resident_capacity} needs "
                f"{plan.required_bytes} bytes including reserve; available {available_device_bytes}")
        return plan
    if not admission(minimum).passed:
        raise MemoryError("Qwen4Exp weights, resident scratch and reserve do not fit even minimum context")
    low,high = minimum,native
    while low < high:
        mid = (low+high+1)//2
        if admission(mid).passed:
            low = mid
        else:
            high = mid-1
    return admission(low)
