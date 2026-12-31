"""Resolved legacy cached-prefill choices, separate from package role maps."""

from dataclasses import dataclass

from hipengine.kernels.backends import backend_package_capability


@dataclass(frozen=True)
class LagunaCachedPrefillPolicy:
    kv_preappend: bool
    cached_meta: bool
    global_qrow6: bool
    dense_initial: bool


def resolve_laguna_cached_prefill_policy(
    backend: str, *, policy: LagunaCachedPrefillPolicy | None = None,
    kv_preappend: bool | None = None,
    cached_meta: bool | None = None, global_qrow6: bool | None = None,
    dense_initial: bool | None = None,
) -> LagunaCachedPrefillPolicy:
    """Resolve independent legacy choices without modifying role substitutions."""
    requested = {
        "kv_preappend": kv_preappend, "cached_meta": cached_meta,
        "global_qrow6": global_qrow6, "dense_initial": dense_initial,
    }
    if policy is not None:
        if not isinstance(policy, LagunaCachedPrefillPolicy):
            raise TypeError("cached prefill policy must be LagunaCachedPrefillPolicy")
        if any(value is not None for value in requested.values()):
            raise ValueError("cached prefill policy cannot be combined with legacy overrides")
        return policy
    return LagunaCachedPrefillPolicy(**{
        name: bool(backend_package_capability(
            backend, "LAGUNA_PREFILL_" + name.upper(), False,
        ) if value is None else value)
        for name, value in requested.items()
    })


# The bounded route costs a tile of 128 rows even for fewer. Behind no history the
# routes for the first 512 tokens are as fast.
BOUNDED_MIN_ROWS = 4
BOUNDED_MIN_CONTEXT = 512


@dataclass(frozen=True)
class LagunaLongAttentionPolicy:
    enabled: bool
    bounded: bool


def resolve_laguna_long_attention_policy(
    backend: str, *, policy: LagunaLongAttentionPolicy | None = None,
    enabled: bool | None = None, bounded: bool | None = None,
) -> LagunaLongAttentionPolicy:
    if policy is not None:
        if not isinstance(policy, LagunaLongAttentionPolicy):
            raise TypeError("long attention policy must be LagunaLongAttentionPolicy")
        if enabled is not None or bounded is not None:
            raise ValueError("long attention policy cannot be combined with legacy overrides")
        return policy
    return LagunaLongAttentionPolicy(
        bool(backend_package_capability(backend, "LAGUNA_PREFILL_LONG_ATTENTION_HIPBLASLT", False)
             if enabled is None else enabled),
        bool(backend_package_capability(backend, "LAGUNA_PREFILL_BLOCK_ATTENTION_HIPBLASLT", False)
             if bounded is None else bounded),
    )


def select_laguna_long_attention_route(
    *, enabled: bool, bounded: bool, short_route: bool, full_attention: bool,
    rows: int, start: int, context_length: int, q_heads: int, kv_heads: int,
    head_dim: int,
) -> str | None:
    """Select bounded or full-score execution without conflating their owners.

    The bounded route takes any rows behind any history. The full-score route
    takes one tile of 128 that ends on a multiple of 128.
    """
    if (
        not enabled or short_route or not full_attention
        or start < 0 or start + rows > context_length
        or (q_heads, kv_heads, head_dim) != (48, 8, 128)
    ):
        return None
    if bounded:
        fits = BOUNDED_MIN_ROWS <= rows <= 2_048 and start + rows > BOUNDED_MIN_CONTEXT
        return "bounded" if fits else None
    return "full_score" if rows == 128 and start >= 4_096 and start % 128 == 0 else None
