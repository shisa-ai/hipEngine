"""MoE GGUF NextN drafting: the shared adapter with the MoE target's arithmetic."""

from __future__ import annotations

from dataclasses import replace
from typing import Any


def create_qwen35_gguf_moe_mtp2_adapter(
    owner: Any,
    **kwargs: Any,
) -> Any:
    """Bind the shared NextN adapter to the MoE target's arithmetic, at any width."""

    from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter

    adapter = Qwen35GGUFMTP2Adapter(owner, **kwargs)
    # Confidence-chosen depth measured slower on the MoE target (-1.4%, 2026-12-17).
    adapter.confident_extra_drafts = 0
    # Dense production rowtile arithmetic is independently qualified and must
    # not transfer to the MoE target. Prompt normalization and the packed C2
    # target numerical boundary are qualified in the MoE campaign instead.
    adapter.physical_target_rows = replace(
        adapter.physical_target_rows,
        extra_q4_rowtiles=False,
        q5_rowtiles=False,
        q6_rowtiles=False,
    )
    adapter.production_physical_extra_rowtiles = adapter.physical_target_rows.extra_q4_rowtiles
    adapter.production_physical_q5_rowtile = adapter.physical_target_rows.q5_rowtiles
    adapter.production_physical_q6_rowtile = adapter.physical_target_rows.q6_rowtiles
    from hipengine.core.specdec2_scope import PhysicalTargetArithmeticPlan

    adapter.physical_target_arithmetic = (
        adapter.physical_target_plan.arithmetic
        if adapter.physical_target_plan is not None else getattr(
            owner.generator,
            "physical_target_arithmetic",
            PhysicalTargetArithmeticPlan(True, True, True),
        )
    )
    adapter.target_key = "qwen_moe_gguf"
    adapter.provider_key = "qwen_nextn_moe"
    adapter.policy_prefix = "moe-nextn"
    return adapter


__all__ = [
    "create_qwen35_gguf_moe_mtp2_adapter",
]
