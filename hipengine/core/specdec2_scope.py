"""Request-local SPECDEC2 execution scopes shared by adapters and kernels."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Iterator


@dataclass(frozen=True, slots=True)
class PhysicalTargetArithmeticPlan:
    """Cold-resolved arithmetic choices for one physical target owner."""

    disable_f32_residual: bool = False
    pairreuse: bool = False
    exact_linear: bool = False


_q4_t16_physical_extra_rowtiles: ContextVar[bool] = ContextVar(
    "q4_t16_physical_extra_rowtiles",
    default=False,
)
_target_verifier_active_slots: ContextVar[int] = ContextVar(
    "target_verifier_active_slots",
    default=0,
)
_single_native_verifier: ContextVar[bool] = ContextVar(
    "single_native_verifier", default=False,
)
_q5_t16_physical_rowtile: ContextVar[bool] = ContextVar(
    "q5_t16_physical_rowtile",
    default=False,
)
_q6_t16_physical_rowtile: ContextVar[bool] = ContextVar(
    "q6_t16_physical_rowtile",
    default=False,
)
_q6_t16_physical_mixed_rowtiles: ContextVar[bool] = ContextVar(
    "q6_t16_physical_mixed_rowtiles",
    default=False,
)
_physical_exact_rowtiles: ContextVar[bool] = ContextVar(
    "physical_exact_rowtiles",
    default=False,
)
_physical_target_arithmetic: ContextVar[PhysicalTargetArithmeticPlan] = ContextVar(
    "physical_target_arithmetic",
    default=PhysicalTargetArithmeticPlan(),
)


@contextlib.contextmanager
def physical_target_arithmetic_session(plan: PhysicalTargetArithmeticPlan) -> Iterator[None]:
    """Bind a resolved physical target plan for one verifier call."""

    token = _physical_target_arithmetic.set(plan)
    try:
        yield
    finally:
        _physical_target_arithmetic.reset(token)


@contextlib.contextmanager
def q4_t16_physical_extra_rowtiles_session(enabled: bool) -> Iterator[None]:
    """Select production-qualified extra Q4 rowtiles for one physical target."""

    token = _q4_t16_physical_extra_rowtiles.set(bool(enabled))
    try:
        yield
    finally:
        _q4_t16_physical_extra_rowtiles.reset(token)


def q4_t16_physical_extra_rowtiles_enabled() -> bool:
    """Return whether the current target selected its production extra rowtiles."""

    return bool(_q4_t16_physical_extra_rowtiles.get())


@contextlib.contextmanager
def target_verifier_active_slots_session(active_slots: int) -> Iterator[None]:
    """Publish live request geometry for one packed target-verifier call."""

    slots = int(active_slots)
    if slots < 0:
        raise ValueError("target verifier active slots must be non-negative")
    token = _target_verifier_active_slots.set(slots)
    try:
        yield
    finally:
        _target_verifier_active_slots.reset(token)


def target_verifier_active_slots() -> int:
    """Return the live request count for the current packed target call."""

    return int(_target_verifier_active_slots.get())


@contextlib.contextmanager
def single_native_verifier_session(enabled: bool) -> Iterator[None]:
    """Publish native single-request verification to backend launchers."""

    token = _single_native_verifier.set(enabled)
    try:
        yield
    finally:
        _single_native_verifier.reset(token)


def single_native_verifier_enabled() -> bool:
    return _single_native_verifier.get()


@contextlib.contextmanager
def q5_t16_physical_rowtile_session(enabled: bool) -> Iterator[None]:
    """Select the production-qualified Q5 rows6 physical target rowtile."""

    token = _q5_t16_physical_rowtile.set(bool(enabled))
    try:
        yield
    finally:
        _q5_t16_physical_rowtile.reset(token)


def q5_t16_physical_rowtile_enabled() -> bool:
    """Return whether the current physical target selected the Q5 rowtile."""

    return bool(_q5_t16_physical_rowtile.get())


@contextlib.contextmanager
def q6_t16_physical_rowtile_session(enabled: bool) -> Iterator[None]:
    """Select the production-qualified Q6 rows6 physical target rowtile."""

    token = _q6_t16_physical_rowtile.set(bool(enabled))
    try:
        yield
    finally:
        _q6_t16_physical_rowtile.reset(token)


def q6_t16_physical_rowtile_enabled() -> bool:
    """Return whether the current physical target selected the Q6 rowtile."""

    return bool(_q6_t16_physical_rowtile.get())


@contextlib.contextmanager
def q6_t16_physical_mixed_rowtiles_session(enabled: bool) -> Iterator[None]:
    """Select measured mixed R8/R6 chunks for one physical Q6 target."""

    token = _q6_t16_physical_mixed_rowtiles.set(bool(enabled))
    try:
        yield
    finally:
        _q6_t16_physical_mixed_rowtiles.reset(token)


def q6_t16_physical_mixed_rowtiles_enabled() -> bool:
    """Return whether this target selected mixed Q6 rowtile chunks."""

    return bool(_q6_t16_physical_mixed_rowtiles.get())


@contextlib.contextmanager
def physical_exact_rowtiles_session(enabled: bool) -> Iterator[None]:
    """Admit independently screened exact-row physical target rowtiles."""

    token = _physical_exact_rowtiles.set(bool(enabled))
    try:
        yield
    finally:
        _physical_exact_rowtiles.reset(token)


def physical_exact_rowtiles_enabled() -> bool:
    """Return whether this physical target selected exact-row rowtiles."""

    return bool(_physical_exact_rowtiles.get())


@contextlib.contextmanager
def moe_physical_c2_numerics_session(enabled: bool) -> Iterator[None]:
    """Select the independently gated packed-MoE C2 numerical boundary."""

    with physical_target_arithmetic_session(replace(
        _physical_target_arithmetic.get(), disable_f32_residual=bool(enabled),
    )):
        yield


def moe_physical_c2_f32_residual_disabled() -> bool:
    """Return whether packed MoE C2 replaces the C1 F32-residual diagnostic."""

    return _physical_target_arithmetic.get().disable_f32_residual


@contextlib.contextmanager
def moe_physical_c2_pairreuse_session(enabled: bool) -> Iterator[None]:
    """Select independently qualified R5/R6 MoE target weight reuse."""

    with physical_target_arithmetic_session(replace(
        _physical_target_arithmetic.get(), pairreuse=bool(enabled),
    )):
        yield


def moe_physical_c2_pairreuse_enabled() -> bool:
    """Return whether the current physical MoE C2 target selected pair reuse."""

    return _physical_target_arithmetic.get().pairreuse


@contextlib.contextmanager
def moe_physical_c2_exact_linear_session(enabled: bool) -> Iterator[None]:
    """Select the strict row-exact linear owner for one MoE physical C2 target."""

    with physical_target_arithmetic_session(replace(
        _physical_target_arithmetic.get(), exact_linear=bool(enabled),
    )):
        yield


def moe_physical_c2_exact_linear_enabled() -> bool:
    """Return whether packed MoE C2 uses row-exact linear layers."""

    return _physical_target_arithmetic.get().exact_linear


__all__ = [
    "PhysicalTargetArithmeticPlan",
    "physical_target_arithmetic_session",
    "moe_physical_c2_exact_linear_enabled",
    "moe_physical_c2_exact_linear_session",
    "moe_physical_c2_f32_residual_disabled",
    "moe_physical_c2_numerics_session",
    "moe_physical_c2_pairreuse_enabled",
    "moe_physical_c2_pairreuse_session",
    "physical_exact_rowtiles_enabled",
    "physical_exact_rowtiles_session",
    "q4_t16_physical_extra_rowtiles_enabled",
    "q4_t16_physical_extra_rowtiles_session",
    "q5_t16_physical_rowtile_enabled",
    "q5_t16_physical_rowtile_session",
    "q6_t16_physical_mixed_rowtiles_enabled",
    "q6_t16_physical_mixed_rowtiles_session",
    "q6_t16_physical_rowtile_enabled",
    "q6_t16_physical_rowtile_session",
    "single_native_verifier_enabled",
    "single_native_verifier_session",
    "target_verifier_active_slots",
    "target_verifier_active_slots_session",
]
