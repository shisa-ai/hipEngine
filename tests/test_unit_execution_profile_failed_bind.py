"""A generator whose profile bind fails is closed before the error propagates.

The factory has already materialized the generator's resident weights and
device state when the binder runs. Dropping a half-bound generator leaks that
engine; the next load in the process then starts from a corrupted runtime.
"""

import pytest

from hipengine.execution_profiles import (
    ExecutionProfile,
    RuntimeProfilePlan,
    VariantSelection,
    register_runtime_profile_plan,
    resolve_runtime_profile,
)
from hipengine.kernels.registry import KernelKey, register

_KEY = dict(model="failed_bind_test", backend="failed_bind_backend", quant="failed_bind_quant")


def _resolved(binder):
    register(
        KernelKey(backend=_KEY["backend"], layer="linear", quant=_KEY["quant"], variant="strict"),
        lambda: None,
        replace=True,
    )
    register_runtime_profile_plan(
        **_KEY,
        profile="strict",
        plan=RuntimeProfilePlan(
            selections=(VariantSelection("linear", "all", "strict", "strict"),),
            kv_policy="bf16",
            graph_policy="none",
            binder=binder,
        ),
        replace=True,
    )
    return resolve_runtime_profile(**_KEY, profile=ExecutionProfile.STRICT)


class _Generator:
    def __init__(self, fail_close: bool = False) -> None:
        self.closed = 0
        self.fail_close = fail_close

    def close(self) -> None:
        self.closed += 1
        if self.fail_close:
            raise OSError("close failed")


def _failing_binder(generator, resolved) -> None:
    raise RuntimeError("bind failed")


def test_a_failed_bind_closes_the_constructed_generator() -> None:
    made: list[_Generator] = []

    def factory(**kwargs):
        made.append(_Generator())
        return made[-1]

    with pytest.raises(RuntimeError, match="bind failed"):
        _resolved(_failing_binder).construct_generator(factory)

    assert len(made) == 1 and made[0].closed == 1


def test_a_failing_close_keeps_the_bind_error_and_notes_it() -> None:
    generator = _Generator(fail_close=True)

    with pytest.raises(RuntimeError, match="bind failed") as caught:
        _resolved(_failing_binder).construct_generator(lambda **kwargs: generator)

    assert generator.closed == 1
    assert any("close after the failed bind also failed" in note for note in caught.value.__notes__)


def test_a_generator_without_close_still_reports_the_bind_error() -> None:
    with pytest.raises(RuntimeError, match="bind failed"):
        _resolved(_failing_binder).construct_generator(lambda **kwargs: object())


def test_a_successful_bind_leaves_the_generator_open_and_publishes_metadata() -> None:
    generator = _resolved(lambda generator, resolved: None).construct_generator(
        lambda **kwargs: _Generator()
    )

    assert generator.closed == 0
    assert generator.execution_profile == "strict"
