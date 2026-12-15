"""A withheld profile plan is never selected by default and refuses a named request."""
from types import SimpleNamespace

import pytest

from hipengine.execution_profiles import (
    ExecutionProfile, MissingRuntimeProfilePlanError, RuntimeProfilePlan, VariantSelection,
    register_runtime_profile_plan, resolve_default_execution_profile,
    resolve_runtime_profile,
)
from hipengine.kernels.registry import KernelKey, register


def test_withheld_production_plan_defaults_to_strict_and_refuses_a_named_request():
    key = dict(model='quarantine_test', backend='quarantine_backend', quant='quarantine_quant')
    register(KernelKey(backend=key['backend'], layer='linear', quant=key['quant'], variant='strict'), lambda: None, replace=True)
    strict_selection = VariantSelection('linear', 'all', 'strict', 'strict')
    def strict_factory(**kwargs):
        return SimpleNamespace(owner='strict')
    register_runtime_profile_plan(**key, profile='strict', plan=RuntimeProfilePlan(
        selections=(strict_selection,), kv_policy='bf16', graph_policy='none', factory=strict_factory), replace=True)
    # Failed variant deliberately isn't registered. It must never be verified or bound.
    register_runtime_profile_plan(**key, profile='production', plan=RuntimeProfilePlan(
        selections=(VariantSelection('linear', 'all', 'failed', 'strict'),),
        kv_policy='bf16', graph_policy='none', factory=lambda **kw: (_ for _ in ()).throw(AssertionError()),
        qualification_failure='model gate failed; evidence/test.json'), replace=True)
    # The default names strict explicitly, so it runs strict as strict.
    assert resolve_default_execution_profile(**key) is ExecutionProfile.STRICT
    strict = resolve_runtime_profile(**key, profile='strict')
    assert strict.construct_generator(lambda **kw: None).owner == 'strict'
    # A named production request names the withheld plan and its evidence.
    with pytest.raises(MissingRuntimeProfilePlanError, match='withheld: model gate failed; evidence/test.json'):
        resolve_runtime_profile(**key, profile='production')
