"""The device runner on a tiny ternary GGUF against the NumPy reference."""
import numpy as np
import pytest

from hipengine.loading.nemochonk_gguf import NemochonkGGUFWeights
from hipengine.runtime.nemochonk_reference import NemochonkReference
from tests._nemochonk_gguf_tiny import write_tiny_nemochonk_gguf
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


TOKENS = [int(t) for t in np.random.default_rng(3).integers(0, 512, 40)]


@pytest.fixture(scope="module", params=["every expert", "routed"])
def case(request, tmp_path_factory):
    """Device runner, reference logits and the largest allowed error of the worst position.

    Random routers have near ties, which int8 activations tip; routing to every
    expert and attending to every key leaves arithmetic error only. That case also
    has a decay limit most heads reach.
    """
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner
    from hipengine.runtime.nemochonk_ternary import NemochonkTernaryDeviceWeights

    free = request.param == "every expert"
    settings = dict(expert_used_count=16, attention__indexer__top_k=64,
                    ssm__decay_lower_bound=-0.05) if free else {}
    host = NemochonkGGUFWeights(write_tiny_nemochonk_gguf(tmp_path_factory.mktemp("ternary") / "m", **settings))
    ref = NemochonkReference(host.spec, host, capacity=64).forward(TOKENS)
    weights = NemochonkTernaryDeviceWeights(host)
    device = NemochonkDeviceRunner(host.spec, weights, context_length=256)
    yield device, ref, 0.08 if free else None
    device.close()
    weights.free()


@pytest.mark.parametrize("prefill", [1, 5, 24, 40])
def test_logits_follow_the_reference(case, prefill):
    runner, ref, worst = case
    runner.reset()
    rows = [runner.forward(TOKENS[:prefill], all_logits=True)]
    rows += [runner.forward([token]) for token in TOKENS[prefill:]]
    y = np.concatenate(rows)
    assert np.isfinite(y).all()
    error = np.linalg.norm(y - ref, axis=-1) / np.linalg.norm(ref, axis=-1)
    assert np.median(error) < 0.06
    assert worst is None or error.max() < worst


def test_repeated_runs_are_identical(case):
    runner, _, _ = case
    outputs = []
    for _ in range(2):
        runner.reset()
        outputs.append(runner.forward(TOKENS, all_logits=True))
    assert np.array_equal(*outputs)
