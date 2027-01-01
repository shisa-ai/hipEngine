"""When Qwen3.5 and 3.6 find greedy tokens without the whole output head, and who owns what that takes."""
from types import SimpleNamespace as NS

import pytest

from hipengine.loading.qwen35_gguf_materialize import Qwen35GGUFDeviceWeight
from hipengine.runtime import gguf_greedy_head as module
from hipengine.runtime.gguf_launch_policy import LaunchDecisionOwner

GIB = 1 << 30


class _Screen:
    made, closed, launched = [], [], []

    def __init__(self, sketch, rows, *, inputs):
        self.sketch = sketch
        self.made.append((rows, inputs))

    def launch_tokens(self, *args, **how):
        self.launched.append((args, how))

    def close(self):
        self.closed.append("screen")


@pytest.fixture
def made(monkeypatch):
    for name in ("made", "closed", "launched"):
        setattr(_Screen, name, [])
    monkeypatch.setattr(module, "ScreenedHead", _Screen)
    monkeypatch.setattr(module, "sketch_of", lambda owner, pointer, *, quant, **how: (
        None if quant == "gguf_q4_k" else setattr(owner, "head_sketch", NS(close=lambda: _Screen.closed.append("sketch")))
        or owner.head_sketch))
    return _Screen


def _head(quant="gguf_q6_k_t16_v1", name="tiles", shape=(1024, 2048)):
    return NS(spec=NS(quant_key=quant, allocation_names=(name,), source=NS(shape=shape)), backend="hip_gfx1151",
              allocation=lambda _: NS(tensor=NS(ptr=0x40)), greedy_head=module.GreedyHead())


def _prepare(head, *, production=True, free=8 * GIB):
    return module.prepare_greedy_head(head, LaunchDecisionOwner(production=production), features=2048, vocabulary=1024,
                                      runtime=NS(mem_get_info=lambda: (free, free)))


def test_a_production_plan_makes_it_once_and_the_weight_closes_it(made):
    head = _head()
    assert _prepare(head) and _prepare(head)
    assert made.made == [(256, "bf16")]
    weight = Qwen35GGUFDeviceWeight(spec=head.spec, allocations={}, backend=head.backend)
    assert weight.greedy_head is weight.greedy_head
    weight.extras["greedy_head"] = head.greedy_head
    weight.free()
    weight.free()
    assert made.closed == ["screen", "sketch"]


@pytest.mark.parametrize("head,how", [
    (_head(), {"production": False}), (_head(), {"free": GIB}), (_head(quant="gguf_q4_k"), {}),
    (_head(name="x8"), {}), (_head(shape=(1024, 2560)), {}),
])
def test_without_a_plan_memory_or_kernels_the_whole_head_stays(made, head, how):
    assert not _prepare(head, **how) and not made.made
    assert not module.launch_greedy_tokens(head, LaunchDecisionOwner(production=True), 1, 1, 2)


def test_it_runs_only_inside_a_production_pass_of_a_size_that_it_has_room_for(made):
    head, strict, production = _head(), LaunchDecisionOwner(production=False), LaunchDecisionOwner(production=True)
    assert _prepare(head)
    assert not module.launch_greedy_tokens(head, None, 0x10, 3, 0x20)
    assert not module.launch_greedy_tokens(head, strict, 0x10, 3, 0x20)
    assert not module.launch_greedy_tokens(head, production, 0x10, 257, 0x20) and not made.launched
    assert module.launch_greedy_tokens(head, production, 0x10, 3, 0x20, token_bytes=8, values_ptr=0x30, stream=7)
    assert made.launched == [((0x10, 3, 0x20), {"token_bytes": 8, "values_ptr": 0x30, "stream": 7})]
