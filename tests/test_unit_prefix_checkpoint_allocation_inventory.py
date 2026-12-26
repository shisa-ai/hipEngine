"""Checkpoint budgets count owning device allocations, never views."""
from types import SimpleNamespace

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime.qwen35_gguf_prefix_state import Qwen35GGUFPrefixStateSnapshot


def test_target_inventory_counts_padded_arena_once():
    snapshot = object.__new__(Qwen35GGUFPrefixStateSnapshot)
    snapshot.closed = False
    snapshot.arena = SimpleNamespace(owner=DeviceBuffer(4096, 8192))
    snapshot.layer_conv_states = (DeviceBuffer(4096, 64),)
    snapshot.layer_recurrent_states = (DeviceBuffer(8192, 128),)
    assert snapshot.device_allocations == ((4096, 8192),)
    snapshot.closed = True
    assert snapshot.device_allocations == ()
