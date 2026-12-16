"""HIP may return zero free bytes even when local VRAM is available."""
from types import SimpleNamespace

import pytest

from hipengine.core.hip import HipRuntime
from hipengine.util import amdgpu_vram


@pytest.mark.parametrize('free,total,used,pci,expected', [
    (0, 1024, 64, '0000:0d:00.0', 960),
    (0, 1024, 1024, '0000:0d:00.0', 0),
    (0, 1024, -1, '0000:0d:00.0', 0),
    (0, 1024, 64, '0000:0e:00.0', 0),
    (0, 2048, 64, '0000:0d:00.0', 0),
    (0, 1024, None, '0000:0d:00.0', 0),
    (70, 1024, 64, '0000:0d:00.0', 70),
])
def test_local_vram_requires_pci_and_capacity_match(tmp_path, monkeypatch, free, total, used, pci, expected):
    def info(free_out, total_out):
        free_out._obj.value = free
        total_out._obj.value = total
        return 0

    card = amdgpu_vram.AmdgpuCard('card1', pci, tmp_path, 1024)
    if used is not None:
        card.vram_used_path.write_text(str(used))
    monkeypatch.setattr(amdgpu_vram, 'list_amdgpu_cards', lambda: [card])
    monkeypatch.setattr(HipRuntime, 'device_pci_bus_id', lambda self: '0000:0D:00.0')
    runtime = HipRuntime(SimpleNamespace(hipMemGetInfo=info))
    assert runtime.mem_get_info() == (expected, total)


def test_broken_free_counter_stays_device_local_and_reads_live_usage(tmp_path, monkeypatch):
    pci = '0000:0d:00.0'
    free = 0

    def info(free_out, total_out):
        free_out._obj.value = free
        total_out._obj.value = 1024
        return 0

    card = amdgpu_vram.AmdgpuCard('card1', pci, tmp_path, 1024)
    card.vram_used_path.write_text('128')
    monkeypatch.setattr(amdgpu_vram, 'list_amdgpu_cards', lambda: [card])
    monkeypatch.setattr(HipRuntime, 'device_pci_bus_id', lambda self: pci)
    runtime = HipRuntime(SimpleNamespace(hipMemGetInfo=info))
    assert runtime.mem_get_info() == (896, 1024)
    free = 2  # Runtime allocator returns a small cached block.
    card.vram_used_path.write_text('256')
    assert runtime.mem_get_info() == (768, 1024)
    card.vram_used_path.write_text('1024')
    assert runtime.mem_get_info() == (0, 1024)
    pci = '0000:0f:00.0'
    assert runtime.mem_get_info() == (2, 1024)
