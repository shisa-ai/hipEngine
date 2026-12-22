"""Prompt taps reach the DFlash2 drafter as BF16, not IEEE half."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dflash2_gguf_cycle as cycle
from hipengine.speculative.dflash2_native import _to_bf16_bits


def test_prompt_tap_capture_widens_bf16(monkeypatch):
    rows, hidden = 3, 4
    values = np.linspace(-37.5, 41.0, rows * hidden, dtype=np.float32)
    expected = (_to_bf16_bits(values).astype(np.uint32) << 16).view(np.float32)

    def copy(dst_ptr, buf, runtime=None):
        dst_ptr[:] = _to_bf16_bits(values * buf)

    monkeypatch.setattr(cycle, "host_array_ptr", lambda array: array)
    monkeypatch.setattr(cycle, "copy_device_to_host", copy)
    targets = SimpleNamespace(
        hidden_size=hidden, rows=rows,
        buffers={depth: 1.0 for depth in cycle.DFLASH2_TAP_DEPTHS},
    )
    taps = cycle._capture_taps_host(None, targets, runtime=None)
    assert taps.shape == (rows, hidden * len(cycle.DFLASH2_TAP_DEPTHS))
    for tap in np.split(taps, len(cycle.DFLASH2_TAP_DEPTHS), axis=1):
        np.testing.assert_array_equal(tap.ravel(), expected)
