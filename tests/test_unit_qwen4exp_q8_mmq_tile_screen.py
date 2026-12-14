"""Keep MMQ risk accounting local to each sample, including warmups."""

import pytest

from scripts import qwen4exp_q8_mmq_tile_screen as screen


def test_each_sample_starts_with_an_empty_counter():
    events = []

    class Runtime:
        def memset_async(self, ptr, value, size, stream):
            events.append((ptr, value, size, stream))

        def device_synchronize(self):
            events.append('sync')

    for _ in range(43):  # 43 * 4096 * 12288 exceeds signed int32.
        screen._reset_risk_count(Runtime(), 123, 7, 4096, 12288)
    assert events == [(123, 0, 4, 7), 'sync'] * 43


def test_single_launch_must_fit_counter():
    with pytest.raises(ValueError, match='int32'):
        screen._reset_risk_count(None, 123, 7, 131072, 16384)
