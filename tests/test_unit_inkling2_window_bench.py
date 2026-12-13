"""Causal diagnostic windows must score every target, including the tail."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.inkling2_window_bench import measure_prompt


def target(bad=None):
    def prefill(session, tokens, taps, captured, *, logits):
        if logits:
            return np.eye(10)[1]
        captured[1] = np.array(tokens) + 1
        if bad == 'tap':
            del captured[1]

    def head(rows):
        result = np.eye(10)[rows]
        if bad == 'nan':
            result[0, 0] = np.nan
        return result

    return SimpleNamespace(session=lambda capacity: SimpleNamespace(close=lambda: None), plan=SimpleNamespace(visits=[0]),
                           prefill_with_taps=prefill, projection=SimpleNamespace(project_decode_head=head),
                           cap_logits=lambda x: x, decode_with_taps=lambda s, t, taps, cap: np.eye(10)[t + 1])


@pytest.mark.parametrize('width', range(2, 9))
def test_full_windows_only_in_timing(width):
    times = measure_prompt(target(), {1}, (0,), tuple(range(1, 10)), width)
    assert len(times) == 8 // width
    assert all(0 <= head <= total for total, head in times)


@pytest.mark.parametrize('bad', ['nan', 'tap'])
def test_invalid_window_is_not_timed(bad):
    with pytest.raises(ValueError):
        measure_prompt(target(bad), {1}, (0,), (1, 2, 3), 2)


@pytest.mark.parametrize('position', [0, 2, 3])
def test_first_wrong_token_is_reported_even_in_tail(position):
    ids = [1, 2, 3, 4]
    ids[position] = 0
    with pytest.raises(ValueError, match=f'position {position}'):
        measure_prompt(target(), {1}, (0,), ids, 2)
