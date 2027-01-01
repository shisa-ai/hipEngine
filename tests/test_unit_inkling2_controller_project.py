"""The resident controller chain takes the fused projections for up to eight rows and keeps the separate ones elsewhere."""

from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.loading.inkling2_gguf_device import Inkling2GGUFDeviceProjections

_WIDTH, _RANK, _EPS = 64, 8, 1e-6
_ITEM = np.dtype(np.float32).itemsize


class _Chain:
    """The projection owner without weights: every launch the chain makes is recorded by name."""

    def __init__(self, *, rows, fused):
        self.owner = owner = Inkling2GGUFDeviceProjections.__new__(Inkling2GGUFDeviceProjections)
        self.calls = []
        self.rows, self.count = rows, 2

        def record(name):
            return lambda *args, rows=None: self.calls.append((name, *args) if rows is None else (name, *args, rows))

        owner._controller_direct = (record("form"), record("blend"))
        owner._controller_project = record("project") if fused else None
        owner._launch_projection = lambda src, dst, _rows, _ndim, matrix, _native: self.calls.append(
            ("projection", matrix[0].ptr, src, dst))

    def plans(self):
        """Two controllers of distinct matrices: down (rank by 2*width), then forget and gain (width by rank)."""
        plans = []
        for i in range(self.count):
            weights = []
            for j, (m, n) in enumerate(((_RANK, 2 * _WIDTH), (_WIDTH, _RANK), (_WIDTH, _RANK))):
                weight = SimpleNamespace(ptr=1000 * (i + 1) + 10 * j)
                weights.append((weight, (m, n), False))
            plans.append((np.zeros((self.rows, _WIDTH), np.float32), np.zeros((self.rows, _WIDTH), np.float32),
                          weights[0], (weights[1], weights[2])))
        return plans

    def run(self, plans):
        self.calls.clear()
        self.owner._controller_kernels_direct([5000, 5001], [6000, 6001], 8000, plans, _EPS, [7000, 7001], 9000)
        return self.calls


@pytest.mark.parametrize("rows", (1, 5, 8))
def test_few_rows_take_the_fused_projections_of_every_controller(rows):
    chain = _Chain(rows=rows, fused=True)
    plans = chain.plans()
    calls = chain.run(plans)
    # No input kernel and no separate product: the fused launch, then the blend over its rows.
    assert [call[0] for call in calls] == ["project", "blend"]
    project = calls[0]
    gate = 2 * rows * _WIDTH * _ITEM
    assert project[-2:] == (_EPS, rows)
    assert project[1:6] == ([5000, 5001], [6000, 6001], [1000, 2000], [1010, 2010], [1020, 2020])
    # The gate values open the scratch where the down inputs were; the forget and gain rows keep their places.
    assert project[6:12] == (9000, 9000 + 2 * gate, 9000 + 3 * gate, 2, _WIDTH, _RANK)
    blend = calls[1]
    assert blend[1:5] == ([5000, 5001], [6000, 6001], 9000 + 2 * gate, 9000 + 3 * gate)
    assert blend[5:7] == ([7000, 7001], 8000)


def test_more_rows_keep_the_input_kernel_and_the_separate_projections():
    chain = _Chain(rows=9, fused=True)
    calls = chain.run(chain.plans())
    assert [call[0] for call in calls] == ["form", *["projection"] * 6, "blend"]
    gate = 2 * 9 * _WIDTH * _ITEM
    # Each product reads the stored down inputs or its controller's gate row, and writes the chain's rows.
    assert [(call[1], call[2], call[3]) for call in calls[1:4]] == [
        (1000, 9000, 8000 + gate), (1010, 8000 + gate, 9000 + 2 * gate), (1020, 8000 + gate, 9000 + 3 * gate)]
    assert [(call[1], call[2], call[3]) for call in calls[4:7]] == [
        (2000, 9000 + 2 * 9 * _WIDTH * _ITEM, 8000 + gate + 9 * _RANK * _ITEM), (2010, 8000 + gate + 9 * _RANK * _ITEM,
                                                                                9000 + 2 * gate + 9 * _WIDTH * _ITEM),
        (2020, 8000 + gate + 9 * _RANK * _ITEM, 9000 + 3 * gate + 9 * _WIDTH * _ITEM)]


def test_a_row_without_the_selection_keeps_the_chain():
    chain = _Chain(rows=1, fused=False)
    calls = chain.run(chain.plans())
    assert [call[0] for call in calls] == ["form", *["projection"] * 6, "blend"]


def test_a_packed_or_unequal_controller_keeps_the_chain():
    """One controller whose down matrix is packed, or whose rank differs, sends the row back to the chain."""
    for alter in ("packed", "rank"):
        chain = _Chain(rows=1, fused=True)
        plans = chain.plans()
        hidden, message, down, tails = plans[1]
        # A packed down matrix, or a rank unlike the first controller's.
        matrix = ((down[0], down[1], "q8_0") if alter == "packed"
                  else (down[0], (2 * _RANK, 2 * _WIDTH), False))
        plans[1] = (hidden, message, matrix, tails)
        assert [call[0] for call in chain.run(plans)][:2] == ["form", "projection"], alter
