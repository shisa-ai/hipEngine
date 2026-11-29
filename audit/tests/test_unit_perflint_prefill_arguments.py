"""Argument-hook restoration; synthetic scratch is not GPU evidence."""
from types import SimpleNamespace

import pytest

from audit.hipaudit.perflint.quality import capture_prefill_arguments


@pytest.mark.parametrize('fail', [False, True])
def test_prefill_hook_observes_call_scratch_and_restores(fail):
    class Runner:
        def _run_full_attention_prefill_layer_aotriton(self, layer, src, dst, scratch):
            if fail:
                raise RuntimeError('fixture failure')
            return 'result'
    runner = Runner()
    scratch = SimpleNamespace(rows=3, start=7, prefill_spans=None)
    try:
        with capture_prefill_arguments(runner, read=lambda tensor: []) as records:
            assert runner._run_full_attention_prefill_layer_aotriton(2, 0, 0, scratch) == 'result'
    except RuntimeError:
        assert fail
    assert records[0]['layer_id'] == 2
    assert records[0]['rows'] == 3
    assert records[0]['start'] == 7
    assert records[0]['spans']['status'] == 'unavailable'
    assert '_run_full_attention_prefill_layer_aotriton' not in vars(runner)
