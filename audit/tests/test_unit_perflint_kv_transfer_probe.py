"""Transfer boundary observations preserve calls, failures and absent facts."""
from types import SimpleNamespace as NS
import pytest
from audit.hipaudit.perflint.kv_transfer_probe import capture_kv_transfers


@pytest.mark.parametrize('fail', [False, True])
def test_transfer_probe_restores_and_preserves_distinct_page_spaces(fail):
    class Session:
        def _copy_session_packed_kv_segments(self, session, state, slot, layer, **kwargs):
            if fail:
                raise RuntimeError('copy failed')
            return 'copied'
    original = Session._copy_session_packed_kv_segments
    session = NS(_device_kv_allocation=NS(request_id=7, block_ids=[4]))
    with capture_kv_transfers(Session) as records:
        if fail:
            with pytest.raises(RuntimeError, match='copy failed'):
                Session()._copy_session_packed_kv_segments(session, NS(page_ids=[0, 1]), 0, 3,
                    start_position=0, rows=16, packed_to_session=True)
        else:
            assert Session()._copy_session_packed_kv_segments(session, NS(page_ids=[0, 1]), 0, 3,
                start_position=0, rows=16, packed_to_session=True) == 'copied'
    assert Session._copy_session_packed_kv_segments is original
    assert records[0]['request_block_ids'] == [4]
    assert records[0]['packed_page_ids'] == [0, 1]
    assert records[0]['status'] == ('raised' if fail else 'returned')
    assert not records[0]['device_completion_observed']


def test_missing_transfer_method_is_empty_not_success():
    class Session:
        pass
    with capture_kv_transfers(Session) as records:
        assert records == []
    assert not hasattr(Session, '_copy_session_packed_kv_segments')
