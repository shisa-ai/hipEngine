import pytest

from hipengine.runtime import gguf_linear as linear


@pytest.mark.parametrize('rows', [1, 8, 9, 13, 16, 17, 64])
def test_batch_rowtile_groups_are_owner_local(rows):
    assert linear._batch_rowtile_groups(rows) is None
    with linear.batch_rowtile_session(rows):
        groups = linear._batch_rowtile_groups(rows)
        if 9 <= rows <= 16:
            assert all(2 <= count <= 8 for count, _ in groups)
            assert [base + i for count, base in groups for i in range(count)] == list(range(rows))
            assert linear._batch_rowtile_groups(rows - 1) is None
        else:
            assert groups is None
        with linear.batch_rowtile_session(1):
            assert linear._batch_rowtile_groups(rows) is None
        assert linear._batch_rowtile_groups(rows) == groups
    assert linear._batch_rowtile_groups(rows) is None
