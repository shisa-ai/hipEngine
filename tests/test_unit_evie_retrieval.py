"""Retrieval labels, not another precision's argmax, define relevance."""

import pytest

from scripts.evie_retrieval import compare


def _row(name, *, reference=(3, 1, 2), candidate=(2, 1, 3), group='charts'):
    return dict(query=name, group=group, relevant=['a', 'c'],
                reference=dict(zip('abc', reference)), candidate=dict(zip('abc', candidate)))


def test_different_relevant_documents_are_both_correct():
    result = compare([_row('one'), _row('two')])
    assert result['passed'] and result['overall']['top1_agreement'] == 0
    assert result['overall']['candidate'] == {'top1': 1, 'mrr': 1}


def test_improved_total_does_not_hide_group_loss():
    result = compare([_row('one', candidate=(1, 3, 2)),
                      _row('two', reference=(2, 3, 1), group='invoices')])
    assert not result['passed'] and result['overall']['passed']
    assert result['groups']['charts']['candidate']['mrr'] == 0.5
    assert result['groups']['charts']['lost'] == ['one']


def test_ties_do_not_reward_collapsed_embeddings_or_label_order():
    result = compare([_row('one', candidate=(2, 2, 2)), _row('two')])
    assert not result['passed'] and result['overall']['candidate']['top1'] == 0.5


@pytest.mark.parametrize('change', [dict(relevant=[]), dict(relevant=['d']), dict(relevant=list('abc')),
                                    dict(candidate={'a': 1}), dict(candidate=dict(a=1, b=2, c=float('nan')))])
def test_missing_hard_negatives_or_invalid_scores_are_not_evidence(change):
    with pytest.raises(ValueError):
        compare([{**_row('one'), **change}, _row('two')])


def test_require_multiple_distinct_queries():
    for rows in ([], [_row('one')], [_row('one'), _row('one')]):
        with pytest.raises(ValueError):
            compare(rows)
