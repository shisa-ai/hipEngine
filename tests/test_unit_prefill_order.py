"""Which waiting prompt gets the next turn."""
import pytest

from hipengine.generation.batch_scheduler import ResidentBatchScheduler


def _scheduler(*prompts, capacity=8):
    scheduler = ResidentBatchScheduler(capacity=capacity, context_bucket_size=4)
    ids = [scheduler.submit(list(range(1, size + 1)), max_new_tokens=1) for size in prompts]
    scheduler.admit_pending()
    return scheduler, ids


def _turns(scheduler, count=1000, chunk=4, **options):
    order = []
    while len(order) < count:
        work = scheduler.next_waiting_prefill_work(chunk_size=chunk, **options)
        if work is None:
            break
        order += work.request_ids
    return order


def test_equal_prompts_end_one_after_the_other():
    scheduler, (a, b, c) = _scheduler(12, 12, 12)
    assert _turns(scheduler) == [a, a, a, b, b, b, c, c, c]


def test_a_short_prompt_goes_before_a_long_one_that_has_begun():
    scheduler, (long,) = _scheduler(80)
    assert _turns(scheduler, 1) == [long]
    short = scheduler.submit([1] * 8, max_new_tokens=1)
    scheduler.admit_pending()
    assert _turns(scheduler, 3) == [short, short, long]


def test_a_prompt_that_has_begun_does_not_give_way_to_one_a_little_shorter():
    scheduler, (first,) = _scheduler(24)
    assert _turns(scheduler, 1) == [first]
    second = scheduler.submit([1] * 16, max_new_tokens=1)
    scheduler.admit_pending()
    assert _turns(scheduler) == [first] * 5 + [second] * 4


def test_short_prompts_do_not_hold_up_a_long_one_for_good():
    scheduler, (long,) = _scheduler(40)
    order = []
    while scheduler.active_batch.requests[long].remaining_prefill:
        while sum(r.remaining_prefill > 0 for r in scheduler.active_batch.requests.values()) < 3:
            scheduler.submit([1] * 4, max_new_tokens=1)
            assert scheduler.admit_pending()
        order += _turns(scheduler, 1)
        if order[-1] != long:
            scheduler.active_batch.finish(order[-1])
            scheduler.active_batch.reclaim(order[-1])
    places = [place for place, request_id in enumerate(order) if request_id == long]
    # It gets every fourth turn, and others once nothing shorter than half its rest is there.
    assert order.count(long) == 10 and max(b - a for a, b in zip(places, places[1:])) <= 4


def test_several_long_prompts_end_in_the_order_they_came_beside_short_ones():
    """The oldest gets every fourth turn until it is done, then the next. In rotation all three would end last."""

    scheduler, longs = _scheduler(40, 44, 40)
    requests, order, ended = scheduler.active_batch.requests, [], {}
    while len(ended) < 3:
        while sum(requests[i].remaining_prefill > 0 for i in requests if i not in longs) < 2:
            scheduler.submit([1] * 4, max_new_tokens=1)
            assert scheduler.admit_pending()
        order += _turns(scheduler, 1)
        if order[-1] not in longs:
            scheduler.active_batch.finish(order[-1])
            scheduler.active_batch.reclaim(order[-1])
        elif not requests[order[-1]].remaining_prefill:
            ended[order[-1]] = len(order)
    assert list(ended) == longs
    # 10, 11 and 10 pieces, each in the fourth turn at the latest, and the short ones went in between.
    assert all(end <= most for end, most in zip(ended.values(), (40, 84, 124), strict=True))
    assert sum(request_id not in longs for request_id in order) > len(order) / 2


def test_a_request_that_ended_before_its_prompt_was_read_gets_no_turn():
    scheduler, (a, b) = _scheduler(12, 12)
    scheduler.active_batch.finish(a)
    assert _turns(scheduler) == [b, b, b]


@pytest.mark.parametrize("size", [1, 3, 9])
def test_a_deferred_piece_comes_again(size):
    scheduler, (a, b) = _scheduler(size, 9)
    work = scheduler.next_waiting_prefill_work(chunk_size=4)
    scheduler.defer_prefill_work(work, work.request_ids)
    again = scheduler.next_waiting_prefill_work(chunk_size=4)
    assert again.request_ids == work.request_ids == (a,) and again.token_rows == work.token_rows
