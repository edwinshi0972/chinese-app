"""Unit tests for the SM-2 scheduler in `srs.py`.

These tests exercise the algorithm in isolation with fake review histories.
There is intentionally no Flask/DB setup here — that's the whole point of
keeping `srs.py` decoupled.
"""

from datetime import date, timedelta

import pytest

from srs import (
    DEFAULT_EASE,
    FIRST_INTERVAL,
    MIN_EASE,
    SECOND_INTERVAL,
    CardState,
    new_card,
    next_interval,
    schedule,
    update_ease,
)


# --- Step 1: scaffolding smoke tests ---------------------------------------
# These confirm the module imports and the starting state is what SM-2 expects.
# The real scheduling behavior is covered by tests added in Steps 2-4.


def test_new_card_starts_at_sm2_defaults():
    card = new_card()
    assert card.repetitions == 0
    assert card.ease_factor == DEFAULT_EASE
    assert card.interval_days == FIRST_INTERVAL
    assert card.next_review_date is None


def test_card_state_is_immutable():
    # Frozen dataclass: schedule() must return a new state, never mutate in place.
    # Assigning to a field raises FrozenInstanceError (a subclass of AttributeError).
    card = new_card()
    with pytest.raises(AttributeError):
        card.ease_factor = 9.9


# --- Step 2: ease-factor update --------------------------------------------
# Expected values are hand-computed from the SM-2 formula (not read back from
# the code), so the test would catch a wrong implementation.


@pytest.mark.parametrize(
    "quality, expected",
    [
        (5, 2.60),  # perfect recall: ease rises by +0.10
        (4, 2.50),  # break-even: quality 4 leaves ease unchanged
        (3, 2.36),  # passed but effortful: ease starts dropping
        (2, 2.18),  # failed recalls push ease down...
        (1, 1.96),
        (0, 1.70),  # ...and the penalty grows faster as quality falls
    ],
)
def test_update_ease_from_default(quality, expected):
    assert update_ease(DEFAULT_EASE, quality) == pytest.approx(expected)


def test_update_ease_is_floored_at_minimum():
    # Even a total blank on an already-low card can't push ease below 1.3.
    assert update_ease(MIN_EASE, quality=0) == pytest.approx(MIN_EASE)


def test_update_ease_never_goes_below_floor_over_many_lapses():
    # Repeatedly failing should converge to the floor and stay there.
    ease = DEFAULT_EASE
    for _ in range(10):
        ease = update_ease(ease, quality=0)
    assert ease == pytest.approx(MIN_EASE)


# --- Step 3: interval + repetition logic -----------------------------------
# next_interval() returns (new_interval_days, new_repetitions). Expected
# numbers are hand-computed from the SM-2 interval ladder.


def test_first_success_sets_interval_to_one():
    # reps 0 -> 1: fixed first interval, whatever the prior interval was.
    interval, reps = next_interval(
        interval_days=99, repetitions=0, ease_factor=DEFAULT_EASE, quality=5
    )
    assert (interval, reps) == (FIRST_INTERVAL, 1)


def test_second_success_sets_interval_to_six():
    # reps 1 -> 2: fixed second interval (a passing but effortful q=4 still counts).
    interval, reps = next_interval(
        interval_days=1, repetitions=1, ease_factor=DEFAULT_EASE, quality=4
    )
    assert (interval, reps) == (SECOND_INTERVAL, 2)


def test_third_success_multiplies_previous_interval_by_ease():
    # reps 2 -> 3: round(6 * 2.5) = 15
    interval, reps = next_interval(
        interval_days=6, repetitions=2, ease_factor=2.5, quality=5
    )
    assert (interval, reps) == (15, 3)


def test_mature_interval_is_rounded_to_whole_days():
    # round(10 * 2.36) = round(23.6) = 24
    interval, reps = next_interval(
        interval_days=10, repetitions=4, ease_factor=2.36, quality=5
    )
    assert (interval, reps) == (24, 5)


@pytest.mark.parametrize("quality", [0, 1, 2])
def test_lapse_resets_interval_and_repetitions(quality):
    # A failed recall throws even a long-matured card back to the start.
    interval, reps = next_interval(
        interval_days=100, repetitions=5, ease_factor=2.5, quality=quality
    )
    assert (interval, reps) == (FIRST_INTERVAL, 0)


@pytest.mark.parametrize("quality", [3, 4, 5])
def test_any_passing_grade_advances_repetitions(quality):
    _, reps = next_interval(
        interval_days=1, repetitions=0, ease_factor=2.5, quality=quality
    )
    assert reps == 1


# --- Step 4: schedule() composition + multi-review histories ----------------
# schedule() ties update_ease() and next_interval() together and stamps the due
# date. These tests check the whole thing end-to-end, including realistic
# sequences of reviews (fake histories).

# A fixed reference date so every test is deterministic (schedule() never reads
# the clock — it uses the `today` we pass in).
DAY_ONE = date(2026, 7, 14)


def replay(qualities, first_day=DAY_ONE):
    """Apply a sequence of graded reviews starting from a fresh card.

    Simulates studying each card exactly on its due date: the `today` handed to
    each review is the previous review's `next_review_date`. Returns the list of
    CardStates produced, one per review, so tests can inspect the trajectory.
    """
    states = []
    card = new_card()
    today = first_day
    for q in qualities:
        card = schedule(card, q, today)
        states.append(card)
        today = card.next_review_date
    return states


def test_schedule_single_review_from_fresh_card():
    # Fresh card + a perfect recall: reps 0->1 (fixed interval 1), ease 2.5->2.6,
    # due one day out.
    result = schedule(new_card(), quality=5, today=DAY_ONE)
    assert result.repetitions == 1
    assert result.ease_factor == pytest.approx(2.6)
    assert result.interval_days == FIRST_INTERVAL
    assert result.next_review_date == DAY_ONE + timedelta(days=1)


def test_next_review_date_is_today_plus_interval():
    # A mature card: interval becomes round(10 * 2.5) = 25, so due 25 days out.
    card = CardState(repetitions=2, ease_factor=2.5, interval_days=10)
    result = schedule(card, quality=5, today=DAY_ONE)
    assert result.interval_days == 25
    assert result.next_review_date == DAY_ONE + timedelta(days=25)


def test_schedule_does_not_mutate_input_state():
    # Purity: scheduling returns a new state and leaves the original untouched.
    card = new_card()
    schedule(card, quality=5, today=DAY_ONE)
    assert card == new_card()


def test_all_correct_history_grows_intervals():
    # Four perfect recalls: intervals climb the SM-2 ladder, reps count up,
    # ease rises +0.1 each time. (See the hand-computed table.)
    states = replay([5, 5, 5, 5])
    assert [s.interval_days for s in states] == [1, 6, 16, 45]
    assert [s.repetitions for s in states] == [1, 2, 3, 4]
    assert [s.ease_factor for s in states] == pytest.approx([2.6, 2.7, 2.8, 2.9])


def test_lapse_resets_interval_and_reps_but_keeps_lowered_ease():
    # Three good recalls, then a failure. Interval and reps reset to the start,
    # but ease is NOT reset — it keeps the penalty from the failed review.
    final = replay([5, 5, 5, 1])[-1]
    assert final.interval_days == FIRST_INTERVAL
    assert final.repetitions == 0
    assert final.ease_factor == pytest.approx(2.26)
    assert final.ease_factor < DEFAULT_EASE  # a lapse leaves the card "harder"


# --- Step 5: edge cases + a longer learning curve ---------------------------


@pytest.mark.parametrize("quality", [-1, 6, 100, -50])
def test_schedule_rejects_out_of_range_quality(quality):
    # Grades outside 0-5 are a caller bug; schedule() rejects them loudly.
    with pytest.raises(ValueError):
        schedule(new_card(), quality, DAY_ONE)


@pytest.mark.parametrize("quality", [0, 5])
def test_schedule_accepts_boundary_qualities(quality):
    # 0 and 5 are the valid extremes and must NOT raise.
    result = schedule(new_card(), quality, DAY_ONE)
    assert isinstance(result, CardState)


def test_realistic_learning_curve_with_a_lapse_and_recovery():
    # Struggle-pass, nail it twice, forget it (lapse), then relearn. Numbers
    # hand-computed from the SM-2 ladder.
    states = replay([3, 5, 5, 2, 4, 5])
    assert [s.interval_days for s in states] == [1, 6, 15, 1, 1, 6]
    assert [s.repetitions for s in states] == [1, 2, 3, 0, 1, 2]
    # The 4th review is the lapse: interval and reps reset to the start.
    assert states[3].interval_days == FIRST_INTERVAL
    assert states[3].repetitions == 0
    # Net effect: the lapse's ease penalty persists, so the card ends up
    # "harder" (lower ease) than a fresh card would be.
    assert states[-1].ease_factor < DEFAULT_EASE


def test_all_q4_history_holds_ease_at_default_while_intervals_grow():
    # q=4 is the break-even grade: ease never moves off its starting value, even
    # across many reviews — yet intervals still spread out (ease stays > 1).
    states = replay([4, 4, 4, 4, 4])
    assert all(s.ease_factor == pytest.approx(DEFAULT_EASE) for s in states)
    intervals = [s.interval_days for s in states]
    assert intervals == sorted(intervals)  # non-decreasing...
    assert intervals[-1] > intervals[0]  # ...and actually grew
