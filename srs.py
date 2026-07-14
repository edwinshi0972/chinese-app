"""SM-2 spaced-repetition algorithm.

This module is deliberately self-contained: it has NO Flask or SQLAlchemy
imports, so the scheduling logic can be unit-tested on its own (see
`tests/test_srs.py`). The Flask route in Phase 4 is responsible for translating
between the `Review` ORM row and the plain `CardState` used here.

Design choices (see plan.md / project notes):
- `schedule()` is a PURE function: same inputs always give the same output, and
  it never reads the clock. The caller passes in `today`, which makes the
  interval math deterministic and easy to test with fake histories.
- `CardState` is a frozen dataclass, so `schedule()` returns a brand-new state
  rather than mutating the one it was given.

Reference: the canonical SM-2 algorithm, https://super-memory.com/english/ol/sm2.htm
"""

from dataclasses import dataclass
from datetime import date, timedelta

# --- SM-2 constants ---------------------------------------------------------

# Ease factor for a brand-new card. SM-2 starts every card at 2.5.
DEFAULT_EASE = 2.5
# Ease is never allowed below this; otherwise a few bad reviews would collapse
# intervals toward zero and the card would show up almost every day forever.
MIN_EASE = 1.3
# The first two intervals are fixed by SM-2; after that they compound by ease.
FIRST_INTERVAL = 1   # days, after the 1st successful review
SECOND_INTERVAL = 6  # days, after the 2nd successful review
# Quality is graded 0-5. A score below this counts as a lapse (failed recall).
PASSING_QUALITY = 3


@dataclass(frozen=True)
class CardState:
    """The SM-2 state for one card, decoupled from the `Review` ORM model.

    Field mapping to the `reviews` table (translated by the Phase 4 route):
      repetitions      -> review_count   (consecutive successful recalls; the
                                          SM-2 "n" that resets to 0 on a lapse)
      ease_factor      -> ease_factor
      interval_days    -> interval_days
      next_review_date -> next_review_date
    """

    repetitions: int = 0
    ease_factor: float = DEFAULT_EASE
    interval_days: int = FIRST_INTERVAL
    # None until the card has been scheduled at least once.
    next_review_date: date | None = None


def new_card() -> CardState:
    """A fresh, never-reviewed card at SM-2's starting defaults."""
    return CardState()


def update_ease(ease_factor: float, quality: int) -> float:
    """Return the new ease factor after a review graded `quality` (0-5).

    This is the canonical SM-2 ease update:

        EF' = EF + (0.1 - (5 - q)(0.08 + (5 - q) * 0.02))

    Reading the formula: `(5 - q)` is "how far short of a perfect 5 this recall
    was". The further short you fell, the larger the penalty, and it grows
    faster than linearly (the `(5 - q)` appears twice), so a total blank (q=0)
    hurts ease much more than a small hesitation. A perfect q=5 adds +0.1; q=4
    is the break-even point that leaves ease unchanged; anything below 4 lowers
    it.

    The result is floored at MIN_EASE (1.3): without this floor, a run of bad
    reviews would push ease toward zero and collapse every future interval, so
    the card would resurface almost daily forever.
    """
    q = quality
    delta = 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)
    return max(MIN_EASE, ease_factor + delta)


def next_interval(
    interval_days: int, repetitions: int, ease_factor: float, quality: int
) -> tuple[int, int]:
    """Return `(new_interval_days, new_repetitions)` after a graded review.

    `repetitions` is the count of *consecutive* successful recalls so far (the
    SM-2 "n"). On a pass it advances; on a lapse it resets to 0.

    Interval schedule for a passing review, by the new repetition number:
        1st success -> 1 day   (FIRST_INTERVAL)
        2nd success -> 6 days  (SECOND_INTERVAL)
        3rd on      -> round(previous interval * ease)   (spacing out)

    A lapse (quality below PASSING_QUALITY) throws the card back to the start:
    interval 1 day and repetitions 0, so it has to climb the ladder again.

    `ease_factor` is the value to spread the interval by; `schedule()` decides
    whether that's the pre- or post-update ease (see there).
    """
    if quality < PASSING_QUALITY:
        return FIRST_INTERVAL, 0

    new_repetitions = repetitions + 1
    if new_repetitions == 1:
        interval = FIRST_INTERVAL
    elif new_repetitions == 2:
        interval = SECOND_INTERVAL
    else:
        # round() to keep intervals whole days; it grows because ease > 1.
        interval = round(interval_days * ease_factor)
    return interval, new_repetitions


def schedule(state: CardState, quality: int, today: date) -> CardState:
    """Return the next `CardState` after grading a review `quality` (0-5).

    `today` is injected (not read from the clock) so the resulting
    `next_review_date` is deterministic and testable.

    This composes the two building blocks — `next_interval()` and
    `update_ease()` — and stamps the due date, returning a fresh CardState.
    """
    # Quality is graded 0-5; anything outside that is a caller bug (Phase 4's
    # button->score mapping should only ever produce 0-5). Fail loudly here
    # rather than silently computing a nonsense interval downstream.
    if not 0 <= quality <= 5:
        raise ValueError(f"quality must be between 0 and 5, got {quality!r}")

    # Spread the interval by the PRE-update ease (state.ease_factor), then
    # update ease afterward. This is the canonical SM-2 ordering: today's grade
    # adjusts ease for *future* reviews, but this review's interval reflects the
    # difficulty established coming in. (Passing new_ef here instead would be the
    # Anki-style variant — more responsive, but it double-counts today's grade.)
    new_interval, new_repetitions = next_interval(
        state.interval_days, state.repetitions, state.ease_factor, quality
    )


    # update EF
    new_ef = update_ease(state.ease_factor, quality)

    # create new CardState
    new_date = today + timedelta(days = new_interval)
    return CardState(
        repetitions=new_repetitions,
        ease_factor=new_ef,
        interval_days=new_interval,
        next_review_date=new_date,
    )
