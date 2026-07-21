"""Unit tests for the Review <-> CardState translation (see models.py).

Like the srs tests, these are Flask/DB-free: they build `Review` objects in
memory and never open a session. That works because SQLAlchemy applies column
defaults at INSERT time, not at construction — so every field a test cares
about is passed explicitly here. Fast, and it proves the mapping needs no DB.
"""

from datetime import date

from models import Review
from srs import CardState, schedule


def test_to_card_state_maps_columns():
    # review_count -> repetitions is the one rename; the rest are pass-through.
    review = Review(
        review_count=3,
        ease_factor=2.36,
        interval_days=15,
        next_review_date=date(2026, 7, 20),
    )
    assert review.to_card_state() == CardState(
        repetitions=3,
        ease_factor=2.36,
        interval_days=15,
        next_review_date=date(2026, 7, 20),
    )


def test_apply_writes_graded_state_and_stamps_last_reviewed():
    review = Review(
        review_count=0,
        ease_factor=2.5,
        interval_days=1,
        next_review_date=date(2026, 7, 14),
        last_reviewed=None,
    )
    graded = CardState(
        repetitions=1,
        ease_factor=2.6,
        interval_days=1,
        next_review_date=date(2026, 7, 15),
    )

    review.apply(graded, today=date(2026, 7, 14))

    assert review.review_count == 1
    assert review.ease_factor == 2.6
    assert review.interval_days == 1
    assert review.next_review_date == date(2026, 7, 15)
    # last_reviewed has no CardState field; apply() stamps it from `today`.
    assert review.last_reviewed == date(2026, 7, 14)


def test_round_trip_matches_schedule():
    # This is exactly what the /review route will do: row -> CardState ->
    # schedule() -> back onto the row. The row should end up carrying whatever
    # schedule() produced, with last_reviewed stamped on top.
    review = Review(
        review_count=1,
        ease_factor=2.5,
        interval_days=1,
        next_review_date=date(2026, 7, 8),
    )
    today = date(2026, 7, 14)

    graded = schedule(review.to_card_state(), quality=4, today=today)
    review.apply(graded, today=today)

    assert review.review_count == graded.repetitions
    assert review.ease_factor == graded.ease_factor
    assert review.interval_days == graded.interval_days
    assert review.next_review_date == graded.next_review_date
    assert review.last_reviewed == today
