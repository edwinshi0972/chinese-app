"""Route tests for the review-session flow (app.py).

Unlike the srs and translation tests, these DO spin up Flask and a database,
because the point is to exercise /review and the grade route as real HTTP
requests. conftest.py has already pointed the app at an in-memory SQLite DB, so
nothing here touches the real words.db.
"""

from datetime import date, timedelta

import pytest

import app as appmod
from models import db, Word, Review


@pytest.fixture
def client():
    """A test client with fresh, empty tables for each test.

    create_all/drop_all around every test keeps them independent — no review
    from one test can leak into the next.
    """
    # These tests post forms directly, without fetching a page to get a CSRF
    # token first, so turn off Flask-WTF's app-wide CSRF check for the test app.
    appmod.app.config["WTF_CSRF_ENABLED"] = False
    with appmod.app.app_context():
        db.create_all()
        yield appmod.app.test_client()
        db.session.remove()
        db.drop_all()


def _studied_word(chinese, due, **review_fields):
    """Create a Word plus a Review due on `due`, and return the Word.

    Extra SM-2 fields (review_count, interval_days, ...) can be passed through
    to set up a specific card state for a test.
    """
    word = Word(chinese=chinese, pinyin="pinyin", english="sense a; sense b", hsk_level=1)
    db.session.add(word)
    db.session.commit()
    db.session.add(Review(word=word, next_review_date=due, **review_fields))
    db.session.commit()
    return word


TODAY = date.today()


def test_review_serves_a_due_card_and_hides_future_ones(client):
    _studied_word("快乐", due=TODAY - timedelta(days=1))   # overdue -> should show
    _studied_word("明天", due=TODAY + timedelta(days=7))   # future -> should not
    body = client.get("/review").get_data(as_text=True)
    assert "快乐" in body
    assert "明天" not in body
    assert "1 card due" in body  # singular, and counts only the due one


def test_review_empty_state_when_nothing_due(client):
    _studied_word("明天", due=TODAY + timedelta(days=7))
    body = client.get("/review").get_data(as_text=True)
    assert "all caught up" in body


def test_grade_good_reschedules_and_redirects(client):
    word = _studied_word("学习", due=TODAY - timedelta(days=1))  # fresh card defaults

    resp = client.post(f"/review/{word.id}/grade", data={"rating": "good"})

    assert resp.status_code == 302
    assert resp.headers["Location"] == "/review"
    row = Review.query.filter_by(word_id=word.id).first()
    # Fresh card + a passing grade -> 1st successful rep, 1-day interval.
    assert row.review_count == 1
    assert row.interval_days == 1
    assert row.next_review_date == TODAY + timedelta(days=1)
    assert row.last_reviewed == TODAY


def test_grade_again_lapses_the_card(client):
    # A card several reps in; "Again" (a lapse) must throw it back to the start.
    word = _studied_word(
        "复习", due=TODAY, review_count=3, interval_days=15, ease_factor=2.5
    )

    client.post(f"/review/{word.id}/grade", data={"rating": "again"})

    row = Review.query.filter_by(word_id=word.id).first()
    assert row.review_count == 0                     # reps reset
    assert row.interval_days == 1                     # interval reset
    assert row.next_review_date == TODAY + timedelta(days=1)
    assert row.ease_factor == pytest.approx(2.18)     # SM-2 penalty for quality 2


def test_grade_rejects_unknown_rating(client):
    word = _studied_word("测试", due=TODAY)
    resp = client.post(f"/review/{word.id}/grade", data={"rating": "bogus"})
    assert resp.status_code == 400


def test_grade_unknown_word_is_404(client):
    resp = client.post("/review/999999/grade", data={"rating": "good"})
    assert resp.status_code == 404


def _plain_word(chinese, level):
    """Create a Word with no review, and return it."""
    word = Word(chinese=chinese, pinyin="p", english="e", hsk_level=level)
    db.session.add(word)
    db.session.commit()
    return word


def test_add_whole_level_creates_reviews_for_that_level_only(client):
    _plain_word("一", level=1)
    _plain_word("二", level=1)
    _plain_word("三", level=2)  # different level -> must be left out

    resp = client.post("/study/level/1")

    assert resp.status_code == 302
    assert Review.query.count() == 2
    assert all(r.word.hsk_level == 1 for r in Review.query.all())


def test_add_whole_level_skips_already_studied(client):
    w1 = _plain_word("一", level=1)
    _plain_word("二", level=1)
    db.session.add(Review(word=w1))  # w1 is already being studied
    db.session.commit()

    client.post("/study/level/1")

    # w1 not duplicated (one-per-word), w2 newly added -> 2 total, not 3.
    assert Review.query.count() == 2


def _new_word_card(chinese, due=TODAY):
    """A bulk-added-style card: a Review never reviewed yet (introduced_on None)."""
    word = Word(chinese=chinese, pinyin="p", english="e", hsk_level=1)
    db.session.add(word)
    db.session.commit()
    db.session.add(Review(word=word, next_review_date=due))
    db.session.commit()
    return word


def test_new_cards_are_capped_per_day(client):
    # More brand-new cards than the daily cap, all ready today.
    for i in range(appmod.NEW_CARDS_PER_DAY + 5):
        _new_word_card(f"新{i}")
    body = client.get("/review").get_data(as_text=True)
    assert f"{appmod.NEW_CARDS_PER_DAY} cards due" in body  # capped, not +5


def test_due_reviews_are_not_capped(client):
    # Cards reviewed before (introduced long ago) that are due again should all
    # count, even beyond the new-card cap.
    n = appmod.NEW_CARDS_PER_DAY + 5
    for i in range(n):
        w = _new_word_card(f"复{i}")
        Review.query.filter_by(word_id=w.id).first().introduced_on = TODAY - timedelta(days=10)
    db.session.commit()
    body = client.get("/review").get_data(as_text=True)
    assert f"{n} cards due" in body


def test_introducing_new_cards_shrinks_the_daily_budget(client):
    words = [_new_word_card(f"n{i}") for i in range(appmod.NEW_CARDS_PER_DAY + 3)]
    # Introduce (grade) two new cards today -> stamps introduced_on=today on them.
    for w in words[:2]:
        client.post(f"/review/{w.id}/grade", data={"rating": "good"})
    body = client.get("/review").get_data(as_text=True)
    # Budget is now cap-2; plenty of new cards remain, so exactly cap-2 show.
    assert f"{appmod.NEW_CARDS_PER_DAY - 2} cards due" in body
