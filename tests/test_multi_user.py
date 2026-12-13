"""Two users, one database: each user's study list and progress stay their own.

Every test logs in two separate clients (two cookie jars = two browsers): `a`
and `b`. Then it checks that what one does never shows up for, or changes, the
other. This is the main guarantee of the multi-user work (Phase 8, step 6).
"""

from datetime import date

import pytest
from sqlalchemy.exc import IntegrityError

import app as appmod
from conftest import log_in, make_user
from models import Review, Word, db


@pytest.fixture
def users(app_ctx):
    """Returns (user_a, client_a, user_b, client_b), each client logged in."""
    user_a, user_b = make_user("a"), make_user("b")
    client_a, client_b = appmod.app.test_client(), appmod.app.test_client()
    log_in(client_a, "a")
    log_in(client_b, "b")
    return user_a, client_a, user_b, client_b


def _word(chinese, level=1):
    word = Word(chinese=chinese, pinyin="p", english="e", hsk_level=level)
    db.session.add(word)
    db.session.commit()
    return word


def _count(**filters):
    return Review.query.filter_by(**filters).count()


def test_studying_a_word_only_adds_it_for_that_user(users):
    user_a, client_a, user_b, client_b = users
    word = _word("学习")

    client_a.post(f"/words/{word.id}/study")

    assert _count(user_id=user_a.id) == 1
    assert _count(user_id=user_b.id) == 0
    assert "Not studied yet" in client_b.get(f"/words/{word.id}").get_data(as_text=True)


def test_review_queue_only_shows_own_cards(users):
    _, client_a, _, client_b = users
    word = _word("快乐")
    client_a.post(f"/words/{word.id}/study")  # new card, due today

    assert "快乐" in client_a.get("/review").get_data(as_text=True)
    assert "all caught up" in client_b.get("/review").get_data(as_text=True)


def test_cannot_grade_a_card_you_are_not_studying(users):
    _, client_a, _, client_b = users
    word = _word("复习")
    client_a.post(f"/words/{word.id}/study")

    resp = client_b.post(f"/review/{word.id}/grade", data={"rating": "good"})

    assert resp.status_code == 404  # B has no review for this word
    assert Review.query.one().review_count == 0  # A's card untouched


def test_both_users_can_study_the_same_word_independently(users):
    user_a, client_a, user_b, client_b = users
    word = _word("朋友")
    client_a.post(f"/words/{word.id}/study")
    client_b.post(f"/words/{word.id}/study")

    client_b.post(f"/review/{word.id}/grade", data={"rating": "good"})

    review_a = Review.query.filter_by(user_id=user_a.id, word_id=word.id).one()
    review_b = Review.query.filter_by(user_id=user_b.id, word_id=word.id).one()
    assert review_b.review_count == 1 and review_b.last_reviewed == date.today()
    assert review_a.review_count == 0 and review_a.last_reviewed is None


def test_removing_a_word_only_removes_your_own_review(users):
    user_a, client_a, user_b, client_b = users
    word = _word("再见")
    client_a.post(f"/words/{word.id}/study")
    client_b.post(f"/words/{word.id}/study")

    client_b.post(f"/words/{word.id}/reset")

    assert _count(user_id=user_b.id) == 0
    assert _count(user_id=user_a.id) == 1


def test_add_whole_level_skips_only_your_own_studied_words(users):
    user_a, client_a, user_b, client_b = users
    w1, _ = _word("一"), _word("二")
    client_a.post(f"/words/{w1.id}/study")  # A already studies w1, B doesn't

    client_b.post("/study/level/1")
    client_a.post("/study/level/1")

    assert _count(user_id=user_b.id) == 2  # B gets both: A's review of w1 doesn't count for B
    assert _count(user_id=user_a.id) == 2  # A gets just w2 added, w1 not duplicated


def test_daily_new_card_cap_is_per_user(users):
    _, client_a, _, client_b = users
    cap = appmod.NEW_CARDS_PER_DAY
    for i in range(cap + 5):
        _word(f"词{i}")
    client_a.post("/study/level/1")
    client_b.post("/study/level/1")

    # A introduces (grades) two new cards today; only A's budget shrinks.
    first_two = Word.query.order_by(Word.id).limit(2).all()
    for w in first_two:
        client_a.post(f"/review/{w.id}/grade", data={"rating": "good"})

    assert f"{cap - 2} cards due" in client_a.get("/review").get_data(as_text=True)
    assert f"{cap} cards due" in client_b.get("/review").get_data(as_text=True)


def test_database_rejects_duplicate_review_for_same_user_and_word(users):
    """The UNIQUE(user_id, word_id) constraint itself, below the app's checks."""
    user_a, *_ = users
    word = _word("重复")
    db.session.add(Review(word=word, user_id=user_a.id))
    db.session.commit()

    db.session.add(Review(word=word, user_id=user_a.id))
    with pytest.raises(IntegrityError):
        db.session.commit()
    db.session.rollback()
