"""Route tests for the word-detail "similar words" feature (app.py).

Like the review-route tests, these spin up Flask + an in-memory DB. The Claude
call is never made for real: `similarity.explain_nuance` is monkeypatched, so
these tests are fully offline and need no API key. The nearest-neighbour math
runs for real on tiny hand-built embeddings.
"""

import numpy as np
import pytest

import app as appmod
import similarity
from models import db, Word


@pytest.fixture
def client():
    """A test client with fresh, empty tables and a cleared embedding cache.

    The embedding matrix is memoized in app.py, so it must be reset around each
    test — otherwise one test's seeded vectors leak into the next.
    """
    # Consistent with the other route tests: disable CSRF so the test client can
    # post forms without first fetching a token (these tests are GET-only today,
    # but this keeps the route-test setup uniform).
    appmod.app.config["WTF_CSRF_ENABLED"] = False
    with appmod.app.app_context():
        db.create_all()
        appmod.reset_embedding_cache()
        yield appmod.app.test_client()
        db.session.remove()
        db.drop_all()
        appmod.reset_embedding_cache()


def _word(chinese, vec, **kwargs):
    """Create a Word with a hand-built embedding, and return it."""
    word = Word(
        chinese=chinese,
        pinyin="p",
        english="a sense",
        hsk_level=1,
        embedding=similarity.to_blob(np.array(vec, dtype="float32")),
        **kwargs,
    )
    db.session.add(word)
    db.session.commit()
    return word


def test_cached_nuance_is_shown_without_calling_claude(client, monkeypatch):
    # nuance is already cached, so explain_nuance must NOT be called.
    monkeypatch.setattr(
        similarity, "explain_nuance",
        lambda *a, **k: pytest.fail("explain_nuance should not run when nuance is cached"),
    )
    target = _word("快乐", [1.0, 0.0, 0.0], nuance="快乐 is the casual, everyday one.")
    near = _word("高兴", [0.9, 0.1, 0.0])
    _word("桌子", [0.0, 0.0, 1.0])  # far away — still listed (k=5), just ranked low

    resp = client.get(f"/words/{target.id}")
    body = resp.get_data(as_text=True)

    assert resp.status_code == 200
    assert "快乐 is the casual, everyday one." in body  # cached explanation shown
    assert "高兴" in body                                # nearest neighbour listed
    assert f"/words/{near.id}" in body                   # and linked to its page


def test_nuance_is_generated_and_cached_on_first_view(client, monkeypatch):
    calls = []

    def fake_explain(target, neighbours, **kwargs):
        calls.append((target.chinese, [n.chinese for n in neighbours]))
        return "generated nuance blurb"

    monkeypatch.setattr(similarity, "explain_nuance", fake_explain)

    target = _word("快乐", [1.0, 0.0, 0.0])
    _word("高兴", [0.9, 0.1, 0.0])

    resp = client.get(f"/words/{target.id}")
    assert "generated nuance blurb" in resp.get_data(as_text=True)
    assert len(calls) == 1  # generated once
    # persisted, so a second view serves from the column instead of regenerating
    assert db.session.get(Word, target.id).nuance == "generated nuance blurb"
    client.get(f"/words/{target.id}")
    assert len(calls) == 1


def test_word_without_embedding_shows_no_similar_section(client, monkeypatch):
    monkeypatch.setattr(
        similarity, "explain_nuance",
        lambda *a, **k: pytest.fail("no embedding -> no Claude call"),
    )
    word = Word(chinese="孤", pinyin="gū", english="alone", hsk_level=6)  # no embedding
    db.session.add(word)
    db.session.commit()

    resp = client.get(f"/words/{word.id}")
    assert resp.status_code == 200
    assert "Similar words" not in resp.get_data(as_text=True)
