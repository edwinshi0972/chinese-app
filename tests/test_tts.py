"""Tests for the TTS pipeline (tts.py).

gTTS is mocked out everywhere here, so these tests never touch the network and
run instantly. AUDIO_DIR is redirected to a per-test tmp folder so we never
write real clips into static/audio/. What we actually check is the caching
contract: the path is deterministic, and gTTS is called exactly when — and only
when — a clip is missing.
"""

from types import SimpleNamespace

import pytest

import tts


@pytest.fixture
def fake_gtts(monkeypatch):
    """Replace gTTS with a stub that records calls and writes a dummy file.

    Returns a list of (text, lang) tuples, one per gTTS(...) construction, so a
    test can assert how many times synthesis happened.
    """
    calls = []

    class FakeGTTS:
        def __init__(self, text, lang):
            calls.append((text, lang))

        def save(self, path):
            # Stand in for a real mp3 so later existence checks see a file.
            with open(path, "wb") as f:
                f.write(b"fake-mp3")

    monkeypatch.setattr(tts, "gTTS", FakeGTTS)
    return calls


@pytest.fixture
def audio_dir(tmp_path, monkeypatch):
    """Point AUDIO_DIR at a throwaway folder for the duration of a test."""
    monkeypatch.setattr(tts, "AUDIO_DIR", tmp_path / "audio")
    return tmp_path / "audio"


def _word(word_id, chinese="你好"):
    """A minimal stand-in for a Word — ensure_audio only needs id + chinese."""
    return SimpleNamespace(id=word_id, chinese=chinese)


def test_audio_path_is_deterministic_and_pure(audio_dir):
    # Same id -> same path, named by id, and nothing gets written just by asking.
    assert tts.audio_path_for(42) == audio_dir / "42.mp3"
    assert tts.audio_path_for(42) == tts.audio_path_for(42)
    assert not audio_dir.exists()


def test_ensure_audio_generates_when_missing(audio_dir, fake_gtts):
    path = tts.ensure_audio(_word(7, chinese="学习"))

    assert path == audio_dir / "7.mp3"
    assert path.exists()
    # Synthesized exactly once, with the hanzi and the Mandarin lang code.
    assert fake_gtts == [("学习", tts.LANG)]


def test_ensure_audio_is_cached_on_second_call(audio_dir, fake_gtts):
    word = _word(7)
    tts.ensure_audio(word)
    tts.ensure_audio(word)  # file now exists -> must not synthesize again

    assert len(fake_gtts) == 1


# --- Route (app.py) --------------------------------------------------------
# These spin up Flask to exercise /words/<id>/audio as real requests, still
# with gTTS mocked so no network is hit.

import app as appmod
from models import db, Word


@pytest.fixture
def client(audio_dir, fake_gtts):
    with appmod.app.app_context():
        db.create_all()
        yield appmod.app.test_client()
        db.session.remove()
        db.drop_all()


def test_audio_route_serves_generated_clip(client):
    word = Word(chinese="你好", pinyin="nǐ hǎo", english="hello", hsk_level=1)
    db.session.add(word)
    db.session.commit()

    resp = client.get(f"/words/{word.id}/audio")

    assert resp.status_code == 200
    assert resp.mimetype == "audio/mpeg"
    assert resp.get_data() == b"fake-mp3"


def test_audio_route_unknown_word_is_404(client):
    assert client.get("/words/999999/audio").status_code == 404
