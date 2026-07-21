"""Text-to-speech pipeline: turn a word's hanzi into a cached audio clip.

Kept as its own module (like `srs.py`), free of Flask and ORM imports, so the
generation logic can be unit-tested on its own with the network mocked.

Design notes:
- Clips are stored under `static/audio/` named by word id (`42.mp3`). The path
  is fully determined by the id, so there's no need to store an `audio_path`
  column on `words` — file existence already answers "generated yet?".
- Generation is LAZY: `ensure_audio` synthesizes a clip only if it isn't on
  disk yet, then returns its path. That makes it both the cache check and the
  cache fill, so the web route and the pre-warm script share one code path.
- gTTS (Google Translate TTS) is the engine: free, no API key, one call to an
  mp3. It needs internet, and quality is basic, but it's the simplest thing
  that works for a solo learning project.
"""

from pathlib import Path

from gtts import gTTS

# Clips live inside Flask's static/ folder so they can be served as static
# files. Resolved relative to THIS module, so it doesn't depend on the working
# directory the app or script was launched from.
AUDIO_DIR = Path(__file__).parent / "static" / "audio"

# Chinese (Mandarin) language code for gTTS.
LANG = "zh-CN"


def audio_path_for(word_id: int) -> Path:
    """Return the deterministic on-disk path for a word's audio clip.

    Pure string math — does not touch the filesystem or generate anything.
    """
    return AUDIO_DIR / f"{word_id}.mp3"


def ensure_audio(word) -> Path:
    """Make sure `word`'s pronunciation clip exists on disk, and return its path.

    If the clip is already cached, this is a no-op that just returns the path.
    Otherwise it synthesizes the audio from `word.chinese` via gTTS and writes
    it. Idempotent, so it's safe to call on every play and from the batch script.

    Takes any object with `.id` and `.chinese` (a Word, or a stand-in in tests),
    so this module never has to import the ORM.
    """
    path = audio_path_for(word.id)
    if path.exists():
        return path

    # Create static/audio/ on first use so a fresh clone doesn't need the (empty,
    # gitignored) folder committed. parents/exist_ok make this safe to repeat.
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    gTTS(text=word.chinese, lang=LANG).save(str(path))
    return path
