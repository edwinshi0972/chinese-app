"""Meaning-similarity engine: embeddings + (later) cosine retrieval + RAG.

Kept as its own module (like `srs.py` and `tts.py`), free of Flask and ORM
imports, so the logic can be unit-tested on its own. This file grows over
Phase 6; for now it holds only the two impure edges the batch script needs:

- `embed_text` / `embed_texts` — turn text into a vector. This is the one
  model-loading piece; isolated here so nothing else has to know about torch.
- `to_blob` / `from_blob` — the float32 <-> bytes conversion. Keeping the
  storage format in one place means the batch script (which writes) and the
  retrieval code (which reads, later) can never disagree about the layout.

The pure, tested core (`cosine_top_k`) and the Claude call (`explain_nuance`)
land in later steps.

Design notes:
- Embeddings are stored as raw float32 bytes on `words.embedding` (see models.py).
  ~384 floats x 4 bytes = ~1.5 KB/word, so the whole HSK set is a few MB — small
  enough to hold in a NumPy matrix in memory and brute-force scan, no vector DB.
- Model: a local multilingual sentence-transformer. Local + offline + free +
  deterministic + no second API key, at the cost of a heavier install (torch).
  The model name lives here alone, so switching models is a one-line change.
- We embed hanzi + English gloss but NOT pinyin: the English carries the meaning
  signal, and pinyin is phonetic — feeding it in would leak sound-similarity into
  a feature that is meant to be about meaning. (Sound-alike is a separate idea.)
"""

import numpy as np

# Multilingual MiniLM: 384-dim, ~120 MB, CPU-fast, understands both the Chinese
# and the English in our composed text. Downloaded once, then cached on disk by
# sentence-transformers. Swap this string to try a larger model (e.g.
# "sentence-transformers/paraphrase-multilingual-mpnet-base-v2").
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Loading the model takes a few seconds and pulls in torch, so we do it lazily
# and only once, on the first call that actually needs it. Importing this module
# stays cheap (handy for tests that only touch to_blob/from_blob).
_model = None


def get_model():
    """Load (once) and return the sentence-transformer model."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # local import: keep torch off the import path until needed

        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of strings into a (len(texts), dim) float32 matrix.

    Batching through one encode() call is far faster than looping one string at
    a time, so this is what the batch script should use.
    """
    vectors = get_model().encode(texts)
    return np.asarray(vectors, dtype="float32")


def embed_text(text: str) -> np.ndarray:
    """Embed a single string into a 1-D float32 vector.

    Convenience wrapper over `embed_texts` for the query-time case (embedding one
    target word to find its neighbours).
    """
    return embed_texts([text])[0]


def to_blob(vector: np.ndarray) -> bytes:
    """Serialize a vector to the raw float32 bytes stored in words.embedding."""
    return np.asarray(vector, dtype="float32").tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    """Read a words.embedding blob back into a 1-D float32 vector."""
    return np.frombuffer(blob, dtype="float32")

def cosine_top_k(target_vec, matrix, k, exclude_index=None, matrix_is_normalized=False):
    """Return the `k` rows of `matrix` most cosine-similar to `target_vec`.

    `matrix` is (N, D) — one word vector per row — and `target_vec` is (D,).
    Returns a list of (index, score) pairs, highest score first, where `index`
    is the row's position in `matrix` so the caller can map it back to a word.

    Pass `exclude_index` to drop one row from the results (used to stop a word
    from being its own nearest neighbour). We exclude by *masking its score*,
    never by removing the row — deleting a row would renumber every row after
    it and break the index -> word mapping this function promises.

    `matrix_is_normalized`: set True when the caller has ALREADY L2-normalized
    every row of `matrix`, so we can skip re-normalizing all N rows on every
    call. The live app normalizes its fixed embedding matrix once, at cache-build
    time, and passes True (see app.get_embedding_cache) — turning each query into
    a single dot product. The unit tests pass raw vectors and leave it False, so
    the normalization still happens here and their by-hand cosines hold.
    """
    # L2-normalize so cosine similarity is just a dot product. keepdims keeps the
    # per-row norms as a column (N, 1), so each row is divided by its own norm.
    # The target is a single vector, so normalizing it here is always cheap; only
    # the (N, D) matrix normalization is worth hoisting out via matrix_is_normalized.
    target_normalized = target_vec / np.linalg.norm(target_vec)
    if matrix_is_normalized:
        matrix_normalized = matrix
    else:
        matrix_normalized = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)

    # One score per row: (N, D) @ (D,) -> (N,). Indices line up with `matrix`.
    scores = matrix_normalized @ target_normalized

    # Knock the excluded row out of contention without disturbing the numbering.
    if exclude_index is not None:
        scores[exclude_index] = -np.inf

    # Highest-scoring indices first. argsort is ascending, so take the tail and
    # reverse. (argpartition would skip the full sort, but at N~5k a full sort is
    # sub-millisecond and this reads more clearly.)
    top_indices = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in top_indices]


# --- RAG nuance explanation (Phase 6 step 3) -------------------------------

# Sonnet 5: near-Opus quality on this short explanatory task at lower cost. The
# per-call cost is a fraction of a cent either way at our volume, so this is
# chosen on fit, not price. The name lives here alone, so swapping is one line.
EXPLAIN_MODEL = "claude-sonnet-5"

# The stable "who you are / how to answer" instruction. Kept as a SYSTEM prompt,
# separate from the per-word data (which goes in the user turn), so the role
# never varies request-to-request — the natural home for a system prompt.
EXPLAIN_SYSTEM = (
    "You are a Chinese-language tutor. Given a target word and a few words with "
    "similar meanings, explain how the target differs from each so a learner knows "
    "when to use which. Open with one sentence on the target word, then give one "
    "short bullet point per neighbour. Format the answer in Markdown, but do not "
    "include a title or heading — start directly with the sentence. Keep each point "
    "practical and concise."
)


def _build_prompt(target, neighbours) -> str:
    """Compose the user-turn text: the target word plus its retrieved neighbours.

    Pure string-building, no network — so the prompt can be unit-tested on its
    own, without a client. `target` and each neighbour are duck-typed word
    objects with .chinese / .pinyin / .english (real Word rows at runtime; tiny
    fakes in tests), which is what keeps this module free of any ORM import.
    """
    prompt = f"The target word is {target.chinese} ({target.pinyin}) : {target.english}. Its neighbours are: "
    for i in range(len(neighbours)):
        prompt += f"{neighbours[i].chinese} ({neighbours[i].pinyin}) : {neighbours[i].english}"
        if i != len(neighbours) - 1:
            prompt += ", "
    prompt += ". Explain the nuance between the target word and its neighbours."
    return prompt


def explain_nuance(target, neighbours, *, client=None) -> str:
    """Explain how `target` differs from its nearest-meaning `neighbours`.

    The RAG step: the neighbours that cosine_top_k retrieved become the context
    for a single Claude call, and we return its explanation as a plain string.

    `client` is keyword-only and injectable: tests pass a stub so they never hit
    the network or need an API key (the same decoupling that keeps the srs/tts
    tests offline). Left as None, we lazily build a real anthropic.Anthropic().
    """
    prompt = _build_prompt(target, neighbours)

    if client is None:
        import anthropic  # lazy import: keep the SDK off the module import path

        client = anthropic.Anthropic()

    response = client.messages.create(
        model=EXPLAIN_MODEL,
        max_tokens=1024,
        system=EXPLAIN_SYSTEM,
        # Short task; low effort keeps it fast/cheap. Sonnet 5 runs adaptive
        # thinking by default (no `thinking` arg needed).
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}],
    )

    # response.content is a list of blocks; join the text ones into a string.
    return "".join(block.text for block in response.content if block.type == "text")