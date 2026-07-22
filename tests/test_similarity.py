"""Unit tests for the pure retrieval core in `similarity.py`.

Like `test_srs.py`, these run the algorithm in isolation on hand-built fake
vectors — no Flask, no DB, no real embedding model. That's the whole point of
keeping `cosine_top_k` pure: we can assert its ranking behavior with vectors
whose cosine relationships we know by construction.

NOTE: this file won't collect until you've written `cosine_top_k` in
similarity.py — the import below will fail first (the "red" in red-green). The
other test files still run.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from similarity import cosine_top_k, explain_nuance


# A tiny 3-D space is enough to reason about cosine by hand:
#   [1,0,0] and [0,1,0] are orthogonal (cosine 0)
#   [1,0,0] and [2,0,0] point the same way (cosine 1, despite different length)


# --- Step 2a: basic ranking -------------------------------------------------
# The core guarantee: results come back sorted by cosine similarity, highest
# first, as (index, score) pairs pointing back into the input matrix.


def test_identical_vector_ranks_first():
    matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.7, 0.7, 0.0],
        ],
        dtype="float32",
    )
    target = np.array([1.0, 0.0, 0.0], dtype="float32")  # identical to row 0

    results = cosine_top_k(target, matrix, k=2)

    top_index, top_score = results[0]
    assert top_index == 0
    assert top_score == pytest.approx(1.0, abs=1e-5)


# --- Step 2b: cosine ignores magnitude (the L2-normalize step) --------------
# A scaled copy of the target points the same direction, so it must still score
# ~1.0. This is the test that fails if you forget to normalize before the scan.


def test_magnitude_does_not_change_ranking():
    """A vector that is just `target * 3` should score ~1.0, not 3.0."""
    matrix = np.array(
        [
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.7, 0.7, 0.0],
        ],
        dtype="float32",
    )
    target = np.array([1.0, 0.0, 0.0], dtype="float32")  # row 0 scaled by 3

    results = cosine_top_k(target, matrix, k=2)

    top_index, top_score = results[0]
    assert top_index == 0
    assert top_score == pytest.approx(1.0, abs=1e-5)


# --- Step 2c: orthogonal vectors rank last ----------------------------------


def test_orthogonal_vector_ranks_last():
    """A vector orthogonal to the target (dot product 0) scores ~0.0 and ranks
    below any row that shares direction with the target."""
    matrix = np.array(
        [
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.7, 0.7, 0.0],
        ],
        dtype="float32",
    )
    target = np.array([1.0, 0.0, 0.0], dtype="float32")  # identical to row 0

    results = cosine_top_k(target, matrix, k=3)

    worst_index, worst_score = results[-1]
    assert worst_index == 1
    assert worst_score == pytest.approx(0, abs=1e-5)


# --- Step 2d: k limits how many results come back ---------------------------


def test_k_limits_number_of_results():
    """cosine_top_k(..., k=n) returns exactly n pairs (when the matrix has at
    least n rows to return)."""
    matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.7, 0.7, 0.0],
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 1.0]
        ],
        dtype="float32",
    )
    target = np.array([2.0, 0.0, 0.0], dtype="float32")  # identical to row 0

    results = cosine_top_k(target, matrix, k=4)

    assert len(results) == 4


# --- Step 2e: excluding the target's own row --------------------------------
# The word detail page must not list a word as its own neighbour. Decide how
# your signature handles this (e.g. an exclude_index arg, or the caller drops
# it) and write the test to match whatever you chose.


def test_target_row_can_be_excluded():
    """The target word should not appear among its own nearest neighbours."""
    matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.7, 0.7, 0.0],
        ],
        dtype="float32",
    )
    target = np.array([1.0, 0.0, 0.0], dtype="float32")  # identical to row 0

    results = cosine_top_k(target, matrix, k=1, exclude_index=0)

    top_index, top_score = results[0]
    assert top_index == 2  # row 0 (the word itself) is excluded -> row 2 is next-closest


# --- Step 3: explain_nuance (the RAG call), with a mocked client ------------
# explain_nuance makes one Claude call. Tests must never hit the network, so we
# use the injectable `client`: pass a hand-built fake whose messages.create()
# records the call and returns canned text. No API key, no mock/patch machinery
# — that plain-object substitution is the whole payoff of dependency injection.


class _FakeTextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _FakeResponse:
    def __init__(self, text):
        self.content = [_FakeTextBlock(text)]


class _FakeMessages:
    def __init__(self, recorder):
        self._recorder = recorder

    def create(self, **kwargs):
        self._recorder.update(kwargs)  # record what explain_nuance sent
        return _FakeResponse("快乐 is lighter and more everyday than 高兴.")


class FakeClient:
    """Stand-in for anthropic.Anthropic(): records the call, returns canned text."""

    def __init__(self):
        self.last_call = {}
        self.messages = _FakeMessages(self.last_call)


def test_explain_nuance_returns_text_and_sends_a_grounded_prompt():
    target = SimpleNamespace(chinese="快乐", pinyin="kuàilè", english="happy; joyful")
    neighbours = [
        SimpleNamespace(chinese="高兴", pinyin="gāoxìng", english="glad; pleased"),
        SimpleNamespace(chinese="开心", pinyin="kāixīn", english="happy; delighted"),
    ]
    client = FakeClient()

    result = explain_nuance(target, neighbours, client=client)

    # 1. returns the response text, unwrapped from the content blocks.
    assert result == "快乐 is lighter and more everyday than 高兴."
    # 2. the prompt is grounded in the retrieved words (the RAG part): the target
    #    and every neighbour appear in what we actually sent.
    sent_prompt = client.last_call["messages"][0]["content"]
    for hanzi in ["快乐", "高兴", "开心"]:
        assert hanzi in sent_prompt
    # 3. we called the model we intended.
    assert client.last_call["model"] == "claude-sonnet-5"
