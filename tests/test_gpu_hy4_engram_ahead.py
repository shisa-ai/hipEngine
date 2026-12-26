"""Engram rows read one chunk early: used for the named tokens only, and released with the session."""
from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from tests._hy41_checkpoint import checkpoint, config, tokenizer_files
from tests._rocm_guard import hip_runtime_available

pytestmark = pytest.mark.skipif(not hip_runtime_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module")
def generator(tmp_path_factory):
    from hipengine import LLM

    path = tmp_path_factory.mktemp("hy41-ahead")
    checkpoint(path, config(sparse=True))
    tokenizer_files(path)
    with closing(LLM(str(path), max_sequence_length=2048)) as llm:
        llm.prepare()
        yield llm._get_text_generator()


def prefill(generator, first, second, named):
    """Logits of two chunks, and every read as (tokens, prefetcher)."""
    reads = []
    with closing(generator._make_session(2048, len(first) + len(second))) as session:
        start = session._read_engram

        def read(history, tokens):
            reads.append((tuple(tokens), start(history, tokens)))
            return reads[-1][1]

        session._read_engram = read
        if named is not None:
            session.read_ahead(named)
        session.prefill_chunk(first)
        logits = session.prefill_chunk(second)
    return logits, reads


def test_named_tokens_are_read_once_and_others_are_read_again(generator):
    rng = np.random.default_rng(4)
    first, second, other = (tuple(rng.integers(0, 58, 300).tolist()) for _ in range(3))
    want, plain = prefill(generator, first, second, None)
    right, once = prefill(generator, first, second, second)
    wrong, again = prefill(generator, first, second, other)
    assert want is not None
    assert [t for t, _ in plain] == [t for t, _ in once] == [first, second]
    assert [t for t, _ in again] == [first, other, second]
    np.testing.assert_array_equal(right, want)
    np.testing.assert_array_equal(wrong, want)
    assert all(p.closed for _, p in (*plain, *once, *again))


def test_a_session_closed_before_the_named_chunk_ends_its_read(generator):
    rng = np.random.default_rng(5)
    first, named = (tuple(rng.integers(0, 58, 300).tolist()) for _ in range(2))
    reads = []
    session = generator._make_session(2048, 600)
    try:
        start = session._read_engram
        session._read_engram = lambda history, tokens: reads.append(start(history, tokens)) or reads[-1]
        session.read_ahead(named)
        session.prefill_chunk(first)
        assert len(reads) == 2 and not reads[1].closed
        thread = reads[1].thread
    finally:
        session.close()
    assert reads[1].closed and not thread.is_alive()
