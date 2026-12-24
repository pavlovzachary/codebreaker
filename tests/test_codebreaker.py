"""
Tests for the codebreaker project. Run from this folder:

    python -m pytest -q                 everything
    python -m pytest -q -k text         stage 1: text_model.py
    python -m pytest -q -k cipher       stage 2: cipher.py
    python -m pytest -q -k score        stage 3: score.py
    python -m pytest -q -k metropolis   stage 4: metropolis.py
"""
from pathlib import Path

import numpy as np
import pytest

from codebreaker import cipher
from codebreaker import metropolis
from codebreaker import score
from codebreaker import text_model as tm

BOOK = Path(__file__).parent.parent / "data" / "Scarlet_Letter.txt"

# Not from the book, so the model has never seen it.
MESSAGE = """
The harbor was quiet when the last ferry came in, and nobody on the pier
seemed to notice that one passenger had stayed on board. She waited until the
lamps were put out, then walked down the ramp with a small brown suitcase and
a folded map. The town had changed since she was a child. The bakery on the
corner sold bicycles now, and the old theater had become a garage, but the
smell of salt and engine oil was exactly the same. She followed the road up
the hill, counting the houses under her breath, until she reached a gate with
a broken hinge. Somebody had planted roses along the path. A dog began to
bark, a window opened, and a voice she had not heard for twenty years asked
who was there at such an hour. For a moment she could not answer. She had
practiced this speech on trains and in hotel rooms, in front of mirrors and
strangers, and every word of it had just gone out of her head. So she put the
suitcase down in the wet grass, laughed quietly at herself, and said the only
thing that was left, which was her own name.
"""


@pytest.fixture(scope="module")
def M():
    """The English chain, estimated from the book."""
    raw = BOOK.read_text(encoding="utf-8")
    text = tm.clean_text(tm.strip_gutenberg(raw))
    return tm.transition_matrix(tm.pair_counts(tm.encode(text)))


def swap_key(a, b):
    """The identity key with letters number a and b exchanged."""
    key = np.arange(27)
    key[a], key[b] = b, a
    return key


# --- Stage 1: text_model.py -------------------------------------------------

def test_text_strip_gutenberg():
    raw = "license\n*** START OF THE EBOOK X ***\nHello\n*** END OF THE EBOOK X ***\nmore"
    assert tm.strip_gutenberg(raw).strip() == "Hello"
    with pytest.raises(ValueError):
        tm.strip_gutenberg("no markers here")


def test_text_clean():
    assert tm.clean_text("  Hello,\n\n world! 42 times ") == "HELLO WORLD TIMES"
    assert tm.clean_text("Custom-House") == "CUSTOM HOUSE"


def test_text_encode_decode():
    codes = tm.encode("AB Z")
    assert isinstance(codes, np.ndarray)
    assert codes.tolist() == [0, 1, 26, 25]
    assert tm.decode(codes) == "AB Z"


def test_text_pair_counts():
    F = tm.pair_counts(tm.encode("ABABA"))   # AB, BA, AB, BA
    assert F.shape == (27, 27)
    assert F[0, 1] == 2 and F[1, 0] == 2 and F.sum() == 4


def test_text_transition_matrix_smoothing():
    F = np.zeros((27, 27), dtype=int)
    F[0, 1] = 3
    M = tm.transition_matrix(F)
    assert np.allclose(M.sum(axis=1), 1)
    assert np.isclose(M[0, 1], 4 / 30)       # (3 + 1) / (3 + 27)
    assert np.isclose(M[0, 2], 1 / 30)
    assert np.isclose(M[5, 5], 1 / 27)       # a letter that never appeared


def test_text_english_chain(M):
    A, E, H, Q, T, U = (tm.ALPHABET.index(c) for c in "AEHQTU")
    assert (M > 0).all()
    assert M[Q].argmax() == U
    assert M[T].argmax() == H
    from codebreaker.matrix_operations import MarkovChain
    chain = MarkovChain(M)
    assert chain.is_regular and not chain.is_reversible
    assert chain.w[:26].argmax() == E


# --- Stage 2: cipher.py -----------------------------------------------------

def test_cipher_random_key():
    rng = np.random.default_rng(0)
    keys = [cipher.random_key(rng) for _ in range(20)]
    for key in keys:
        assert sorted(key.tolist()) == list(range(27))
        assert key[tm.SPACE] == tm.SPACE
    assert len({tuple(k.tolist()) for k in keys}) == 20


def test_cipher_apply_and_invert():
    key = cipher.random_key(np.random.default_rng(1))
    text = tm.clean_text(MESSAGE)
    secret = cipher.apply_key(text, key)
    assert secret != text
    assert cipher.apply_key(secret, cipher.invert_key(key)) == text
    assert cipher.apply_key("ABC A", swap_key(0, 1)) == "BAC B"


def test_cipher_accuracy():
    assert cipher.accuracy("AB CD", "AB CD") == 1
    assert cipher.accuracy("AB CD", "AB XY") == 0.5   # spaces do not count
    with pytest.raises(ValueError):
        cipher.accuracy("AB", "ABC")


# --- Stage 3: score.py ------------------------------------------------------

def test_score_matches_direct_product(M):
    """The count formula must agree with walking through the decrypted text."""
    text = "THE SCARLET LETTER"
    key = cipher.random_key(np.random.default_rng(2))
    F = tm.pair_counts(tm.encode(text))
    decrypted = tm.encode(cipher.apply_key(text, key))
    direct = sum(np.log(M[a, b]) for a, b in zip(decrypted, decrypted[1:]))
    assert np.isclose(score.log_score(F, np.log(M), key), direct)


def test_score_true_key_beats_random_keys(M):
    rng = np.random.default_rng(3)
    key = cipher.random_key(rng)
    secret = cipher.apply_key(tm.clean_text(MESSAGE), key)
    F, log_M = tm.pair_counts(tm.encode(secret)), np.log(M)
    true = score.log_score(F, log_M, cipher.invert_key(key))
    assert all(true > score.log_score(F, log_M, cipher.random_key(rng))
               for _ in range(200))


# --- Stage 4: metropolis.py -------------------------------------------------

def test_metropolis_propose_swap():
    rng = np.random.default_rng(4)
    key = cipher.random_key(rng)
    before = key.copy()
    for _ in range(300):
        new = metropolis.propose_swap(key, rng)
        assert np.array_equal(key, before)            # input not modified
        assert (new != key).sum() == 2                # exactly two changes
        assert sorted(new.tolist()) == list(range(27))
        assert new[tm.SPACE] == tm.SPACE


def test_metropolis_accept():
    rng = np.random.default_rng(5)
    assert all(metropolis.accept(-10.0, -9.0, rng) for _ in range(100))
    # The new key is half as plausible, so accept with probability 1/2
    rate = np.mean([metropolis.accept(-10.0, -10.0 + np.log(0.5), rng)
                    for _ in range(20000)])
    assert abs(rate - 0.5) < 0.02
    assert not any(metropolis.accept(0.0, -1000.0, rng) for _ in range(100))
    assert metropolis.accept(-5000.0, -1000.0, rng)   # huge gain, no overflow


def test_metropolis_run_chain(M):
    rng = np.random.default_rng(6)
    secret = cipher.apply_key(tm.clean_text(MESSAGE), cipher.random_key(rng))
    F, log_M = tm.pair_counts(tm.encode(secret)), np.log(M)
    start = cipher.random_key(rng)
    before = start.copy()
    result = metropolis.run_chain(F, log_M, start, 500, rng)
    assert np.array_equal(start, before)
    assert len(result.trace) == 501                   # the start plus 500 steps
    assert np.isclose(result.trace[0], score.log_score(F, log_M, start))
    assert np.isclose(result.best_score, max(result.trace))
    assert np.isclose(result.best_score, score.log_score(F, log_M, result.best_key))


def test_metropolis_cracks_the_code(M):
    rng = np.random.default_rng(7)
    text = tm.clean_text(MESSAGE)
    secret = cipher.apply_key(text, cipher.random_key(rng))
    result = metropolis.crack(secret, M, n_steps=5000, n_restarts=5, rng=rng)
    decrypted = cipher.apply_key(secret, result.best_key)
    assert cipher.accuracy(text, decrypted) > 0.95
