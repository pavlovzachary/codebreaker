"""
cipher.py: make keys, and use them to encrypt and decrypt.

A key is an integer array of length 27, a permutation of the codes 0..26:
    key[c] = the code that c is replaced by
Space always maps to itself: key[26] == 26.
"""
import numpy as np

from .text_model import SPACE, decode, encode


def random_key(rng):
    """
    Return a uniformly random key with space fixed.
    """
    return np.append(rng.permutation(26),SPACE)


def invert_key(key):
    """
    Return the inverse permutation: if key[a] == b, then inverse[b] == a.
    """
    inverse=np.zeros(len(key),dtype=int)
    inverse[key] = np.arange(len(key))
    return inverse

def apply_key(text, key):
    """
    Replace every symbol of text according to key, and return the new text.
    """
    codes=encode(text)
    return decode(key[codes])


def accuracy(text, guess):
    """
    Return the fraction of LETTERS that match, ignoring positions where text
    has a space. Raise ValueError if the lengths differ.
    """
    if len(text)!=len(guess):
        raise ValueError("Lengths differ")
    if isinstance(text, str):
        text=encode(text)
    if isinstance(guess, str):
        guess=encode(guess)
    #defaults to comparing codes so the function works with text and code directly
    #program mutates codes, so it makes no sense to compare only text if we need to convert to codes anyway
    return ((text==guess) & (text!=SPACE)).sum()/(text!=SPACE).sum()
