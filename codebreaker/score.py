"""
score.py: measure how much a decryption looks like English.

    log score = sum over a, b of F[a, b] * log M[key[a], key[b]]

F holds the pair counts of the CIPHERTEXT, so it is computed only once.
"""
import numpy as np


def log_score(F, log_M, key):
    """
    Return the log score of a decryption key, as a float.
    """
    return (F*log_M[key][:,key]).sum()
