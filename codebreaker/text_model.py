"""
text_model.py: turn a book into a Markov chain on letters.

Pipeline (each function feeds the next):

    raw book -> strip_gutenberg -> clean_text -> encode -> pair_counts
             -> transition_matrix -> M

M feeds score.py; encode, decode and pair_counts are used everywhere.

Conventions:
    - 27 symbols: A..Z are the codes 0..25, and space is 26.
    - "text" is a str of those symbols; "codes" is the same text as an
      integer NumPy array.

Fill in each TODO, then run:  python -m pytest -q -k text
"""
import re

import numpy as np
from pathlib import Path

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ "
N_SYMBOLS = len(ALPHABET)   # 27
SPACE = 26                  # the code for " "


def strip_gutenberg(raw):
    """
    Return only the text between "*** START OF" and "*** END OF".
    Raise ValueError if either marker is missing.
    """
    _start=raw.find("*** START OF")
    if _start==-1:
        raise ValueError("Start marker missing in text")
    start=raw.find("\n",_start)
    end=raw.find("*** END OF")
    if end==-1:
            raise ValueError("End marker missing in text")
    return raw[start:end]


def clean_text(raw):
    """
    Uppercase the text, replace every run of characters outside A-Z with ONE
    space, and remove spaces at both ends.
        "  Hello,\\n\\n world! " -> "HELLO WORLD"
    """
    raw=raw.upper()
    raw=re.sub("’","",raw)
    raw=re.sub("'","",raw)
    return " ".join(re.findall(r"[A-Z]+", raw))


def encode(text):
    """
    Convert clean text to an integer array of codes: "AB Z" -> [0, 1, 26, 25].
    """
    code={}
    for c in range(N_SYMBOLS):
        code[ALPHABET[c]]=c
    text=list(text)
    for i in range(len(text)):
        text[i]=code[text[i]]
    return np.asarray(text,dtype=int)
        


def decode(codes):
    """Convert codes back to text: [0, 1, 26, 25] -> "AB Z"."""
    text={}
    for c in range(N_SYMBOLS):
        text[str(c)]=ALPHABET[c]
    codes=list(codes)
    for i in range(len(codes)):
        codes[i]=text[str(codes[i])]
    return "".join(codes)


def pair_counts(codes):
    """
    Return the 27 x 27 integer matrix F, where F[a, b] = number of times code b
    comes immediately after code a.
    """
    F=np.zeros((N_SYMBOLS,N_SYMBOLS))
    for i in range(len(codes)-1):
        a,b=codes[i],codes[i+1]
        F[a,b]+=1
    return F


def transition_matrix(F, alpha=1.0):
    """
    Return M, where M[a, b] = probability that b follows a:
    add alpha to every count (smoothing).
    """
    S=F+alpha
    t=S.sum(axis=1,keepdims=True)
    return S/t
