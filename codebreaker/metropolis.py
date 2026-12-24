"""
metropolis.py: a Markov chain on the 26! keys, built so that its stationary
distribution pi is proportional to the score.

    propose_swap -> accept -> run_chain -> crack

Fill in each TODO, then run:  python -m pytest -q -k metropolis
"""
from collections import namedtuple

import numpy as np

from .cipher import random_key
from .score import log_score
from .text_model import encode, pair_counts

# best_key:   the highest-scoring key the chain visited
# best_score: its log score
# trace:      the log score of the current key at every step
RunResult = namedtuple("RunResult", ["best_key", "best_score", "trace"])


def propose_swap(key, rng):
    """
    Return a NEW key equal to `key` with the values at two different, randomly
    chosen letters exchanged. Do not move space or modify 'key'.
    """
    a,b=tuple(rng.choice(len(key)-1,size=2,replace=False))
    copy_key=key.copy()
    copy_key[a],copy_key[b]=copy_key[b],copy_key[a]
    return copy_key


def accept(current_score, new_score, rng):
    """
    Return True if the chain should move to the new key. Metropolis rule:
    accept with probability min(1, pi(new) / pi(current)). 
    """
    log_p=new_score-current_score
    if log_p>0:
        return True
    else:
        return rng.random()<np.exp(log_p)


def run_chain(F, log_M, start_key, n_steps, rng):
    """
    Run n_steps of Metropolis from start_key and return a RunResult.
    trace has n_steps + 1 entries, beginning with the score of start_key.
    """
    current_key=start_key
    best_score=log_score(F,log_M,current_key)
    current_score=best_score
    best_key=start_key
    trace=[current_score]
    for _ in range(n_steps):
        new_key=propose_swap(current_key,rng)
        new_score=log_score(F,log_M,new_key)
        if new_score>best_score:
            best_score=new_score
            best_key=new_key
        if accept(current_score,new_score,rng):
            current_key=new_key
            current_score=new_score
        trace.append(current_score)
    return RunResult(best_key,best_score,trace)
    
def run_chain_show_keys(F, log_M, start_key, n_steps, rng):
    """
    Run n_steps of Metropolis from start_key and return a RunResult.
    trace has n_steps + 1 entries, beginning with the score of start_key.
    """
    current_key=start_key
    best_score=log_score(F,log_M,current_key)
    current_score=best_score
    best_key=start_key
    trace=[current_key]
    for _ in range(n_steps):
        new_key=propose_swap(current_key,rng)
        new_score=log_score(F,log_M,new_key)
        if new_score>best_score:
            best_score=new_score
            best_key=new_key
        if accept(current_score,new_score,rng):
            current_key=new_key
            current_score=new_score
        trace.append(best_key)
    return RunResult(best_key,best_score,trace)
    


def crack(ciphertext, M, n_steps, n_restarts, rng):
    """
    Run n_restarts chains, each from a fresh random key, and return the
    RunResult with the highest best_score.
    """
    F=pair_counts(encode(ciphertext))
    log_M=np.log(M)
    best_run=None
    for _ in range(n_restarts):
        start_key=random_key(rng)
        result=run_chain(F,log_M,start_key,n_steps,rng)
        if best_run is None:
            best_run=result
        else:
            if result.best_score>best_run.best_score:
                best_run=result
    return best_run

def crack_show_keys(ciphertext, M, n_steps, n_restarts, rng):
    """
    Run n_restarts chains, each from a fresh random key, and return the
    RunResult with the highest best_score.
    """
    F=pair_counts(encode(ciphertext))
    log_M=np.log(M)
    best_run=None
    for _ in range(n_restarts):
        start_key=random_key(rng)
        result=run_chain_show_keys(F,log_M,start_key,n_steps,rng)
        if best_run is None:
            best_run=result
        else:
            if result.best_score>best_run.best_score:
                best_run=result
    return best_run