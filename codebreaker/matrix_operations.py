"""
matrix_operations.py: the machinery for finite Markov chains.

Roadmap (each section uses the ones above it):

    1. Validation and classification
         validate_transition_matrix, reachable_from, absorbing_states,
         is_absorbing_chain, is_ergodic, is_regular
    2. Absorbing chains
         canonical_form -> Q, R
         fundamental_matrix_absorbing   N = (I - Q)^-1
         absorption_times               t = N@1
         absorption_probabilities       B = N@R
         absorption_time_variance       (2N - I) t - t_sq
    3. Ergodic chains
         stationary_distribution        w@P = w, sum(w) = 1
         fundamental_matrix_ergodic     Z = (I - P + W)^-1
         mean_recurrence_times          r_i = 1 / w_i
         mean_first_passage_matrix      m_ij = (z_jj - z_ij) / w_j
         clt_variance                   sigma_j^2 = 2 w_j z_jj - w_j - w_j^2
         is_reversible                  w_i p_ij = w_j p_ji

Conventions:
    - P is a square NumPy array; P[i, j] = probability of moving from i to j.
    - States are the integers 0..n-1, in the order of P's rows.
    - Results for absorbing chains are indexed by position in the
      `transient` / `absorbing` lists that canonical_form returns.
"""
import numpy as np
from collections import deque, namedtuple

TOL = 1e-10   # treat |x| < TOL as zero when comparing floats
CanonicalForm=namedtuple("CanonicalForm", ["Q", "R","transient","absorbing"])


# ---------------------------------------------------------------------------
# 1. Validation and classification
# ---------------------------------------------------------------------------

def validate_transition_matrix(P, tol=TOL):
    """
    Convert P to a float NumPy array and check it is
    square, nonnegative (up to tol), and every row sums to 1.
    Raise ValueError if any fail.
    """
    P=np.array(P,dtype=float)
    if P.ndim!=2:
        raise ValueError("Input must be two dimensional matrix")
    if P.shape[0]!=P.shape[1]:
        raise ValueError("Input must be a square matrix")
    if (P<-tol).any():
        raise ValueError("All entries must be nonnegative")
    row_sums=P.sum(axis=1)
    if not np.allclose(row_sums,1):
        bad=np.nonzero(~np.isclose(row_sums,1))[0]
        raise ValueError(f"Rows do not sum to 1, {bad.tolist()}")
    return P


def reachable_from(P, i):
    """
    Return the set of states reachable from state i in zero or more steps.
    """
    return MarkovChain(P)._reachable_from(i).copy()


def absorbing_states(P):
    """Return the sorted list of states i with P[i, i] == 1."""
    return list(MarkovChain(P).absorbing_states)


def is_absorbing_chain(P):
    """
    True if the chain has at least one absorbing state AND every state can
    reach some absorbing state.
    """
    return MarkovChain(P).is_absorbing


def is_ergodic(P):
    """True if every state can reach every other state."""
    return MarkovChain(P).is_ergodic


def is_regular(P):
    """
    True if some power of P has all entries strictly positive.

    Wielandt's
    theorem says for an n-state chain, if any power works, then the power
    (n - 1)^2 + 1 works.
    """
    return MarkovChain(P).is_regular



# ---------------------------------------------------------------------------
# 2. Absorbing chains
# ---------------------------------------------------------------------------

def canonical_form(P):
    """
    Return (Q, R, transient, absorbing), where
        Q=matrix of intra-transient state transitions
        R=matrix of transient-to-absorbing state transitions
        transient = list of transient states
        absorbing = list of absorbing states
    Raise ValueError if P is not an absorbing chain.
    Note that transients and absorbers are returned in original order, but reindexed. 
    """
    chain=MarkovChain(P)
    return (chain.Q,chain.R,list(chain.transient_states),list(chain.absorbing_states))




def fundamental_matrix_absorbing(P):
    """
    N = (I - Q)^-1.  N[a, b] = expected number of visits to transient
    state transient[b], starting from transient[a] (start is included).
    """
    return MarkovChain(P).N


def absorption_times(P):
    """
    t = N@1.  t[a] = expected number of steps until absorption from transient[a].
    """
    return MarkovChain(P).t
    


def absorption_probabilities(P):
    """
    B = N@R.  B[a, k] = probability that the chain started at transient[a]
    is absorbed in absorbing[k].
    """
    return MarkovChain(P).B


def absorption_time_variance(P):
    """
    Variance of T (the number of steps until absorption), one entry per
    transient starting state:
        t2 = (2N - I) t - t_sq,   where t_sq is t squared entrywise.
    """
    return MarkovChain(P).t_var
    


# ---------------------------------------------------------------------------
# 3. Ergodic chains
# ---------------------------------------------------------------------------

def stationary_distribution(P):
    """
    Return the unique probability vector w with w P = w.
    Raise ValueError if P is not ergodic.

    We use w (I - P + C) = (1, ..., 1). 
    I - P + C is invertible for an ergodic chain.
    Transposing both sides and using np.solve gives w. 
    """
    return MarkovChain(P).w


def fundamental_matrix_ergodic(P):
    """
    Z = (I - P + W)^-1, where every row of W equals w.
    """
    return MarkovChain(P).Z


def mean_recurrence_times(P):
    """r_i = expected number of steps to return to i, starting at i = 1 / w_i."""
    return MarkovChain(P).r


def mean_first_passage_matrix(P):
    """
    M[i, j] = expected number of steps to first reach j from i (0 on the diagonal):
        m_ij = (z_jj - z_ij) / w_j
    """
    return MarkovChain(P).M


def clt_variance(P):
    """
    sigma_j^2 = lim (variance of S_n) / n, where S_n = number of visits to j
    in the first n steps:
        sigma_j^2 = 2 w_j z_jj - w_j - w_j^2
    """
    return MarkovChain(P).clt_var


def is_reversible(P, tol=TOL):
    """
    True if detailed balance holds: w_i p_ij = w_j p_ji for all i, j.
    """
    return MarkovChain(P).is_reversible


# ---------------------------------------------------------------------------
# Markov Chain Object Class
# ---------------------------------------------------------------------------

class MarkovChain:

    def __init__(self,P):
        self._P=validate_transition_matrix(P).copy()
        self._P.flags.writeable=False
        self._n=len(self._P)
        self._absorbers=self._absorbing_states()
        self._absorbing_set=set(self._absorbers)
        self._is_absorbing = all(self._reachable_from(node) & self._absorbing_set for node in range(self._n))
        self._is_ergodic=all(len(self._reachable_from(node))==self._n for node in range(self._n))
        self._cache={}

    def _absorbing_states(self):
        absorbers=[]
        for i in range(self._n):
            if np.isclose(self._P[i,i],1):
                absorbers.append(i)
        return absorbers

    def _reachable_from(self, i):
        reachable=set()
        que=deque([i])
        while que:
            node=deque.popleft(que)
            if node not in reachable:
                reachable.add(node)
            adjacent=np.nonzero(self._P[node]>TOL)[0]
            for neighbor in adjacent:
                if neighbor not in reachable:
                    reachable.add(int(neighbor))
                    que.append(neighbor)
        return reachable

    @property
    def is_absorbing(self):
        return self._is_absorbing

    @property
    def is_ergodic(self):
        return self._is_ergodic

    @property
    def is_regular(self):
        return self._is_regular

    @property
    def P(self):
        return self._P

    def _canonical_form(self):
        if "canonical_form" not in self._cache:
            if not self.is_absorbing:
                raise ValueError("Canonical form requires an absorbing matrix")
            transients=[x for x in range(self._n) if x not in self._absorbing_set]
            Q=self._P[np.ix_(transients,transients)]
            R=self._P[np.ix_(transients,self._absorbers)]
            cf=CanonicalForm(Q,R,transients,self._absorbers)
            cf.Q.flags.writeable = False
            cf.R.flags.writeable = False
            self._cache["canonical_form"]=cf
        return self._cache["canonical_form"]
    
    @property
    def Q(self):
        return self._canonical_form().Q

    @property
    def R(self):
        return self._canonical_form().R

    @property
    def transient_states(self):
        return tuple(self._canonical_form().transient)

    @property
    def absorbing_states(self):
        return tuple(self._absorbers)

    @property
    def N(self):
        if "N" not in self._cache:
            if not self.is_absorbing:
                raise ValueError("N requires an absorbing matrix")
            n=len(self.Q)
            N=np.linalg.inv(np.eye(n)-self.Q)
            N.flags.writeable=False
            self._cache["N"]=N
        return self._cache["N"]

    @property
    def B(self):
        if "B" not in self._cache:
            if not self.is_absorbing:
                raise ValueError("B requires an absorbing matrix")
            n=len(self.Q)
            B=np.linalg.solve(np.eye(n)-self.Q,self.R)
            B.flags.writeable=False
            self._cache["B"]=B
        return self._cache["B"] 

    @property
    def t(self):
        if "t" not in self._cache:
            if not self.is_absorbing:
                raise ValueError("t requires an absorbing matrix")
            n=len(self.Q)
            t=np.linalg.solve(np.eye(n)-self.Q,np.ones(n))
            t.flags.writeable=False
            self._cache["t"]=t
        return self._cache["t"] 
    
    @property
    def t_var(self):
        if "t_var" not in self._cache:
            if not self.is_absorbing:
                raise ValueError("t_var requires an absorbing matrix")
            n=len(self.Q)
            u=np.linalg.solve(np.eye(n)-self.Q,self.t+self.Q@self.t)
            t_var=u-self.t**2
            t_var.flags.writeable=False
            self._cache["t_var"]=t_var
        return self._cache["t_var"] 

    @property
    def w(self):
        if "w" not in self._cache:
            if not self.is_ergodic:
                raise ValueError("w requires an ergodic matrix")
            w=np.linalg.solve((np.eye(self._n)-self._P+np.ones((self._n,self._n))).T,np.ones(self._n))
            w.flags.writeable=False
            self._cache["w"]=w
        return self._cache["w"]

    @property
    def Z(self):
        if "Z" not in self._cache:
            if not self.is_ergodic:
                raise ValueError("Z requires an ergodic matrix")
            Z=np.linalg.inv(np.eye(self._n)-self._P+np.outer(np.ones(self._n),self.w))
            Z.flags.writeable=False
            self._cache["Z"]=Z
        return self._cache["Z"]

    @property
    def r(self):
        if "r" not in self._cache:
            if not self.is_ergodic:
                raise ValueError("r requires an ergodic matrix")
            r=1/self.w
            r.flags.writeable=False
            self._cache["r"]=r
        return self._cache["r"]

    @property
    def M(self):
        if "M" not in self._cache:
            if not self.is_ergodic:
                raise ValueError("M requires an ergodic matrix")
            M=(np.diag(self.Z)[None,:]-self.Z)*self.r[None,:]
            M.flags.writeable=False
            self._cache["M"]=M
        return self._cache["M"]

    @property
    def clt_var(self):
        if "clt_var" not in self._cache:
            if not self.is_ergodic:
                raise ValueError("clt_var requires an ergodic matrix")
            clt_var=2*self.w*np.diag(self.Z)-self.w-self.w**2
            clt_var.flags.writeable=False
            self._cache["clt_var"]=clt_var
        return self._cache["clt_var"]

    @property
    def is_regular(self):
        if "is_regular" not in self._cache:
            if not self.is_ergodic:
                raise ValueError("Regularty requires ergodic matrix")
            _is_regular=bool(np.linalg.matrix_power(self._P>TOL,(self._n-1)**2+1).all())
            self._cache["is_regular"]=_is_regular
        return self._cache["is_regular"]

    @property
    def is_reversible(self):
        if "is_reversible" not in self._cache:
            if not self.is_ergodic:
                raise ValueError("Reversibility requires ergodic matrix")
            F=self._P*self.w[:,None]
            _is_reversible=np.allclose(F,F.T,atol=TOL)
            self._cache["is_reversible"]=_is_reversible
        return self._cache["is_reversible"]


    