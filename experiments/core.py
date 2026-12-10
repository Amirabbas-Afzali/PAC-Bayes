"""
Core primitives for locating the InfAlign parametrization gap in finite spaces.

Setting (single prompt / contextual bandit):

    Y        finite response set, |Y| = n
    p_ref    reference policy on Y
    r        JUDGE reward -- defines the win rate. May have ties.
    rhat     SELECTOR reward -- what the inference-time procedure ranks by.

`rhat == r` makes T a calibrated procedure in the sense of InfAlign Def. 6
(selection depends on y only through its r-rank). `rhat != r` breaks that.

InfAlign objective (Def. 5):

    J(p) = W_r^T(p > p_ref) - beta * KL(p || p_ref)

InfAlign-CTRL restricts the RLHF reward to R = Phi(C_{r,p_ref}), which forces R
-- and hence log(p/p_ref) -- to be CONSTANT ON LEVEL SETS OF r, since C is a
strictly monotone transform of r. Theorem 1 imposes no such constraint. The gap
between the two optima is the object of interest.

Everything here is exact for finite Y, including reward ties, which the paper's
continuous-language-model analysis (Lemmas 4, 5) excludes.
"""

import numpy as np

# --------------------------------------------------------------------------
# basic quantities
# --------------------------------------------------------------------------


def win_matrix(r):
    """M[y, z] = 1{r_y > r_z} + 0.5 * 1{r_y == r_z}   (InfAlign w_r)."""
    r = np.asarray(r, dtype=float)
    return (r[:, None] > r[None, :]).astype(float) + 0.5 * (r[:, None] == r[None, :])


def group_ids(vals):
    """Ascending tie-group index per item, plus group count."""
    uniq, inv = np.unique(np.asarray(vals, dtype=float), return_inverse=True)
    return inv.astype(int), len(uniq)


def kl(p, p_ref):
    p = np.asarray(p, float)
    m = p > 0
    return float(np.sum(p[m] * np.log(p[m] / np.asarray(p_ref, float)[m])))


# --------------------------------------------------------------------------
# exact discrete inference-time procedures (ties handled)
# --------------------------------------------------------------------------


def _group_masses(p, gid, m):
    q = np.bincount(gid, weights=p, minlength=m)
    G = np.concatenate([[0.0], np.cumsum(q)[:-1]])   # mass strictly below group k
    H = G + q                                        # mass at or below group k
    return q, G, H


def selection_policy(p, gid, m, N, kind):
    """
    Distribution of the response returned by Best-of-N / Worst-of-N selection on
    `rhat`, with ties broken uniformly at random among sampled extremal draws.

    For a tie group A with mass q, below-mass G and H = G + q:

        pi_T(y) = p(y)/q * (H^N - G^N)          (BoN)
        pi_T(y) = p(y)/q * ((1-G)^N - (1-H)^N)  (WoN)

    With no ties this collapses to the familiar H^N - G^N. Note this is NOT the
    paper's Lemma 5 form (N * p * C^(N-1)), which assumes distinct rewards; the
    two agree only in the tie-free continuous limit.
    """
    q, G, H = _group_masses(p, gid, m)
    if kind == "bon":
        D = H ** N - G ** N
    elif kind == "won":
        D = (1.0 - G) ** N - (1.0 - H) ** N
    else:
        raise ValueError(kind)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(q > 0, D / np.where(q > 0, q, 1.0), 0.0)
    return p * ratio[gid]


def calibrated_reward(p, M):
    """C_{r,p}(y) = E_{z~p} w_r(y, z) = (M p)_y."""
    return M @ np.asarray(p, float)


# --------------------------------------------------------------------------
# objective and analytic gradient
# --------------------------------------------------------------------------


class Instance:
    """A synthetic InfAlign instance: (p_ref, judge r, selector rhat, T, beta)."""

    def __init__(self, p_ref, r, rhat, N, kind="bon"):
        self.p_ref = np.asarray(p_ref, float) / np.sum(p_ref)
        self.r = np.asarray(r, float)
        self.rhat = np.asarray(rhat, float)
        self.N = int(N)
        self.kind = kind
        self.n = len(self.p_ref)

        self.M = win_matrix(self.r)
        self.gid, self.m_sel = group_ids(self.rhat)      # selector tie groups
        self.lev, self.m_jud = group_ids(self.r)         # judge level sets

        # reference inference-time policy and the fixed vector c = M pi_ref^T,
        # i.e. the calibrated reward under pi_ref^T (InfAlign Eq. 2).
        self.pi_ref_T = selection_policy(self.p_ref, self.gid, self.m_sel,
                                         self.N, self.kind)
        self.c = self.M @ self.pi_ref_T

        # calibrated reward under the BASE policy: what CTRL's Phi sees.
        self.C_ref = self.M @ self.p_ref

    # -- pieces ------------------------------------------------------------

    def win_rate(self, p):
        piT = selection_policy(p, self.gid, self.m_sel, self.N, self.kind)
        return float(self.c @ piT)

    def objective(self, p, beta):
        return self.win_rate(p) - beta * kl(p, self.p_ref)

    def grad_p(self, p, beta):
        """d/dp of the objective (before any simplex reparametrization)."""
        q, G, H = _group_masses(p, self.gid, self.m_sel)
        N, c = self.N, self.c
        S = np.bincount(self.gid, weights=c * p, minlength=self.m_sel)
        A = np.where(q > 0, S / np.where(q > 0, q, 1.0), 0.0)

        # Both procedures share the shape
        #     dW/dp_j = D_t/q_t * c_j - D_t S_t / q_t^2
        #               + N * ( sum_{k>=t} aH_k  -  sum_{k>t} aG_k )
        # only the two arrays differ:
        #   BoN  dH_k/dp_j = 1{k>=t},  dG_k/dp_j = 1{k>t}
        #   WoN  Htail = 1-G, Gtail = 1-H, so the chain rule picks up a minus
        #        sign and swaps which index carries the >= and the >.
        if self.kind == "bon":
            D = H ** N - G ** N
            aH = A * H ** (N - 1)              # summed over k >= t
            aG = A * G ** (N - 1)              # summed over k >  t
        else:
            D = (1.0 - G) ** N - (1.0 - H) ** N
            aH = A * (1.0 - H) ** (N - 1)      # Gtail^(N-1), summed over k >= t
            aG = A * (1.0 - G) ** (N - 1)      # Htail^(N-1), summed over k >  t

        s1 = np.cumsum(aH[::-1])[::-1]         # sum_{k >= t}
        s2 = np.cumsum(aG[::-1])[::-1] - aG    # sum_{k >  t}

        qs = np.maximum(q, 1e-250)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            Dq = np.where(q > 0, D / qs, 0.0)
            DSq2 = np.nan_to_num(np.where(q > 0, D * S / qs ** 2, 0.0),
                                 nan=0.0, posinf=0.0, neginf=0.0)

        t = self.gid
        dW = Dq[t] * c - DSq2[t] + N * (s1[t] - s2[t])
        dKL = np.log(np.maximum(p, 1e-300) / self.p_ref) + 1.0
        return dW - beta * dKL
