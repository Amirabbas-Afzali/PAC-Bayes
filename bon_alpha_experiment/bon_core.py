"""
Core math for the one-parameter BoN selector experiment.

Everything here is exact for a finite response set. No sampling is used: the
Best-of-N output distribution is computed in closed form, including selector
ties. See the experiment specification, sections 1, 2 and 4.

Conventions that matter and are easy to get wrong:

  * omega uses deterministic half-tie credit, NOT a Bradley-Terry sigmoid.
  * the comparator for every win rate is the UNPROCESSED reference p, never the
    BoN-processed reference.
  * tie groups are formed on a [0,1]-normalised score, comparing each response
    against the FIRST score of the current group so tolerances cannot chain.
"""

import numpy as np
from scipy.special import logsumexp

TIE_TOL = 1e-12
OBJ_TOL = 1e-10


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------

def calibrate(R, p):
    """C[y,u] = sum_z p_z (1{R_yu > R_zu} + 1/2 1{R_yu == R_zu})."""
    R = np.asarray(R, float)
    p = np.asarray(p, float)
    n, K = R.shape
    C = np.empty((n, K))
    for u in range(K):
        r = R[:, u]
        gt = (r[:, None] > r[None, :]).astype(float)
        eq = (r[:, None] == r[None, :]).astype(float)
        C[:, u] = (gt + 0.5 * eq) @ p
    return C


def type_welfare(q, C):
    """v_u = W_{r_u}(q > p) = sum_y q_y C[y,u]."""
    return np.asarray(q, float) @ C


# --------------------------------------------------------------------------
# selector family
# --------------------------------------------------------------------------

def phi(t, alpha):
    """Direct form, for validation only. Not used in the hot path."""
    t = np.asarray(t, float)
    if alpha == 1.0:
        return np.log(t)
    return (t ** (1.0 - alpha) - 1.0) / (1.0 - alpha)


def alpha_score(logC, w, alpha):
    """
    Log of the weighted power mean of C. Order-equivalent to
    s_alpha(y) = sum_u w_u phi_alpha(C[y,u]) for every fixed alpha, and stable
    at large alpha where the direct form underflows.
    """
    logC = np.asarray(logC, float)
    w = np.asarray(w, float)
    b = 1.0 - alpha
    if alpha == 1.0:
        return logC @ w
    if abs(b) < 1e-4:
        # expm1/log1p, to avoid cancellation as b -> 0
        return np.log1p(np.sum(w[None, :] * np.expm1(b * logC), axis=1)) / b
    return logsumexp(np.log(w)[None, :] + b * logC, axis=1) / b


# --------------------------------------------------------------------------
# exact Best-of-N with tie groups
# --------------------------------------------------------------------------

def group_scores(s, tie_tol=TIE_TOL):
    """
    Partition responses into equal-score groups, ascending.

    Returns (order, gstart, ngroups) where `order` sorts responses ascending by
    score and `gstart` holds the index in `order` at which each group begins.
    A response joins the current group when its normalised score is within
    tie_tol of that group's FIRST score.
    """
    s = np.asarray(s, float)
    lo, hi = s.min(), s.max()
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.arange(s.size), np.array([0]), 1
    sn = (s - lo) / (hi - lo)
    order = np.argsort(sn, kind="stable")
    ss = sn[order]
    gstart = [0]
    first = ss[0]
    for i in range(1, ss.size):
        if ss[i] - first > tie_tol:
            gstart.append(i)
            first = ss[i]
    return order, np.array(gstart, int), len(gstart)


def bon_distribution(p, order, gstart, N, renorm_log=None):
    """
    Exact BoN output distribution.

    For a tie group B with reference mass m_B, mass strictly below G_B and
    H_B = G_B + m_B:   q_y = p_y / m_B * (H_B^N - G_B^N).

    N independent draws from p; uniform choice among sampled POSITIONS holding
    the best score, which is what the group formula encodes.
    """
    p = np.asarray(p, float)
    if N == 1:
        return p.copy()
    ps = p[order]
    ends = np.append(gstart[1:], ps.size)
    m = np.add.reduceat(ps, gstart)
    H = np.cumsum(m)
    total = H[-1]
    if abs(total - 1.0) > 1e-9:
        raise ValueError("reference mass %.3e away from 1" % (total - 1.0))
    H[-1] = 1.0                       # exact, per spec 4.1
    G = H - m

    mass = np.empty_like(m)
    zero = G <= 0.0
    mass[zero] = H[zero] ** N
    nz = ~zero
    if np.any(nz):
        lh, lg = np.log(H[nz]), np.log(G[nz])
        mass[nz] = np.exp(N * lh) * (-np.expm1(N * (lg - lh)))

    if np.any(mass < -1e-12):
        raise ValueError("negative BoN group mass")
    mass = np.maximum(mass, 0.0)
    tot = mass.sum()
    if abs(tot - 1.0) > 1e-9:
        raise ValueError("BoN mass %.3e away from 1" % (tot - 1.0))
    if renorm_log is not None and abs(tot - 1.0) > 0:
        renorm_log.append(float(tot - 1.0))
    mass = mass / tot

    q = np.empty_like(ps)
    rep = np.repeat(np.arange(m.size), ends - gstart)
    q = ps / m[rep] * mass[rep]
    out = np.empty_like(q)
    out[order] = q
    return out


# --------------------------------------------------------------------------
# objective and metrics
# --------------------------------------------------------------------------

def delta_J(v, w):
    """sum_u w_u log(2 v_u). Reference sampling gives 0."""
    return float(np.asarray(w, float) @ np.log(2.0 * np.asarray(v, float)))


def geometric_mean(v, w):
    return float(np.exp(np.asarray(w, float) @ np.log(np.asarray(v, float))))


def metrics(q, C, w, R, minority=None):
    v = type_welfare(q, C)
    w = np.asarray(w, float)
    harmed = float(w @ (v < 0.5 - 1e-10))
    shortfall = float(w @ np.maximum(0.0, 0.5 - v))
    return dict(dJ=delta_J(v, w), GM=geometric_mean(v, w),
                v_bar=float(w @ v), v_min=float(v.min()),
                v_minority=float(v[minority]) if minority is not None else np.nan,
                harmed_weight=harmed, shortfall=shortfall,
                pooled_reward=float(q @ (np.asarray(R, float) @ w)),
                v=v)


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------

def baseline_scores(C, logC, w, R):
    """The fixed, non-tuned selectors of spec section 5."""
    w = np.asarray(w, float)
    return {"pool": np.asarray(R, float) @ w,          # oracle: cardinal rewards
            "pop_alpha0": C @ w,
            "response_nash_alpha1": logC @ w,
            "max_min": C.min(axis=1)}


# --------------------------------------------------------------------------
# generators (spec section 6)
# --------------------------------------------------------------------------

def gen_A(rng, n=14, w_min=0.2, a=0.8):
    """Conflicting two-type population. Column 0 majority, column 1 minority."""
    r_maj = rng.normal(size=n)
    e = rng.normal(size=n)
    r_min = -a * r_maj + np.sqrt(max(0.0, 1.0 - a * a)) * e
    R = np.column_stack([r_maj, r_min])
    w = np.array([1.0 - w_min, w_min])
    p = rng.dirichlet(2.0 * np.ones(n))
    return R, w, p


def gen_B(rng, n=14, K=3, rho=0.2, kappa=0.8):
    """Three-type heterogeneous population with a shared latent factor g."""
    g = rng.normal(size=n)
    E = rng.normal(size=(n, K))
    eps = rng.normal(size=K)
    R = np.exp(kappa * eps)[None, :] * (np.sqrt(rho) * g[:, None]
                                        + np.sqrt(max(0.0, 1.0 - rho)) * E)
    w = rng.dirichlet(5.0 * np.ones(K))
    p = rng.dirichlet(2.0 * np.ones(n))
    return R, w, p


# --------------------------------------------------------------------------
# alpha grids (spec section 8)
# --------------------------------------------------------------------------

ALPHA_MAX = 32.0


def initial_grid():
    g = np.concatenate([np.arange(0.0, 4.0 + 1e-9, 0.05),
                        np.arange(4.25, 8.0 + 1e-9, 0.25),
                        np.arange(9.0, 16.0 + 1e-9, 1.0),
                        np.array([18.0, 20.0, 24.0, 28.0, 32.0])])
    return _dedup_keep_exact(g)


def dense_grid():
    g = np.r_[np.linspace(0, 4, 401), np.linspace(4, 16, 241),
              np.linspace(16, 64, 97)]
    return _dedup_keep_exact(g)


def shared_grid():
    return _dedup_keep_exact(np.r_[initial_grid(), dense_grid()])


def _dedup_keep_exact(g):
    g = np.sort(np.asarray(g, float))
    keep = [g[0]]
    for x in g[1:]:
        if x - keep[-1] > 1e-9:
            keep.append(x)
    out = np.array(keep)
    for exact in (0.0, 1.0):                 # preserve the two named members
        if not np.any(np.abs(out - exact) < 1e-15):
            out = np.sort(np.append(out, exact))
        else:
            out[np.argmin(np.abs(out - exact))] = exact
    return out
