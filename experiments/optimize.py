"""
Global optimizers for the InfAlign objective over three nested policy classes.

  UNRESTRICTED   p in the full simplex  (Theorem 1: R*(x,.) arbitrary)
  CTRL           log(p/p_ref) constant on level sets of r
                 (InfAlign-CTRL: R = Phi(C_{r,p_ref}), Phi arbitrary)
  EXP-TILT       Phi restricted to the paper's family sign(t) e^{t u}

CTRL is solved as the *best member of the whole class*, not any particular Phi,
so a measured gap is a lower bound on the gap against a practical solver.

SEARCH SYMMETRY. The objective is non-concave in general (see
probe_concavity.py), so an apparent gap can be an optimizer artifact: whichever
class is searched harder wins. `solve_pair` therefore cross-seeds the two
searches -- the unrestricted solve is seeded with the CTRL optimum, and the
CTRL solve is seeded with the PROJECTION of the unrestricted optimum onto the
CTRL class. When the judge reward is injective the projection is exact, so the
two classes coincide and the measured gap must collapse to 0; that is the
control in E0 and the reason this machinery exists.
"""

import numpy as np
from scipy.optimize import minimize

_OPT = dict(maxiter=4000, ftol=1e-15, gtol=1e-11)


def _softmax(theta):
    z = theta - np.max(theta)
    e = np.exp(z)
    return e / np.sum(e)


def project_to_ctrl(inst, p):
    """
    phi with  p_ctrl ∝ p_ref * exp(phi[level])  matching p's level masses.
    Within each judge level p_ctrl reverts to the reference proportions, which
    is exactly the CTRL structural constraint. Exact (lossless) iff the judge
    reward is injective.
    """
    P = np.bincount(inst.lev, weights=p, minlength=inst.m_jud)
    Pref = np.bincount(inst.lev, weights=inst.p_ref, minlength=inst.m_jud)
    return np.log(np.maximum(P, 1e-300)) - np.log(np.maximum(Pref, 1e-300))


# --------------------------------------------------------------------------


def solve_ctrl(inst, beta, n_trials=8, warms=()):
    """Best policy of the form p ∝ p_ref * exp(phi[level(y)])."""
    lev, m = inst.lev, inst.m_jud
    logref = np.log(inst.p_ref)

    def negJ(phi):
        p = _softmax(logref + phi[lev])
        J = inst.objective(p, beta)
        g = inst.grad_p(p, beta)
        gp = g * p
        P = np.bincount(lev, weights=p, minlength=m)
        gpsum = np.bincount(lev, weights=gp, minlength=m)
        return -J, -(gpsum - P * float(np.sum(gp)))

    inits = [np.zeros(m)] + [np.asarray(w, float).copy() for w in warms]
    rng = np.random.default_rng(0)
    for k in range(n_trials):
        inits.append(rng.normal(0, [0.5, 1.0, 2.0, 4.0, 8.0][k % 5], m))

    best = None
    for phi0 in inits:
        res = minimize(negJ, phi0, jac=True, method="L-BFGS-B", options=_OPT)
        if best is None or res.fun < best.fun:
            best = res
    return _softmax(logref + best.x[lev]), -best.fun, best.x


def solve_unrestricted(inst, beta, n_restarts=12, seed=0, seed_policies=()):
    """Optimum over the full simplex, by multi-start L-BFGS."""
    logref = np.log(inst.p_ref)

    def negJ(theta):
        p = _softmax(theta)
        J = inst.objective(p, beta)
        g = inst.grad_p(p, beta)
        return -J, -(p * (g - float(g @ p)))

    inits = [logref.copy()]
    inits += [np.log(np.maximum(sp, 1e-12)) for sp in seed_policies]
    rng = np.random.default_rng(seed)
    for k in range(n_restarts):
        inits.append(logref + rng.normal(0, [0.5, 1.0, 2.0, 4.0, 8.0][k % 5], inst.n))

    best, vals = None, []
    for th0 in inits:
        res = minimize(negJ, th0, jac=True, method="L-BFGS-B", options=_OPT)
        vals.append(-res.fun)
        if best is None or res.fun < best.fun:
            best = res
    return _softmax(best.x), -best.fun, np.array(vals)


def solve_pair(inst, beta, n_restarts=12, seed=0, warm_phi=None, warm_p=()):
    """
    Cross-seeded solve of both classes. Returns (p_u, J_u, p_c, J_c, phi_c, vals).
    Guarantees J_u >= J_c and gives CTRL the unrestricted search's information.
    """
    p_u0, J_u0, vals0 = solve_unrestricted(inst, beta, n_restarts, seed,
                                           seed_policies=list(warm_p))
    warms = [project_to_ctrl(inst, p_u0)]
    if warm_phi is not None:
        warms.append(warm_phi)
    p_c, J_c, phi_c = solve_ctrl(inst, beta, warms=warms)
    p_u, J_u, vals = solve_unrestricted(inst, beta, n_restarts, seed,
                                        seed_policies=[p_c, p_u0] + list(warm_p))
    return p_u, J_u, p_c, J_c, phi_c, np.concatenate([vals0, vals])


def solve_exp_tilt(inst, beta, t_grid=None):
    """
    The paper's practical family: R = Phi_t(C_{r,p_ref}), Phi_t(u)=sign(t)e^{tu}.
    One free scalar t, found by dense grid search.
    """
    if t_grid is None:
        t_grid = np.concatenate([
            -np.geomspace(0.05, 40, 160)[::-1], [0.0], np.geomspace(0.05, 40, 160)])
    logref = np.log(inst.p_ref)
    u = inst.C_ref
    best_J, best_p, best_t = -np.inf, None, None
    for t in t_grid:
        R = u if t == 0.0 else np.sign(t) * np.exp(t * u)
        p = _softmax(logref + R / beta)
        J = inst.objective(p, beta)
        if J > best_J:
            best_J, best_p, best_t = J, p, t
    return best_p, best_J, best_t
