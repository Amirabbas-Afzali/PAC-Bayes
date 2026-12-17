"""The behavioural metric of an adapter frame, with damping, for any adapter size.

The calibration Fisher F has rank at most N (the number of calibration prompts). When the adapter
has more coordinates than that (LoRA-XS r = 8: u = 7,168 > N = 1,394; LoRA, VeRA: u ~ 10^5-10^6),
most directions are flat: the undamped behavioural code (preference.whitened) rounds them to zero in
every menu entry, so whatever the adapter learnt there is lost.

Damping replaces F by F + lambda I, lambda = c tr(F) / u with c from DAMPS (fixed in advance, so the
menu grows by a factor len(DAMPS) and the code pays ln of that): directions the calibration prompts
do not see are kept at a floor precision instead of being dropped. c = 0 is the undamped code.

Two representations, the same hypothesis class in spirit:
  dense    (u <= DENSE_MAX): F itself; the whitened coordinates are y_i = (phi_i + lambda)^gamma v_i^T w
           over all u eigenvectors of F (exactly the old code when c = 0).
  low-rank (u > DENSE_MAX):  only G (N x u per-prompt gradients) and l0 are stored, F = G_w^T G_w;
           its m non-flat eigenvectors V come from the N x N Gram matrix. The top block is coded as
           above; the residual r = w - V V^T w (the flat directions) is rounded in the parameter
           basis with step s / lambda^gamma and coded by its own spike-and-slab prior.

Everything here depends only on pi_ref, the frame and the unlabelled calibration prompts, never on S.
"""

import math
import os

import numpy as np

from preference.code_length import config_code_nats
from preference.fisher import sigmoid
from preference.whitened import EPS_GRID, PHI_FLOOR, log_cell_mass, q_code_v2

DENSE_MAX = 16384
DAMPS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)  # lambda = c * tr(F) / u
# residual block: up to ~10^6 coordinates, almost all zero, so zeros must be nearly free
PI0_RES = (0.5, 0.9, 0.99, 0.999, 1 - 1e-4, 1 - 1e-5, 1 - 1e-6, 1 - 1e-7)


class Metric:
    """Eigen-decomposition of the calibration Fisher of one frame (dense or low-rank)."""

    def __init__(self, V: np.ndarray, phi: np.ndarray, u: int, trace: float, dense: bool):
        self.V, self.phi, self.u, self.trace, self.dense = V, phi, u, trace, dense
        self.mean_eig = max(trace / u, 1e-300)
        self._frames = {}

    # -- construction ------------------------------------------------------------------------
    @classmethod
    def from_F(cls, F: np.ndarray) -> "Metric":
        phi, V = np.linalg.eigh((F + F.T) / 2)
        phi, V = np.clip(phi[::-1], 0, None), np.ascontiguousarray(V[:, ::-1])
        return cls(V, phi, len(F), float(phi.sum()), dense=True)

    @classmethod
    def from_gradients(cls, G: np.ndarray, l0: np.ndarray) -> "Metric":
        """F = (1/N) sum_i p_i (1 - p_i) g_i g_i^T without forming it: eigenvectors from the Gram
        matrix of the weighted gradients. V is kept in float32 (u x m)."""
        N = len(G)
        p = sigmoid(l0)
        a = np.sqrt(p * (1 - p) / N)
        Gw = np.asarray(G, np.float32) * a[:, None].astype(np.float32)
        gram = _gram_chunked(Gw)
        phi, U = np.linalg.eigh((gram + gram.T) / 2)
        phi, U = np.clip(phi[::-1], 0, None), U[:, ::-1]
        keep = phi > PHI_FLOOR * max(phi[0], 1e-300)
        phi, U = phi[keep], U[:, keep]
        Us = U / np.sqrt(phi)
        V = np.empty((Gw.shape[1], len(phi)), np.float32)  # u x m, orthonormal columns
        for j in range(0, Gw.shape[1], 65536):  # in float64, row chunk by row chunk
            V[j:j + 65536] = Gw[:, j:j + 65536].T.astype(np.float64) @ Us
        return cls(V, phi, Gw.shape[1], float(phi.sum()), dense=False)

    @classmethod
    def load(cls, fisher_dir: str) -> "Metric":
        z = np.load(os.path.join(fisher_dir, "fisher.npz"))
        if "F" in z.files:
            return cls.from_F(z["F"])
        return cls.from_gradients(z["G"], z["l0"])

    # -- frames and rounding -----------------------------------------------------------------
    def lam(self, damp: float) -> float:
        return damp * self.mean_eig

    def frame(self, gamma: float, damp: float):
        """(root, res_root): the whitening factors of the eigen-directions and of the residual."""
        key = (gamma, damp)
        if key not in self._frames:
            lam = self.lam(damp)
            root = (self.phi + lam) ** gamma
            if damp == 0:  # undamped: flat directions are dropped (as preference.whitened)
                root[self.phi < PHI_FLOOR * max(self.phi[0], 1e-300)] = 0.0
            res_root = 0.0 if (self.dense or damp == 0) else lam ** gamma
            self._frames[key] = (root, res_root)
        return self._frames[key]

    def project(self, w: np.ndarray) -> np.ndarray:
        """z = V^T w (the eigen-coordinates of w)."""
        w = np.asarray(w, np.float64)
        if self.dense:
            return self.V.T @ w
        return (self.V.T @ w.astype(np.float32)).astype(np.float64)

    def lift(self, z: np.ndarray) -> np.ndarray:
        """V z as float64."""
        if self.dense:
            return self.V @ z
        return (self.V @ z.astype(np.float32)).astype(np.float64)

    def quantise(self, w: np.ndarray, gamma: float, damp: float, s: float, z=None):
        """(q_top, q_res, w_hat): grid indices of the whitened coordinates at resolution s (and of
        the residual, low-rank and damped only; else None) and the adapter they describe."""
        root, res_root = self.frame(gamma, damp)
        w = np.asarray(w, np.float64)
        z = self.project(w) if z is None else z
        q = np.rint(root * z / s).astype(np.int64)
        q[root == 0] = 0
        z_hat = np.divide(s * q, root, out=np.zeros_like(z), where=root > 0)
        w_hat = self.lift(z_hat)
        q_res = None
        if res_root > 0:
            r = w - self.lift(z)
            q_res = np.rint(res_root * r / s).astype(np.int64)
            w_hat = w_hat + (s / res_root) * q_res
        return q, q_res, w_hat


def _gram_chunked(Gw: np.ndarray, chunk: int = 65536) -> np.ndarray:
    """Gw Gw^T in float64, accumulated over column chunks (Gw is N x u with u large)."""
    N = len(Gw)
    out = np.zeros((N, N))
    for j in range(0, Gw.shape[1], chunk):
        b = Gw[:, j:j + chunk].astype(np.float64)
        out += b @ b.T
    return out


def q_code_res(q: np.ndarray, s: float) -> dict:
    """Exact code length (nats) of the residual block under a uniform mixture of spike-and-slab
    product priors P(q_i) = pi0 [q_i = 0] + (1 - pi0) G_eps(q_i) over EPS_GRID x PI0_RES (each sums
    to 1). Coordinates are exchangeable, so the length depends only on the value counts."""
    vals, counts = np.unique(np.asarray(q, np.int64), return_counts=True)
    nz = vals != 0
    lens = []
    for eps in EPS_GRID:
        lg = log_cell_mass(vals, s, eps)
        for pi0 in PI0_RES:
            l = np.where(nz, math.log1p(-pi0) + lg, np.logaddexp(math.log(pi0), math.log1p(-pi0) + lg))
            lens.append(-float((counts * l).sum()))
    lens = np.array(lens)
    from scipy.special import logsumexp

    return {"nats": math.log(len(lens)) - float(logsumexp(-lens)),
            "nonzero": int(counts[nz].sum())}


def code_length_damped(q: np.ndarray, q_res, s: float, menu_size: int, seed: int) -> dict:
    """Total code length: which menu entry and the seed, the top block (preference.whitened v2
    code) and the residual block, if any."""
    top = q_code_v2(q, s)
    res = q_code_res(q_res, s) if q_res is not None else {"nats": 0.0, "nonzero": 0}
    overhead = config_code_nats(menu_size, seed)
    return {**top, "top_nats": top["nats"], "res_nats": res["nats"],
            "nonzero_top": top["nonzero"], "nonzero_res": res["nonzero"],
            "nonzero": top["nonzero"] + res["nonzero"], "nats": top["nats"] + res["nats"],
            "overhead": overhead, "total": overhead + top["nats"] + res["nats"]}
