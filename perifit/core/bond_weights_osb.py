"""Bond weights for ordinary state-based (LPS) peridynamics (new in perifit 3.1.0).

LPS with influence function omega = 1 (perifit's OSB convention):

    theta_i = (d / m) sum_j beta_ij r_ij e_ij V_j ,          e_ij = extension of bond ij
    W_i     = kappa_d theta_i^2 / 2 + (alpha / 2) sum_j beta_ij (e_ij - theta_i r_ij / d)^2 V_j

with the weighted volume m kept at its analytical full-horizon value. For an affine displacement field
e_ij = r_ij n.eps.n, so theta_i and W_i are exact at every node if the bond weights reproduce the full-horizon
moments

    sum_j beta_ij r_ij^2 n^a V_j  =  int r^2 n^a dV       for all |a| = 2   (dilatation)
                                                            and all |a| = 4   (deviatoric energy)

i.e. perifit's bond-weight problem with the radial weight r^2 instead of r. Two moment sets are offered:
``"even"`` (default: only exponents that are all even, as perifit's bond-based set; the components with an odd
exponent vanish by reflection symmetry in complete families and at grid-aligned faces) and ``"full"`` (experimental:
every monomial of degree 2 and 4; the mixed ones have target 0 and remove spurious dilatation under shear at boundary
nodes, at the price of conditions that cannot all be met with non-negative weights at convex corners).
All monomials have even total degree, so a bond enters both end nodes with the same coefficient and one shared
beta keeps the stiffness symmetric. Solution as in perifit: minimum ||beta - 1|| subject to the moment rows
(row-normalised), LSMR, active set beta >= 0; optional LSMR damping for infeasible boundary nodes; or the exact
minimizer with ``solver="exact"`` (:mod:`perifit.core._kkt`).
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import LinearOperator, lsmr

from .bond_weights import BondWeightInfo, sphere_moment
from .families import build_bonds


def moment_set(d: int, kind: str = "full"):
    """Exponent tuples a with |a| in {2, 4} (1-D: only a = (2,))."""
    if d == 1:
        return [(2,)]
    out = []
    for deg in (2, 4):
        for a in itertools.product(range(deg + 1), repeat=d):
            if sum(a) == deg and (kind == "full" or all(k % 2 == 0 for k in a)):
                out.append(tuple(a))
    return out


def compute_bond_weights_osb(coords, volumes, horizon, bonds=None, moments="even", nonneg=True, damp=0.0,
                             rtol=1e-10, max_iter=None, solver="active_set"):
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 1)
    n, d = pts.shape
    vol = np.asarray(volumes, dtype=np.float64)
    bonds = build_bonds(pts, horizon) if bonds is None else np.asarray(bonds, dtype=np.int64)
    nb = len(bonds)
    bi, bj = bonds[:, 0], bonds[:, 1]
    xi = pts[bj] - pts[bi]
    r = np.linalg.norm(xi, axis=1)
    e = xi / r[:, None]
    mset = moment_set(d, moments)
    nc = len(mset)
    G = np.empty((nb, nc)); t = np.empty(nc)
    p = 2
    for k, a in enumerate(mset):
        G[:, k] = (r / horizon) ** p * np.prod(e ** np.asarray(a), axis=1) / horizon ** d
        t[k] = sphere_moment(a) / (p + d) if d > 1 else 2.0 / (p + 1)     # 1-D "sphere" = two points
    lo, hi = np.minimum(bi, bj), np.maximum(bi, bj)
    kk = np.arange(nc)
    indices = np.concatenate([lo[:, None] * nc + kk, hi[:, None] * nc + kk], axis=1).ravel()
    data = np.concatenate([G * vol[hi][:, None], G * vol[lo][:, None]], axis=1).ravel()
    indptr = np.arange(0, 2 * nc * nb + 1, 2 * nc)
    row_norm = np.sqrt(np.bincount(indices, data ** 2, minlength=n * nc))
    live = row_norm > 0.0
    Dsc = np.zeros(n * nc); Dsc[live] = 1.0 / row_norm[live]
    data *= Dsc[indices]
    A = csc_matrix((data, indices, indptr), shape=(n * nc, nb))
    At = A.T
    target = Dsc * np.tile(t, n)

    def solve(active):
        op = LinearOperator((n * nc, nb), dtype=np.float64, matvec=lambda x: A @ (active * x),
                            rmatvec=lambda y: active * (At @ y))
        sol = lsmr(op, target - A @ active, damp=damp, atol=rtol, btol=rtol,
                   maxiter=max_iter if max_iter is not None else 20000)
        return active * (1.0 + sol[0]), int(sol[2])

    if solver not in ("active_set", "exact"):
        raise ValueError(f"solver must be 'active_set' or 'exact', got {solver!r}")
    if solver == "exact":
        from ._kkt import solve_kkt
        beta, _, its, _ = solve_kkt(A[live], target[live])
        residual = float(np.linalg.norm(A @ beta - target) / np.linalg.norm(target))
        info = BondWeightInfo(residual, int(np.sum(beta == 0.0)), 1, its, int(np.sum(~live)))
        if residual > 1e-6:
            warnings.warn(f"OSB bond weights: moment equations satisfied only to a relative residual of {residual:.1e}",
                          RuntimeWarning, stacklevel=2)
        return bonds, beta, info

    active = np.ones(nb)
    beta, its = solve(active)
    passes = 1
    if nonneg:
        while passes < 50:
            neg = (beta < 0.0) & (active > 0.0)
            if not neg.any():
                break
            active[neg] = 0.0
            beta, its = solve(active)
            passes += 1
        beta = np.maximum(beta, 0.0)
    residual = float(np.linalg.norm(A @ beta - target) / np.linalg.norm(target))
    info = BondWeightInfo(residual, int(np.sum(beta == 0.0)), passes, its, int(np.sum(~live)))
    if residual > 1e-6:
        warnings.warn(f"OSB bond weights: moment equations satisfied only to a relative residual of {residual:.1e}",
                      RuntimeWarning, stacklevel=2)
    return bonds, beta, info


def weighted_volume(d: int, horizon: float) -> float:
    """m = int_{|xi|<delta} |xi|^2 dV (omega = 1)."""
    return {1: 2 * horizon ** 3 / 3, 2: math.pi * horizon ** 4 / 2, 3: 4 * math.pi * horizon ** 5 / 5}[d]
