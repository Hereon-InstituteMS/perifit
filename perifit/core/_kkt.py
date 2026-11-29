"""Exact minimum-change bond weights: the solution of

    min_beta 1/2 ||beta - 1||^2   subject to   A beta = t,   beta >= 0

(the Euclidean projection of the vector of ones onto {A beta = t, beta >= 0}) by a semismooth Newton method on the
dual. The Karush-Kuhn-Tucker conditions give beta(eta) = max(0, 1 + A^T eta), with the multipliers eta the root of

    F(eta) = A max(0, 1 + A^T eta) - t = 0 ,

the gradient of the convex dual function phi(eta) = 1/2 ||max(0, 1 + A^T eta)||^2 - t . eta. Newton step
(A P A^T + eps I) d = -F with P the diagonal of the bonds with 1 + A^T eta > 0 (sparse direct solve for small problems,
Jacobi-preconditioned conjugate gradients otherwise), Armijo line search on phi. An empty feasible set makes phi
unbounded below; the iteration then stops with a residual that does not decrease, and the residual is reported.

Unlike the active-set procedure of :func:`perifit.core.bond_weights.compute_bond_weights`, which never readmits a bond
it has set to zero, the result satisfies the optimality conditions, so it is the unique minimizer whenever the
constraints can be met. Used with ``solver="exact"``.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags, identity
from scipy.sparse.linalg import LinearOperator, cg, spsolve


def solve_kkt(A, t, eta0=None, tol=1e-12, max_iter=200, eps=1e-12, direct="auto", cg_rtol=1e-3,
              cg_maxiter=20000):
    """Return (beta, eta, iterations, relative residual) of the exact minimum-change problem for (A, t)."""
    nrow, nb = A.shape
    A = A.tocsr()
    At = A.T.tocsr()
    if direct == "auto":
        direct = nb <= 200_000
    eta = np.zeros(nrow) if eta0 is None else np.asarray(eta0, float).copy()
    A2 = A.multiply(A).tocsr()
    tn = np.linalg.norm(t)

    def parts(eta):
        z = 1.0 + At @ eta
        beta = np.maximum(z, 0.0)
        return z, beta, A @ beta - t, 0.5 * beta @ beta - t @ eta

    z, beta, F, phi = parts(eta)
    it = 0
    for it in range(max_iter):
        res = np.linalg.norm(F) / tn
        if res < tol:
            break
        P = (z > 0).astype(float)
        if direct:
            J = (A @ diags(P) @ At) + eps * identity(nrow, format="csr")
            d = spsolve(J.tocsc(), -F)
        else:
            dg = A2 @ P + eps
            dg[dg == 0] = 1.0
            op = LinearOperator((nrow, nrow), matvec=lambda v: A @ (P * (At @ v)) + eps * v, dtype=float)
            pre = LinearOperator((nrow, nrow), matvec=lambda v: v / dg, dtype=float)
            d, _ = cg(op, -F, rtol=min(cg_rtol, np.sqrt(res)), maxiter=cg_maxiter, M=pre)
        s, slope = 1.0, F @ d
        while True:
            z_n, beta_n, F_n, phi_n = parts(eta + s * d)
            if phi_n <= phi + 1e-4 * s * slope or s < 1e-10:
                break
            s *= 0.5
        eta, z, beta, F, phi = eta + s * d, z_n, beta_n, F_n, phi_n
    return beta, eta, it, float(np.linalg.norm(F) / tn)
