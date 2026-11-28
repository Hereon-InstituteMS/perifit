"""Linearised ordinary state-based PD (LPS, omega = 1) with an optional multiplier per bond -- experimental.

Energy of node i (d = 1, 2, 3):
    theta_i = (d / m_i) sum_j f_ij r_ij e_ij V_j
    W_i     = k theta_i^2 / 2 + (alpha_i / 2) sum_j f_ij (e_ij - theta_i r_ij / d)^2 V_j
    e_ij    = n_ij . (u_j - u_i)                       (linearised extension)
Constants (derived by matching the energy of an affine field in a full horizon):
    1-D : k = E,                       alpha = 0
    2-D : k = E / (2 (1 - nu)) (plane stress) or lambda + mu (plane strain),  alpha = 8 mu / m
    3-D : k = E / (3 (1 - 2 nu)),      alpha = 15 mu / m
m_i: 'discrete' (sum_j r^2 V_j, standard LPS practice) or 'analytic' (full-horizon value, as perifit prescribes
for corrected models). f_ij: bond multiplier (1 for standard PD, (w_i + w_j)/2 for nodal weights, beta_b).
"""
from __future__ import annotations

import math

import numpy as np

from .core.bond_weights_osb import weighted_volume


class LPS:
    def __init__(self, nodes, volumes, bonds, factor, horizon, E, nu, m_mode="discrete", plane="stress"):
        X = np.asarray(nodes, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        self.X, self.d = X, X.shape[1]
        self.n = len(X)
        self.V = np.asarray(volumes, dtype=np.float64)
        b = np.asarray(bonds, dtype=np.int64)
        self.bi, self.bj = b[:, 0], b[:, 1]
        xi = X[self.bj] - X[self.bi]
        self.r = np.linalg.norm(xi, axis=1)
        self.e = xi / self.r[:, None]
        self.f = np.asarray(factor, dtype=np.float64)
        d = self.d
        mu = E / (2 * (1 + nu))
        if d == 1:
            self.k, a_const = E, 0.0
        elif d == 2:
            self.k = E / (2 * (1 - nu)) if plane == "stress" else E * nu / ((1 + nu) * (1 - 2 * nu)) + mu
            a_const = 8 * mu
        else:
            self.k, a_const = E / (3 * (1 - 2 * nu)), 15 * mu
        if m_mode == "discrete":
            r2V = self.r ** 2
            self.m = (np.bincount(self.bi, r2V * self.V[self.bj], minlength=self.n)
                      + np.bincount(self.bj, r2V * self.V[self.bi], minlength=self.n))
        else:
            self.m = np.full(self.n, weighted_volume(d, horizon))
        self.alpha = a_const / self.m
        # bond-wise constants
        self.Vi, self.Vj = self.V[self.bi], self.V[self.bj]

    def _ext(self, u):
        U = u.reshape(self.n, self.d)
        return np.einsum("bk,bk->b", self.e, U[self.bj] - U[self.bi])

    def theta(self, u):
        ex = self._ext(u)
        w = self.f * self.r * ex
        s = np.bincount(self.bi, w * self.Vj, minlength=self.n) + np.bincount(self.bj, w * self.Vi, minlength=self.n)
        return self.d * s / self.m, ex

    def energy_density(self, u):
        th, ex = self.theta(u)
        d = self.d
        ed_i = ex - th[self.bi] * self.r / d
        ed_j = ex - th[self.bj] * self.r / d
        dev = (np.bincount(self.bi, self.f * ed_i ** 2 * self.Vj, minlength=self.n)
               + np.bincount(self.bj, self.f * ed_j ** 2 * self.Vi, minlength=self.n))
        return 0.5 * self.k * th ** 2 + 0.5 * self.alpha * dev

    def K(self, u):
        """Internal force vector dE/du (E = sum_i V_i W_i): the action of the stiffness matrix."""
        d, r, f = self.d, self.r, self.f
        th, ex = self.theta(u)
        ed_i = ex - th[self.bi] * r / d
        ed_j = ex - th[self.bj] * r / d
        S = (np.bincount(self.bi, f * r * ed_i * self.Vj, minlength=self.n)
             + np.bincount(self.bj, f * r * ed_j * self.Vi, minlength=self.n))
        g = self.k * th * d - self.alpha * S                # per node
        Ti = self.Vi * self.Vj * f * (g[self.bi] * r / self.m[self.bi] + self.alpha[self.bi] * ed_i)
        Tj = self.Vi * self.Vj * f * (g[self.bj] * r / self.m[self.bj] + self.alpha[self.bj] * ed_j)
        fb = (Ti + Tj)[:, None] * self.e
        out = np.zeros((self.n, d))
        for k in range(d):
            out[:, k] = np.bincount(self.bj, fb[:, k], minlength=self.n) - np.bincount(self.bi, fb[:, k], minlength=self.n)
        return out.ravel()

    def block_diag_inv(self):
        """Approximate 1x1/2x2/3x3 diagonal blocks (bond-wise terms) for a block-Jacobi preconditioner."""
        d, r, f = self.d, self.r, self.f
        c = self.Vi * self.Vj * f * (self.alpha[self.bi] + self.alpha[self.bj]
                                     + self.k * d * d * r ** 2 * (self.Vj / self.m[self.bi] ** 2 + self.Vi / self.m[self.bj] ** 2))
        B = c[:, None, None] * self.e[:, :, None] * self.e[:, None, :]
        D = np.zeros((self.n, d, d))
        np.add.at(D, self.bi, B); np.add.at(D, self.bj, B)
        tr = np.trace(D, axis1=1, axis2=2)
        D += (np.where(tr > 0, 1e-12 * tr.max(), 1.0))[:, None, None] * np.eye(d)
        return np.linalg.inv(D)

    def solve(self, load, fixed, values, rtol=1e-10, maxit=200000):
        """K u = load with u[fixed] = values (PCG on the free dofs)."""
        n2 = self.n * self.d
        free = np.ones(n2, dtype=bool); free[fixed] = False
        up = np.zeros(n2); up[fixed] = values
        b = (np.asarray(load, float) - self.K(up)) * free
        Dinv = self.block_diag_inv()
        prec = lambda r_: np.einsum("nij,nj->ni", Dinv, r_.reshape(self.n, self.d)).ravel() * free
        x = np.zeros(n2); r_ = b.copy(); z = prec(r_); p = z.copy(); rz = r_ @ z; bn = np.linalg.norm(b); it = 0
        while np.linalg.norm(r_) > rtol * bn and it < maxit:
            Ap = self.K(p) * free; a = rz / (p @ Ap); x += a * p; r_ -= a * Ap
            z = prec(r_); rzn = r_ @ z; p = z + rzn / rz * p; rz = rzn; it += 1
        return x + up, it
