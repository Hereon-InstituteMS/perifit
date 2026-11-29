"""Bond weights of the linear peridynamic solid (model 'osb') and the exact minimum-change solver (3.1.0)."""
import numpy as np
import pytest

import perifit
from perifit.core.bond_weights import compute_bond_weights
from perifit.core.bond_weights_osb import compute_bond_weights_osb, weighted_volume
from perifit.core.families import build_bonds
from perifit.lps import LPS


def _square(n=16, m=4.0):
    g = np.arange(n) + 0.5
    X = np.array(np.meshgrid(g, g, indexing="ij")).reshape(2, -1).T
    return X, np.ones(len(X)), m * (1 + 1e-9)


def _interior(X, delta, n):
    c = (n - 1) / 2 + 0.5
    return np.flatnonzero(np.all(np.abs(X - c) < c - delta - 0.5, axis=1))


class TestStateBased:
    @pytest.fixture(scope="class")
    @classmethod
    def square(cls):
        X, V, delta = _square()
        bonds, beta, info = compute_bond_weights_osb(X, V, delta)
        return X, V, delta, bonds, beta, info

    def test_conditions_met_and_nonnegative(self, square):
        *_, beta, info = square
        assert info.residual < 1e-8
        assert beta.min() >= 0.0

    def test_homogeneous_deformation_exact_at_every_node(self, square):
        """A homogeneous strain without shear in the grid axes involves only the imposed (all-even) components, so
        theta_i = tr(eps) and W_i = plane-stress energy at every node, including corners."""
        X, V, delta, bonds, beta, _ = square
        E, nu = 1.0, 0.3
        lps = LPS(X, V, bonds, beta, delta, E, nu, m_mode="analytic")
        eps = np.array([[1.0e-3, 0.0], [0.0, -0.7e-3]])
        u = (X @ eps.T).ravel()
        th = lps.theta(u)[0]
        W = lps.energy_density(u)
        mu = E / (2 * (1 + nu)); lam = E * nu / (1 - nu ** 2)
        W_cl = 0.5 * lam * np.trace(eps) ** 2 + mu * np.sum(eps * eps)
        assert np.allclose(th, np.trace(eps), rtol=1e-7)
        assert np.allclose(W, W_cl, rtol=1e-7)

    def test_stiffness_symmetric_psd_with_rigid_modes_only(self, square):
        X, V, delta, bonds, beta, _ = square
        for nu in (0.1, 0.3, 0.45):
            lps = LPS(X, V, bonds, beta, delta, 1.0, nu, m_mode="analytic")
            n2 = X.size
            K = np.column_stack([lps.K(np.eye(n2)[k]) for k in range(n2)])
            assert np.abs(K - K.T).max() < 1e-12 * np.abs(K).max()
            ev = np.linalg.eigvalsh(0.5 * (K + K.T))
            assert ev[0] > -1e-10 * ev[-1]
            assert np.sum(ev < 1e-10 * ev[-1]) == 3            # two translations, one rotation

    def test_weighted_volume(self):
        assert weighted_volume(2, 2.0) == pytest.approx(np.pi * 2.0 ** 4 / 2)


class TestExactSolver:
    @pytest.mark.parametrize("m", [3.0, 4.0])
    def test_bond_based_exact_meets_kkt_and_matches_active_set_on_a_square(self, m):
        X, V, delta = _square(14, m)
        bonds, beta_as, _ = compute_bond_weights(X, V, delta)
        _, beta_ex, info = compute_bond_weights(X, V, delta, bonds=bonds, solver="exact")
        assert info.residual < 1e-10
        assert beta_ex.min() >= 0.0
        # on a square the active set reaches the minimizer (verified in the JPD-01 study)
        assert np.abs(beta_ex - beta_as).max() < 1e-6
        obj_ex, obj_as = 0.5 * np.sum((beta_ex - 1) ** 2), 0.5 * np.sum((beta_as - 1) ** 2)
        assert obj_ex <= obj_as * (1 + 1e-9)

    def test_state_based_exact(self):
        X, V, delta = _square(12)
        bonds, beta_as, _ = compute_bond_weights_osb(X, V, delta)
        _, beta_ex, info = compute_bond_weights_osb(X, V, delta, bonds=bonds, solver="exact")
        assert info.residual < 1e-10
        obj_ex, obj_as = 0.5 * np.sum((beta_ex - 1) ** 2), 0.5 * np.sum((beta_as - 1) ** 2)
        assert obj_ex <= obj_as * (1 + 1e-9)

    def test_api_passes_model_and_solver(self):
        X, V, delta = _square(10)
        b1, w1 = perifit.bond_weights(X, V, delta, model="osb", solver="exact")
        b2, w2 = perifit.bond_weights(X, V, delta, model="bb", solver="exact")
        assert np.array_equal(b1, b2) and w1.shape == w2.shape

    def test_unknown_solver(self):
        X, V, delta = _square(8)
        with pytest.raises(ValueError, match="solver"):
            compute_bond_weights(X, V, delta, solver="newton")
