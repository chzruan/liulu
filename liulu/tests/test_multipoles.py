"""Tests for Legendre multipole projection.

Tests with a known analytic xi(s, mu) = 1 + mu^2 (monopole and quadrupole
are analytically known).
"""

import numpy as np
import pytest

from liulu.numerics.multipoles import multipoles_from_2d, wedges_from_2d


def test_monopole_isotropic():
    """For xi(s, mu) = A (constant), xi_0 = A, xi_2 = 0, xi_4 = 0."""
    A = 0.5

    def xi_func(s_perp, s_par):
        return np.full_like(s_perp, A)

    s = np.array([10.0, 20.0, 50.0])
    result = multipoles_from_2d(xi_func, s, n_mu=50)

    np.testing.assert_allclose(result[0], A, atol=1e-10)
    np.testing.assert_allclose(result[2], 0.0, atol=1e-10)
    np.testing.assert_allclose(result[4], 0.0, atol=1e-10)


def test_quadrupole_mu2():
    """For xi(s, mu) = mu^2, monopole = 1/3, quadrupole = 2/3."""
    # xi_0 = (1) * int_0^1 mu^2 * L_0(mu) dmu = 1/3
    # xi_2 = (5) * int_0^1 mu^2 * L_2(mu) dmu
    #       = 5 * int_0^1 mu^2 * (3*mu^2 - 1)/2 dmu
    #       = 5 * [3/10 - 1/6] = 5 * 2/15 = 2/3

    def xi_func(s_perp, s_par):
        s = np.sqrt(s_perp**2 + s_par**2)
        mu = np.where(s > 0, s_par / s, 0.0)
        return mu**2

    s = np.array([10.0, 50.0])
    result = multipoles_from_2d(xi_func, s, n_mu=100)

    np.testing.assert_allclose(result[0], 1.0 / 3.0, atol=1e-8)
    np.testing.assert_allclose(result[2], 2.0 / 3.0, atol=1e-8)


def test_wedge_isotropic():
    """For xi = const, all wedges equal the constant."""
    A = 1.5

    def xi_func(s_perp, s_par):
        return np.full_like(s_perp, A)

    s = np.array([10.0, 30.0])
    mu_edges = [(0.0, 0.5), (0.5, 1.0)]
    wedges = wedges_from_2d(xi_func, s, mu_edges)

    for w in wedges:
        np.testing.assert_allclose(w, A, atol=1e-10)
