"""Legendre decomposition of xi^s(s_perp, s_par) into multipoles and wedges.

xi_ell(s) = (2*ell+1)/2 * int_{-1}^{1} xi^s(s, mu) * L_ell(mu) dmu

By symmetry xi^s(s, mu) = xi^s(s, -mu), so:
xi_ell(s) = (2*ell+1) * int_0^1 xi^s(s, mu) * L_ell(mu) dmu  for even ell
"""

import numpy as np
from scipy.special import legendre


def multipoles_from_2d(xi_s_func, s_array, n_mu=100, ell_list=(0, 2, 4)):
    """Compute multipoles from a function xi^s(s_perp, s_par).

    Parameters
    ----------
    xi_s_func : callable
        Function xi^s(s_perp, s_par) that accepts scalar or 1D arrays.
    s_array : ndarray
        Separation values, Mpc/h.
    n_mu : int
        Number of Gauss-Legendre nodes on [0, 1].
    ell_list : tuple of int
        Multipole orders to compute.

    Returns
    -------
    dict
        {ell: xi_ell(s)} for each ell in ell_list.
    """
    # Gauss-Legendre on [0, 1] (symmetry: only even ell)
    nodes, weights = np.polynomial.legendre.leggauss(n_mu)
    mu = 0.5 * (nodes + 1.0)
    w = 0.5 * weights

    # Precompute Legendre polynomials at mu points
    L = {}
    for ell in ell_list:
        L[ell] = legendre(ell)(mu)

    result = {}
    for ell in ell_list:
        xi_ell = np.empty(len(s_array))
        for i, s in enumerate(s_array):
            s_perp = s * np.sqrt(1.0 - mu**2)
            s_par = s * mu
            xi_vals = xi_s_func(s_perp, s_par)
            xi_ell[i] = (2 * ell + 1) * np.sum(w * xi_vals * L[ell])
        result[ell] = xi_ell

    return result


def wedges_from_2d(xi_s_func, s_array, mu_edges, n_mu_per_wedge=50):
    """Compute wedge-averaged xi(s, Delta_mu).

    Parameters
    ----------
    xi_s_func : callable
        Function xi^s(s_perp, s_par).
    s_array : ndarray
        Separation values, Mpc/h.
    mu_edges : list of tuples
        List of (mu_min, mu_max) for each wedge.
    n_mu_per_wedge : int
        Number of GL nodes per wedge.

    Returns
    -------
    list of ndarray
        Wedge-averaged xi(s) for each wedge.
    """
    result = []
    for mu_min, mu_max in mu_edges:
        nodes, weights = np.polynomial.legendre.leggauss(n_mu_per_wedge)
        mu = 0.5 * (mu_max + mu_min) + 0.5 * (mu_max - mu_min) * nodes
        w = 0.5 * (mu_max - mu_min) * weights

        xi_wedge = np.empty(len(s_array))
        for i, s in enumerate(s_array):
            s_perp = s * np.sqrt(1.0 - mu**2)
            s_par = s * mu
            xi_vals = xi_s_func(s_perp, s_par)
            xi_wedge[i] = np.sum(w * xi_vals) / (mu_max - mu_min)
        result.append(xi_wedge)

    return result
