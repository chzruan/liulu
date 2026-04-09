"""2D grid construction for redshift-space correlation function.

Builds (s_perp, s_par) grids and (s, mu) grids, handling symmetry.
"""

import numpy as np


def s_perp_par_grid(s_perp_max, s_par_max, n_perp, n_par,
                    s_perp_min=0.1, s_par_min=0.0):
    """Build a 2D grid in (s_perp, s_par).

    Parameters
    ----------
    s_perp_max, s_par_max : float
        Maximum values, Mpc/h.
    n_perp, n_par : int
        Number of grid points in each dimension.
    s_perp_min : float
        Minimum s_perp (avoid zero).
    s_par_min : float
        Minimum s_par.

    Returns
    -------
    s_perp_grid : ndarray, shape (n_perp, n_par)
    s_par_grid : ndarray, shape (n_perp, n_par)
    """
    s_perp = np.linspace(s_perp_min, s_perp_max, n_perp)
    s_par = np.linspace(s_par_min, s_par_max, n_par)
    return np.meshgrid(s_perp, s_par, indexing='ij')


def s_mu_grid(s_min, s_max, n_s, n_mu):
    """Build a grid in (s, mu) for multipole computation.

    Parameters
    ----------
    s_min, s_max : float
        Separation range, Mpc/h.
    n_s : int
        Number of s bins.
    n_mu : int
        Number of mu points (Gauss-Legendre nodes on [0, 1]).

    Returns
    -------
    s_array : ndarray, shape (n_s,)
    mu_nodes : ndarray, shape (n_mu,)
        Gauss-Legendre nodes on [0, 1].
    mu_weights : ndarray, shape (n_mu,)
        Gauss-Legendre weights on [0, 1].
    """
    s_array = np.linspace(s_min, s_max, n_s)

    # GL nodes and weights on [-1, 1], then map to [0, 1]
    nodes, weights = np.polynomial.legendre.leggauss(n_mu)
    mu_nodes = 0.5 * (nodes + 1.0)
    mu_weights = 0.5 * weights

    return s_array, mu_nodes, mu_weights
