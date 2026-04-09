"""1D integration strategies for the streaming integral.

All functions accept a callable f(x), limits x_min, x_max, and return
the integral value. No cosmological knowledge.
"""

import numpy as np
from scipy import integrate


def gauss_kronrod(f, x_min, x_max, epsabs=1e-8, epsrel=1e-8,
                  limit=200, **kwargs):
    """Adaptive Gauss-Kronrod quadrature via scipy.integrate.quad.

    Parameters
    ----------
    f : callable
        Integrand f(x).
    x_min, x_max : float
        Integration limits.

    Returns
    -------
    float
        Integral value.
    """
    result, _ = integrate.quad(f, x_min, x_max,
                               epsabs=epsabs, epsrel=epsrel,
                               limit=limit, **kwargs)
    return result


def gauss_legendre(f, x_min, x_max, n=100):
    """Fixed-order Gauss-Legendre quadrature.

    Parameters
    ----------
    f : callable
        Integrand f(x).
    x_min, x_max : float
        Integration limits.
    n : int
        Number of quadrature points.

    Returns
    -------
    float
        Integral value.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n)
    # Map from [-1, 1] to [x_min, x_max]
    mid = 0.5 * (x_max + x_min)
    half = 0.5 * (x_max - x_min)
    x = mid + half * nodes
    return half * np.sum(weights * f(x))


def trapezoid(f, x_min, x_max, n=500):
    """Trapezoidal rule on a uniform grid.

    Parameters
    ----------
    f : callable
        Integrand f(x). Must accept arrays.
    x_min, x_max : float
        Integration limits.
    n : int
        Number of grid points.

    Returns
    -------
    float
        Integral value.
    """
    x = np.linspace(x_min, x_max, n)
    return np.trapz(f(x), x)
