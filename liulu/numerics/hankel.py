"""P(k) <-> xi(r) Hankel transforms.

Implements the spherical Bessel transform:
    xi(r) = 1/(2*pi^2) * int_0^inf P(k) * k^2 * j_0(kr) dk

where j_0(x) = sin(x)/x is the zeroth-order spherical Bessel function.

Both directions use direct trapezoidal quadrature of an oscillatory kernel:
the input grid must resolve the oscillation at the farthest output point
(sample spacing x farthest abscissa < ~0.5 rad), or ringing/aliasing bias
the result -- a RuntimeWarning is emitted when this is violated. For
BAO-scale work prefer an FFTLog implementation (e.g. mcfit, hankl).
"""

import warnings

import numpy as np


def _check_oscillation_sampling(dx_max, y_max, name):
    """Warn when the grid cannot resolve sin(x*y) at the farthest output."""
    phase = dx_max * y_max
    if phase > 0.5:
        warnings.warn(
            f"{name}: input grid spacing (max {dx_max:.4g}) is too coarse to "
            f"resolve the j0 oscillation at the farthest requested point "
            f"({y_max:.4g}): {phase:.2g} rad per step (need < ~0.5). Refine "
            f"the input grid or use an FFTLog transform (mcfit / hankl).",
            RuntimeWarning, stacklevel=3)


def pk_to_xi(k, pk, r):
    """Transform P(k) to xi(r) via direct quadrature.

    Parameters
    ----------
    k : ndarray
        Wavenumbers, h/Mpc.
    pk : ndarray
        Power spectrum, (Mpc/h)^3.
    r : array_like
        Separations at which to evaluate xi, Mpc/h.

    Returns
    -------
    ndarray
        Correlation function xi(r).
    """
    r = np.atleast_1d(np.asarray(r, dtype=np.float64))
    _check_oscillation_sampling(float(np.max(np.diff(k))), float(np.max(r)),
                                "pk_to_xi")
    xi = np.empty_like(r)

    for i, ri in enumerate(r):
        kr = k * ri
        # j_0(x) = sin(x)/x, handle x->0 limit
        j0 = np.where(kr > 1e-10, np.sin(kr) / kr, 1.0)
        integrand = pk * k**2 * j0
        xi[i] = np.trapezoid(integrand, k) / (2.0 * np.pi**2)

    return xi


def xi_to_pk(r, xi, k):
    """Transform xi(r) to P(k) via direct quadrature (inverse Hankel).

    Parameters
    ----------
    r : ndarray
        Separations, Mpc/h.
    xi : ndarray
        Correlation function.
    k : array_like
        Wavenumbers at which to evaluate P(k), h/Mpc.

    Returns
    -------
    ndarray
        Power spectrum P(k), (Mpc/h)^3.
    """
    k = np.atleast_1d(np.asarray(k, dtype=np.float64))
    _check_oscillation_sampling(float(np.max(np.diff(r))), float(np.max(k)),
                                "xi_to_pk")
    pk = np.empty_like(k)

    for i, ki in enumerate(k):
        kr = ki * r
        j0 = np.where(kr > 1e-10, np.sin(kr) / kr, 1.0)
        integrand = xi * r**2 * j0
        pk[i] = 4.0 * np.pi * np.trapezoid(integrand, r)

    return pk
