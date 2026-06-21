"""Real-space two-point correlation function xi(r) providers.

Concrete implementations of RealSpaceCorrelation:
- TabulatedXi: interpolate from simulation measurement or external file.
- LinearTheoryXi: from P_lin(k) via Hankel transform.
- HalofitXi: from Halofit/HMCode P(k) via Hankel transform.
"""

import numpy as np

from .base import RealSpaceCorrelation


class TabulatedXi(RealSpaceCorrelation):
    """Interpolate xi(r) from tabulated data.

    Parameters
    ----------
    r_table : array_like
        Separation values, Mpc/h.
    xi_table : array_like
        Correlation function values.
    interpolator : callable, optional
        Interpolation factory with signature (r, xi) -> callable.
        Defaults to log-linear scipy interpolation.
    """

    def __init__(self, r_table, xi_table, interpolator=None):
        self._r = np.asarray(r_table, dtype=np.float64)
        self._xi = np.asarray(xi_table, dtype=np.float64)

        if interpolator is not None:
            self._interp = interpolator(self._r, self._xi)
        else:
            from ..numerics.interpolation import loglog_interp
            # Power-law (log-log) interpolation: xi(r) is steeply falling and
            # ~power-law, so log-log is near-exact and avoids the convex
            # overestimate of log-linear (which biased the model monopole ~1.4%
            # high). Constant (edge) extrapolation below r_min keeps clustering
            # on small scales; xi -> 0 above r_max. log-log falls back to
            # log-linear where xi is non-positive.
            self._interp = loglog_interp(
                self._r, self._xi, fill_value=("edge", 0.0),
                name="TabulatedXi xi(r)")

    def __call__(self, r):
        return self._interp(r)


class LinearTheoryXi(RealSpaceCorrelation):
    """xi(r) from linear theory power spectrum via Hankel transform.

    Parameters
    ----------
    k : array_like
        Wavenumbers, h/Mpc.
    pk : array_like
        Linear power spectrum P(k), (Mpc/h)^3.
    hankel_transform : callable, optional
        Transform function with signature (k, pk, r) -> xi.
        Defaults to numerics.hankel.pk_to_xi.
    """

    def __init__(self, k, pk, hankel_transform=None):
        self._k = np.asarray(k, dtype=np.float64)
        self._pk = np.asarray(pk, dtype=np.float64)

        if hankel_transform is not None:
            self._transform = hankel_transform
        else:
            from ..numerics.hankel import pk_to_xi
            self._transform = pk_to_xi

    def __call__(self, r):
        return self._transform(self._k, self._pk, r)


class HalofitXi(RealSpaceCorrelation):
    """xi(r) from Halofit/HMCode nonlinear P(k) via Hankel transform.

    Same interface as LinearTheoryXi but expects nonlinear P(k).
    """

    def __init__(self, k, pk_nl, hankel_transform=None):
        self._k = np.asarray(k, dtype=np.float64)
        self._pk = np.asarray(pk_nl, dtype=np.float64)

        if hankel_transform is not None:
            self._transform = hankel_transform
        else:
            from ..numerics.hankel import pk_to_xi
            self._transform = pk_to_xi

    def __call__(self, r):
        return self._transform(self._k, self._pk, r)
