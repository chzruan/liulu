"""Pairwise velocity moment implementations.

Concrete implementations of PairwiseVelocityMoments:
- TabulatedMoments: interpolate all moments from tabulated data
  (the supported production path; moments come from simulation measurements).

A linear-theory moments provider is intentionally not shipped: see the
"As-built addendum" in plan.md. The previous ``LinearTheoryMoments`` was
removed because its dispersions were incorrect (it set sigma_t^2 = sigma_r^2,
using only the perpendicular velocity-correlation kernel).
"""

import numpy as np

from .base import PairwiseVelocityMoments


class TabulatedMoments(PairwiseVelocityMoments):
    """Interpolate pairwise velocity moments from tabulated data.

    Parameters
    ----------
    r_table : array_like
        Separation values, Mpc/h.
    v_r : array_like
        Mean radial pairwise velocity, km/s (negative = infall).
    sigma_r : array_like
        Radial pairwise velocity dispersion, km/s.
    sigma_t : array_like
        Tangential pairwise velocity dispersion (per component), km/s.
    gamma_r : array_like, optional
        Radial standardised skewness. Defaults to zero.
    kappa_r : array_like, optional
        Radial excess kurtosis. Defaults to zero (Gaussian).
    kappa_t : array_like, optional
        Tangential excess kurtosis. Defaults to zero (Gaussian).
    c_12_table : array_like, optional
        Cross central moment <(v_r - <v_r>) v_t^2>. Defaults to zero.
    c_22_table : array_like, optional
        Cross central moment <(v_r - <v_r>)^2 v_t^2>. If None, defaults
        to sigma_r^2 * sigma_t^2 (independence assumption).
    interpolator : callable, optional
        Interpolation factory with signature (r, y) -> callable.
    """

    def __init__(self, r_table, v_r, sigma_r, sigma_t,
                 gamma_r=None, kappa_r=None, kappa_t=None,
                 c_12_table=None, c_22_table=None,
                 interpolator=None):
        from ..numerics.interpolation import log_linear_interp

        r = np.asarray(r_table, dtype=np.float64)
        if interpolator is not None:
            _interp = interpolator
        else:
            # Constant (edge) extrapolation: outside the table the dispersions
            # plateau to their boundary value rather than collapsing to 0
            # (which the PDF would read as "no pairs" and drop from the integral).
            def _interp(r_, y_):
                return log_linear_interp(r_, y_, fill_value="edge",
                                         name="TabulatedMoments")

        sigma_r = np.asarray(sigma_r, dtype=np.float64)
        sigma_t = np.asarray(sigma_t, dtype=np.float64)

        self._v_r = _interp(r, np.asarray(v_r, dtype=np.float64))
        self._sigma_r = _interp(r, sigma_r)
        self._sigma_t = _interp(r, sigma_t)

        if gamma_r is not None:
            _gamma_r = _interp(r, np.asarray(gamma_r, dtype=np.float64))
            self._c_30 = lambda r_: _gamma_r(r_) * self._sigma_r(r_) ** 3
        else:
            self._c_30 = None

        if kappa_r is not None:
            _kappa_r = _interp(r, np.asarray(kappa_r, dtype=np.float64))
            self._c_40 = lambda r_: (_kappa_r(r_) + 3.0) * self._sigma_r(r_) ** 4
        else:
            self._c_40 = None

        if kappa_t is not None:
            _kappa_t = _interp(r, np.asarray(kappa_t, dtype=np.float64))
            self._c_04 = lambda r_: (_kappa_t(r_) + 3.0) * self._sigma_t(r_) ** 4
        else:
            self._c_04 = None

        if c_12_table is not None:
            self._c_12 = _interp(r, np.asarray(c_12_table, dtype=np.float64))
        else:
            self._c_12 = None

        if c_22_table is not None:
            self._c_22 = _interp(r, np.asarray(c_22_table, dtype=np.float64))
        else:
            self._c_22 = None

    def m_10(self, r):
        return self._v_r(r)

    def c_20(self, r):
        return self._sigma_r(r) ** 2

    def c_02(self, r):
        return self._sigma_t(r) ** 2

    def c_30(self, r):
        if self._c_30 is not None:
            return self._c_30(r)
        return super().c_30(r)

    def c_12(self, r):
        if self._c_12 is not None:
            return self._c_12(r)
        return super().c_12(r)

    def c_40(self, r):
        if self._c_40 is not None:
            return self._c_40(r)
        return super().c_40(r)

    def c_04(self, r):
        if self._c_04 is not None:
            return self._c_04(r)
        return super().c_04(r)

    def c_22(self, r):
        if self._c_22 is not None:
            return self._c_22(r)
        return super().c_22(r)
