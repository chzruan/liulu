"""Pairwise velocity moment implementations.

Concrete implementations of PairwiseVelocityMoments:
- TabulatedMoments: interpolate all moments from tabulated data.
- LinearTheoryMoments: from f, aH, P(k) via pair-conservation.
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
        _interp = interpolator if interpolator is not None else log_linear_interp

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


class LinearTheoryMoments(PairwiseVelocityMoments):
    """Linear-theory pairwise velocity moments.

    Uses the pair-conservation equation for the mean radial pairwise velocity:
        v_r(r) = -2/3 * f * aH * r * xi_bar(r) / (1 + xi(r))

    For the dispersions, uses linear theory:
        sigma_r^2(r) = sigma_t^2(r) = sigma_v^2 * [1 - psi(r)]

    Higher moments default to Gaussian + independent.

    Parameters
    ----------
    k : array_like
        Wavenumbers, h/Mpc.
    pk : array_like
        Linear power spectrum, (Mpc/h)^3.
    f : float
        Linear growth rate.
    aH : float
        a*H(z) in km/s/(Mpc/h).
    xi_real : RealSpaceCorrelation
        Real-space correlation function.
    """

    def __init__(self, k, pk, f, aH, xi_real):
        self._k = np.asarray(k, dtype=np.float64)
        self._pk = np.asarray(pk, dtype=np.float64)
        self._f = f
        self._aH = aH
        self._xi_real = xi_real

        # 1D linear velocity dispersion squared
        self._sigma_v2 = ((f * aH) ** 2 / (6.0 * np.pi ** 2)
                          * np.trapz(self._pk, self._k))

    def _xi_bar(self, r):
        """Volume-averaged correlation function."""
        r = np.atleast_1d(np.asarray(r, dtype=np.float64))
        result = np.empty_like(r)
        for i, ri in enumerate(r):
            if ri < 1e-10:
                result[i] = 0.0
                continue
            n_pts = max(200, int(ri * 10))
            r_grid = np.linspace(1e-6, ri, n_pts)
            xi_vals = self._xi_real(r_grid)
            integrand = xi_vals * r_grid ** 2
            result[i] = 3.0 / ri ** 3 * np.trapz(integrand, r_grid)
        return result

    def _psi(self, r):
        """Velocity correlation function."""
        from scipy.special import spherical_jn

        r = np.atleast_1d(np.asarray(r, dtype=np.float64))
        result = np.empty_like(r)
        sigma_v2_norm = self._sigma_v2 / (self._f * self._aH) ** 2

        for i, ri in enumerate(r):
            if ri < 1e-10:
                result[i] = 1.0
                continue
            kr = self._k * ri
            j1_kr = spherical_jn(1, kr)
            ratio = np.where(kr > 1e-10, j1_kr / kr, 1.0 / 3.0)
            integral = np.trapz(self._pk * ratio, self._k)
            result[i] = integral / (2.0 * np.pi ** 2 * sigma_v2_norm)
        return result

    def m_10(self, r):
        r = np.atleast_1d(np.asarray(r, dtype=np.float64))
        xi = self._xi_real(r)
        xi_bar = self._xi_bar(r)
        return -2.0 / 3.0 * self._f * self._aH * r * xi_bar / (1.0 + xi)

    def c_20(self, r):
        psi = self._psi(r)
        return self._sigma_v2 * np.maximum(1.0 - psi, 0.0)

    def c_02(self, r):
        return self.c_20(r)
