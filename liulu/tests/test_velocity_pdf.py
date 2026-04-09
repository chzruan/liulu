"""Tests for velocity PDF models.

Tests:
- Gaussian: integrates to 1, mean and variance match input moments.
- Skew-t: integrates to 1, degenerates to Gaussian when gamma -> 0, kappa -> 0.
"""

import numpy as np
import pytest

from liulu.physics.base import PairwiseVelocityMoments
from liulu.physics.velocity_pdf import GaussianPDF, SkewTPDF


class ConstantMoments(PairwiseVelocityMoments):
    """Constant moments for testing."""

    def __init__(self, v_r=-150.0, sigma_r=300.0, sigma_t=250.0,
                 gamma_r=0.0, kappa_r=0.0, kappa_t=0.0):
        self._v_r = v_r
        self._sigma_r = sigma_r
        self._sigma_t = sigma_t
        self._gamma_r = gamma_r
        self._kappa_r = kappa_r
        self._kappa_t = kappa_t

    def m_10(self, r):
        return np.full_like(np.atleast_1d(r), self._v_r, dtype=np.float64)

    def c_20(self, r):
        return np.full_like(np.atleast_1d(r), self._sigma_r ** 2, dtype=np.float64)

    def c_02(self, r):
        return np.full_like(np.atleast_1d(r), self._sigma_t ** 2, dtype=np.float64)

    def c_30(self, r):
        return np.full_like(np.atleast_1d(r),
                            self._gamma_r * self._sigma_r ** 3, dtype=np.float64)

    def c_40(self, r):
        return np.full_like(np.atleast_1d(r),
                            (self._kappa_r + 3.0) * self._sigma_r ** 4, dtype=np.float64)

    def c_04(self, r):
        return np.full_like(np.atleast_1d(r),
                            (self._kappa_t + 3.0) * self._sigma_t ** 4, dtype=np.float64)


class TestGaussianPDF:

    def test_normalisation(self):
        """Gaussian PDF integrates to 1."""
        moments = ConstantMoments()
        pdf = GaussianPDF(moments)

        r_perp = np.array([10.0])
        r_par = np.array([15.0])
        v = np.linspace(-3000, 3000, 10000)
        p = pdf(v, r_perp, r_par)
        integral = np.trapz(p, v)
        assert integral == pytest.approx(1.0, abs=1e-4)

    def test_mean(self):
        """Mean of Gaussian PDF matches projected LOS mean."""
        moments = ConstantMoments()
        pdf = GaussianPDF(moments)

        r_perp = np.array([10.0])
        r_par = np.array([15.0])
        v = np.linspace(-3000, 3000, 10000)
        p = pdf(v, r_perp, r_par)

        numerical_mean = np.trapz(v * p, v)
        # Expected: mu * v_r, where mu = r_par / r
        r = np.sqrt(10.0 ** 2 + 15.0 ** 2)
        mu = 15.0 / r
        expected = mu * (-150.0)
        assert numerical_mean == pytest.approx(expected, abs=1.0)

    def test_variance(self):
        """Variance of Gaussian PDF matches projected LOS variance."""
        moments = ConstantMoments()
        pdf = GaussianPDF(moments)

        r_perp = np.array([10.0])
        r_par = np.array([15.0])
        v = np.linspace(-4000, 4000, 20000)
        p = pdf(v, r_perp, r_par)

        mean = np.trapz(v * p, v)
        numerical_var = np.trapz((v - mean) ** 2 * p, v)
        # Expected: mu^2 * sigma_r^2 + (1-mu^2) * sigma_t^2
        r = np.sqrt(10.0 ** 2 + 15.0 ** 2)
        mu = 15.0 / r
        expected = mu ** 2 * 300.0 ** 2 + (1 - mu ** 2) * 250.0 ** 2
        assert numerical_var == pytest.approx(expected, rel=1e-3)


class TestSkewTPDF:

    def test_normalisation_zero_skew(self):
        """Skew-t with zero skewness/kurtosis integrates to 1."""
        moments = ConstantMoments(gamma_r=0.0, kappa_r=0.0, kappa_t=0.0)
        pdf = SkewTPDF(moments)

        r_perp = np.array([10.0])
        r_par = np.array([15.0])
        v = np.linspace(-4000, 4000, 20000)
        p = pdf(v, r_perp, r_par)
        integral = np.trapz(p, v)
        assert integral == pytest.approx(1.0, abs=1e-2)

    def test_degenerates_to_gaussian(self):
        """Skew-t -> Gaussian when skewness and kurtosis are zero."""
        moments = ConstantMoments(gamma_r=0.0, kappa_r=0.0, kappa_t=0.0)

        gauss = GaussianPDF(moments)
        skewt = SkewTPDF(moments)

        r_perp = np.array([10.0])
        r_par = np.array([15.0])
        v = np.linspace(-3000, 3000, 5000)

        p_gauss = gauss(v, r_perp, r_par)
        p_skewt = skewt(v, r_perp, r_par)

        mask = p_gauss > 1e-8
        np.testing.assert_allclose(p_skewt[mask], p_gauss[mask], rtol=0.05)
