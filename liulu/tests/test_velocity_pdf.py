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
        integral = np.trapezoid(p, v)
        assert integral == pytest.approx(1.0, abs=1e-4)

    def test_mean(self):
        """Mean of Gaussian PDF matches projected LOS mean."""
        moments = ConstantMoments()
        pdf = GaussianPDF(moments)

        r_perp = np.array([10.0])
        r_par = np.array([15.0])
        v = np.linspace(-3000, 3000, 10000)
        p = pdf(v, r_perp, r_par)

        numerical_mean = np.trapezoid(v * p, v)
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

        mean = np.trapezoid(v * p, v)
        numerical_var = np.trapezoid((v - mean) ** 2 * p, v)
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
        integral = np.trapezoid(p, v)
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


class TestSkewTMomentRecovery:
    """The central scientific claim: the skew-t PDF reproduces NON-ZERO target
    skewness and excess kurtosis (not just the Gaussian-fallback branch).

    Evaluated at mu_r = 1 (pure radial: r_perp = 0), where the projected LOS
    skewness/kurtosis equal the radial inputs gamma_r/kappa_r exactly, giving
    clean analytic targets.
    """

    @staticmethod
    def _recover(gamma_r, kappa_r, v_r=-50.0, sigma_r=300.0):
        import warnings
        moments = ConstantMoments(v_r=v_r, sigma_r=sigma_r, sigma_t=200.0,
                                  gamma_r=gamma_r, kappa_r=kappa_r, kappa_t=0.5)
        # tabulate=False -> exact per-point fsolve (tests the moment-matching
        # relations + density directly, no interpolation/disk-cache dependency).
        pdf = SkewTPDF(moments, tabulate=False)
        v = np.linspace(-6000.0, 6000.0, 300001)
        with warnings.catch_warnings():
            # fsolve transiently probes nu < 1 etc.; final solution is valid.
            warnings.simplefilter("ignore")
            p = pdf(v, np.array([0.0]), np.array([30.0])).ravel()
        norm = np.trapezoid(p, v)
        mean = np.trapezoid(v * p, v)
        var = np.trapezoid((v - mean) ** 2 * p, v)
        std = np.sqrt(var)
        g1 = np.trapezoid((v - mean) ** 3 * p, v) / std ** 3
        g2 = np.trapezoid((v - mean) ** 4 * p, v) / std ** 4 - 3.0
        return norm, mean, std, g1, g2

    @pytest.mark.parametrize("gamma_r,kappa_r", [(-0.6, 1.5), (0.4, 1.0), (-0.8, 2.5)])
    def test_recovers_first_four_moments(self, gamma_r, kappa_r):
        norm, mean, std, g1, g2 = self._recover(gamma_r, kappa_r)
        assert norm == pytest.approx(1.0, abs=1e-3)
        assert mean == pytest.approx(-50.0, abs=1.0)
        assert std == pytest.approx(300.0, rel=2e-3)
        assert g1 == pytest.approx(gamma_r, abs=0.02)
        assert g2 == pytest.approx(kappa_r, abs=0.05)

    def test_skewt_is_actually_skewed(self):
        """Sanity: a negative-skew input yields a genuinely asymmetric PDF,
        not the symmetric Gaussian fallback."""
        norm, mean, std, g1, g2 = self._recover(gamma_r=-0.6, kappa_r=1.5)
        assert g1 < -0.3  # clearly non-zero skewness, well away from Gaussian
