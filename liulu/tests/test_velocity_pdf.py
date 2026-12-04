"""Tests for velocity PDF models.

Tests:
- Gaussian: integrates to 1, mean and variance match input moments.
- Skew-t: integrates to 1, degenerates to Gaussian when gamma -> 0, kappa -> 0.
"""

import numpy as np
import pytest

from liulu.physics.base import PairwiseVelocityMoments
from liulu.physics.velocity_pdf import (
    GaussianPDF, SkewTPDF, NormInvGaussPDF, GeneralizedHyperbolicPDF,
    TabulatedGHPDF, scale_dependent_lambda)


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


def _pdf_moments(pdf, v_grid):
    """Integrate a VelocityPDF at mu_r=1 (r_perp=0) and return its moments."""
    p = pdf(v_grid, np.array([0.0]), np.array([30.0])).ravel()
    norm = np.trapezoid(p, v_grid)
    mean = np.trapezoid(v_grid * p, v_grid)
    var = np.trapezoid((v_grid - mean) ** 2 * p, v_grid)
    sd = np.sqrt(var)
    g1 = np.trapezoid((v_grid - mean) ** 3 * p, v_grid) / sd ** 3
    g2 = np.trapezoid((v_grid - mean) ** 4 * p, v_grid) / sd ** 4 - 3.0
    return norm, mean, sd, g1, g2


class TestNormInvGaussPDF:
    """Normal-inverse-Gaussian (generalised hyperbolic, lambda=-1/2) PDF.
    Should reproduce the same four LOS moments as the skew-t but with a
    Gaussian-mixture shape. Evaluated at mu_r=1 (r_perp=0) for clean targets."""

    @pytest.mark.parametrize("gamma_r,kappa_r", [(-0.6, 1.5), (0.4, 1.0), (-0.8, 2.5)])
    def test_recovers_first_four_moments(self, gamma_r, kappa_r):
        mom = ConstantMoments(v_r=-50.0, sigma_r=300.0, sigma_t=200.0,
                              gamma_r=gamma_r, kappa_r=kappa_r, kappa_t=0.5)
        v = np.linspace(-7000.0, 7000.0, 400001)
        norm, mean, sd, g1, g2 = _pdf_moments(NormInvGaussPDF(mom), v)
        assert norm == pytest.approx(1.0, abs=2e-3)
        assert mean == pytest.approx(-50.0, abs=1.0)
        assert sd == pytest.approx(300.0, rel=3e-3)
        assert g1 == pytest.approx(gamma_r, abs=0.03)
        assert g2 == pytest.approx(kappa_r, abs=0.08)

    def test_gaussian_fallback_outside_norminvgauss_domain(self):
        """When excess kurtosis < 5/3 skewness^2 the normal-inverse-Gaussian is
        infeasible -> the PDF must fall back to a (symmetric) Gaussian, not
        blow up."""
        mom = ConstantMoments(v_r=0.0, sigma_r=300.0, sigma_t=200.0,
                              gamma_r=1.0, kappa_r=1.0, kappa_t=0.0)  # 1.0 < 5/3*1.0
        v = np.linspace(-6000.0, 6000.0, 200001)
        norm, mean, sd, g1, g2 = _pdf_moments(NormInvGaussPDF(mom), v)
        assert norm == pytest.approx(1.0, abs=2e-3)
        assert sd == pytest.approx(300.0, rel=3e-3)
        assert abs(g1) < 0.02     # fell back to Gaussian: no skew
        assert abs(g2) < 0.02     # ... and no excess kurtosis

    def test_3d_array_broadcasting(self):
        """Works on the (n_s, n_mu, n_y)-shaped arrays the streaming model
        passes, returning finite, non-negative densities."""
        mom = ConstantMoments(gamma_r=-0.5, kappa_r=1.5)
        pdf = NormInvGaussPDF(mom)
        v = np.linspace(-1000, 1000, 7)[None, None, :]
        rp = np.full((2, 3, 1), 5.0)
        rpar = np.full((2, 3, 1), 8.0)
        out = pdf(v, rp, rpar)
        assert out.shape == (2, 3, 7)
        assert np.all(np.isfinite(out)) and np.all(out >= 0)

    def test_former_names_still_work(self):
        """Existing scripts import the former names NIGPDF and
        _nig_params_from_moments; they must stay plain aliases that give no
        warning (any warning is turned into an error here)."""
        import warnings
        import liulu
        from liulu.physics import velocity_pdf as vp
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            from liulu import NIGPDF as top_level
            from liulu.physics.velocity_pdf import (
                NIGPDF, _nig_params_from_moments)
            NIGPDF(ConstantMoments(gamma_r=-0.6, kappa_r=1.5))(
                np.array([0.0]), np.array([0.0]), np.array([30.0]))
        assert NIGPDF is vp.NormInvGaussPDF
        assert top_level is liulu.NormInvGaussPDF
        assert "NIGPDF" in liulu.__all__
        assert _nig_params_from_moments is vp._norminvgauss_params_from_moments


class TestGeneralizedHyperbolicPDF:

    def test_lambda_minus_half_equals_norminvgauss(self):
        mom = ConstantMoments(gamma_r=-0.6, kappa_r=1.5)
        v = np.linspace(-4000, 4000, 4001)
        a = GeneralizedHyperbolicPDF(mom, lam=-0.5)(v, np.array([0.0]), np.array([30.0]))
        b = NormInvGaussPDF(mom)(v, np.array([0.0]), np.array([30.0]))
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-30)

    def test_general_lambda_recovers_moments(self):
        """Full GH with lambda != -1/2 (vectorised shape solve) reproduces the
        four target moments."""
        import warnings
        mom = ConstantMoments(v_r=-40.0, sigma_r=280.0, sigma_t=200.0,
                              gamma_r=-0.5, kappa_r=1.6, kappa_t=0.0)
        v = np.linspace(-7000.0, 7000.0, 400001)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            norm, mean, sd, g1, g2 = _pdf_moments(
                GeneralizedHyperbolicPDF(mom, lam=1.0), v)
        assert norm == pytest.approx(1.0, abs=3e-3)
        assert mean == pytest.approx(-40.0, abs=1.5)
        assert sd == pytest.approx(280.0, rel=5e-3)
        assert g1 == pytest.approx(-0.5, abs=0.05)
        assert g2 == pytest.approx(1.6, abs=0.12)

    def test_callable_lambda_constant_minus_half_matches_norminvgauss(self):
        """A callable lam returning -1/2 (vectorised Newton path) reproduces the
        analytic normal-inverse-Gaussian."""
        mom = ConstantMoments(gamma_r=-0.6, kappa_r=1.5)
        v = np.linspace(-4000.0, 4000.0, 4001)
        gh = GeneralizedHyperbolicPDF(
            mom, lam=lambda rp, rpar: np.full_like(np.atleast_1d(np.asarray(rp, float)), -0.5))
        a = gh(v, np.array([0.0]), np.array([30.0]))
        b = NormInvGaussPDF(mom)(v, np.array([0.0]), np.array([30.0]))
        np.testing.assert_allclose(a, b, rtol=2e-2, atol=1e-6)

    def test_scale_dependent_lambda_3d(self):
        """Scale-dependent lam(r_perp,r_par) works on (n_s,n_mu,n_y) arrays."""
        mom = ConstantMoments(gamma_r=-0.5, kappa_r=1.8)
        gh = GeneralizedHyperbolicPDF(mom, lam=lambda rp, rpar: -0.5 + 0.05 * np.asarray(rpar))
        v = np.linspace(-1000.0, 1000.0, 7)[None, None, :]
        rp = np.full((2, 3, 1), 5.0); rpar = np.full((2, 3, 1), 8.0)
        out = gh(v, rp, rpar)
        assert out.shape == (2, 3, 7)
        assert np.all(np.isfinite(out)) and np.all(out >= 0)


class TestTabulatedGHPDF:
    """Scale-dependent GHD with parameters tabulated over separation."""

    def test_normalisation_and_moment_recovery(self):
        mom = ConstantMoments(v_r=-50.0, sigma_r=300.0, sigma_t=200.0,
                              gamma_r=-0.6, kappa_r=1.5, kappa_t=0.5)
        tg = TabulatedGHPDF(mom, lam=-0.5, rp_max=20.0, rpar_max=45.0, n_rp=20, n_rpar=30)
        v = np.linspace(-6000.0, 6000.0, 300001)
        # r_perp=0.5 (inside the table), r_par=30 -> mu~1 -> radial moments
        p = tg(v, np.array([0.5]), np.array([30.0])).ravel()
        assert np.trapezoid(p, v) == pytest.approx(1.0, abs=3e-3)
        mean = np.trapezoid(v * p, v)
        sd = np.sqrt(np.trapezoid((v - mean) ** 2 * p, v))
        g1 = np.trapezoid((v - mean) ** 3 * p, v) / sd ** 3
        assert sd == pytest.approx(300.0, rel=5e-3)
        assert g1 == pytest.approx(-0.6, abs=0.06)

    def test_scale_dependent_lambda_callable_runs(self):
        mom = ConstantMoments(gamma_r=-0.5, kappa_r=1.8)
        lam = scale_dependent_lambda(
            np.array([0.0, 5.0, 12.0]), np.array([0.0, 10.0, 40.0]),
            np.array([[0.5, 0.5, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -0.5]]))
        tg = TabulatedGHPDF(mom, lam=lam, rp_max=12.0, rpar_max=40.0, n_rp=16, n_rpar=24)
        v = np.linspace(-1000.0, 1000.0, 7)[None, None, :]
        rp = np.full((2, 3, 1), 5.0); rpar = np.full((2, 3, 1), 8.0)
        out = tg(v, rp, rpar)
        assert out.shape == (2, 3, 7)
        assert np.all(np.isfinite(out)) and np.all(out >= 0)

    def test_falls_back_to_norminvgauss_outside_grid(self):
        """Queries beyond the tabulation grid must stay finite
        (normal-inverse-Gaussian fallback)."""
        mom = ConstantMoments(gamma_r=-0.6, kappa_r=1.5)
        tg = TabulatedGHPDF(mom, lam=0.5, rp_max=10.0, rpar_max=20.0, n_rp=14, n_rpar=18)
        v = np.linspace(-3000.0, 3000.0, 5001)
        out = tg(v, np.array([50.0]), np.array([200.0]))  # far outside grid
        assert np.all(np.isfinite(out)) and np.trapezoid(out.ravel(), v) == pytest.approx(1.0, abs=5e-3)
