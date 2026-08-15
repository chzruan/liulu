"""Tests for the out-of-range / extrapolation policy of the interpolators
and the Tabulated* physics inputs that rely on them.
"""

import warnings

import numpy as np
import pytest

from liulu.numerics.interpolation import (
    log_linear_interp, log_spline_interp, loglog_interp)
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF


R = np.array([1.0, 2.0, 5.0, 10.0, 20.0])
Y = np.array([10.0, 8.0, 4.0, 2.0, 1.0])


@pytest.mark.parametrize("interp", [log_linear_interp, log_spline_interp])
class TestInterpolatorFillPolicy:

    def test_edge_extrapolation_both_sides(self, interp):
        f = interp(R, Y, fill_value="edge", warn=False)
        assert f(0.1)[0] == pytest.approx(Y[0])    # below -> first value
        assert f(50.0)[0] == pytest.approx(Y[-1])  # above -> last value
        assert f(2.0)[0] == pytest.approx(8.0)     # in-range unchanged

    def test_asymmetric_fill(self, interp):
        f = interp(R, Y, fill_value=("edge", 0.0), warn=False)
        assert f(0.1)[0] == pytest.approx(Y[0])    # low side: edge
        assert f(50.0)[0] == pytest.approx(0.0)    # high side: zero

    def test_scalar_fill_backward_compatible(self, interp):
        f = interp(R, Y, fill_value=0.0, warn=False)
        assert f(0.1)[0] == pytest.approx(0.0)
        assert f(50.0)[0] == pytest.approx(0.0)

    def test_nonpositive_x_does_not_crash(self, interp):
        """log(x<=0) is nan/-inf; must resolve to the below-range fill, not NaN."""
        f = interp(R, Y, fill_value=("edge", 0.0), warn=False)
        out = f(np.array([-1.0, 0.0, 2.0]))
        assert np.isfinite(out).all()
        assert out[0] == pytest.approx(Y[0])   # x<0 treated as below-range
        assert out[2] == pytest.approx(8.0)

    def test_warns_out_of_range(self, interp):
        f = interp(R, Y, name="quantity", warn=True)
        with pytest.warns(RuntimeWarning, match="below table minimum"):
            f(np.array([0.1, 2.0]))
        with pytest.warns(RuntimeWarning, match="above table maximum"):
            f(np.array([2.0, 50.0]))

    def test_warn_false_is_silent(self, interp):
        f = interp(R, Y, warn=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any warning -> failure
            f(np.array([0.1, 50.0]))


class TestTabulatedMomentsEdgeExtrapolation:
    """The hazard fix: below r_min the dispersions must plateau (edge value),
    so pairs are NOT dropped from the streaming integral (var=0 -> PDF=0)."""

    def _moments(self):
        r = np.array([1.0, 2.0, 5.0, 10.0])
        return TabulatedMoments(
            r_table=r, v_r=np.full(4, -100.0),
            sigma_r=np.full(4, 300.0), sigma_t=np.full(4, 200.0))

    def test_dispersion_does_not_collapse_to_zero(self):
        mom = self._moments()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c20 = mom.c_20(np.array([0.5]))   # r=0.5 < r_min=1.0
        assert c20[0] == pytest.approx(300.0 ** 2)  # edge value, not 0

    def test_pdf_normalised_below_table(self):
        mom = self._moments()
        pdf = GaussianPDF(mom)
        v = np.linspace(-3000.0, 3000.0, 20000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = pdf(v, np.array([0.0]), np.array([0.5])).ravel()  # below r_min
        # Previously this was identically 0 (pair silently dropped); now ~1.
        assert np.trapezoid(p, v) == pytest.approx(1.0, abs=1e-3)

    def test_warns_when_queried_below_table(self):
        mom = self._moments()
        with pytest.warns(RuntimeWarning, match="TabulatedMoments"):
            mom.c_20(np.array([0.5]))


class TestTabulatedXiEdgePolicy:
    """xi(r): constant edge extrapolation below r_min, zero above r_max."""

    def _xi(self):
        return TabulatedXi(r_table=np.array([1.0, 2.0, 5.0, 10.0]),
                           xi_table=np.array([5.0, 2.0, 0.5, 0.1]))

    def test_low_side_edge_high_side_zero(self):
        xi = self._xi()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert xi(np.array([0.3]))[0] == pytest.approx(5.0)   # edge
            assert xi(np.array([50.0]))[0] == pytest.approx(0.0)  # zero


class TestLogLogInterp:
    """Power-law (log-log) interpolation for xi(r) -- the monopole-bias fix."""

    def test_exact_for_power_law(self):
        r = np.geomspace(1.0, 50.0, 12)
        xi = 3.0 * r ** -1.8                       # a power law
        f_ll = loglog_interp(r, xi, fill_value="edge", warn=False)
        f_lin = log_linear_interp(r, xi, fill_value="edge", warn=False)
        rq = np.geomspace(1.2, 40.0, 60)
        true = 3.0 * rq ** -1.8
        err_loglog = np.max(np.abs(f_ll(rq) / true - 1.0))
        err_loglin = np.max(np.abs(f_lin(rq) / true - 1.0))
        assert err_loglog < 1e-6                   # log-log is exact for a power law
        assert err_loglin > 100 * err_loglog       # log-linear has a real (convex) bias

    def test_asymmetric_edge_zero_fill(self):
        r = np.array([1.0, 2.0, 5.0, 10.0]); xi = np.array([5.0, 2.0, 0.5, 0.1])
        f = loglog_interp(r, xi, fill_value=("edge", 0.0), warn=False)
        assert f(0.3)[0] == pytest.approx(5.0)     # below -> edge
        assert f(50.0)[0] == pytest.approx(0.0)    # above -> zero

    def test_honours_nonpositive_values(self):
        # Hybrid rule: log-log only across positive-positive intervals; any
        # interval touching xi<=0 is linear in (log r, xi). Node values exact.
        r = np.array([1.0, 2.0, 5.0, 10.0]); xi = np.array([5.0, 2.0, -0.1, 0.05])
        f = loglog_interp(r, xi, fill_value=("edge", 0.0), warn=False)
        assert f(5.0)[0] == pytest.approx(-0.1, rel=1e-12)         # node exact
        w = (np.log(3.0) - np.log(2.0)) / (np.log(5.0) - np.log(2.0))
        assert f(3.0)[0] == pytest.approx(2.0 + w * (-0.1 - 2.0), rel=1e-12)
        w = (np.log(8.0) - np.log(5.0)) / (np.log(10.0) - np.log(5.0))
        assert f(8.0)[0] == pytest.approx(-0.1 + w * (0.05 + 0.1), rel=1e-12)
        # positive-positive interval still log-log (power-law exact)
        w = np.log(1.5) / np.log(2.0)
        expect = np.exp(np.log(5.0) + w * (np.log(2.0) - np.log(5.0)))
        assert f(1.5)[0] == pytest.approx(expect, rel=1e-12)

    def test_power_tail_continues_power_law(self):
        # a pure power law extrapolated above r_max stays exact with tail="power"
        r = np.geomspace(1.0, 10.0, 8)
        xi = 3.0 * r ** -1.8
        f = loglog_interp(r, xi, fill_value=("edge", "power"), warn=False)
        rq = np.array([20.0, 50.0, 130.0])             # all above r_max=10
        np.testing.assert_allclose(f(rq), 3.0 * rq ** -1.8, rtol=1e-6)
        # contrast: zero-tail drops to 0 there
        fz = loglog_interp(r, xi, fill_value=("edge", 0.0), warn=False)
        assert fz(50.0)[0] == pytest.approx(0.0)

    def test_power_tail_clamps_rising_input(self):
        # an up-turning table must not produce a tail that GROWS with r
        r = np.geomspace(1.0, 10.0, 6)
        xi = np.array([1.0, 1.2, 1.5, 2.0, 2.8, 4.0])
        f = loglog_interp(r, xi, fill_value=("edge", "power"), warn=False)
        above = f(np.array([20.0, 50.0, 130.0]))
        assert np.all(above <= xi[-1] + 1e-9)          # bounded by the edge value
        assert np.all(np.diff(above) <= 0)             # weakly falling, not rising

    def test_unknown_fill_string_raises(self):
        r = np.array([1.0, 2.0, 5.0, 10.0]); xi = np.array([5.0, 2.0, 0.5, 0.1])
        with pytest.raises(ValueError, match="above-fill"):
            loglog_interp(r, xi, fill_value=("edge", "powr"), warn=False)

    def test_power_with_inconsistent_trailing_sign_warns_and_uses_edge(self):
        # y[-1] > 0 but y[-2] < 0: trailing consistent-sign run has one point,
        # too short for a power-law fit -> degrade to edge, announced.
        r = np.array([1.0, 2.0, 5.0, 10.0]); xi = np.array([5.0, 2.0, -1.0, 0.1])
        with pytest.warns(RuntimeWarning, match="power-law tail requested"):
            f = loglog_interp(r, xi, fill_value=("edge", "power"), warn=False)
        assert f(20.0)[0] == pytest.approx(0.1)   # edge value

    def test_power_tail_from_negative_ending_table(self):
        # a table ending negative gets a DECAYING NEGATIVE tail (xi -> 0^-),
        # exact for a negative power law
        r = np.geomspace(1.0, 10.0, 8); xi = -3.0 * r ** -1.8
        f = loglog_interp(r, xi, fill_value=("edge", "power"), warn=False)
        rq = np.array([20.0, 50.0, 130.0])
        np.testing.assert_allclose(f(rq), -3.0 * rq ** -1.8, rtol=1e-6)

    def test_warning_describes_power_tail(self):
        r = np.geomspace(1.0, 10.0, 6); xi = 2.0 * r ** -1.6
        f = loglog_interp(r, xi, fill_value=("edge", "power"))
        with pytest.warns(RuntimeWarning, match="power-law tail"):
            f(np.array([50.0]))


class TestTabulatedXiPowerTail:
    """TabulatedXi(tail='power') exposes the power-law large-r continuation."""

    def test_tail_power_vs_zero(self):
        r = np.geomspace(1.0, 10.0, 8); xi = 3.0 * r ** -1.8
        xi_pow = TabulatedXi(r, xi, tail="power")
        xi_zero = TabulatedXi(r, xi)                    # default tail="zero"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert xi_pow(np.array([50.0]))[0] == pytest.approx(3.0 * 50.0 ** -1.8, rel=1e-6)
            assert xi_zero(np.array([50.0]))[0] == pytest.approx(0.0)


class TestTabulatedXiNegativeRegion:
    """Regression for the silent-discard bug: in-range negative xi (post-BAO,
    halo exclusion) must be returned as tabulated, with the correct sign --
    previously the default interpolation bridged over or zeroed it."""

    def _bao_like(self):
        # crosses zero at r = 140, negative beyond; nodes every 10 Mpc/h
        r = np.linspace(100.0, 200.0, 11)
        xi = 1e-3 * (140.0 - r) / 40.0
        return r, xi

    def test_default_keeps_in_range_negative_values(self):
        r, xi = self._bao_like()
        model = TabulatedXi(r, xi)                      # default tail="zero"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert model(np.array([150.0]))[0] == pytest.approx(xi[r == 150.0][0], rel=1e-12)
            assert model(np.array([190.0]))[0] == pytest.approx(xi[r == 190.0][0], rel=1e-12)
            assert model(np.array([155.0]))[0] < 0      # between nodes: still negative

    def test_power_tail_decays_negative_beyond_table(self):
        r, xi = self._bao_like()
        model = TabulatedXi(r, xi, tail="power")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = model(np.array([250.0, 400.0]))
        assert np.all(v < 0)                            # stays negative ...
        assert np.all(np.abs(v) <= abs(xi[-1]) + 1e-15)  # ... and decays toward 0

    def test_leading_negative_values_interpolated_not_frozen(self):
        # halo-exclusion-like dip at small r: in-range values interpolated,
        # only queries below r_min get the edge fill
        r = np.array([0.5, 1.0, 2.0, 5.0])
        xi = np.array([-0.8, -0.2, 3.0, 1.0])
        model = TabulatedXi(r, xi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert model(np.array([1.0]))[0] == pytest.approx(-0.2, rel=1e-12)
            w = (np.log(0.7) - np.log(0.5)) / (np.log(1.0) - np.log(0.5))
            assert model(np.array([0.7]))[0] == pytest.approx(-0.8 + w * 0.6, rel=1e-12)
            assert model(np.array([0.3]))[0] == pytest.approx(-0.8)  # below r_min: edge
