"""Line-of-sight pairwise velocity PDF models.

Two implementations:
- GaussianPDF: uses first and second LOS moments.
- SkewTPDF: Azzalini & Capitanio (2003) skew-t, uses moments up to fourth order.

Both are constructed from a PairwiseVelocityMoments object. The radial-tangential
moments are projected to the line of sight internally via the general binomial
projection (los_projection.project_to_los).

Adapted from gsm/models/gaussian/ and gsm/models/skewt/.
"""

import os

import numpy as np
from scipy import special
from scipy.stats import t as student_t
from scipy.optimize import fsolve

from .base import VelocityPDF, PairwiseVelocityMoments
from .los_projection import project_to_los


# ─── Gaussian ─────────────────────────────────────────────────────────

class GaussianPDF(VelocityPDF):
    """Gaussian LOS pairwise velocity PDF.

    Parameters
    ----------
    moments : PairwiseVelocityMoments
        Radial-tangential moment functions.
    """

    def __init__(self, moments: PairwiseVelocityMoments):
        self._mean_los = project_to_los(moments, n=1, mode="m")
        self._c2_los = project_to_los(moments, n=2, mode="c")

    def __call__(self, v_los, r_perp, r_par):
        mean = self._mean_los(r_perp, r_par)
        var = self._c2_los(r_perp, r_par)
        safe_var = np.where(var > 0, var, 1.0)
        inv_sigma = 1.0 / np.sqrt(safe_var)
        z = (v_los - mean) * inv_sigma
        pdf = np.exp(-0.5 * z * z) * inv_sigma / np.sqrt(2.0 * np.pi)
        return np.where(var > 0, pdf, 0.0)


# ─── Skew-t ───────────────────────────────────────────────────────────

def _skewt_pdf(v, w, v_c, alpha, nu):
    """Skew-t density (Azzalini & Capitanio 2003).

    Parameters
    ----------
    v : ndarray
        Random variable.
    w : ndarray
        Scale parameter.
    v_c : ndarray
        Location parameter.
    alpha : ndarray
        Skewness parameter.
    nu : ndarray
        Degrees of freedom.
    """
    z = (v - v_c) / w
    cdf_arg = alpha * z * np.sqrt((nu + 1.0) / (z ** 2 + nu))
    return 2.0 / w * student_t.pdf(z, df=nu) * student_t.cdf(cdf_arg, df=nu + 1.0)


def _gamma1_constraint(alpha, nu, target):
    """Skewness constraint for moment matching."""
    b = np.sqrt(nu / np.pi) * special.gamma(0.5 * (nu - 1)) / special.gamma(0.5 * nu)
    delta = alpha / np.sqrt(1 + alpha ** 2)
    gamma = (
        delta * b
        * (nu * (3 - delta ** 2) / (nu - 3) - 3 * nu / (nu - 2) + 2 * delta ** 2 * b ** 2)
        * (nu / (nu - 2) - delta ** 2 * b ** 2) ** (-1.5)
    )
    return gamma - target


def _gamma2_constraint(alpha, nu, target):
    """Excess kurtosis constraint for moment matching."""
    b = np.sqrt(nu / np.pi) * special.gamma(0.5 * (nu - 1)) / special.gamma(0.5 * nu)
    delta = alpha / np.sqrt(1 + alpha ** 2)
    kurt = (
        3 * nu ** 2 / ((nu - 2) * (nu - 4))
        - 4 * delta ** 2 * b ** 2 * nu * (3 - delta ** 2) / (nu - 3)
        + 6 * delta ** 2 * b ** 2 * nu / (nu - 2)
        - 3 * delta ** 4 * b ** 4
    ) * (nu / (nu - 2) - delta ** 2 * b ** 2) ** (-2.0) - 3.0
    return kurt - target


def _moments_to_st_params(mean, std, gamma1, gamma2, p0=(-0.7, 5.0)):
    """Convert (mean, std, skewness, excess kurtosis) to skew-t parameters.

    Returns (w, v_c, alpha, nu).
    """
    def constraints(x):
        alpha, nu = x
        return (
            _gamma1_constraint(alpha, nu, gamma1),
            _gamma2_constraint(alpha, nu, gamma2),
        )

    alpha, nu = fsolve(constraints, p0, full_output=False)

    delta = alpha / np.sqrt(1 + alpha ** 2)
    b = np.sqrt(nu / np.pi) * special.gamma((nu - 1) / 2.0) / special.gamma(nu / 2.0)
    w = std / np.sqrt(nu / (nu - 2) - delta ** 2 * b ** 2)
    v_c = mean - w * delta * b
    return w, v_c, alpha, nu


_SKEWT_TABLE_VERSION = 1

# Default cache location: <package_dir>/data/skewt_param_table.npz
_DEFAULT_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                  "data")


def _build_skewt_grid(g1_arr, g2_arr):
    """Solve the skew-t moment-matching on a (gamma1, gamma2) grid.

    Returns (alpha_tab, nu_tab) arrays with NaN where no valid solution.
    """
    n_g1, n_g2 = len(g1_arr), len(g2_arr)
    alpha_tab = np.full((n_g1, n_g2), np.nan)
    nu_tab = np.full((n_g1, n_g2), np.nan)

    p0_default = np.array([-0.7, 8.0])

    for i in range(n_g1):
        p0 = p0_default.copy()
        for j in range(n_g2):
            def _cons(x, _g1=g1_arr[i], _g2=g2_arr[j]):
                return (_gamma1_constraint(x[0], x[1], _g1),
                        _gamma2_constraint(x[0], x[1], _g2))

            sol, _, ier, _ = fsolve(_cons, p0, full_output=True)
            if ier == 1 and sol[1] > 4.01 and np.all(np.isfinite(sol)):
                alpha_tab[i, j] = sol[0]
                nu_tab[i, j] = sol[1]
                p0 = sol.copy()
            else:
                sol, _, ier, _ = fsolve(_cons, p0_default, full_output=True)
                if ier == 1 and sol[1] > 4.01 and np.all(np.isfinite(sol)):
                    alpha_tab[i, j] = sol[0]
                    nu_tab[i, j] = sol[1]
                    p0 = sol.copy()

    return alpha_tab, nu_tab


class _SkewTParamTable:
    """Pre-tabulated (gamma1, gamma2) -> (alpha, nu) lookup.

    The skew-t moment matching ``(gamma1, gamma2) -> (alpha, nu)`` is
    independent of the first two moments (mean, std).  This class solves
    the nonlinear system once on a regular grid and provides fast 2-D
    interpolation for new inputs.  Points where the solver fails or
    ``nu <= 4`` are marked NaN; callers should fall back to Gaussian there.

    The grid is cached to disk as a ``.npz`` file.  On subsequent
    instantiations with the same parameters the table is loaded from
    cache without re-solving.

    Parameters
    ----------
    gamma1_range : tuple
        (min, max) for standardised skewness.
    gamma2_range : tuple
        (min, max) for excess kurtosis.
    n_g1, n_g2 : int
        Grid resolution along each axis.
    cache_dir : str or None
        Directory for the cache file.  Defaults to ``<package>/data/``.
        Set to ``None`` to disable caching (always recompute).
    """

    def __init__(self, gamma1_range=(-5.0, 5.0), gamma2_range=(-1.0, 50.0),
                 n_g1=500, n_g2=500, cache_dir=_DEFAULT_CACHE_DIR):
        import warnings
        from scipy.interpolate import RegularGridInterpolator

        g1_arr = np.linspace(*gamma1_range, n_g1)
        g2_arr = np.linspace(*gamma2_range, n_g2)

        loaded = False
        cache_path = None

        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)
            cache_path = os.path.join(cache_dir, "skewt_param_table.npz")

            if os.path.isfile(cache_path):
                cached = np.load(cache_path)
                if (int(cached.get("version", 0)) == _SKEWT_TABLE_VERSION
                        and np.array_equal(cached["g1"], g1_arr)
                        and np.array_equal(cached["g2"], g2_arr)):
                    alpha_tab = cached["alpha"]
                    nu_tab = cached["nu"]
                    loaded = True

        if not loaded:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                alpha_tab, nu_tab = _build_skewt_grid(g1_arr, g2_arr)

            if cache_path is not None:
                np.savez(cache_path, g1=g1_arr, g2=g2_arr,
                         alpha=alpha_tab, nu=nu_tab,
                         version=_SKEWT_TABLE_VERSION)

        self._alpha = RegularGridInterpolator(
            (g1_arr, g2_arr), alpha_tab, method='linear',
            bounds_error=False, fill_value=np.nan)
        self._nu = RegularGridInterpolator(
            (g1_arr, g2_arr), nu_tab, method='linear',
            bounds_error=False, fill_value=np.nan)

    def __call__(self, gamma1, gamma2):
        """Return (alpha, nu) arrays; NaN where no valid solution exists."""
        gamma1 = np.asarray(gamma1, dtype=np.float64)
        gamma2 = np.asarray(gamma2, dtype=np.float64)
        shape = np.broadcast_shapes(gamma1.shape, gamma2.shape)
        pts = np.column_stack([
            np.broadcast_to(gamma1, shape).ravel(),
            np.broadcast_to(gamma2, shape).ravel(),
        ])
        alpha = self._alpha(pts).reshape(shape)
        nu = self._nu(pts).reshape(shape)
        return alpha, nu


class SkewTPDF(VelocityPDF):
    """Skew-t LOS pairwise velocity PDF (Azzalini & Capitanio 2003).

    Constructed from PairwiseVelocityMoments. Projects radial-tangential
    moments to the four LOS moments (mean, variance, skewness, kurtosis),
    then converts to skew-t parameters.

    Parameters
    ----------
    moments : PairwiseVelocityMoments
        Radial-tangential moment functions.
    tabulate : bool
        If True (default), pre-compute (alpha, nu) on a (gamma1, gamma2)
        grid for fast vectorised evaluation.  If False, use per-point
        ``fsolve`` (slow but exact).
    table_kw : dict
        Keyword arguments forwarded to ``_SkewTParamTable`` (e.g.
        ``gamma1_range``, ``gamma2_range``, ``n_g1``, ``n_g2``).
    """

    def __init__(self, moments: PairwiseVelocityMoments, *,
                 tabulate: bool = True, **table_kw):
        self._mean_los = project_to_los(moments, n=1, mode="m")
        self._c2_los = project_to_los(moments, n=2, mode="c")
        self._c3_los = project_to_los(moments, n=3, mode="c")
        self._c4_los = project_to_los(moments, n=4, mode="c")

        self._table = _SkewTParamTable(**table_kw) if tabulate else None

    def _los_moments(self, r_perp, r_par):
        """Compute the four LOS moments at (r_perp, r_par)."""
        mean = self._mean_los(r_perp, r_par)
        c2 = self._c2_los(r_perp, r_par)
        c3 = self._c3_los(r_perp, r_par)
        c4 = self._c4_los(r_perp, r_par)

        std = np.sqrt(np.maximum(c2, 0.0))
        safe_c2 = np.where(c2 > 0, c2, 1.0)
        gamma1 = np.where(c2 > 0, c3 / safe_c2 ** 1.5, 0.0)
        gamma2 = np.where(c2 > 0, c4 / safe_c2 ** 2 - 3.0, 0.0)
        return mean, std, gamma1, gamma2

    def __call__(self, v_los, r_perp, r_par):
        mean, std, gamma1, gamma2 = self._los_moments(r_perp, r_par)
        if self._table is not None:
            return self._eval_tabulated(v_los, mean, std, gamma1, gamma2)
        return self._eval_direct(v_los, mean, std, gamma1, gamma2)

    # ── fast path: tabulated ──────────────────────────────────────────

    def _eval_tabulated(self, v_los, mean, std, gamma1, gamma2):
        """Fully vectorised evaluation via pre-tabulated skew-t params."""
        v_los = np.asarray(v_los, dtype=np.float64)
        mean = np.atleast_1d(np.asarray(mean, dtype=np.float64))
        std = np.atleast_1d(np.asarray(std, dtype=np.float64))
        gamma1 = np.atleast_1d(np.asarray(gamma1, dtype=np.float64))
        gamma2 = np.atleast_1d(np.asarray(gamma2, dtype=np.float64))

        out_shape = np.broadcast_shapes(v_los.shape, mean.shape)

        alpha, nu = self._table(gamma1, gamma2)

        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            delta = alpha / np.sqrt(1.0 + alpha ** 2)
            b = (np.sqrt(nu / np.pi)
                 * special.gamma((nu - 1.0) / 2.0)
                 / special.gamma(nu / 2.0))
            w = std / np.sqrt(nu / (nu - 2.0) - delta ** 2 * b ** 2)
            v_c = mean - w * delta * b
            result = _skewt_pdf(v_los, w, v_c, alpha, nu)

        # Gaussian fallback where the table had no valid solution
        bad = ~np.isfinite(result)
        if np.any(bad):
            safe_std = np.where(std > 0, std, 1.0)
            inv_s = 1.0 / safe_std
            z = (v_los - mean) * inv_s
            gauss = np.exp(-0.5 * z * z) * inv_s / np.sqrt(2.0 * np.pi)
            result = np.where(bad, gauss, result)

        return np.where(np.broadcast_to(std, out_shape) > 0, result, 0.0)

    # ── slow path: direct fsolve per point ────────────────────────────

    def _eval_direct(self, v_los, mean, std, gamma1, gamma2):
        """Per-point evaluation using fsolve (exact, no interpolation)."""
        mean = np.atleast_1d(np.asarray(mean, dtype=np.float64))
        std = np.atleast_1d(np.asarray(std, dtype=np.float64))
        gamma1 = np.atleast_1d(np.asarray(gamma1, dtype=np.float64))
        gamma2 = np.atleast_1d(np.asarray(gamma2, dtype=np.float64))
        v_los = np.asarray(v_los, dtype=np.float64)

        if mean.size == 1:
            if std.ravel()[0] <= 0:
                return np.zeros_like(v_los)
            g1, g2 = gamma1.ravel()[0], gamma2.ravel()[0]
            if np.abs(g1) < 1e-8 and np.abs(g2) < 1e-4:
                inv_s = 1.0 / std.ravel()[0]
                z = (v_los - mean.ravel()[0]) * inv_s
                return np.exp(-0.5 * z * z) * inv_s / np.sqrt(2.0 * np.pi)
            w, v_c, alpha, nu = _moments_to_st_params(
                mean.ravel()[0], std.ravel()[0], g1, g2)
            return _skewt_pdf(v_los, w, v_c, alpha, nu)

        out_shape = np.broadcast_shapes(v_los.shape, mean.shape)
        v_flat = np.broadcast_to(v_los, out_shape).ravel()
        mean_flat = np.broadcast_to(mean, out_shape).ravel()
        std_flat = np.broadcast_to(std, out_shape).ravel()
        g1_flat = np.broadcast_to(gamma1, out_shape).ravel()
        g2_flat = np.broadcast_to(gamma2, out_shape).ravel()

        # Group by unique (mean, std, g1, g2) to amortise fsolve calls
        params = np.column_stack([mean_flat, std_flat, g1_flat, g2_flat])
        _, inverse, counts = np.unique(
            params, axis=0, return_inverse=True, return_counts=True,
        )
        result = np.empty_like(v_flat)
        for uid in range(len(counts)):
            mask = inverse == uid
            m, s, g1, g2 = params[mask][0]
            v_sub = v_flat[mask]
            if s <= 0:
                result[mask] = 0.0
            elif np.abs(g1) < 1e-8 and np.abs(g2) < 1e-4:
                inv_s = 1.0 / s
                z = (v_sub - m) * inv_s
                result[mask] = np.exp(-0.5 * z * z) * inv_s / np.sqrt(2.0 * np.pi)
            else:
                w, v_c, alpha, nu = _moments_to_st_params(m, s, g1, g2)
                result[mask] = _skewt_pdf(v_sub, w, v_c, alpha, nu)
        return result.reshape(out_shape)
