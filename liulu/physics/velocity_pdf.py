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


# ─── Generalized hyperbolic / normal-inverse-Gaussian ──────────────────
#
# The generalised hyperbolic distribution (GHD; Barndorff-Nielsen 1977) is a
# normal variance-mean (Gaussian) mixture: X = mu + beta*p + sqrt(p)*Z with
# Z ~ N(0,1) and p ~ generalised-inverse-Gaussian.  Kuruvilla & Porciani (2018,
# arXiv:1710.09379) show it models the line-of-sight pairwise-velocity PDF far
# better than the Gaussian/exponential/skew-t.  It strictly generalises the
# skew-t (a boundary limit) and contains the Gaussian, hyperbolic,
# normal-inverse-Gaussian (NIG; lambda=-1/2) and variance-gamma laws as special
# cases.  See docs/streaming_model_report.tex for the moment->parameter algebra.


def _gh_density(v, alpha, beta, delta, lam, mu):
    """Generalised hyperbolic density (Kuruvilla & Porciani 2018, eq. 47).

    Parameters
    ----------
    v : ndarray
        Random variable (LOS pairwise velocity, km/s).
    alpha, beta, delta, lam, mu : float or ndarray
        Tail (alpha), asymmetry (beta, |beta|<alpha), scale (delta>0), class
        index (lam) and location (mu).  Broadcast against ``v``.
    """
    g = np.sqrt(alpha ** 2 - beta ** 2)
    log_c = (lam * np.log(g) - 0.5 * np.log(2.0 * np.pi)
             - (lam - 0.5) * np.log(alpha) - lam * np.log(delta)
             - np.log(special.kv(lam, delta * g)))
    q = np.sqrt(delta ** 2 + (v - mu) ** 2)
    return (np.exp(log_c) * q ** (lam - 0.5) * np.exp(beta * (v - mu))
            * special.kv(lam - 0.5, alpha * q))


def _nig_params_from_moments(mean, var, gamma1, gamma2):
    """Analytic NIG (GH with lambda = -1/2) parameters from the first four
    moments.  Vectorised.

    The NIG (skewness, excess kurtosis) domain is gamma2 > (5/3) gamma1**2;
    points outside (or with var<=0) are flagged invalid for a Gaussian fallback.

    Returns
    -------
    (alpha, beta, delta, mu, valid) : tuple of ndarray
    """
    mean = np.asarray(mean, dtype=np.float64)
    var = np.asarray(var, dtype=np.float64)
    g1 = np.asarray(gamma1, dtype=np.float64)
    g2 = np.asarray(gamma2, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = 3.0 * g2 - 4.0 * g1 ** 2
        valid = (var > 0) & (g2 > (5.0 / 3.0) * g1 ** 2 + 1e-9) & (denom > 0)
        sym = np.abs(g1) < 1e-9
        rho2 = np.where(sym, 0.0, g1 ** 2 / np.where(denom > 0, denom, 1.0))
        rho2 = np.clip(rho2, 0.0, 1.0 - 1e-9)
        rho = np.sign(g1) * np.sqrt(rho2)
        # zeta = delta*gamma (= delta*sqrt(alpha^2-beta^2))
        zeta = np.where(sym, 3.0 / np.where(g2 > 0, g2, 1.0),
                        9.0 * rho2 / np.where(np.abs(g1) > 0, g1 ** 2, 1.0))
        one_m = 1.0 - rho2
        safe_var = np.where(var > 0, var, 1.0)
        alpha = np.sqrt(zeta / (safe_var * one_m ** 2))
        beta = rho * alpha
        gam = alpha * np.sqrt(one_m)
        delta = zeta / gam
        mu = mean - delta * beta / gam
    return alpha, beta, delta, mu, valid


def _gh_shape_skew_kurt(lam, zeta, rho):
    """(skewness, excess kurtosis, reference variance at alpha=1) of a GH with
    affine-invariant shape (lam, zeta=delta*gamma, rho=beta/alpha).

    Uses the GIG mixing cumulants via Bessel-function ratios
    R_n = K_{lam+n}(zeta) / K_lam(zeta) and the normal variance-mean mixture
    cumulant relations.
    """
    K0 = special.kv(lam, zeta)
    R1, R2, R3, R4 = (special.kv(lam + n, zeta) / K0 for n in (1, 2, 3, 4))
    m = zeta / (1.0 - rho ** 2)                  # E[p] scale with alpha=1
    Ep = m * R1
    k2p = m ** 2 * (R2 - R1 ** 2)
    k3p = m ** 3 * (R3 - 3 * R2 * R1 + 2 * R1 ** 3)
    k4p = m ** 4 * (R4 - 4 * R3 * R1 - 3 * R2 ** 2 + 12 * R2 * R1 ** 2 - 6 * R1 ** 4)
    k2 = rho ** 2 * k2p + Ep
    k3 = rho ** 3 * k3p + 3 * rho * k2p
    k4 = rho ** 4 * k4p + 6 * rho ** 2 * k3p + 3 * k2p
    return k3 / k2 ** 1.5, k4 / k2 ** 2, k2


def _gh_params_from_moments_scalar(lam, mean, var, gamma1, gamma2):
    """Numerically match (mean, var, gamma1, gamma2) to GH (alpha,beta,delta,mu)
    at fixed lam by solving for the invariant shape (zeta, rho).  Returns None
    if the solver fails or the result is outside the GH domain."""
    def eqs(u):
        zeta = np.exp(u[0])
        rho = np.tanh(u[1])
        s, k, _ = _gh_shape_skew_kurt(lam, zeta, rho)
        return [s - gamma1, k - gamma2]

    seed = [np.log(2.0), np.arctanh(np.clip(np.sign(gamma1) * 0.3, -0.9, 0.9))]
    try:
        sol, _, ier, _ = fsolve(eqs, seed, full_output=True)
    except Exception:
        return None
    if ier != 1:
        return None
    zeta = np.exp(sol[0])
    rho = np.tanh(sol[1])
    _, _, var0 = _gh_shape_skew_kurt(lam, zeta, rho)
    if not np.isfinite(var0) or var0 <= 0:
        return None
    b = np.sqrt(var / var0)                       # affine scale to match variance
    alpha = 1.0 / b
    beta = rho / b
    delta = (zeta / np.sqrt(1.0 - rho ** 2)) * b
    gam = np.sqrt(1.0 - rho ** 2) / b
    # GH mean = mu + beta*E[p], with E[p] = (delta/gamma) K_{lam+1}(zeta)/K_lam(zeta)
    R1 = special.kv(lam + 1, zeta) / special.kv(lam, zeta)
    mu = mean - beta * (delta / gam) * R1
    if not np.all(np.isfinite([alpha, beta, delta, mu])) or alpha <= abs(beta):
        return None
    return alpha, beta, delta, mu


class GeneralizedHyperbolicPDF(VelocityPDF):
    """Generalised hyperbolic LOS pairwise-velocity PDF (Kuruvilla & Porciani
    2018).  A normal variance-mean (Gaussian) mixture; strictly generalises the
    skew-t.

    The four projected LOS moments (mean, variance, skewness, excess kurtosis)
    are matched to the GH parameters at a fixed class index ``lam``:

    - ``lam == -0.5`` (NIG) uses the analytic, fully vectorised inversion
      (fast; the recommended default -- see :class:`NIGPDF`);
    - other ``lam`` use a per-(unique-moment) numerical match (slower).

    Points whose (skewness, excess kurtosis) fall outside the attainable region
    fall back to a Gaussian with the same first two moments.

    Parameters
    ----------
    moments : PairwiseVelocityMoments
    lam : float
        GH class index (default -0.5 = NIG).
    """

    def __init__(self, moments: PairwiseVelocityMoments, *, lam: float = -0.5):
        self.lam = float(lam)
        self._mean_los = project_to_los(moments, n=1, mode="m")
        self._c2_los = project_to_los(moments, n=2, mode="c")
        self._c3_los = project_to_los(moments, n=3, mode="c")
        self._c4_los = project_to_los(moments, n=4, mode="c")

    def _los_moments(self, r_perp, r_par):
        mean = self._mean_los(r_perp, r_par)
        c2 = self._c2_los(r_perp, r_par)
        c3 = self._c3_los(r_perp, r_par)
        c4 = self._c4_los(r_perp, r_par)
        safe = np.where(c2 > 0, c2, 1.0)
        g1 = np.where(c2 > 0, c3 / safe ** 1.5, 0.0)
        g2 = np.where(c2 > 0, c4 / safe ** 2 - 3.0, 0.0)
        return mean, c2, g1, g2

    def __call__(self, v_los, r_perp, r_par):
        v_los = np.asarray(v_los, dtype=np.float64)
        mean, c2, g1, g2 = self._los_moments(r_perp, r_par)
        mean = np.atleast_1d(np.asarray(mean, dtype=np.float64))
        c2 = np.atleast_1d(np.asarray(c2, dtype=np.float64))
        g1 = np.atleast_1d(np.asarray(g1, dtype=np.float64))
        g2 = np.atleast_1d(np.asarray(g2, dtype=np.float64))
        std = np.sqrt(np.maximum(c2, 0.0))
        out_shape = np.broadcast_shapes(v_los.shape, mean.shape)

        if abs(self.lam + 0.5) < 1e-12:
            alpha, beta, delta, mu, valid = _nig_params_from_moments(mean, c2, g1, g2)
        else:
            alpha, beta, delta, mu, valid = self._params_general(mean, c2, g1, g2)

        with np.errstate(invalid="ignore", divide="ignore",
                         over="ignore", under="ignore"):
            p = _gh_density(v_los, alpha, beta, delta, self.lam, mu)

        bad = (~valid) | ~np.isfinite(p) | (p < 0)
        if np.any(bad):
            safe_std = np.where(std > 0, std, 1.0)
            z = (v_los - mean) / safe_std
            gauss = np.exp(-0.5 * z * z) / (safe_std * np.sqrt(2.0 * np.pi))
            p = np.where(bad, gauss, p)
        return np.where(np.broadcast_to(std, out_shape) > 0, p, 0.0)

    def _params_general(self, mean, var, g1, g2):
        """Per-(unique-moment) numerical GH matching for lam != -0.5."""
        shape = mean.shape
        mean_f = mean.ravel(); var_f = var.ravel()
        g1_f = g1.ravel(); g2_f = g2.ravel()
        alpha = np.ones(mean_f.size); beta = np.zeros(mean_f.size)
        delta = np.ones(mean_f.size); mu = mean_f.copy()
        valid = np.zeros(mean_f.size, dtype=bool)
        key = np.round(np.column_stack([var_f, g1_f, g2_f]), 6)
        uniq, inverse = np.unique(key, axis=0, return_inverse=True)
        for uid in range(len(uniq)):
            sel = inverse == uid
            v0, s1, s2 = var_f[sel][0], g1_f[sel][0], g2_f[sel][0]
            if v0 <= 0:
                continue
            res = _gh_params_from_moments_scalar(self.lam, 0.0, v0, s1, s2)
            if res is None:
                continue
            a, b, d, mu0 = res            # mu0 = location for mean = 0
            alpha[sel] = a; beta[sel] = b; delta[sel] = d
            mu[sel] = mean_f[sel] + mu0   # shift to each point's mean
            valid[sel] = True
        return (alpha.reshape(shape), beta.reshape(shape), delta.reshape(shape),
                mu.reshape(shape), valid.reshape(shape))


class NIGPDF(GeneralizedHyperbolicPDF):
    """Normal-inverse-Gaussian LOS pairwise-velocity PDF (GH with lambda=-1/2).

    Analytic, vectorised four-moment matching with Gaussian fallback; the
    recommended fast default among the generalised-hyperbolic family.
    """

    def __init__(self, moments: PairwiseVelocityMoments):
        super().__init__(moments, lam=-0.5)
