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
from .los_projection import project_to_los, separation_geometry


def _require_positive_variance(c2, cls_name):
    """Refuse a non-positive projected LOS variance.

    Returning P = 0 there (the old behaviour) silently deleted those pairs
    from the streaming integral -- a hidden bias, not a model choice.
    """
    c2 = np.asarray(c2)
    if not np.all(c2 > 0):
        n_bad = int(np.count_nonzero(~(c2 > 0)))
        raise ValueError(
            f"{cls_name}: projected LOS velocity variance is <= 0 at {n_bad} "
            f"of {c2.size} evaluation points (min c2 = {np.min(c2):.6g} "
            f"(km/s)^2). A vanishing variance would silently drop these pairs "
            f"from the streaming integral; check the dispersion tables (and "
            f"their extrapolation) feeding PairwiseVelocityMoments.")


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
        r, mu = separation_geometry(r_perp, r_par)
        mean = self._mean_los(r_perp, r_par, _r=r, _mu=mu)
        var = self._c2_los(r_perp, r_par, _r=r, _mu=mu)
        _require_positive_variance(var, "GaussianPDF")
        inv_sigma = 1.0 / np.sqrt(var)
        z = (v_los - mean) * inv_sigma
        return np.exp(-0.5 * z * z) * inv_sigma / np.sqrt(2.0 * np.pi)


# ─── Shared four-moment machinery ─────────────────────────────────────

class _FourMomentPDF(VelocityPDF):
    """Base for LOS velocity PDFs matched to the first four projected
    moments (skew-t and generalised-hyperbolic families).

    Owns the four LOS projections, the moment computation with its
    positive-variance check, the Gaussian-fallback density, and fallback
    accounting: ``fallback_fraction`` reports how much of the model is not
    actually the nominal four-moment shape.
    """

    def __init__(self, moments: PairwiseVelocityMoments):
        self._mean_los = project_to_los(moments, n=1, mode="m")
        self._c2_los = project_to_los(moments, n=2, mode="c")
        self._c3_los = project_to_los(moments, n=3, mode="c")
        self._c4_los = project_to_los(moments, n=4, mode="c")
        self._n_eval = 0
        self._n_fallback = 0

    def _los_moments(self, r_perp, r_par):
        """(mean, c2, gamma1, gamma2) at (r_perp, r_par), all atleast-1d."""
        r, mu = separation_geometry(r_perp, r_par)
        mean = np.atleast_1d(self._mean_los(r_perp, r_par, _r=r, _mu=mu))
        c2 = np.atleast_1d(self._c2_los(r_perp, r_par, _r=r, _mu=mu))
        c3 = np.atleast_1d(self._c3_los(r_perp, r_par, _r=r, _mu=mu))
        c4 = np.atleast_1d(self._c4_los(r_perp, r_par, _r=r, _mu=mu))
        _require_positive_variance(c2, type(self).__name__)
        g1 = c3 / c2 ** 1.5
        g2 = c4 / c2 ** 2 - 3.0
        return mean, c2, g1, g2

    @staticmethod
    def _gaussian(v_los, mean, std):
        """Gaussian with the same first two moments (the fallback shape)."""
        z = (v_los - mean) / std
        return np.exp(-0.5 * z * z) / (std * np.sqrt(2.0 * np.pi))

    def _count_fallback(self, bad):
        """Accumulate fallback accounting over density evaluations."""
        self._n_eval += int(bad.size)
        self._n_fallback += int(np.count_nonzero(bad))

    @property
    def fallback_fraction(self):
        """Fraction of density evaluations (since construction) that fell
        back to a simpler shape because the four-moment match was infeasible
        or failed. A non-negligible value means part of the model is *not*
        the nominal distribution -- check the input moments there."""
        return self._n_fallback / self._n_eval if self._n_eval else 0.0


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
    # special.stdtr is the Student-t CDF ufunc scipy.stats.t.cdf wraps
    # (bit-identical), minus the distribution-machinery overhead.
    return 2.0 / w * student_t.pdf(z, df=nu) * special.stdtr(nu + 1.0, cdf_arg)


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
            cache_path = os.path.join(cache_dir, "skewt_param_table.npz")
            try:
                os.makedirs(cache_dir, exist_ok=True)
            except OSError as exc:
                # e.g. package installed read-only: degrade to in-memory
                warnings.warn(
                    f"skew-t parameter table cache directory {cache_dir!r} "
                    f"is not writable ({exc}); the table will be rebuilt in "
                    f"memory each session.", RuntimeWarning)
                cache_path = None

            if cache_path is not None and os.path.isfile(cache_path):
                try:
                    with np.load(cache_path) as cached:
                        if (int(cached.get("version", 0)) == _SKEWT_TABLE_VERSION
                                and np.array_equal(cached["g1"], g1_arr)
                                and np.array_equal(cached["g2"], g2_arr)):
                            alpha_tab = cached["alpha"]
                            nu_tab = cached["nu"]
                            loaded = True
                except Exception as exc:
                    # a truncated / corrupt cache (e.g. from an interrupted
                    # writer) must trigger a rebuild, never a crash
                    warnings.warn(
                        f"skew-t parameter table cache {cache_path!r} is "
                        f"unreadable ({exc}); rebuilding.", RuntimeWarning)

        if not loaded:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                alpha_tab, nu_tab = _build_skewt_grid(g1_arr, g2_arr)

            if cache_path is not None:
                # Atomic publish: write to a per-process temp file, then
                # os.replace. Concurrent builders (e.g. a SLURM array all
                # missing the cache) each publish a complete file and the
                # last writer wins; readers never see a partial .npz.
                tmp_path = None
                try:
                    import tempfile
                    fd, tmp_path = tempfile.mkstemp(
                        dir=cache_dir, suffix=".npz.tmp")
                    with os.fdopen(fd, "wb") as fh:
                        np.savez(fh, g1=g1_arr, g2=g2_arr,
                                 alpha=alpha_tab, nu=nu_tab,
                                 version=_SKEWT_TABLE_VERSION)
                    os.replace(tmp_path, cache_path)
                    tmp_path = None
                except OSError as exc:
                    warnings.warn(
                        f"could not write skew-t parameter table cache to "
                        f"{cache_path!r} ({exc}); continuing without cache.",
                        RuntimeWarning)
                finally:
                    if tmp_path is not None and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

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


class SkewTPDF(_FourMomentPDF):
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
        super().__init__(moments)
        self._table = _SkewTParamTable(**table_kw) if tabulate else None

    def __call__(self, v_los, r_perp, r_par):
        mean, c2, gamma1, gamma2 = self._los_moments(r_perp, r_par)
        std = np.sqrt(c2)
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
        self._count_fallback(bad)
        if np.any(bad):
            result = np.where(bad, self._gaussian(v_los, mean, std), result)

        return np.broadcast_to(result, out_shape)

    # ── slow path: direct fsolve per point ────────────────────────────

    def _eval_direct(self, v_los, mean, std, gamma1, gamma2):
        """Per-point evaluation using fsolve (exact, no interpolation)."""
        mean = np.atleast_1d(np.asarray(mean, dtype=np.float64))
        std = np.atleast_1d(np.asarray(std, dtype=np.float64))
        gamma1 = np.atleast_1d(np.asarray(gamma1, dtype=np.float64))
        gamma2 = np.atleast_1d(np.asarray(gamma2, dtype=np.float64))
        v_los = np.asarray(v_los, dtype=np.float64)

        if mean.size == 1:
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
            if np.abs(g1) < 1e-8 and np.abs(g2) < 1e-4:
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
# normal-inverse-Gaussian (lambda=-1/2) and variance-gamma laws as special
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


def _norminvgauss_params_from_moments(mean, var, gamma1, gamma2):
    """Analytic normal-inverse-Gaussian (GH with lambda = -1/2) parameters
    from the first four moments.  Vectorised.

    The normal-inverse-Gaussian (skewness, excess kurtosis) domain is
    gamma2 > (5/3) gamma1**2;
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


# Former name, kept as a silent alias so existing scripts keep working.
_nig_params_from_moments = _norminvgauss_params_from_moments


def _gh_shape_skew_kurt(lam, zeta, rho):
    """(skewness, excess kurtosis, reference variance at alpha=1) of a GH with
    affine-invariant shape (lam, zeta=delta*gamma, rho=beta/alpha).

    Uses the GIG mixing cumulants via Bessel-function ratios
    R_n = K_{lam+n}(zeta) / K_lam(zeta) and the normal variance-mean mixture
    cumulant relations.
    """
    with np.errstate(all="ignore"):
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


def _gh_invert_shape(lam, g1, g2, n_iter=60, tol=1e-7):
    """Vectorised solve of the GH invariant shape (zeta=delta*gamma, rho=beta/alpha)
    from (skewness, excess kurtosis) at per-point ``lam``.

    Damped Newton on (u, w) = (log zeta, arctanh rho), seeded from the analytic
    normal-inverse-Gaussian solution; Jacobian by finite differences. Works
    on arrays (lam, g1, g2 broadcast together). Returns (zeta, rho, ok).
    """
    g1 = np.asarray(g1, dtype=np.float64)
    g2 = np.asarray(g2, dtype=np.float64)
    lam = np.broadcast_to(np.asarray(lam, dtype=np.float64), g1.shape).astype(np.float64)
    with np.errstate(all="ignore"):
        denom = 3.0 * g2 - 4.0 * g1 ** 2
        rho2 = np.where(np.abs(g1) > 1e-9, g1 ** 2 / denom, 0.0)
        rho2 = np.clip(rho2, 0.0, 0.95)
        rho0 = np.sign(g1) * np.sqrt(rho2)
        zeta0 = np.where(np.abs(g1) > 1e-9, 9.0 * rho2 / np.maximum(g1 ** 2, 1e-12),
                         3.0 / np.maximum(g2, 1e-3))
    zeta0 = np.clip(zeta0, 1e-2, 1e3)
    u = np.log(zeta0)
    w = np.arctanh(np.clip(rho0, -0.95, 0.95))
    h = 1e-5
    ok = np.zeros(g1.shape, dtype=bool)
    for _ in range(n_iter):
        with np.errstate(all="ignore"):
            zeta, rho = np.exp(u), np.tanh(w)
            s, k, _ = _gh_shape_skew_kurt(lam, zeta, rho)
            f1, f2 = s - g1, k - g2
            ok = ok | (np.maximum(np.abs(f1), np.abs(f2)) < tol)
            if np.all(ok):
                break
            su, ku, _ = _gh_shape_skew_kurt(lam, np.exp(u + h), rho)
            sw, kw, _ = _gh_shape_skew_kurt(lam, zeta, np.tanh(w + h))
            J11, J21 = (su - s) / h, (ku - k) / h
            J12, J22 = (sw - s) / h, (kw - k) / h
            det = J11 * J22 - J12 * J21
            det = np.where(np.abs(det) < 1e-30, np.nan, det)
            du = -(J22 * f1 - J12 * f2) / det
            dw = -(-J21 * f1 + J11 * f2) / det
            du = np.clip(du, -0.7, 0.7)
            dw = np.clip(dw, -0.7, 0.7)
            upd = ~ok & np.isfinite(du) & np.isfinite(dw)
            u = np.where(upd, u + du, u)
            w = np.where(upd, w + dw, w)
    zeta, rho = np.exp(u), np.tanh(w)
    s, k, _ = _gh_shape_skew_kurt(lam, zeta, rho)
    ok = (np.maximum(np.abs(s - g1), np.abs(k - g2)) < 1e-3) & np.isfinite(zeta) & (np.abs(rho) < 0.999)
    return zeta, rho, ok


def _gh_params_vectorized(lam, mean, var, g1, g2):
    """Vectorised GH (alpha,beta,delta,mu,valid) at per-point ``lam`` from the
    four moments, using :func:`_gh_invert_shape` + affine scaling."""
    lam = np.broadcast_to(np.asarray(lam, dtype=np.float64), np.shape(g1)).astype(np.float64)
    zeta, rho, ok = _gh_invert_shape(lam, g1, g2)
    with np.errstate(all="ignore"):
        _, _, var0 = _gh_shape_skew_kurt(lam, zeta, rho)
        b = np.sqrt(var / var0)
        alpha = 1.0 / b
        beta = rho / b
        delta = zeta / np.sqrt(1.0 - rho ** 2) * b
        gam = np.sqrt(1.0 - rho ** 2) / b
        R1 = special.kv(lam + 1, zeta) / special.kv(lam, zeta)
        mu = mean - beta * (delta / gam) * R1
    valid = (ok & (var > 0) & np.isfinite(alpha) & np.isfinite(delta)
             & np.isfinite(mu) & (alpha > np.abs(beta)))
    return alpha, beta, delta, mu, valid


class GeneralizedHyperbolicPDF(_FourMomentPDF):
    """Generalised hyperbolic LOS pairwise-velocity PDF (Kuruvilla & Porciani
    2018).  A normal variance-mean (Gaussian) mixture; strictly generalises the
    skew-t.

    The four projected LOS moments (mean, variance, skewness, excess kurtosis)
    are matched to the GH parameters at class index ``lam``:

    - ``lam == -0.5`` (normal-inverse-Gaussian) uses the analytic, fully
      vectorised inversion (fast; the recommended default -- see
      :class:`NormInvGaussPDF`);
    - any other scalar ``lam`` uses a vectorised damped-Newton shape solve;
    - ``lam`` may also be a **callable** ``lam(r_perp, r_par)`` returning a
      per-separation class index -- this realises the *scale-dependent* GHD of
      Kuruvilla & Porciani (2018), in which the fifth (shape) parameter drifts
      with pair separation. Calibrate such a ``lam(r)`` from a measured velocity
      PDF (e.g. via :func:`calibrate_gh_lambda` in
      ``scripts/calibrate_gh_lambda.py``).

    Points whose (skewness, excess kurtosis) fall outside the attainable region
    fall back to a Gaussian with the same first two moments.

    Parameters
    ----------
    moments : PairwiseVelocityMoments
    lam : float or callable
        GH class index (default -0.5 = normal-inverse-Gaussian), or
        ``lam(r_perp, r_par) -> ndarray``
        for a scale-dependent shape.
    """

    def __init__(self, moments: PairwiseVelocityMoments, *, lam=-0.5):
        super().__init__(moments)
        self.lam = lam if callable(lam) else float(lam)

    def __call__(self, v_los, r_perp, r_par):
        v_los = np.asarray(v_los, dtype=np.float64)
        mean, c2, g1, g2 = self._los_moments(r_perp, r_par)
        std = np.sqrt(c2)
        out_shape = np.broadcast_shapes(v_los.shape, mean.shape)

        if callable(self.lam):
            lam = np.broadcast_to(np.atleast_1d(np.asarray(self.lam(r_perp, r_par),
                                                           dtype=np.float64)), mean.shape)
        else:
            lam = self.lam

        if np.isscalar(lam) and abs(lam + 0.5) < 1e-12:
            alpha, beta, delta, mu, valid = _norminvgauss_params_from_moments(
                mean, c2, g1, g2)
        else:
            alpha, beta, delta, mu, valid = _gh_params_vectorized(lam, mean, c2, g1, g2)

        with np.errstate(invalid="ignore", divide="ignore",
                         over="ignore", under="ignore"):
            p = _gh_density(v_los, alpha, beta, delta, lam, mu)

        bad = np.broadcast_to((~valid) | ~np.isfinite(p) | (p < 0), out_shape)
        self._count_fallback(bad)
        if np.any(bad):
            p = np.where(bad, self._gaussian(v_los, mean, std), p)
        return np.broadcast_to(p, out_shape)


class NormInvGaussPDF(GeneralizedHyperbolicPDF):
    """Normal-inverse-Gaussian LOS pairwise-velocity PDF (GH with lambda=-1/2).

    Analytic, vectorised four-moment matching with Gaussian fallback; the
    recommended fast default among the generalised-hyperbolic family.
    """

    def __init__(self, moments: PairwiseVelocityMoments):
        super().__init__(moments, lam=-0.5)


# Former name, kept as a silent alias so existing scripts keep working.
NIGPDF = NormInvGaussPDF


def scale_dependent_lambda(rp_grid, rpar_grid, lam_grid, fill=-0.5):
    """Build a callable ``lam(r_perp, r_par)`` interpolating a calibrated
    lambda(separation) table, for :class:`TabulatedGHPDF`. Outside the grid it
    returns ``fill`` (default -0.5 = normal-inverse-Gaussian), so the model
    degrades gracefully to the normal-inverse-Gaussian on scales where no
    calibration exists.
    """
    from scipy.interpolate import RegularGridInterpolator
    rgi = RegularGridInterpolator(
        (np.asarray(rp_grid, dtype=np.float64), np.asarray(rpar_grid, dtype=np.float64)),
        np.asarray(lam_grid, dtype=np.float64),
        bounds_error=False, fill_value=float(fill))

    def lam(r_perp, r_par):
        rp, rpar = np.broadcast_arrays(np.atleast_1d(np.asarray(r_perp, dtype=np.float64)),
                                       np.atleast_1d(np.asarray(r_par, dtype=np.float64)))
        out = rgi(np.stack([rp.ravel(), rpar.ravel()], axis=-1)).reshape(rp.shape)
        return np.where(np.isfinite(out), out, fill)

    return lam


def _gh_shape_solve_scalar(lam, g1, g2):
    """Robust scalar solve of the GH invariant shape (zeta, rho) from (g1, g2)
    at fixed lam (per-point fsolve, for the coarse tabulation grid). Returns
    (nan, nan) on failure / infeasibility."""
    def eqs(u):
        z, r = np.exp(u[0]), np.tanh(u[1])
        s, k, _ = _gh_shape_skew_kurt(lam, z, r)
        return [s - g1, k - g2]
    seed = [np.log(2.0), np.arctanh(np.clip(np.sign(g1) * 0.3, -0.9, 0.9))]
    try:
        sol, _, ier, _ = fsolve(eqs, seed, full_output=True)
    except Exception:
        return np.nan, np.nan
    z, r = np.exp(sol[0]), np.tanh(sol[1])
    s, k, _ = _gh_shape_skew_kurt(lam, z, r)
    if ier != 1 or max(abs(s - g1), abs(k - g2)) > 1e-4 or not np.isfinite(z) or abs(r) >= 0.999:
        return np.nan, np.nan
    return z, r


class TabulatedGHPDF(_FourMomentPDF):
    """Generalised-hyperbolic LOS velocity PDF with **scale-dependent** shape,
    its parameters tabulated over pair separation (Kuruvilla & Porciani 2018).

    The expensive GH shape solve is done once on a coarse ``(r_perp, r_par)``
    grid (the GH invariant shape ``(zeta, rho)`` is smooth in separation) and
    interpolated thereafter; the first two moments (location, scale) are taken
    from the *exact* local projected moments, so only the higher-order shape is
    interpolated. The class index ``lam`` may vary with separation -- pass a
    callable ``lam(r_perp, r_par)`` (e.g. the calibrated ``lam(r)`` of
    :func:`calibrate_gh_lambda`) to realise the scale-dependent GHD.

    Outside the tabulation grid, or where the shape solve fails, it falls back
    to the analytic normal-inverse-Gaussian (and then Gaussian), so it is
    always well defined.

    Parameters
    ----------
    moments : PairwiseVelocityMoments
    lam : float or callable
        Class index, scalar or ``lam(r_perp, r_par) -> ndarray``.
    rp_max, rpar_max : float
        Extent of the tabulation grid in r_perp, r_par (Mpc/h).
    n_rp, n_rpar : int
        Grid resolution.
    """

    def __init__(self, moments: PairwiseVelocityMoments, *, lam=-0.5,
                 rp_max=60.0, rpar_max=150.0, n_rp=48, n_rpar=80):
        super().__init__(moments)
        self.lam = lam
        self._norminvgauss = NormInvGaussPDF(moments)

        from scipy.interpolate import RegularGridInterpolator
        rp_g = np.concatenate([[1e-3], np.geomspace(0.05, rp_max, n_rp - 1)])
        rpar_g = np.concatenate([[1e-3], np.geomspace(0.05, rpar_max, n_rpar - 1)])
        RP, RPAR = np.meshgrid(rp_g, rpar_g, indexing="ij")
        mean, c2, g1, g2 = self._los_moments(RP, RPAR)
        lam_g = (np.asarray(lam(RP, RPAR), float) if callable(lam)
                 else np.full(RP.shape, float(lam)))
        zeta = np.full(RP.shape, np.nan)
        rho = np.full(RP.shape, np.nan)
        gg1, gg2, ll = g1.ravel(), g2.ravel(), lam_g.ravel()
        c2r = c2.ravel()
        zf, rf = zeta.ravel(), rho.ravel()
        for i in range(gg1.size):
            if c2r[i] > 0 and gg2[i] > (5.0 / 3.0) * gg1[i] ** 2 + 1e-6:
                zf[i], rf[i] = _gh_shape_solve_scalar(ll[i], gg1[i], gg2[i])
        zeta = zf.reshape(RP.shape); rho = rf.reshape(RP.shape)
        valid = np.isfinite(zeta) & np.isfinite(rho)
        # interpolate the (smooth) shape; NaN -> 0 so fill marks invalid
        kw = dict(bounds_error=False, fill_value=np.nan)
        self._zeta_i = RegularGridInterpolator((rp_g, rpar_g), np.where(valid, zeta, np.nan), **kw)
        self._rho_i = RegularGridInterpolator((rp_g, rpar_g), np.where(valid, rho, np.nan), **kw)
        self._lam_i = RegularGridInterpolator((rp_g, rpar_g), lam_g, **kw)
        self._coverage = valid.mean()

    def __call__(self, v_los, r_perp, r_par):
        v_los = np.asarray(v_los, dtype=np.float64)
        rp = np.atleast_1d(np.asarray(r_perp, dtype=np.float64))
        rpar = np.atleast_1d(np.asarray(r_par, dtype=np.float64))
        mean, c2, g1, g2 = self._los_moments(rp, rpar)
        std = np.sqrt(c2)
        out_shape = np.broadcast_shapes(v_los.shape, mean.shape)

        pts = np.stack([np.broadcast_arrays(rp, rpar)[0].ravel(),
                        np.broadcast_arrays(rp, rpar)[1].ravel()], axis=-1)
        zeta = self._zeta_i(pts).reshape(mean.shape)
        rho = self._rho_i(pts).reshape(mean.shape)
        lam = self._lam_i(pts).reshape(mean.shape)
        good = np.isfinite(zeta) & np.isfinite(rho) & (c2 > 0)

        with np.errstate(all="ignore"):
            _, _, var0 = _gh_shape_skew_kurt(lam, zeta, rho)
            b = np.sqrt(c2 / var0)
            alpha = 1.0 / b
            beta = rho / b
            delta = zeta / np.sqrt(1.0 - rho ** 2) * b
            gam = np.sqrt(1.0 - rho ** 2) / b
            R1 = special.kv(lam + 1, zeta) / special.kv(lam, zeta)
            mu = mean - beta * (delta / gam) * R1
            p = _gh_density(v_los, alpha, beta, delta, lam, mu)
        good = good & np.isfinite(p) & (p >= 0)

        # fallback to the analytic normal-inverse-Gaussian where the GH table
        # is invalid/out of range
        bad = np.broadcast_to(~good, out_shape)
        self._count_fallback(bad)
        if np.any(bad):
            p_fb = self._norminvgauss(v_los, rp, rpar)
            p = np.where(bad, p_fb, p)
        return np.broadcast_to(p, out_shape)
