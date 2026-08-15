"""Driver / orchestration for the streaming model.

Implements the streaming model integral (Scoccimarro 2004; Reid & White 2011):

    1 + xi^s(s_perp, s_par) = aH * int [1 + xi(r)] P_v(v_los, s_perp, |y|) dy

where y is the real-space parallel separation, r = sqrt(s_perp^2 + y^2),
and v_los = aH * (s_par - y) * sign(y).

The integral over y (rather than v_los) follows the approach of
gsm/streaming_integral/real2redshift.py.
"""

import warnings

import numpy as np
from scipy.integrate import simpson
from scipy.special import legendre

from .physics.base import RealSpaceCorrelation, VelocityPDF

# Relative truncation estimate above which the LOS integral warns that the
# integrand has not decayed at the domain edge (see xi_s_smu).
_TRUNCATION_WARN_REL = 1e-3

# Below this the Fingers-of-God dip in xi_2 (s ~ 3-5 Mpc/h) is under-resolved.
_N_Y_FLOOR = 300


class StreamingModel:
    """Streaming model of redshift-space distortions.

    Parameters
    ----------
    xi_real : RealSpaceCorrelation
        Real-space correlation function xi(r). Must stay bounded as r -> 0
        (guaranteed for TabulatedXi via its edge fill below r_min); an
        unbounded xi ~ r^-gamma with gamma >= 1 makes the mu = +-1 line of
        the integral ill-defined.
    velocity_pdf : VelocityPDF
        LOS pairwise velocity PDF, already constructed from moments.
    aH : float
        a * H(z) in km/s/(Mpc/h).
    y_max : float, optional
        Hard cap on |y| (Mpc/h) for the LOS integration domain. Default
        None (no cap; recommended -- the domain follows s_par, see
        ``y_pad``). If set and it truncates where the integrand has not
        decayed, ``xi_s_smu`` emits a RuntimeWarning.
    n_y : int
        Quadrature points per half of the LOS integration domain
        (2 * n_y points total per (s, mu) evaluation).
    n_mu : int
        Number of mu points for multipole projection.
    y_pad : float
        Margin (Mpc/h) of the per-point integration domain
        ``[min(0, s_par) - y_pad, max(0, s_par) + y_pad]`` beyond the two
        integrand features (the (1+xi) peak at y ~ 0 and the velocity-PDF
        peak at y ~ s_par). Must exceed the PDF's LOS reach: several
        sigma_v / aH, with ~8-10 sigma advisable for the heavy-tailed
        skew-t / NIG. The truncation warning fires when it is too small.
    """

    def __init__(
        self,
        xi_real: RealSpaceCorrelation,
        velocity_pdf: VelocityPDF,
        aH: float,
        y_max: float = None,
        n_y: int = 600,
        n_mu: int = 100,
        y_pad: float = 60.0,
    ):
        if y_max is not None and y_max <= 0:
            raise ValueError(f"y_max must be positive or None, got {y_max}.")
        if y_pad <= 0:
            raise ValueError(f"y_pad must be positive, got {y_pad}.")
        if n_y < _N_Y_FLOOR:
            warnings.warn(
                f"StreamingModel: n_y={n_y} < {_N_Y_FLOOR}; the Fingers-of-God "
                f"dip in xi_2 (s ~ 3-5 Mpc/h) is under-resolved at this "
                f"resolution. Use n_y >= {_N_Y_FLOOR} for science results.",
                RuntimeWarning, stacklevel=2)
        self.xi = xi_real
        self.pdf = velocity_pdf
        self.aH = aH
        self.y_max = y_max
        self.n_y = n_y
        self.n_mu = n_mu
        self.y_pad = y_pad

    # ── core integral ─────────────────────────────────────────────────

    def xi_s_smu(self, s, mu):
        """Compute xi^s on a (s, mu) grid.

        Parameters
        ----------
        s : array_like
            Redshift-space pair separations, Mpc/h.
        mu : array_like
            Cosine of the angle to the line of sight, in [-1, 1] (values
            beyond by more than a rounding tolerance raise ValueError).

        Returns
        -------
        ndarray, shape (n_s, n_mu)
            Redshift-space correlation function.
        """
        s = np.atleast_1d(np.asarray(s, dtype=np.float64))
        mu = np.atleast_1d(np.asarray(mu, dtype=np.float64))
        if np.any(np.abs(mu) > 1.0 + 1e-8):
            raise ValueError(
                f"mu must lie in [-1, 1]; got values in "
                f"[{mu.min():.6g}, {mu.max():.6g}].")
        mu = np.clip(mu, -1.0, 1.0)

        S = s.reshape(-1, 1)
        MU = mu.reshape(1, -1)
        s_par = S * MU
        s_perp = S * np.sqrt(1.0 - MU ** 2)

        # Per-point integration domain following s_par: it always covers the
        # (1+xi) peak at y ~ 0 and the velocity-PDF peak at y ~ s_par with a
        # y_pad margin, so no s_par silently runs off the end of a fixed grid.
        lo = np.minimum(0.0, s_par) - self.y_pad
        hi = np.maximum(0.0, s_par) + self.y_pad
        if self.y_max is not None:
            if np.any(np.abs(s_par) > self.y_max):
                n_bad = int(np.count_nonzero(np.abs(s_par) > self.y_max))
                warnings.warn(
                    f"StreamingModel: y_max={self.y_max:.4g} excludes the "
                    f"velocity-PDF peak (at y ~ s_par) for {n_bad} (s, mu) "
                    f"points with |s_par| up to {np.abs(s_par).max():.4g} "
                    f"Mpc/h; xi^s there is invalid. Raise y_max or leave it "
                    f"None.", RuntimeWarning, stacklevel=2)
            lo = np.maximum(lo, -self.y_max)
            hi = np.minimum(hi, self.y_max)

        u = np.linspace(0.0, 1.0, 2 * self.n_y)
        Y = lo[:, :, np.newaxis] + (hi - lo)[:, :, np.newaxis] * u
        PERP = s_perp[:, :, np.newaxis]
        PARA = s_par[:, :, np.newaxis]

        r = np.sqrt(PERP ** 2 + Y ** 2)
        # At y = 0 the projected PDF is symmetric in v (all odd LOS moments
        # vanish at mu_r = 0), so either sign gives the same density and
        # sign(0) := +1 is exact -- no epsilon hole around the origin needed.
        sign_y = np.where(Y >= 0.0, 1.0, -1.0)
        v_los = self.aH * (PARA - Y) * sign_y

        xi_r = self.xi(r)
        pdf_val = self.pdf(v_los, PERP, np.abs(Y))
        integrand = self.aH * (1.0 + xi_r) * pdf_val
        if not np.all(np.isfinite(integrand)):
            bad = ~np.isfinite(integrand)
            i_s, i_mu, _ = np.unravel_index(np.argmax(bad), bad.shape)
            raise ValueError(
                f"StreamingModel: non-finite integrand at "
                f"{np.count_nonzero(bad)} of {bad.size} quadrature points "
                f"(first at s={s[i_s]:.6g}, mu={mu[i_mu]:.6g}). Check the "
                f"xi(r) and velocity-moment inputs and their extrapolation.")

        one_plus_xi_s = simpson(integrand, x=Y, axis=-1)

        # Truncation diagnostic: the integrand should have decayed at both
        # domain edges; if not, the missing tail is estimated (conservatively,
        # as edge value x y_pad) and compared against the integral itself.
        edge = np.maximum(integrand[..., 0], integrand[..., -1])
        tail_est = edge * self.y_pad
        rel = tail_est / np.maximum(np.abs(one_plus_xi_s), 1e-2)
        if np.any(rel > _TRUNCATION_WARN_REL):
            n_bad = int(np.count_nonzero(rel > _TRUNCATION_WARN_REL))
            i_s, i_mu = np.unravel_index(np.argmax(rel), rel.shape)
            hint = ("increase y_pad"
                    if self.y_max is None
                    else "increase y_pad and raise (or drop) y_max")
            warnings.warn(
                f"StreamingModel: LOS integrand has not decayed at the "
                f"integration-domain edge for {n_bad} of {rel.size} (s, mu) "
                f"points (worst estimated truncation ~{rel.max():.2g} "
                f"relative, at s={s[i_s]:.4g}, mu={mu[i_mu]:.4g}); {hint}.",
                RuntimeWarning, stacklevel=2)

        return one_plus_xi_s - 1.0

    # ── convenience wrappers ──────────────────────────────────────────

    def xi_s_2d(self, s_perp, s_par):
        """Evaluate xi^s at given (s_perp, s_par) points.

        Parameters
        ----------
        s_perp : array_like
            Transverse separation(s), Mpc/h.
        s_par : array_like
            Line-of-sight separation(s), Mpc/h.

        Returns
        -------
        ndarray
            xi^s values, same shape as input.
        """
        s_perp = np.atleast_1d(np.asarray(s_perp, dtype=np.float64))
        s_par = np.atleast_1d(np.asarray(s_par, dtype=np.float64))

        s = np.sqrt(s_perp ** 2 + s_par ** 2)
        mu = np.where(s > 0, s_par / s, 0.0)

        # Evaluate one by one (each point may have unique s,mu)
        shape = s.shape
        s_flat = s.ravel()
        mu_flat = mu.ravel()

        result = np.empty(s_flat.size)
        for i in range(s_flat.size):
            xi = self.xi_s_smu(np.array([s_flat[i]]), np.array([mu_flat[i]]))
            result[i] = xi[0, 0]
        return result.reshape(shape)

    def multipoles(self, s_array, ell_max=4):
        """Compute multipoles xi_0(s), xi_2(s), xi_4(s).

        Uses Gauss-Legendre quadrature over mu in [0, 1] (even-ell symmetry).

        Parameters
        ----------
        s_array : array_like
            Separation values, Mpc/h.
        ell_max : int
            Maximum multipole order (must be even).

        Returns
        -------
        dict
            {0: xi_0(s), 2: xi_2(s), 4: xi_4(s), ...}
        """
        s_array = np.atleast_1d(np.asarray(s_array, dtype=np.float64))

        # Gauss-Legendre nodes on [0, 1]
        nodes, weights = np.polynomial.legendre.leggauss(self.n_mu)
        mu = 0.5 * (nodes + 1.0)
        w = 0.5 * weights

        # Vectorised: compute xi^s for all (s, mu) at once
        xi_s = self.xi_s_smu(s_array, mu)  # shape (n_s, n_mu)

        ell_list = list(range(0, ell_max + 1, 2))
        result = {}
        for ell in ell_list:
            L = legendre(ell)(mu)
            result[ell] = (2 * ell + 1) * np.sum(w * xi_s * L, axis=1)
        return result

    def multipoles_binned(self, s_edges, ell_max=4, n_sub=7):
        """Bin-averaged multipoles, matching a binned pair-count estimator.

        A periodic-box estimator (e.g. pycorr) reports, per ``s`` bin, the
        pair-weighted average of ``xi`` over the bin -- for random pairs
        ``RR ~ s^2 ds``, the ``s^2``-weighted mean of ``xi_ell(s)`` -- not the
        value at the bin centre. Point-evaluating the model at the geometric
        centre over-predicts steep multipoles by O(1%) for the ~25%-wide log
        bins typical of small-``s`` measurements, and is first-order wrong
        wherever ``xi_ell`` is curved (Fingers-of-God, zero crossings), so
        model-vs-measurement comparisons should use this method with the
        estimator's bin edges.

        Parameters
        ----------
        s_edges : array_like, shape (n_bins + 1,)
            The measurement's separation bin edges, Mpc/h.
        ell_max : int
            Maximum multipole order (must be even).
        n_sub : int
            Gauss-Legendre nodes per bin for the in-bin average.

        Returns
        -------
        dict
            ``{ell: ndarray of length n_bins}`` of ``s^2``-weighted bin
            averages of the multipoles.
        """
        s_edges = np.asarray(s_edges, dtype=np.float64)
        x, w = np.polynomial.legendre.leggauss(n_sub)
        lo, hi = s_edges[:-1], s_edges[1:]
        S = 0.5 * (hi + lo)[:, None] + 0.5 * (hi - lo)[:, None] * x[None, :]
        W = 0.5 * (hi - lo)[:, None] * w[None, :] * S ** 2
        mp = self.multipoles(S.ravel(), ell_max=ell_max)
        return {ell: (W * v.reshape(S.shape)).sum(axis=1) / W.sum(axis=1)
                for ell, v in mp.items()}

    def wedges(self, s_array, mu_edges, n_mu_per_wedge=50):
        """Compute wedge-averaged xi(s, Delta_mu).

        Parameters
        ----------
        s_array : array_like
            Separation values, Mpc/h.
        mu_edges : list of tuples
            List of (mu_min, mu_max) for each wedge.
        n_mu_per_wedge : int
            Number of GL nodes per wedge.

        Returns
        -------
        list of ndarray
            Wedge-averaged xi(s) for each wedge.
        """
        s_array = np.atleast_1d(np.asarray(s_array, dtype=np.float64))
        result = []
        for mu_min, mu_max in mu_edges:
            nodes, weights = np.polynomial.legendre.leggauss(n_mu_per_wedge)
            mu = 0.5 * (mu_max + mu_min) + 0.5 * (mu_max - mu_min) * nodes
            w = 0.5 * (mu_max - mu_min) * weights

            xi_s = self.xi_s_smu(s_array, mu)  # (n_s, n_mu)
            xi_wedge = np.sum(w * xi_s, axis=1) / (mu_max - mu_min)
            result.append(xi_wedge)
        return result
