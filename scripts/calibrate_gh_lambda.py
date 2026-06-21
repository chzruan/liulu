"""Calibrate the scale-dependent GH class index lambda(r_perp, r_par) from the
measured LOS pairwise-velocity PDF, then validate the resulting scale-dependent
GHD streaming model (TabulatedGHPDF) against NIG / skew-t / measurement.

For each (r_perp, r_par) cell of the empirical histogram we fit lambda by
minimising KL(empirical || GH(lambda; 4 moments)); lambda is adopted only where
it beats the fixed-lambda NIG (else -0.5). The table is saved and turned into a
callable for TabulatedGHPDF.  (LCDM, z=0.25, log10M>=13, 100-box moments.)
"""
import sys
from pathlib import Path
import numpy as np
import warnings
warnings.simplefilter("ignore")
from scipy.optimize import minimize_scalar
from scipy.special import kv
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from liulu import StreamingModel
from liulu.physics.velocity_pdf import (
    _gh_shape_solve_scalar, _gh_shape_skew_kurt, _gh_density,
    scale_dependent_lambda, TabulatedGHPDF, NIGPDF, SkewTPDF, GaussianPDF)
from empirical_pdf_test import build_skewt_and_xi, DATA

MIN_PAIRS = 3000


def cell_moments(p, v, dv):
    p = p / (p.sum() * dv)
    m = np.sum(v * p) * dv
    var = np.sum((v - m) ** 2 * p) * dv
    sd = np.sqrt(var)
    g1 = np.sum((v - m) ** 3 * p) * dv / sd ** 3
    g2 = np.sum((v - m) ** 4 * p) * dv / sd ** 4 - 3.0
    return m, var, g1, g2


def kl(p, q, dv):
    q = np.where(q > 0, q, 1e-300); q = q / (q.sum() * dv)
    msk = p > 0
    return np.sum(p[msk] * np.log(p[msk] / q[msk])) * dv


def gh_on_grid(lam, mean, var, g1, g2, v):
    z, r = _gh_shape_solve_scalar(lam, g1, g2)
    if not np.isfinite(z):
        return None
    _, _, var0 = _gh_shape_skew_kurt(lam, z, r)
    b = np.sqrt(var / var0); a = 1 / b; be = r / b
    d = z / np.sqrt(1 - r ** 2) * b; gam = np.sqrt(1 - r ** 2) / b
    mu = mean - be * (d / gam) * kv(lam + 1, z) / kv(lam, z)
    return _gh_density(v, a, be, d, lam, mu)


def fit_lambda_cell(p, v, dv):
    m, var, g1, g2 = cell_moments(p, v, dv)
    if not (g2 > 5.0 / 3.0 * g1 ** 2 + 0.05) or var <= 0:
        return -0.5
    p_n = p / (p.sum() * dv)

    def obj(lam):
        q = gh_on_grid(lam, m, var, g1, g2, v)
        return 1e9 if q is None else kl(p_n, q, dv)

    res = minimize_scalar(obj, bounds=(-3.0, 4.0), method="bounded")
    return res.x if obj(res.x) < obj(-0.5) - 1e-6 else -0.5


def main():
    z = np.load(DATA / "empirical_pdf_hist.npz")
    H, rp_c, rpar_c, v_c = z["H"], z["rp_c"], z["rpar_c"], z["v_c"]
    dv = v_c[1] - v_c[0]
    lam_grid = np.full((len(rp_c), len(rpar_c)), -0.5)
    n_fit = 0
    for i in range(len(rp_c)):
        for j in range(len(rpar_c)):
            p = H[i, j]
            if p.sum() >= MIN_PAIRS:
                lam_grid[i, j] = fit_lambda_cell(p.astype(float), v_c, dv)
                if abs(lam_grid[i, j] + 0.5) > 1e-3:
                    n_fit += 1
    np.savez(DATA / "gh_lambda_table.npz", rp_c=rp_c, rpar_c=rpar_c, lam=lam_grid)
    fitted = lam_grid[np.abs(lam_grid + 0.5) > 1e-3]
    print(f"calibrated lambda: {n_fit} cells fitted (beat NIG); "
          f"lambda range [{fitted.min():.2f}, {fitted.max():.2f}], median {np.median(fitted):.2f}"
          if n_fit else "no cells beat NIG")
    # show lambda vs r_par at a near-radial and a transverse r_perp slice
    for ip, tag in [(np.argmin(np.abs(rp_c - 0.6)), "r_perp~0.6"),
                    (np.argmin(np.abs(rp_c - 3.0)), "r_perp~3.0")]:
        sl = lam_grid[ip][(rpar_c <= 12)]
        print(f"  {tag}: lambda(r_par<12) = {np.round(sl[::3], 2)}")

    # ── validate scale-dependent GHD in the streaming model ──
    th = get_cosmology("LCDM", 0); Om0, h = float(th["Omega_m"]), float(th["h"])
    aH = (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(0.25).value / h
    xi_real, mm = build_skewt_and_xi(aH, 120.0)
    lam_call = scale_dependent_lambda(rp_c, rpar_c, lam_grid, fill=-0.5)

    S = np.loadtxt(DATA / "xi_S024.dat")
    s_c, x2m, e2m = S[:, 0], S[:, 2], S[:, 5]
    mk = lambda pdf: StreamingModel(xi_real, pdf, aH=aH, y_max=120.0).multipoles(s_c, ell_max=4)
    g = mk(GaussianPDF(mm)); t = mk(SkewTPDF(mm)); n = mk(NIGPDF(mm))
    tg = mk(TabulatedGHPDF(mm, lam=lam_call, rp_max=60.0, rpar_max=150.0))

    def metrics(p, msk):
        fr = np.sqrt(np.mean((p[msk] - x2m[msk]) ** 2)) / np.sqrt(np.mean(x2m[msk] ** 2))
        c2 = np.sum(((p[msk] - x2m[msk]) / e2m[msk]) ** 2) / msk.sum()
        return fr, c2
    full = s_c > 0; dip = (s_c >= 3) & (s_c <= 5.5)
    print("\n=== xi2 fit vs measured (LCDM 13.0, 100 boxes) ===")
    print(f"{'model':>16} | {'fracRMS full':>12} {'chi2/ndof full':>14} {'fracRMS dip':>12}")
    for name, p in [("Gaussian", g[2]), ("skew-t", t[2]), ("NIG", n[2]), ("scale-dep GHD", tg[2])]:
        frf, c2f = metrics(p, full); frd, _ = metrics(p, dip)
        print(f"{name:>16} | {frf:12.1%} {c2f:14.0f} {frd:12.1%}")


if __name__ == "__main__":
    main()
