"""Constant-lambda GH: predictive recalibration (estimator-consistent) and a
cross-simulation transfer test targeting the FoG -> quasi-linear transition.

Two calibrations of a single, constant GH class index lambda, neither fitted
to the data it is finally judged on:

  (a) SHAPE-calibrated: minimise the npairs-weighted total
      KL(empirical || GH(lambda; cell's own four moments)) over the DEGRACE
      pair histogram -- once over all well-populated cells, once over a
      transition-focused subset 2 <= r3d <= 15 Mpc/h (the separations that
      feed xi_2 at s ~ 6-8). No xi_2 information enters.
  (b) OBSERVABLE-calibrated on DEGRACE only: minimise the DEGRACE xi_2
      chi^2/ndof (bin-averaged model, 100-box errors) over lambda.

Both candidates (and NIG, skew-t) are then TRANSFERRED unchanged to
AbacusSummit c000 M13.0 -- a different code, cosmology, redshift and a much
stronger FoG -- and scored at the transition (per-bin xi_2 at s=4.9-10) and
globally (chi^2 cut sweep, range medians). Passing the transfer means a single
constant lambda is predictive, not tuned.

GH evaluation uses TabulatedGHPDF (coarse-grid shape solve + exact local
first two moments; NIG fallback off-grid), the deployment path. Its lam=-1/2
limit is checked against the analytic NIGPDF first.

Everything is compared estimator-consistently: multipoles_binned over the
measurement's s bins; pair-weighted xi(r) abscissae.
"""
import sys
import time
from pathlib import Path

import numpy as np
import warnings
warnings.simplefilter("ignore")
from scipy.optimize import minimize_scalar
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from liulu import StreamingModel
from liulu.physics.velocity_pdf import TabulatedGHPDF, NIGPDF, SkewTPDF
from calibrate_gh_lambda import cell_moments, kl, gh_on_grid
from empirical_pdf_test import build_skewt_and_xi, DATA, S_EDGES
import streaming_vs_abacus as SVA

MIN_PAIRS = 3000
Y_MAX = 120.0
LAM_GRID = np.array([-0.5, -0.2, 0.1, 0.4, 0.7, 1.0, 1.4, 2.0])
ABACUS_DIR = "data/measurements/abacus_c000_z0p2_fine_M13p0"


# ── (a) shape calibration: total KL over histogram cells ────────────────

def total_kl(lam, cells, v_c, dv):
    """npairs-weighted mean KL(emp || GH(lam)); NIG fallback where the lam
    shape solve fails (mirrors TabulatedGHPDF deployment)."""
    tot = w = 0.0
    for (p_n, npair, m, var, g1, g2) in cells:
        q = gh_on_grid(lam, m, var, g1, g2, v_c)
        if q is None:
            q = gh_on_grid(-0.5, m, var, g1, g2, v_c)
            if q is None:
                continue
        tot += npair * kl(p_n, q, dv)
        w += npair
    return tot / w if w > 0 else np.inf


def prep_cells(H, rp_c, rpar_c, v_c, dv, r3d_range=None):
    cells = []
    for i in range(len(rp_c)):
        for j in range(len(rpar_c)):
            n = H[i, j].sum()
            if n < MIN_PAIRS:
                continue
            r3d = np.hypot(rp_c[i], rpar_c[j])
            if r3d_range and not (r3d_range[0] <= r3d <= r3d_range[1]):
                continue
            p = H[i, j].astype(float)
            m, var, g1, g2 = cell_moments(p, v_c, dv)
            if var <= 0 or not (g2 > 5.0 / 3.0 * g1 ** 2 + 0.05):
                continue
            cells.append((p / (p.sum() * dv), n, m, var, g1, g2))
    return cells


# ── (b)/(transfer) xi2 evaluation helpers ────────────────────────────────

def degrace_setup():
    th = get_cosmology("LCDM", 0)
    Om0, h = float(th["Omega_m"]), float(th["h"])
    aH = (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(0.25).value / h
    xi_real, mm = build_skewt_and_xi(aH, Y_MAX)
    S = np.loadtxt(DATA / "xi_S024.dat")
    return dict(aH=aH, xi_real=xi_real, mm=mm, s_edges=S_EDGES,
                s=S[:, 0], x0=S[:, 1], x2=S[:, 2], e0=S[:, 4], e2=S[:, 5],
                rp_max=50.0, rpar_max=125.0, tag="DEGRACE M13.0 (100 boxes)")


def abacus_setup():
    xiR, xiS, moms, ns, meta = SVA.load_boxes(ABACUS_DIR)
    nb = len(ns)
    xiS_avg = xiS.mean(0)
    xiS_err = xiS.std(0, ddof=1) / np.sqrt(nb)
    mom_avg = SVA.weighted_mean_moments(moms)
    xi_real, mm = SVA.build_inputs(meta["r"], meta["s_edges"][-1],
                                   xiR.mean(0), mom_avg, meta["r_xi"])
    return dict(aH=meta["aH"], xi_real=xi_real, mm=mm, s_edges=meta["s_edges"],
                s=meta["s"], x0=xiS_avg[0], x2=xiS_avg[1],
                e0=xiS_err[0], e2=xiS_err[1],
                rp_max=65.0, rpar_max=125.0, tag=f"Abacus c000 M13.0 ({nb} boxes)")


def gh_pdf(setup, lam):
    if abs(lam + 0.5) < 1e-9:
        return NIGPDF(setup["mm"])
    return TabulatedGHPDF(setup["mm"], lam=float(lam),
                          rp_max=setup["rp_max"], rpar_max=setup["rpar_max"])


def xi2_binned(setup, pdf):
    return StreamingModel(setup["xi_real"], pdf, aH=setup["aH"],
                          y_max=Y_MAX).multipoles_binned(setup["s_edges"],
                                                         ell_max=2)


def chi2n(pred, meas, err, msk):
    return np.sum(((pred[msk] - meas[msk]) / err[msk]) ** 2) / msk.sum()


def score(setup, mp, label):
    s, x2, e2 = setup["s"], setup["x2"], setup["e2"]
    p2 = mp[2]
    cuts = {f"s>{c:g}": s > c for c in (5, 8, 20)}
    chis = "  ".join(f"{k}={chi2n(p2, x2, e2, m):7.1f}" for k, m in cuts.items())
    with np.errstate(invalid="ignore", divide="ignore"):
        fr = (p2 - x2) / x2
    trans = " ".join(f"{s[i]:.1f}:{fr[i]*100:+6.1f}%"
                     for i in np.where((s > 4.5) & (s < 10.5))[0])
    regs = {"FoG(<6)": s < 6, "quasi(6-25)": (s >= 6) & (s <= 25),
            "large(>25)": s > 25}
    meds = "  ".join(f"{k}={np.nanmedian(np.abs(fr[m])):5.1%}"
                     for k, m in regs.items())
    print(f"  {label:22s} chi2[{chis}]")
    print(f"  {'':22s} {meds}")
    print(f"  {'':22s} transition bins: {trans}")


def main():
    t00 = time.time()
    # ── sanity: TabulatedGHPDF(lam=-1/2) vs analytic NIG ────────────────
    dg = degrace_setup()
    nig = xi2_binned(dg, NIGPDF(dg["mm"]))
    tab_nig = xi2_binned(dg, TabulatedGHPDF(dg["mm"], lam=-0.5,
                                            rp_max=dg["rp_max"],
                                            rpar_max=dg["rpar_max"]))
    dmax = np.nanmax(np.abs((tab_nig[2] - nig[2]) /
                            np.where(np.abs(dg["x2"]) > 0, dg["x2"], np.nan)))
    print(f"sanity TabulatedGH(lam=-1/2) vs NIGPDF: max |d xi2|/|xi2_meas| = {dmax:.2%}")

    # ── (a) shape-calibrated constant lambda ───────────────────────────
    z = np.load(DATA / "empirical_pdf_hist.npz")
    H, rp_c, rpar_c, v_c = z["H"], z["rp_c"], z["rpar_c"], z["v_c"]
    dv = v_c[1] - v_c[0]
    lam_shape = {}
    for name, rng in (("all cells", None), ("2<=r3d<=15", (2.0, 15.0))):
        cells = prep_cells(H, rp_c, rpar_c, v_c, dv, rng)
        res = minimize_scalar(lambda l: total_kl(l, cells, v_c, dv),
                              bounds=(-1.2, 3.0), method="bounded",
                              options={"xatol": 0.02})
        kl_nig = total_kl(-0.5, cells, v_c, dv)
        lam_shape[name] = res.x
        print(f"shape-cal lambda [{name}] ({len(cells)} cells): "
              f"lambda*={res.x:+.2f}  KL={res.fun*1e3:.3f}e-3 "
              f"(NIG: {kl_nig*1e3:.3f}e-3)", flush=True)

    # ── (b) xi2-calibrated on DEGRACE (grid + parabolic refine) ────────
    print("\nDEGRACE xi2 chi2/ndof(full) scan over lambda:", flush=True)
    chi_curve = []
    for lam in LAM_GRID:
        t0 = time.time()
        mp = xi2_binned(dg, gh_pdf(dg, lam))
        c = chi2n(mp[2], dg["x2"], dg["e2"], dg["s"] > 0)
        chi_curve.append(c)
        print(f"  lambda={lam:+.2f}: chi2/ndof={c:8.1f}   ({time.time()-t0:.0f}s)",
              flush=True)
    chi_curve = np.array(chi_curve)
    ib = int(np.argmin(chi_curve))
    if 0 < ib < len(LAM_GRID) - 1:      # parabolic refine
        x0, x1, x2_ = LAM_GRID[ib - 1:ib + 2]
        y0, y1, y2 = chi_curve[ib - 1:ib + 2]
        denom = (x0 - x1) * (x0 - x2_) * (x1 - x2_)
        A = (x2_ * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
        B = (x2_**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
        lam_xi2 = float(np.clip(-B / (2 * A), x0, x2_)) if A > 0 else float(LAM_GRID[ib])
    else:
        lam_xi2 = float(LAM_GRID[ib])
    print(f"xi2-cal lambda (DEGRACE): lambda*={lam_xi2:+.2f}")

    # ── candidates, in-sample + transfer ────────────────────────────────
    cands = [("NIG (lam=-1/2)", -0.5),
             (f"GH shape-all  ({lam_shape['all cells']:+.2f})", lam_shape["all cells"]),
             (f"GH shape-trans({lam_shape['2<=r3d<=15']:+.2f})", lam_shape["2<=r3d<=15"]),
             (f"GH xi2-DG     ({lam_xi2:+.2f})", lam_xi2)]

    for setup in (dg, abacus_setup()):
        print(f"\n===== {setup['tag']} =====")
        st = xi2_binned(setup, SkewTPDF(setup["mm"]))
        score(setup, st, "skew-t")
        for label, lam in cands:
            mp = xi2_binned(setup, gh_pdf(setup, lam))
            score(setup, mp, label)
    print(f"\ntotal {time.time()-t00:.0f}s")


if __name__ == "__main__":
    main()
