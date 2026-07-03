"""Definitive test: replace the skew-t LOS velocity PDF with the EMPIRICALLY
measured pairwise-velocity PDF and run it through liulu's streaming integral.

Since the streaming model is formally exact given the true pair-conditional
PDF P(v_los | r_perp, r_par), the gap the empirical PDF closes (relative to
skew-t) is the part attributable to the skew-t parametric shape; whatever it
still misses is the genuine >4-moment / framework floor.

Method (LOS = z, periodic box):
  - for each box, find real-space pairs within a cylinder (r_perp<=RP_MAX,
    r_par<=RPAR_MAX) via a periodic cKDTree;
  - r_perp = sqrt(dx^2+dy^2), r_par = |dz|, and the LOS pairwise velocity
    dvz = (v_iz - v_jz) * sign(dz)  [matches liulu's r_par>=0 convention];
  - accumulate a 3D histogram H[r_perp, r_par, v]; normalise per (r_perp,r_par)
    cell to a PDF in v;
  - wrap it as a VelocityPDF and run StreamingModel; compare xi0/xi2 to the
    directly-measured multipoles and to the skew-t model.
No Julia (PairVel) is used here, so no segfault risk.

Two estimator pitfalls are fixed relative to the first version of this test
(both had biased it low -- the old "-12% empirical monopole at s~1" and the
"17% irreducible dip floor" were artefacts of the test, not of the framework):
  - the (r_perp, r_par) PDF grid is EDGE-PADDED to 0, so the integrand no
    longer sees P=0 holes below the first bin centres (r_perp<0.2 at mu~1,
    r_par<0.25 around y~0);
  - model multipoles are s^2-weighted BIN AVERAGES over the measurement's s
    bins (StreamingModel.multipoles_binned), matching what pycorr reports,
    and xi(r) is tabulated at pair-weighted separations.
With these fixed, the empirical PDF reproduces the measurement to ~1% in xi0
at every scale (the residual is histogram-statistics/cell-smoothing), so
whatever gap a parametric PDF leaves IS its four-moment-closure error.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from halocat import config as C
from halocat.io import read_halo_hdf5
from halocat.cosmology import get_cosmology
from astropy.cosmology import FlatLambdaCDM

from liulu import StreamingModel
from liulu.physics.base import VelocityPDF
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import SkewTPDF, GaussianPDF
from liulu.numerics.extrapolation import extend_table
from liulu.numerics.binning import pair_weighted_centres
from liulu.numerics.interpolation import log_linear_interp

GRAVITY, REDSHIFT, IMODEL = "LCDM", 0.25, 0
BOXSIZE = C.BOX_SIZE
DATA = Path("data/measurements/halos_LCDM_imodel0")
RP_MAX, RPAR_MAX, VMAX = 10.0, 30.0, 3000.0
DRP, DRPAR, DV = 0.4, 0.5, 15.0
MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")
# measurement grids -- must match test_streaming_vs_halos.py
R_EDGES = np.geomspace(0.5, 60.0, 25)
S_EDGES = np.geomspace(1.0, 50.0, 19)


def load_halos(ib, logM_min):
    path = f"{C.get_output_dir(GRAVITY, REDSHIFT, IMODEL, ib)}/halo.hdf5"
    d = read_halo_hdf5(path)
    sel = np.log10(d[C.MASS_COLUMN]) >= logM_min
    pos = np.stack([d["x"][sel], d["y"][sel], d["z"][sel]], 1).astype(np.float64)
    vel = np.stack([d["vx"][sel], d["vy"][sel], d["vz"][sel]], 1).astype(np.float64)
    return pos, vel


def accumulate_hist(pos, vel, H, rp_edges, rpar_edges, v_edges):
    r3d = np.sqrt(RP_MAX**2 + RPAR_MAX**2)
    tree = cKDTree(pos, boxsize=BOXSIZE)
    pairs = tree.query_pairs(r3d, output_type="ndarray")  # (Np,2)
    i, j = pairs[:, 0], pairs[:, 1]
    d = pos[i] - pos[j]
    d -= BOXSIZE * np.round(d / BOXSIZE)           # min image
    r_perp = np.sqrt(d[:, 0]**2 + d[:, 1]**2)
    dz = d[:, 2]
    r_par = np.abs(dz)
    dvz = (vel[i, 2] - vel[j, 2]) * np.sign(dz)    # LOS pairwise velocity, r_par>=0
    m = (r_perp < RP_MAX) & (r_par < RPAR_MAX) & (np.abs(dvz) < VMAX)
    Hb, _ = np.histogramdd(
        np.column_stack([r_perp[m], r_par[m], dvz[m]]),
        bins=(rp_edges, rpar_edges, v_edges))
    H += Hb
    return int(m.sum())


class EmpiricalPDF(VelocityPDF):
    """LOS pairwise-velocity PDF from a measured 3D histogram, P(v|r_perp,r_par).

    The (r_perp, r_par) grid is edge-padded to 0 so queries below the first
    bin centres (r_perp < rp_c[0] at mu~1; r_par < rpar_c[0] around y~0)
    return the first cell's PDF instead of the interpolator's fill value 0 --
    a P=0 hole there deletes real integrand mass and biased xi0 low by up to
    ~10% at s~1 in the original version of this test.
    """

    def __init__(self, H, rp_c, rpar_c, v_c, dv):
        norm = H.sum(axis=2, keepdims=True) * dv
        P = np.where(norm > 0, H / np.where(norm > 0, norm, 1.0), 0.0)
        rp_g = np.concatenate([[0.0], rp_c])
        rpar_g = np.concatenate([[0.0], rpar_c])
        P = np.concatenate([P[:1], P], axis=0)
        P = np.concatenate([P[:, :1], P], axis=1)
        self._rgi = RegularGridInterpolator(
            (rp_g, rpar_g, v_c), P, method="linear",
            bounds_error=False, fill_value=0.0)

    def __call__(self, v_los, r_perp, r_par):
        v_los, r_perp, r_par = np.broadcast_arrays(
            np.asarray(v_los, float), np.asarray(r_perp, float), np.asarray(r_par, float))
        pts = np.column_stack([r_perp.ravel(), r_par.ravel(), v_los.ravel()])
        return self._rgi(pts).reshape(v_los.shape)


def build_skewt_and_xi(aH, y_max):
    R = np.loadtxt(DATA / "xi_R.dat"); r_c, xiR = R[:, 0], R[:, 1]
    M = np.loadtxt(DATA / "velmom.csv"); mom = {k: M[:, i + 1] for i, k in enumerate(MOM_KEYS)}
    v = np.isfinite(xiR) & (xiR > -1) & (mom["c20"] > 0) & (mom["c02"] > 0)
    rv = r_c[v]
    r_lo, r_hi = 1e-3, 1.02 * np.sqrt(RP_MAX**2 + y_max**2)

    # xi(r) abscissa: pair-weighted bin centre (the geo-centre under-estimates
    # the steep xi by ~2%), computed from the measured xi on the known grid.
    vx = np.isfinite(xiR)
    xi_i = log_linear_interp(r_c[vx], xiR[vx], fill_value=("edge", "edge"),
                             warn=False)
    r_pw = pair_weighted_centres(R_EDGES, xi_i)

    # xi power-law tail; variances rise; shape moments edge-normalised
    # (matches the validation driver's large-s quadrupole de-bias).
    xi_real = TabulatedXi(r_pw[v], xiR[v], tail="power")
    ext = lambda c, high="edge": extend_table(rv, c[v], r_lo, r_hi, low="edge", high=high)[1]
    rme = extend_table(rv, mom["c20"][v], r_lo, r_hi, high="rise")[0]
    c20s, c02s = ext(mom["c20"], "rise"), ext(mom["c02"], "rise")
    c20n, c02n = ext(mom["c20"], "edge"), ext(mom["c02"], "edge")
    import warnings; warnings.simplefilter("ignore")
    mm = TabulatedMoments(r_table=rme, v_r=ext(mom["m10"]),
                          sigma_r=np.sqrt(c20s), sigma_t=np.sqrt(c02s),
                          gamma_r=ext(mom["c30"]) / c20n**1.5,
                          kappa_r=ext(mom["c40"]) / c20n**2 - 3,
                          kappa_t=ext(mom["c04"]) / c02n**2 - 3,
                          c_12_table=ext(mom["c12"]), c_22_table=ext(mom["c22"]))
    return xi_real, mm


def main(n_boxes, logM_min):
    th = get_cosmology(GRAVITY, IMODEL); Om0, h = float(th["Omega_m"]), float(th["h"])
    aH = (1 / (1 + REDSHIFT)) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(REDSHIFT).value / h
    y_max = RPAR_MAX

    rp_edges = np.arange(0, RP_MAX + 1e-9, DRP)
    rpar_edges = np.arange(0, RPAR_MAX + 1e-9, DRPAR)
    v_edges = np.arange(-VMAX, VMAX + 1e-9, DV)
    rp_c = 0.5 * (rp_edges[:-1] + rp_edges[1:])
    rpar_c = 0.5 * (rpar_edges[:-1] + rpar_edges[1:])
    v_c = 0.5 * (v_edges[:-1] + v_edges[1:])

    cache = DATA / "empirical_pdf_hist.npz"
    if cache.is_file():
        z = np.load(cache); H = z["H"]
        print(f"loaded cached histogram ({int(H.sum()):,} pairs)")
    else:
        H = np.zeros((len(rp_c), len(rpar_c), len(v_c)))
        for ib in range(1, n_boxes + 1):
            pos, vel = load_halos(ib, logM_min)
            npairs = accumulate_hist(pos, vel, H, rp_edges, rpar_edges, v_edges)
            print(f"  box {ib}: N={len(pos):,}  pairs(in cyl)={npairs:,}", flush=True)
        np.savez(cache, H=H, rp_c=rp_c, rpar_c=rpar_c, v_c=v_c)
    print(f"total pairs in cylinder = {int(H.sum()):,}")

    emp = EmpiricalPDF(H, rp_c, rpar_c, v_c, DV)
    xi_real, mm = build_skewt_and_xi(aH, y_max)

    S = np.loadtxt(DATA / "xi_S024.dat")
    s_c, x0m, x2m, e0m, e2m = S[:, 0], S[:, 1], S[:, 2], S[:, 4], S[:, 5]
    keep = s_c <= 6.5   # stay interior to the r_perp<RP_MAX cylinder
    s_c, x0m, x2m, e0m, e2m = s_c[keep], x0m[keep], x2m[keep], e0m[keep], e2m[keep]
    edges_keep = S_EDGES[: keep.sum() + 1]

    # s^2-weighted bin averages over the measurement's bins (what pycorr
    # reports); centre evaluation is first-order wrong through the dip.
    def binned(pdf):
        return StreamingModel(xi_real, pdf, aH=aH, y_max=y_max,
                              n_y=600).multipoles_binned(edges_keep, ell_max=4)
    mp_emp = binned(emp)
    mp_st = binned(SkewTPDF(mm))
    mp_g = binned(GaussianPDF(mm))

    print(f"\naH={aH:.3f}  y_max={y_max}  (empirical PDF: r_perp<{RP_MAX}, r_par<{RPAR_MAX} Mpc/h)")
    print(f"\n{'s':>6} | {'xi0_meas':>9} {'emp':>9} {'skewt':>9} | {'xi2_meas':>9} {'emp':>9} {'skewt':>9} {'gauss':>9}")
    for i in range(len(s_c)):
        print(f"{s_c[i]:6.2f} | {x0m[i]:9.4f} {mp_emp[0][i]:9.4f} {mp_st[0][i]:9.4f} "
              f"| {x2m[i]:9.4f} {mp_emp[2][i]:9.4f} {mp_st[2][i]:9.4f} {mp_g[2][i]:9.4f}")

    # quantify in the dip
    dip = (s_c >= 3.0) & (s_c <= 5.5)
    def medfrac(pred, meas):
        return np.nanmedian(np.abs((pred - meas) / np.where(np.abs(meas) > 0, meas, np.nan))[dip])
    print(f"\nDip (3-5.5 Mpc/h) median |frac resid|:")
    print(f"  xi0: emp={medfrac(mp_emp[0],x0m):.1%}  skewt={medfrac(mp_st[0],x0m):.1%}")
    print(f"  xi2: emp={medfrac(mp_emp[2],x2m):.1%}  skewt={medfrac(mp_st[2],x2m):.1%}  gauss={medfrac(mp_g[2],x2m):.1%}")

    # plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, ell, xm, em in [(axes[0], 0, x0m, e0m), (axes[1], 2, x2m, e2m)]:
        ax.errorbar(s_c, s_c**2 * xm, yerr=s_c**2 * em, fmt="o", ms=4, capsize=2,
                    color="k", label="Measured", zorder=4)
        ax.plot(s_c, s_c**2 * mp_emp[ell], "-", lw=2, color="C2", label="Empirical PDF")
        ax.plot(s_c, s_c**2 * mp_st[ell], "--", lw=2, color="C3", label="Skew-t")
        if ell == 2:
            ax.plot(s_c, s_c**2 * mp_g[ell], ":", lw=1.5, color="C1", label="Gaussian")
        ax.set_xlabel(r"$s$ [Mpc/$h$]"); ax.set_ylabel(rf"$s^2\xi_{{{ell}}}$")
        ax.set_title(rf"$\ell={ell}$"); ax.legend()
    fig.suptitle("Empirical-PDF streaming model vs measurement (LCDM halos, dip region)")
    fig.tight_layout(); fig.savefig("plots/empirical_pdf_test.pdf", bbox_inches="tight")
    print("\nSaved plots/empirical_pdf_test.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boxes", type=int, default=10)
    ap.add_argument("--logM_min", type=float, default=13.0)
    a = ap.parse_args()
    main(a.n_boxes, a.logM_min)
