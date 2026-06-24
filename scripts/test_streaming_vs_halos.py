"""End-to-end test of liulu's streaming model against halo catalogues.

Pipeline (gravity=LCDM, z=0.25, imodel=0, ibox=1..N):
  1. load halos (halocat), apply a mass threshold -> one auto sample
  2. measure real-space xi(r), pairwise velocity central moments, and
     redshift-space xi(s,mu) -> multipoles (0,2,4) per box
  3. average across boxes (moments npairs-weighted; xi simple mean + jackknife
     error from the box-to-box scatter)
  4. feed xi(r) + moments into liulu.StreamingModel (Gaussian + skew-t)
  5. compare predicted vs directly-measured redshift-space multipoles,
     save tables + plot + a printed residual summary.

The streaming-model inputs (xi, moments) are edge-extended onto the integral's
r range so the run is free of out-of-range warnings (results unchanged).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pycorr import TwoPointCorrelationFunction

sys.path.insert(0, "/cosma8/data/dp203/dc-ruan1/pairvel/python")
# pairvel (PyJulia) is imported lazily inside the box-compute path so that a
# fully-cached rerun does not start the Julia runtime at all.

from halocat import config as C
from halocat.io import read_halo_hdf5
from halocat.cosmology import get_cosmology

from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF, SkewTPDF, NIGPDF

GRAVITY = "LCDM"
REDSHIFT = 0.25
IMODEL = 0
BOXSIZE = C.BOX_SIZE
LOS = "z"
ELLS = (0, 2, 4)
MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")
Y_MAX = 120.0


# ── geometry / IO helpers ────────────────────────────────────────────

def geo_centres(edges):
    return np.sqrt(edges[:-1] * edges[1:])


def load_halos(ibox, logM_min):
    path = f"{C.get_output_dir(GRAVITY, REDSHIFT, IMODEL, ibox)}/halo.hdf5"
    if not os.path.isfile(path):
        from halocat.pipeline import run_single
        run_single(GRAVITY, REDSHIFT, IMODEL, ibox,
                   do_halo=True, do_hmf=False, do_tpcf=False, do_vel=False)
    d = read_halo_hdf5(path)
    sel = np.log10(d[C.MASS_COLUMN]) >= logM_min
    pos = np.stack([d["x"][sel], d["y"][sel], d["z"][sel]], axis=1).astype(np.float64)
    vel = np.stack([d["vx"][sel], d["vy"][sel], d["vz"][sel]], axis=1).astype(np.float64)
    return pos, vel


def apply_rsd_z(pos, vel, aH):
    out = pos.copy()
    out[:, 2] = np.mod(pos[:, 2] + vel[:, 2] / aH, BOXSIZE)
    return out


def xyz(pos):
    return [pos[:, 0], pos[:, 1], pos[:, 2]]


def measure_xi_real(pos, r_edges):
    res = TwoPointCorrelationFunction(
        mode="s", edges=(r_edges,), boxsize=BOXSIZE, los=LOS,
        position_type="xyz", data_positions1=xyz(pos))
    _, xi = res(return_sep=True)
    return np.asarray(xi, dtype=np.float64)


def measure_xi_redshift(pos, vel, s_edges, mu_edges, aH):
    p = apply_rsd_z(pos, vel, aH)
    res = TwoPointCorrelationFunction(
        mode="smu", edges=(s_edges, mu_edges), boxsize=BOXSIZE, los=LOS,
        position_type="xyz", data_positions1=xyz(p))
    _, poles = res(ells=ELLS, return_sep=True)
    return np.asarray(poles, dtype=np.float64)  # shape (3, n_s)


def weighted_mean_moments(moments_list):
    w = np.stack([m["npairs"] for m in moments_list]).astype(np.float64)
    out = {"npairs": w.sum(axis=0)}
    for k in MOM_KEYS:
        data = np.stack([m[k] for m in moments_list]).astype(np.float64)
        bad = ~np.isfinite(data)
        data = np.where(bad, 0.0, data)
        w_eff = np.where(bad, 0.0, w)
        wsum = w_eff.sum(axis=0)
        safe = np.where(wsum > 0, wsum, 1.0)
        out[k] = np.where(wsum > 0, (data * w_eff).sum(axis=0) / safe, np.nan)
    return out


def extend_table(r, y, r_lo, r_hi, low="edge", high="edge", n_pad=24):
    """Extend a tabulated r-function onto [r_lo, r_hi] for the streaming integral.

    The integral probes r = sqrt(s_perp^2 + y^2) out to ~sqrt(s_max^2 + y_max^2)
    (~130 Mpc/h), far beyond the measured r (~54 Mpc/h), so the large-r
    extension matters for the largest-s multipoles -- a naive xi -> 0 truncation
    plus a frozen (still-rising) velocity dispersion left xi_2 ~3% / 3 sigma high
    at s ~ 45 Mpc/h. The physical tails below remove that drift.

    Parameters
    ----------
    low : {'edge'} or float
        Constant fill below r[0] (edge value or a fixed number).
    high : {'edge', 'zero', 'power', 'rise'} or float
        Tail above r[-1]:
          'edge'  - hold the last value (mean infall, shape moments);
          'zero'  - drop to 0;
          'power' - power-law (log-log) tail fit to the last points -- for
                    xi(r), which is a clean falling power law at large r;
          'rise'  - linear-in-r continuation of the last-points slope, clamped
                    to be >= the edge value -- for the velocity *variances*
                    sigma_r^2, sigma_t^2, which are still rising at r_max.
    """
    lo = y[0] if low == "edge" else float(low)
    rr, yy = [], []
    if r_lo < r[0]:
        rp = np.geomspace(r_lo, r[0], n_pad + 1)[:-1]
        rr.append(rp); yy.append(np.full_like(rp, lo))
    rr.append(r); yy.append(y)
    if r_hi > r[-1]:
        rp = np.geomspace(r[-1], r_hi, n_pad + 1)[1:]
        if high == "edge":
            yp = np.full_like(rp, y[-1])
        elif high == "power":
            pos = y > 0
            if pos[-4:].all():
                sl = np.polyfit(np.log(r[-4:]), np.log(y[-4:]), 1)
                yp = np.exp(sl[1]) * rp ** sl[0]
            elif pos[-2:].all():
                sl = np.polyfit(np.log(r[-2:]), np.log(y[-2:]), 1)
                yp = np.exp(sl[1]) * rp ** sl[0]
            else:                                   # not power-law-like: edge>=0
                yp = np.full_like(rp, max(y[-1], 0.0))
        elif high == "rise":
            sl = np.polyfit(r[-4:], y[-4:], 1)
            yp = np.maximum(sl[0] * rp + sl[1], y[-1])
        else:
            yp = np.full_like(rp, float(high))
        rr.append(rp); yy.append(yp)
    return np.concatenate(rr), np.concatenate(yy)


# ── driver ───────────────────────────────────────────────────────────

def main(box_ids, logM_min, outdir, measure_only=False):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    Path("plots").mkdir(exist_ok=True)

    th = get_cosmology(GRAVITY, IMODEL)
    Om0, h = float(th["Omega_m"]), float(th["h"])
    a = 1.0 / (1.0 + REDSHIFT)
    from astropy.cosmology import FlatLambdaCDM
    aH = a * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(REDSHIFT).value / h
    print(f"{GRAVITY} imodel={IMODEL} z={REDSHIFT}: Om0={Om0:.4f} h={h:.4f} "
          f"aH={aH:.3f} km/s/(Mpc/h)  | mass cut log10M>={logM_min}")

    r_edges = np.geomspace(0.5, 60.0, 25)
    s_edges = np.geomspace(1.0, 50.0, 19)
    mu_edges = np.linspace(-1.0, 1.0, 201)
    r_c, s_c = geo_centres(r_edges), geo_centres(s_edges)

    xiR, xiS, moms, ns = [], [], [], []
    for ib in box_ids:
        cache = outdir / f"box_{ib}.npz"
        if cache.is_file():
            if measure_only:
                continue                          # already done; nothing to do
            z = np.load(cache, allow_pickle=True)
            xiR.append(z["xiR"]); xiS.append(z["xiS"]); ns.append(int(z["n"]))
            moms.append({k: z[f"mom_{k}"] for k in ("npairs",) + MOM_KEYS})
            continue
        t0 = time.time()
        pos, vel = load_halos(ib, logM_min)
        xr = measure_xi_real(pos, r_edges)
        xs = measure_xi_redshift(pos, vel, s_edges, mu_edges, aH)
        from pairvel import compute_moments  # lazy: starts Julia only if needed
        mom = compute_moments(pos, vel, r_edges, BOXSIZE)
        np.savez(cache, xiR=xr, xiS=xs, n=len(pos),
                 **{f"mom_{k}": np.asarray(mom[k]) for k in ("npairs",) + MOM_KEYS})
        print(f"  box {ib}: N={len(pos):,}  ({time.time()-t0:.1f}s)", flush=True)
        if measure_only:
            continue
        xiR.append(xr); xiS.append(xs); ns.append(len(pos)); moms.append(mom)

    if measure_only:
        print(f"measure_only: boxes {box_ids[0]}-{box_ids[-1]} done.")
        return

    # load any boxes not computed in this process (e.g. filled by parallel shards)
    if len(xiR) < len(box_ids):
        xiR, xiS, moms, ns = [], [], [], []
        for ib in box_ids:
            z = np.load(outdir / f"box_{ib}.npz", allow_pickle=True)
            xiR.append(z["xiR"]); xiS.append(z["xiS"]); ns.append(int(z["n"]))
            moms.append({k: z[f"mom_{k}"] for k in ("npairs",) + MOM_KEYS})

    n_boxes = len(box_ids)
    xiR = np.stack(xiR); xiS = np.stack(xiS)  # (B,nr), (B,3,ns)
    xiR_avg, xiR_err = xiR.mean(0), xiR.std(0, ddof=1) / np.sqrt(n_boxes)
    xiS_avg, xiS_err = xiS.mean(0), xiS.std(0, ddof=1) / np.sqrt(n_boxes)
    mom_avg = weighted_mean_moments(moms)
    print(f"\nmean N per box = {np.mean(ns):,.0f}")

    # ── build streaming-model inputs (edge-extend to integral r range) ──
    c20, c02 = mom_avg["c20"], mom_avg["c02"]
    valid = (np.isfinite(xiR_avg) & (xiR_avg > -1 + 1e-12)
             & np.isfinite(c20) & (c20 > 0) & np.isfinite(c02) & (c02 > 0))
    rv = r_c[valid]
    r_lo, r_hi = 1e-3, 1.02 * np.sqrt(s_c.max() ** 2 + Y_MAX ** 2)

    # xi(r): power-law tail (it is a clean falling power law at r_max, ~r^-2.8);
    # zero-truncation here left the largest-s xi_2 biased.
    rxi_e, xi_e = extend_table(rv, xiR_avg[valid], r_lo, r_hi, low="edge", high="power")
    xi_real = TabulatedXi(rxi_e, xi_e)

    # Dispersions sigma_r^2, sigma_t^2 are still rising at r_max -> continue the
    # rise for sigma rather than freezing it (a frozen sigma under-disperses at
    # large r and made xi_2 too negative). The *dimensionless* shape moments
    # (gamma, kappa) are held frozen at their r_max value: they are normalised by
    # the EDGE-extended variance, not the rising one, so the rising sigma does not
    # spuriously deform the skew/kurtosis. Mean infall is held at its edge value.
    def ext(col, high="edge"):
        return extend_table(rv, col[valid], r_lo, r_hi, low="edge", high=high)[1]
    rmom_e = extend_table(rv, c20[valid], r_lo, r_hi, high="rise")[0]
    c20s, c02s = ext(c20, "rise"), ext(c02, "rise")   # for sigma_r, sigma_t
    c20n, c02n = ext(c20, "edge"), ext(c02, "edge")   # for shape normalisation
    with np.errstate(invalid="ignore", divide="ignore"):
        moments = TabulatedMoments(
            r_table=rmom_e,
            v_r=ext(mom_avg["m10"]),
            sigma_r=np.sqrt(c20s), sigma_t=np.sqrt(c02s),
            gamma_r=ext(mom_avg["c30"]) / c20n ** 1.5,
            kappa_r=ext(mom_avg["c40"]) / c20n ** 2 - 3.0,
            kappa_t=ext(mom_avg["c04"]) / c02n ** 2 - 3.0,
            c_12_table=ext(mom_avg["c12"]), c_22_table=ext(mom_avg["c22"]))

    print("Running streaming model (Gaussian + skew-t + NIG/GH) ...")
    import warnings
    warnings.simplefilter("ignore")
    gauss = StreamingModel(xi_real, GaussianPDF(moments), aH=aH, y_max=Y_MAX).multipoles(s_c, ell_max=4)
    skewt = StreamingModel(xi_real, SkewTPDF(moments), aH=aH, y_max=Y_MAX).multipoles(s_c, ell_max=4)
    nig = StreamingModel(xi_real, NIGPDF(moments), aH=aH, y_max=Y_MAX).multipoles(s_c, ell_max=4)

    # ── save ────────────────────────────────────────────────────────
    np.savetxt(outdir / "xi_R.dat", np.column_stack([r_c, xiR_avg, xiR_err]),
               header="r/(Mpc/h)  xiR  xiR_err")
    np.savetxt(outdir / "velmom.csv",
               np.column_stack([r_c] + [mom_avg[k] for k in MOM_KEYS]),
               header="r/(Mpc/h)  " + "  ".join(MOM_KEYS))
    np.savetxt(outdir / "xi_S024.dat",
               np.column_stack([s_c, *xiS_avg, *xiS_err]),
               header="s/(Mpc/h)  xiS0 xiS2 xiS4  xiS0_err xiS2_err xiS4_err")

    # ── residual summary (scale-resolved) ───────────────────────────
    print(f"\n=== Pred vs measured multipoles (log10M>={logM_min}, "
          f"median |frac.resid| by s-range) ===")
    regions = {"full(1-50)": s_c > 0, "dip(3-5.5)": (s_c >= 3) & (s_c <= 5.5),
               "large(>10)": s_c > 10}
    preds = {"Gauss": gauss, "SkewT": skewt, "NIG(GH)": nig}
    for ell in (0, 2):
        idx = ELLS.index(ell)
        meas = xiS_avg[idx]
        print(f"  xi_{ell}:")
        for tag, pr in preds.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                fr = np.abs((pr[ell] - meas) / np.where(np.abs(meas) > 0, meas, np.nan))
            cells = "  ".join(f"{name}={np.nanmedian(fr[msk]):5.1%}"
                              for name, msk in regions.items())
            print(f"    {tag:8s} {cells}")

    # ── plot ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, ell in zip(axes, ELLS):
        idx = ELLS.index(ell)
        ax.errorbar(s_c, s_c**2 * xiS_avg[idx], yerr=s_c**2 * xiS_err[idx],
                    fmt="o", ms=4, capsize=2, color="C0", label="Measured (halos)", zorder=3)
        ax.plot(s_c, s_c**2 * gauss[ell], ":", lw=1.5, color="C1", label="Gaussian SM")
        ax.plot(s_c, s_c**2 * skewt[ell], "--", lw=2, color="C3", label="Skew-t SM")
        ax.plot(s_c, s_c**2 * nig[ell], "-", lw=2, color="C2", label="NIG/GH SM")
        ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.5, alpha=0.3)
        ax.set_xlabel(r"$s$ [Mpc/$h$]"); ax.set_ylabel(rf"$s^2\xi_{{{ell}}}(s)$")
        ax.set_title(rf"$\ell={ell}$");
        if ell == 0: ax.legend()
    fig.suptitle(f"liulu streaming model vs LCDM halos "
                 f"(log10M>={logM_min}, z={REDSHIFT}, {n_boxes} boxes)", fontsize=13)
    fig.tight_layout()
    tag = f"M{logM_min:.1f}".replace(".", "p")
    plot_path = f"plots/streaming_vs_halos_{tag}.pdf"
    fig.savefig(plot_path, bbox_inches="tight")
    print(f"\nSaved -> {outdir}/ and {plot_path}")


def parse_boxes(spec, n_boxes):
    """'1-100' or '11-20' or '1,2,3' -> list of ints; else range(1, n_boxes+1)."""
    if not spec:
        return list(range(1, n_boxes + 1))
    if "-" in spec:
        lo, hi = spec.split("-"); return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boxes", type=int, default=10)
    ap.add_argument("--boxes", default=None,
                    help="box range 'lo-hi' or list 'a,b,c' (overrides --n_boxes)")
    ap.add_argument("--measure_only", action="store_true",
                    help="only fill per-box caches (for parallel sharding); no aggregation")
    ap.add_argument("--gravity", default="LCDM", help="LCDM or fRn1")
    ap.add_argument("--logM_min", type=float, default=13.0)
    ap.add_argument("--outdir", default="data/measurements/halos_LCDM_imodel0")
    a = ap.parse_args()
    GRAVITY = a.gravity   # rebind module global used by load_halos/main
    main(parse_boxes(a.boxes, a.n_boxes), a.logM_min, a.outdir, measure_only=a.measure_only)
