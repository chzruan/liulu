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
from liulu.physics.velocity_pdf import GaussianPDF, SkewTPDF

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
    lo = y[0] if low == "edge" else float(low)
    hi = y[-1] if high == "edge" else float(high)
    rr, yy = [], []
    if r_lo < r[0]:
        rp = np.geomspace(r_lo, r[0], n_pad + 1)[:-1]
        rr.append(rp); yy.append(np.full_like(rp, lo))
    rr.append(r); yy.append(y)
    if r_hi > r[-1]:
        rp = np.geomspace(r[-1], r_hi, n_pad + 1)[1:]
        rr.append(rp); yy.append(np.full_like(rp, hi))
    return np.concatenate(rr), np.concatenate(yy)


# ── driver ───────────────────────────────────────────────────────────

def main(n_boxes, logM_min, outdir):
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
    for ib in range(1, n_boxes + 1):
        cache = outdir / f"box_{ib}.npz"
        if cache.is_file():
            z = np.load(cache, allow_pickle=True)
            xiR.append(z["xiR"]); xiS.append(z["xiS"]); ns.append(int(z["n"]))
            moms.append({k: z[f"mom_{k}"] for k in ("npairs",) + MOM_KEYS})
            print(f"  box {ib}/{n_boxes}: cached (N={int(z['n']):,})", flush=True)
            continue
        t0 = time.time()
        pos, vel = load_halos(ib, logM_min)
        xr = measure_xi_real(pos, r_edges)
        xs = measure_xi_redshift(pos, vel, s_edges, mu_edges, aH)
        from pairvel import compute_moments  # lazy: starts Julia only if needed
        mom = compute_moments(pos, vel, r_edges, BOXSIZE)
        np.savez(cache, xiR=xr, xiS=xs, n=len(pos),
                 **{f"mom_{k}": np.asarray(mom[k]) for k in ("npairs",) + MOM_KEYS})
        xiR.append(xr); xiS.append(xs); ns.append(len(pos)); moms.append(mom)
        print(f"  box {ib}/{n_boxes}: N={len(pos):,}  ({time.time()-t0:.1f}s)", flush=True)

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

    rxi_e, xi_e = extend_table(rv, xiR_avg[valid], r_lo, r_hi, low="edge", high=0.0)
    xi_real = TabulatedXi(rxi_e, xi_e)

    def ext(col):
        return extend_table(rv, col[valid], r_lo, r_hi, low="edge", high="edge")[1]
    rmom_e = extend_table(rv, c20[valid], r_lo, r_hi)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        moments = TabulatedMoments(
            r_table=rmom_e,
            v_r=ext(mom_avg["m10"]),
            sigma_r=np.sqrt(ext(c20)), sigma_t=np.sqrt(ext(c02)),
            gamma_r=ext(mom_avg["c30"]) / ext(c20) ** 1.5,
            kappa_r=ext(mom_avg["c40"]) / ext(c20) ** 2 - 3.0,
            kappa_t=ext(mom_avg["c04"]) / ext(c02) ** 2 - 3.0,
            c_12_table=ext(mom_avg["c12"]), c_22_table=ext(mom_avg["c22"]))

    print("Running streaming model (Gaussian + skew-t) ...")
    gauss = StreamingModel(xi_real, GaussianPDF(moments), aH=aH, y_max=Y_MAX).multipoles(s_c, ell_max=4)
    skewt = StreamingModel(xi_real, SkewTPDF(moments), aH=aH, y_max=Y_MAX).multipoles(s_c, ell_max=4)

    # ── save ────────────────────────────────────────────────────────
    np.savetxt(outdir / "xi_R.dat", np.column_stack([r_c, xiR_avg, xiR_err]),
               header="r/(Mpc/h)  xiR  xiR_err")
    np.savetxt(outdir / "velmom.csv",
               np.column_stack([r_c] + [mom_avg[k] for k in MOM_KEYS]),
               header="r/(Mpc/h)  " + "  ".join(MOM_KEYS))
    np.savetxt(outdir / "xi_S024.dat",
               np.column_stack([s_c, *xiS_avg, *xiS_err]),
               header="s/(Mpc/h)  xiS0 xiS2 xiS4  xiS0_err xiS2_err xiS4_err")

    # ── residual summary ────────────────────────────────────────────
    print("\n=== Predicted vs measured redshift-space multipoles ===")
    for idx, ell in [(0, 0), (1, 2)]:
        meas, err = xiS_avg[idx], xiS_err[idx]
        for tag, pred in [("Gauss", gauss[ell]), ("SkewT", skewt[ell])]:
            with np.errstate(invalid="ignore", divide="ignore"):
                pull = (pred - meas) / np.where(err > 0, err, np.nan)
            m = np.isfinite(pull)
            chi2 = np.nansum(pull[m] ** 2); ndof = m.sum()
            print(f"  xi_{ell} {tag}: chi2/ndof = {chi2:.1f}/{ndof} = {chi2/ndof:.2f}  "
                  f"| median |frac.resid| = {np.nanmedian(np.abs((pred-meas)/np.where(np.abs(meas)>0,meas,np.nan))):.1%}")

    # ── plot ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, ell in zip(axes, ELLS):
        idx = ELLS.index(ell)
        ax.errorbar(s_c, s_c**2 * xiS_avg[idx], yerr=s_c**2 * xiS_err[idx],
                    fmt="o", ms=4, capsize=2, color="C0", label="Measured (halos)", zorder=3)
        ax.plot(s_c, s_c**2 * gauss[ell], "--", lw=2, color="C1", label="Gaussian SM")
        ax.plot(s_c, s_c**2 * skewt[ell], "-", lw=2, color="C3", label="Skew-t SM")
        ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.5, alpha=0.3)
        ax.set_xlabel(r"$s$ [Mpc/$h$]"); ax.set_ylabel(rf"$s^2\xi_{{{ell}}}(s)$")
        ax.set_title(rf"$\ell={ell}$");
        if ell == 0: ax.legend()
    fig.suptitle(f"liulu streaming model vs LCDM halos "
                 f"(log10M>={logM_min}, z={REDSHIFT}, {n_boxes} boxes)", fontsize=13)
    fig.tight_layout()
    fig.savefig("plots/streaming_vs_halos.pdf", bbox_inches="tight")
    print(f"\nSaved -> {outdir}/ and plots/streaming_vs_halos.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boxes", type=int, default=10)
    ap.add_argument("--logM_min", type=float, default=13.0)
    ap.add_argument("--outdir", default="data/measurements/halos_LCDM_imodel0")
    a = ap.parse_args()
    main(a.n_boxes, a.logM_min, a.outdir)
