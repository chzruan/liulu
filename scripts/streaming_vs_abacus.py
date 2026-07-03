"""liulu streaming model vs AbacusSummit c000 halo multipoles (25 x 2 Gpc/h).

Aggregates the per-box caches written by scripts/measure_abacus.py (25 phases,
z=0.2, Planck c000, log10M>=13 ~ n=3.9e-4 -- the same tracer density as the
DEGRACE validation, so the two are directly comparable), feeds the box-averaged
xi(r) + pairwise velocity moments into liulu.StreamingModel (Gaussian, skew-t,
NIG), and compares predicted vs directly-measured redshift-space xi0/xi2/xi4.

The 25 x 8 = 200 (Gpc/h)^3 volume drives the measurement error to the per-mille
level, so this resolves the intrinsic streaming-model systematic (not noise).

Streaming-model inputs are assembled with the validated large-scale recipe
(commit ed433df): xi(r) power-law tail, velocity dispersions continue rising,
shape moments (gamma,kappa) normalised by the EDGE-frozen variance -- all via
liulu.numerics.extrapolation.extend_table and TabulatedXi(tail="power").

The comparison is estimator-consistent on BOTH sides: xi(r) is tabulated at the
pair-weighted separation (r_sep) where measured, and the model multipoles are
s^2-weighted BIN AVERAGES over the measurement's s bins
(StreamingModel.multipoles_binned) -- pycorr reports bin averages, and
point-evaluating the model at geometric bin centres over-predicts the steep
xi_0 by ~1.7% and is first-order wrong through the FoG xi_2 curvature/zero
crossing (it masqueraded as a ~15% NIG "FoG failure"; bin-averaging collapses
it to ~4%).
"""

import argparse
import glob
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF, SkewTPDF, NIGPDF
from liulu.numerics.extrapolation import extend_table

ELLS = (0, 2, 4)
MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")
Y_MAX = 120.0


def load_boxes(outdir, phases=None):
    paths = sorted(glob.glob(str(Path(outdir) / "box_ph*.npz")))
    if phases is not None:
        keep = {f"box_ph{p:03d}.npz" for p in phases}
        paths = [p for p in paths if Path(p).name in keep]
    if not paths:
        raise SystemExit(f"no per-box caches in {outdir}")
    xiR, xiS, moms, ns, r_sep = [], [], [], [], []
    meta = None
    for p in paths:
        z = np.load(p)
        xiR.append(z["xiR"]); xiS.append(z["xiS"]); ns.append(int(z["n"]))
        moms.append({k: z[f"mom_{k}"] for k in ("npairs",) + MOM_KEYS})
        if "r_sep" in z.files:
            r_sep.append(z["r_sep"])
        if meta is None:
            meta = dict(r=z["r_c"], s=z["s_c"], s_edges=z["s_edges"],
                        aH=float(z["aH"]),
                        z=float(z["z"]), box=float(z["box"]),
                        logM_min=float(z["logM_min"]))
    # xi(r) coordinate: pair-weighted separation if measured, else geometric centre
    meta["r_xi"] = np.stack(r_sep).mean(0) if r_sep else meta["r"]
    meta["phases"] = [Path(p).name for p in paths]
    return np.stack(xiR), np.stack(xiS), moms, np.array(ns), meta


def weighted_mean_moments(moms):
    w = np.stack([m["npairs"] for m in moms]).astype(np.float64)
    out = {"npairs": w.sum(0)}
    for k in MOM_KEYS:
        data = np.stack([m[k] for m in moms]).astype(np.float64)
        bad = ~np.isfinite(data)
        data = np.where(bad, 0.0, data)
        weff = np.where(bad, 0.0, w)
        wsum = weff.sum(0)
        safe = np.where(wsum > 0, wsum, 1.0)
        out[k] = np.where(wsum > 0, (data * weff).sum(0) / safe, np.nan)
    return out


def build_inputs(r_c, s_max, xiR_avg, mom_avg, xi_r=None):
    """Assemble (xi_real, moments) with the validated large-scale recipe.

    xi_r is the r-coordinate for xi(r) -- the pair-weighted separation when
    available (meta["r_xi"]), else the geometric bin centres r_c. Using the
    geo-centre under-estimates the steep xi(r) by ~2% and flatters the monopole;
    the pair-weighted r is correct. The velocity moments stay on r_c (PairVel
    bins; their geo-centre bias is small as the moments vary slowly).
    """
    if xi_r is None:
        xi_r = r_c
    c20, c02 = mom_avg["c20"], mom_avg["c02"]
    r_lo, r_hi = 1e-3, 1.02 * np.sqrt(float(s_max) ** 2 + Y_MAX ** 2)

    vx = np.isfinite(xiR_avg) & (xiR_avg > -1 + 1e-12)
    xi_real = TabulatedXi(xi_r[vx], xiR_avg[vx], tail="power")

    valid = np.isfinite(c20) & (c20 > 0) & np.isfinite(c02) & (c02 > 0)
    rv = r_c[valid]

    def ext(col, high="edge"):
        return extend_table(rv, col[valid], r_lo, r_hi, low="edge", high=high)[1]
    rmom_e = extend_table(rv, c20[valid], r_lo, r_hi, high="rise")[0]
    c20s, c02s = ext(c20, "rise"), ext(c02, "rise")    # sigma_r, sigma_t (rising)
    c20n, c02n = ext(c20, "edge"), ext(c02, "edge")    # shape normalisation (edge)
    with np.errstate(invalid="ignore", divide="ignore"):
        moments = TabulatedMoments(
            r_table=rmom_e,
            v_r=ext(mom_avg["m10"]),
            sigma_r=np.sqrt(c20s), sigma_t=np.sqrt(c02s),
            gamma_r=ext(mom_avg["c30"]) / c20n ** 1.5,
            kappa_r=ext(mom_avg["c40"]) / c20n ** 2 - 3.0,
            kappa_t=ext(mom_avg["c04"]) / c02n ** 2 - 3.0,
            c_12_table=ext(mom_avg["c12"]), c_22_table=ext(mom_avg["c22"]))
    return xi_real, moments


def build_models(r_c, s_edges, xiR_avg, mom_avg, aH, xi_r=None):
    """Predict bin-averaged multipoles for the three PDFs.

    Predictions are s^2-weighted bin averages over the measurement's s bins
    (multipoles_binned), the estimator-consistent comparison.
    """
    xi_real, moments = build_inputs(r_c, s_edges[-1], xiR_avg, mom_avg, xi_r)
    warnings.simplefilter("ignore")
    out = {}
    for tag, pdf in (("Gauss", GaussianPDF), ("SkewT", SkewTPDF), ("NIG", NIGPDF)):
        out[tag] = StreamingModel(xi_real, pdf(moments), aH=aH,
                                  y_max=Y_MAX).multipoles_binned(s_edges,
                                                                 ell_max=4)
    return out


def main():
    ap = argparse.ArgumentParser()
    # the converged (fine-r-grid) measurement is the default; the coarse
    # production grid under-resolves the small-r moments (see measure_abacus.py)
    ap.add_argument("--outdir",
                    default="data/measurements/abacus_c000_z0p2_fine_M13p0")
    ap.add_argument("--out", default="plots/streaming_vs_abacus.pdf")
    a = ap.parse_args()

    xiR, xiS, moms, ns, meta = load_boxes(a.outdir)
    r_c, s_c, aH = meta["r"], meta["s"], meta["aH"]
    nb = len(ns)
    xiR_avg = xiR.mean(0)
    xiS_avg = xiS.mean(0)
    xiS_err = xiS.std(0, ddof=1) / np.sqrt(nb)
    mom_avg = weighted_mean_moments(moms)

    print(f"AbacusSummit c000 z={meta['z']} log10M>={meta['logM_min']:.1f} | "
          f"{nb} boxes  aH={aH:.3f}  mean N/box={ns.mean():,.0f}  "
          f"nbar={ns.mean()/meta['box']**3:.3e}")

    preds = build_models(r_c, meta["s_edges"], xiR_avg, mom_avg, aH,
                         xi_r=meta["r_xi"])

    # ── residual summary (volume is huge -> errors ~ per mille) ──────────
    # The robust read is the fractional-residual medians per s-range. The
    # diagonal chi2/dof (no bin-bin covariance) is reported only as an
    # ordering/volume indicator: it is dominated by the FoG->quasi boundary
    # bins (s~6-8) and shrinks fast as the lower s-cut rises, so it is shown
    # for several cuts rather than a single (misleadingly large) number.
    print(f"\n=== Pred vs measured (frac |resid| by s-range; diag chi2/dof cut-sweep) ===")
    regions = {"full": s_c > 0, "FoG(<6)": s_c < 6,
               "quasi(6-25)": (s_c >= 6) & (s_c <= 25), "large(>25)": s_c > 25}
    cuts = (5.0, 8.0, 20.0)
    for ell in (0, 2):
        idx = ELLS.index(ell)
        meas, err = xiS_avg[idx], xiS_err[idx]
        print(f"  xi_{ell}:")
        for tag, pr in preds.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                fr = np.abs((pr[ell] - meas) / np.where(np.abs(meas) > 0, meas, np.nan))
                chis = [np.nanmean(((pr[ell][s_c > c] - meas[s_c > c])
                                    / err[s_c > c]) ** 2) for c in cuts]
            cells = "  ".join(f"{n}={np.nanmedian(fr[m]):5.1%}" for n, m in regions.items())
            chicells = " ".join(f"s>{int(c)}={v:7.1f}" for c, v in zip(cuts, chis))
            print(f"    {tag:6s} {cells}   chi2/dof[{chicells}]")

    # ── save tables ─────────────────────────────────────────────────────
    od = Path(a.outdir)
    np.savetxt(od / "xi_R.dat", np.column_stack([r_c, xiR_avg,
               xiR.std(0, ddof=1) / np.sqrt(nb)]), header="r  xiR  xiR_err")
    np.savetxt(od / "xi_S024.dat", np.column_stack([s_c, *xiS_avg, *xiS_err]),
               header="s  xiS0 xiS2 xiS4  err0 err2 err4")
    np.savetxt(od / "velmom.csv", np.column_stack([r_c] + [mom_avg[k] for k in MOM_KEYS]),
               header="r  " + " ".join(MOM_KEYS))

    # ── plot ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), height_ratios=[2, 1])
    colors = {"Gauss": "C1", "SkewT": "C3", "NIG": "C2"}
    styles = {"Gauss": ":", "SkewT": "--", "NIG": "-"}
    for j, ell in enumerate(ELLS):
        idx = ELLS.index(ell)
        a0, a1 = axes[0, j], axes[1, j]
        a0.errorbar(s_c, s_c**2 * xiS_avg[idx], yerr=s_c**2 * xiS_err[idx],
                    fmt="o", ms=4, capsize=2, color="C0",
                    label=f"Abacus ({nb} boxes)", zorder=3)
        for tag, pr in preds.items():
            a0.plot(s_c, s_c**2 * pr[ell], styles[tag], lw=2, color=colors[tag],
                    label=f"{tag} SM (bin-avg)")
            with np.errstate(invalid="ignore", divide="ignore"):
                a1.plot(s_c, (pr[ell] - xiS_avg[idx]) / xiS_avg[idx],
                        styles[tag], lw=1.8, color=colors[tag])
        a0.set_xscale("log"); a0.axhline(0, color="k", lw=0.5, alpha=0.3)
        a0.set_ylabel(rf"$s^2\xi_{{{ell}}}$"); a0.set_title(rf"$\ell={ell}$")
        if ell == 0:
            a0.legend(fontsize=8)
        a1.axhspan(-0.05, 0.05, color="0.85"); a1.axhline(0, color="k", lw=0.5)
        a1.set_xscale("log"); a1.set_ylim(-0.4, 0.4)
        a1.set_xlabel(r"$s$ [Mpc/$h$]"); a1.set_ylabel(r"$\Delta/\xi$")
    fig.suptitle(f"liulu streaming model vs AbacusSummit c000 halos "
                 f"(log10M>={meta['logM_min']:.1f}, z={meta['z']}, {nb} boxes, "
                 f"2 Gpc/$h$)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    Path("plots").mkdir(exist_ok=True)
    fig.savefig(a.out, bbox_inches="tight")
    print(f"\nSaved -> {od}/ and {a.out}")


if __name__ == "__main__":
    main()
