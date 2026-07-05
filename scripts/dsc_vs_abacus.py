"""Density-split streaming: liulu per-quantile prediction vs the measured CCF.

Reads the DSC per-box caches (scripts/measure_dsc_abacus.py), and for each
density quantile feeds its OWN cross-correlation xi_R^q(r) and OWN PairVel
cross velocity moments c_ij^q(r) through liulu's StreamingModel (Gaussian and
NIG PDFs) to PREDICT the redshift-space CCF multipoles xi_l^q(s). Compares to
the measured CCF. This is the arXiv:2101.09854 (Paillas+21) density-split
streaming, done with liulu -- no liulu-core change, the pipeline is just
applied per quantile (cross-correlation streaming: static seeds, moving
tracers).
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import measure_dsc_abacus as MD
from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF, NIGPDF
from liulu.numerics.extrapolation import extend_table

warnings.simplefilter("ignore")

Y_MAX = 60.0                       # comfortably > s_max so the y-integral isn't
#                                    truncated at the largest s (fixes the
#                                    DS4/DS5 s>~35 over-dive)
N_Q = MD.N_QUANTILE
MOM_KEYS = MD.MOM_KEYS
ELLS = MD.ELLS


def load_dsc(outbase, phases=None):
    d = Path(outbase)
    if phases is not None:
        files = [d / f"box_ph{p:03d}.npz" for p in phases]
    else:
        files = sorted(d.glob("box_ph*.npz"))
    files = [f for f in files if f.is_file()]
    if not files:
        raise SystemExit(f"no DSC caches under {outbase}")
    return [np.load(f) for f in files]


def agg_quantile(boxes, q):
    """Box-mean xi_R, pair-weighted r, and moments for quantile q; the
    redshift-space CCF is returned per box (for the scatter/error)."""
    xiR = np.mean([b[f"xiR_{q}"] for b in boxes], 0)
    rsep = np.mean([b[f"rsep_{q}"] for b in boxes], 0)
    xiS = np.stack([b[f"xiS_{q}"] for b in boxes])          # (nbox, 3, ns)
    mom = {k: np.mean([b[f"mom_{k}_{q}"] for b in boxes], 0) for k in MOM_KEYS}
    return xiR, rsep, xiS, mom


def build_inputs_dsc(r_c, xiR, rsep, mom, s_max, y_max=Y_MAX):
    """liulu (xi_real, moments) for one quantile -- the validated auto-recipe
    (streaming_vs_abacus.build_inputs), but with the DSC y_max. xi_R^q can be
    negative (underdense quantiles) -- TabulatedXi accepts xi > -1."""
    r_lo, r_hi = 1e-3, 1.02 * np.sqrt(float(s_max) ** 2 + y_max ** 2)
    vx = np.isfinite(xiR) & (xiR > -1 + 1e-12)
    xi_real = TabulatedXi(rsep[vx], xiR[vx], tail="power")
    c20, c02 = mom["c20"], mom["c02"]
    valid = np.isfinite(c20) & (c20 > 0) & np.isfinite(c02) & (c02 > 0)
    rv = r_c[valid]

    def ext(col, high="edge"):
        return extend_table(rv, col[valid], r_lo, r_hi, low="edge", high=high)[1]
    rmom = extend_table(rv, c20[valid], r_lo, r_hi, high="rise")[0]
    c20s, c02s = ext(c20, "rise"), ext(c02, "rise")
    c20n, c02n = ext(c20, "edge"), ext(c02, "edge")
    with np.errstate(all="ignore"):
        moments = TabulatedMoments(
            r_table=rmom, v_r=ext(mom["m10"]),
            sigma_r=np.sqrt(c20s), sigma_t=np.sqrt(c02s),
            gamma_r=ext(mom["c30"]) / c20n ** 1.5,
            kappa_r=ext(mom["c40"]) / c20n ** 2 - 3.0,
            kappa_t=ext(mom["c04"]) / c02n ** 2 - 3.0,
            c_12_table=ext(mom["c12"]), c_22_table=ext(mom["c22"]))
    return xi_real, moments


def predict(outbase, phases):
    boxes = load_dsc(outbase, phases)
    b0 = boxes[0]
    r_c, s_c = b0["r_c"], b0["s_c"]
    s_edges, aH = b0["s_edges"], float(b0["aH"])
    qmed = np.mean([b["quantile_med"] for b in boxes], 0)
    nb = len(boxes)
    res = []
    for q in range(N_Q):
        xiR, rsep, xiS, mom = agg_quantile(boxes, q)
        meas = xiS.mean(0)                                   # (3, ns)
        err = (xiS.std(0, ddof=1) / np.sqrt(nb)) if nb > 1 else np.zeros_like(meas)
        xi_real, moments = build_inputs_dsc(r_c, xiR, rsep, mom, s_edges[-1])
        preds = {}
        for tag, pdf in (("Gauss", GaussianPDF), ("NIG", NIGPDF)):
            sm = StreamingModel(xi_real, pdf(moments), aH=aH, y_max=Y_MAX)
            mp = sm.multipoles_binned(s_edges, ell_max=2)
            preds[tag] = {0: mp[0], 2: mp[2]}
        res.append(dict(q=q, xiR=xiR, rsep=rsep, meas=meas, err=err,
                        preds=preds))
    return dict(s_c=np.asarray(s_c), qmed=qmed, nb=nb, res=res)


def plot(outbase, phases, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D = predict(outbase, phases)
    s, res, qmed, nb = D["s_c"], D["res"], D["qmed"], D["nb"]
    # drop the largest s-bin(s): there sqrt(s^2 + y_max^2) exceeds the r-table
    # extent, so the y-integral edge-truncates and the model spikes (untrustworthy)
    keep = s <= 50.0
    s = s[keep]
    s2 = s ** 2
    ei = {e: i for i, e in enumerate(ELLS)}
    # coolwarm underdense->overdense to match the env-split figures
    qcol = [plt.cm.coolwarm(x) for x in np.linspace(0.06, 0.94, N_Q)]
    # darker version for the (otherwise white-ish midpoint) title text
    qcol_txt = [tuple(0.62 * np.asarray(c[:3])) for c in qcol]
    fig, axes = plt.subplots(2, N_Q, figsize=(3.0 * N_Q, 6.3), sharex=True)
    for q in range(N_Q):
        r = res[q]
        for row, ell in enumerate((0, 2)):
            ax = axes[row, q]
            m = r["meas"][ei[ell]][keep]
            e = r["err"][ei[ell]][keep]
            # measured: s^2-weighted +-1sigma band (25-box error on the mean)
            ax.fill_between(s, s2 * (m - e), s2 * (m + e), color="0.80",
                            lw=0, zorder=1,
                            label="Abacus $\\pm1\\sigma$" if (row == 0 and q == 0) else None)
            ax.plot(s, s2 * m, "o", ms=2.6, color="k", zorder=4,
                    label="measured" if (row == 0 and q == 0) else None)
            ax.plot(s, s2 * r["preds"]["Gauss"][ell][keep], "--", color="#ff7f0e",
                    lw=1.6, zorder=3,
                    label="Gauss SM" if (row == 0 and q == 0) else None)
            ax.plot(s, s2 * r["preds"]["NIG"][ell][keep], "-", color="#1f77b4",
                    lw=1.8, zorder=3,
                    label="NIG SM" if (row == 0 and q == 0) else None)
            ax.axhline(0, color="0.6", lw=0.5)
            ax.grid(alpha=0.15, lw=0.5)
            ax.set_xscale("log")
            ax.set_xlim(0.8, 56)
            ax.set_xticks([1, 2, 5, 10, 20, 50])
            ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
            ax.minorticks_off()
            if row == 0:
                ax.set_title(rf"DS{q+1}  $1+\delta_{{15}}\!=\!{qmed[q]:.2f}$",
                             fontsize=9, color=qcol_txt[q], fontweight="bold")
            if q == 0:
                ax.set_ylabel(rf"$s^2\,\xi_{{{ell}}}^{{\rm DS}}(s)$"
                              r"  $[(\mathrm{Mpc}/h)^2]$")
            if row == 1:
                ax.set_xlabel(r"$s$  [Mpc/$h$]")
    axes[0, 0].legend(fontsize=7.5, loc="best")
    fig.suptitle("Density-split streaming (Paillas+21 method) with liulu vs "
                 f"AbacusSummit c000 CCF (logM>=13, z=0.2, {nb} box"
                 f"{'es' if nb > 1 else ''})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    Path("plots").mkdir(exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved {out_pdf}")

    # residual summary
    print(f"\n=== per-quantile |model-meas| (DSC, {nb} box) ===")
    for q in range(N_Q):
        r = res[q]
        for ell in (0, 2):
            m = r["meas"][ei[ell]]
            for tag in ("Gauss", "NIG"):
                d = r["preds"][tag][ell] - m
                rms = np.sqrt(np.nanmean(d ** 2))
                mx = np.nanmax(np.abs(d))
                print(f"  DS{q+1} xi{ell} {tag:5s}: rms {rms:.4f}  max {mx:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outbase", default="data/measurements/dsc_c000_z0p2_M13p0")
    ap.add_argument("--phases", default=None, help="'lo-hi' or 'a,b'; default all cached")
    ap.add_argument("--out", default="plots/dsc_streaming_vs_abacus.pdf")
    a = ap.parse_args()
    phs = MD.parse_phases(a.phases) if a.phases else None
    plot(a.outbase, phs, a.out)
