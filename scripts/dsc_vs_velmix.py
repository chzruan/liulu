"""Side-by-side: two ways to 'split by density', both driven through liulu.

Contrasts the per-environment redshift-space signal produced by

  (top)  the VELOCITY-ONLY environment split -- each density slice keeps the
         GLOBAL real-space xi_R(r) and only swaps in its own conditional
         velocity PDF (env_conditioned_pdf_abacus, the mixture components), and

  (bot)  the FULL-2PCF density split = Paillas+21 density-split clustering
         (DSC) -- each density quantile carries its OWN cross-correlation
         xi_R^q(r) AND its own velocity moments (measure_dsc_abacus +
         dsc_vs_abacus), a genuinely distinct, independently-measured
         observable per bin.

Both rows are s^2-weighted multipoles coloured underdense->overdense. The point
is the dynamic range: the velocity-only split barely moves the monopole across
environments (the FoG only reshapes xi_2), whereas the DSC split fans out from
void exclusion to cluster clustering -- which is why the full-2PCF split is the
more informative density-split observable. Neither touches the liulu core.
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import dsc_vs_abacus as DV
import env_conditioned_pdf_abacus as EV


def velmix_curves():
    """(sk, s2*xi per slice, total, measured total, slice medians) for the
    velocity-only environment split, read from the env_slices cache."""
    cands = sorted(glob.glob(str(EV.OUTDIR / "env_slices_cache_*box.npz")))
    if not cands:
        raise SystemExit("no env_slices cache -- run "
                         "env_conditioned_pdf_abacus.py --plot_slices first")
    z = np.load(cands[-1])
    mp = {0: z["mp0"], 2: z["mp2"]}          # (n_slice, ns)
    tot = {0: z["tot0"], 2: z["tot2"]}
    sk = z["sk"]
    slice_med = z["slice_med"]
    fine = EV._load_fine_multipoles()        # (s_c, mean[2,n], err[2,n], edges)
    meas = {0: fine[1][0], 2: fine[1][1]}
    err = {0: fine[2][0], 2: fine[2][1]}
    return dict(sk=sk, mp=mp, tot=tot, meas=meas, err=err, slice_med=slice_med,
                nslice=mp[0].shape[0], src=Path(cands[-1]).name)


def dsc_curves(outbase):
    """Per-quantile measured CCF + NIG streaming prediction (DSC)."""
    D = DV.predict(outbase, None)
    keep = D["s_c"] <= 50.0                   # drop the r-table edge-truncated bin
    s = D["s_c"][keep]
    ei = {e: i for i, e in enumerate(DV.ELLS)}
    q = []
    for r in D["res"]:
        q.append(dict(
            meas={0: r["meas"][ei[0]][keep], 2: r["meas"][ei[2]][keep]},
            err={0: r["err"][ei[0]][keep], 2: r["err"][ei[2]][keep]},
            nig={0: r["preds"]["NIG"][0][keep], 2: r["preds"]["NIG"][2][keep]}))
    return dict(s=s, q=q, qmed=D["qmed"], nq=len(q), nb=D["nb"])


def _pct_colours(n):
    """coolwarm at each bin's central percentile (underdense->overdense)."""
    import matplotlib.pyplot as plt
    return [plt.cm.coolwarm((i + 0.5) / n) for i in range(n)]


def plot(outbase, out_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    V = velmix_curves()
    G = dsc_curves(outbase)
    # each method on its native separation range (velocity-only split is
    # measured/computed in the deep-FoG regime s<~11; DSC reaches 50)
    ROW_XLIM = [(0.8, float(V["sk"].max()) * 1.05), (0.8, 50.0)]
    ROW_XT = [[1, 2, 3, 5, 7, 10], [1, 2, 5, 10, 20, 50]]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

    # ── row 0: velocity-only environment split ─────────────────────────────
    vcol = _pct_colours(V["nslice"])
    sk = V["sk"]
    for col, ell in enumerate((0, 2)):
        ax = axes[0, col]
        ax.fill_between(sk, sk ** 2 * (V["meas"][ell] - V["err"][ell]),
                        sk ** 2 * (V["meas"][ell] + V["err"][ell]),
                        color="0.82", lw=0, zorder=1)
        ax.plot(sk, sk ** 2 * V["meas"][ell], "o", ms=2.6, color="k", zorder=5,
                label="measured (all env.)")
        ax.plot(sk, sk ** 2 * V["tot"][ell], "-", color="k", lw=1.5, zorder=4,
                label="total mixture")
        for q in range(V["nslice"]):
            ax.plot(sk, sk ** 2 * V["mp"][ell][q], color=vcol[q], lw=1.6,
                    zorder=3)
        ax.axhline(0, color="0.6", lw=0.5)

    # ── row 1: full-2PCF DSC split ─────────────────────────────────────────
    gcol = _pct_colours(G["nq"])
    s = G["s"]
    for col, ell in enumerate((0, 2)):
        ax = axes[1, col]
        for q in range(G["nq"]):
            qc = G["q"][q]
            ax.plot(s, s ** 2 * qc["meas"][ell], "o", ms=2.4, color=gcol[q],
                    zorder=3)
            ax.plot(s, s ** 2 * qc["nig"][ell], "-", color=gcol[q], lw=1.6,
                    zorder=4)
        ax.axhline(0, color="0.6", lw=0.5)
        # legend proxies (points = measured, line = NIG SM)
        if col == 0:
            ax.plot([], [], "o", ms=4, color="0.35", label="measured CCF")
            ax.plot([], [], "-", color="0.35", lw=1.6, label="NIG SM")

    # ── cosmetics ──────────────────────────────────────────────────────────
    row_lab = ["velocity-only split\n" r"(shared $\xi_R$, slice $\mathcal{P}(v)$)",
               "full-2PCF DSC split\n" r"(own $\xi_R^{q}$ + own moments)"]
    for row in range(2):
        for col, ell in enumerate((0, 2)):
            ax = axes[row, col]
            ax.set_xscale("log")
            ax.set_xlim(*ROW_XLIM[row])
            ax.set_xticks(ROW_XT[row])
            ax.set_xticklabels([str(t) for t in ROW_XT[row]])
            ax.minorticks_off()
            ax.grid(alpha=0.15, lw=0.5)
            if row == 0:
                ax.set_title(rf"$\ell={ell}$", fontsize=12)
            ax.set_xlabel(r"$s$  $[\mathrm{Mpc}/h]$")
            if col == 0:
                ax.set_ylabel(row_lab[row] + "\n\n"
                              rf"$s^2\,\xi_{{{ell}}}(s)$  $[(\mathrm{{Mpc}}/h)^2]$",
                              fontsize=10)
            else:
                ax.set_ylabel(rf"$s^2\,\xi_{{{ell}}}(s)$  $[(\mathrm{{Mpc}}/h)^2]$")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    axes[1, 0].legend(fontsize=8, loc="lower left")

    fig.suptitle("Density split, two ways, through liulu -- AbacusSummit c000 "
                 rf"($\log_{{10}}M\geq13$, $z=0.2$, {G['nb']} boxes): "
                 "velocity-only vs full-2PCF (Paillas+21 DSC)", fontsize=11.5)
    # reserve the right strip, then a dedicated colourbar axes (shared
    # percentile axis for both splits) so it never overlaps the ell=2 column
    fig.tight_layout(rect=[0, 0, 0.91, 0.96])
    sm = ScalarMappable(norm=Normalize(0, 1), cmap=plt.cm.coolwarm)
    sm.set_array([])
    cax = fig.add_axes([0.925, 0.10, 0.014, 0.80])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("density percentile  (underdense $\\to$ overdense)")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved {out_pdf}")
    print(f"  velocity-split source: {V['src']}  ({V['nslice']} slices)")
    print(f"  DSC: {G['nq']} quintiles, {G['nb']} boxes")
    # quantify the dynamic-range contrast (the figure's point): the full
    # peak-to-trough range of s^2 xi_0 across ALL environments and s
    vstack = np.stack([sk ** 2 * V["mp"][0][q] for q in range(V["nslice"])])
    gstack = np.stack([s ** 2 * G["q"][q]["meas"][0] for q in range(G["nq"])])
    vlo, vhi = np.nanmin(vstack), np.nanmax(vstack)
    glo, ghi = np.nanmin(gstack), np.nanmax(gstack)
    print(f"  s^2 xi_0 range across env [(Mpc/h)^2]:")
    print(f"    velocity-only split: [{vlo:7.1f}, {vhi:7.1f}]  "
          f"(range {vhi - vlo:.0f}, {'all positive' if vlo > -1 else 'sign change'})")
    print(f"    full-2PCF DSC split: [{glo:7.1f}, {ghi:7.1f}]  "
          f"(range {ghi - glo:.0f}, {'all positive' if glo > -1 else 'exclusion->clustering'})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outbase", default="data/measurements/dsc_c000_z0p2_M13p0")
    ap.add_argument("--out", default="plots/dsc_vs_velmix.pdf")
    a = ap.parse_args()
    plot(a.outbase, a.out)
