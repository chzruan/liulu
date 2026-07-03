"""Figure: why the small-s quadrupole differs between AbacusSummit and
DEGRACE/GLAM (report figs/abacus_vs_degrace_fog.pdf).

Left: radial pairwise-velocity dispersion sigma_r(r) -- AbacusSummit is
~1.3-2.3x larger at small r. Middle: radial excess kurtosis kappa_r(r) -- more
leptokurtic on AbacusSummit. Right: the small-scale quadrupole xi_2(s),
measurement (points) and the NIG streaming model (lines, s^2-weighted
bin-averaged like the estimator). The stronger AbacusSummit FoG flips xi_2
positive at s <~ 5 Mpc/h; the model -- fed only xi(r) and the velocity
moments -- reproduces the sign of each simulation independently.

Inputs: the per-box caches of measure_abacus.py (fine grid) and
test_streaming_vs_halos.py (100 boxes).
"""
import sys
from pathlib import Path
import numpy as np
import warnings
warnings.simplefilter("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
import streaming_vs_abacus as SVA
from massbin_summary import models_for

ABACUS_DIR = "data/measurements/abacus_c000_z0p2_fine_M13p0"
S_SHOW = 10.0


def main():
    # ── Abacus (fine grid, 25 boxes) ─────────────────────────────────
    xiR, xiS, moms, ns, meta = SVA.load_boxes(ABACUS_DIR)
    nb = len(ns)
    mom_ab = SVA.weighted_mean_moments(moms)
    r_ab = meta["r"]
    sig_ab = np.sqrt(mom_ab["c20"])
    kap_ab = mom_ab["c40"] / mom_ab["c20"] ** 2 - 3.0
    s_ab = meta["s"]
    x2_ab = xiS.mean(0)[1]
    e2_ab = xiS.std(0, ddof=1)[1] / np.sqrt(nb)
    preds_ab = SVA.build_models(r_ab, meta["s_edges"], xiR.mean(0), mom_ab,
                                meta["aH"], xi_r=meta["r_xi"])

    # ── DEGRACE (100 boxes, aggregate files + binavg NIG prediction) ──
    s_dg, x2_dg, e2_dg, _, _, _, _, nig_dg = models_for("halos_LCDM_imodel0")
    M = np.loadtxt(Path("data/measurements/halos_LCDM_imodel0") / "velmom.csv")
    r_dg = M[:, 0]
    c20_dg, c40_dg = M[:, 2], M[:, 6]
    sig_dg = np.sqrt(c20_dg)
    kap_dg = c40_dg / c20_dg ** 2 - 3.0

    # ── figure ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    a0, a1, a2 = axes
    a0.plot(r_ab, sig_ab, "-", color="C3", lw=2, label="AbacusSummit c000 ($z=0.2$)")
    a0.plot(r_dg, sig_dg, "-", color="C0", lw=2, label="DEGRACE/GLAM ($z=0.25$)")
    a0.set_xscale("log"); a0.set_xlim(0.3, 60)
    a0.set_xlabel(r"$r$ [Mpc/$h$]"); a0.set_ylabel(r"$\sigma_r(r)$ [km/s]")
    a0.set_title("radial dispersion"); a0.legend(fontsize=9)

    a1.plot(r_ab, kap_ab, "-", color="C3", lw=2)
    a1.plot(r_dg, kap_dg, "-", color="C0", lw=2)
    a1.set_xscale("log"); a1.set_xlim(0.3, 60)
    a1.axhline(0, color="k", lw=0.5)
    a1.set_xlabel(r"$r$ [Mpc/$h$]"); a1.set_ylabel(r"$\kappa_r(r)$")
    a1.set_title("radial excess kurtosis")

    mab = s_ab <= S_SHOW
    mdg = s_dg <= S_SHOW
    a2.errorbar(s_ab[mab], s_ab[mab] ** 2 * x2_ab[mab],
                yerr=s_ab[mab] ** 2 * e2_ab[mab], fmt="o", ms=4, capsize=2,
                color="C3", label="Abacus meas", zorder=3)
    a2.plot(s_ab[mab], s_ab[mab] ** 2 * preds_ab["NIG"][2][mab], "-",
            color="C3", lw=2, label="Abacus NIG SM")
    a2.errorbar(s_dg[mdg], s_dg[mdg] ** 2 * x2_dg[mdg],
                yerr=s_dg[mdg] ** 2 * e2_dg[mdg], fmt="s", ms=4, capsize=2,
                color="C0", label="DEGRACE meas", zorder=3)
    a2.plot(s_dg[mdg], s_dg[mdg] ** 2 * nig_dg[2][mdg], "-",
            color="C0", lw=2, label="DEGRACE NIG SM")
    a2.axhline(0, color="k", lw=0.5)
    a2.set_xscale("log")
    a2.set_xlabel(r"$s$ [Mpc/$h$]"); a2.set_ylabel(r"$s^2\,\xi_2(s)$")
    a2.set_title("small-scale quadrupole (bin-averaged model)")
    a2.legend(fontsize=8)

    fig.suptitle(r"AbacusSummit vs DEGRACE, $\log_{10}M\geq13$: a stronger, more "
                 r"leptokurtic FoG flips the small-$s$ $\xi_2$ positive; the model "
                 r"tracks each sign", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = "plots/abacus_vs_degrace_fog.pdf"
    Path("plots").mkdir(exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
