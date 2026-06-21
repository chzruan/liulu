"""Multi-mass panel: does the velocity-PDF ranking (Gaussian < skew-t < NIG)
hold across halo bias? Shows the quadrupole xi2 for four mass cuts (LCDM,
imodel=0, 100 boxes) -- the discriminating multipole -- for the three
calibration-free PDFs, with a residual row.

(NIG represents the GH family: the scale-dependent GHD overlaps it to plotting
precision and needs a per-sample lambda calibration, so it is omitted here.)
"""
import argparse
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
from massbin_summary import models_for

BOX = 1024.0
STYLE = [("Gaussian", 2, "C1", ":", 1.5), ("skew-t", 2, "C3", "--", 1.8),
         ("NIG (GH)", 2, "C0", "-", 2.0)]


def cuts_for(gravity):
    base = f"halos_{gravity}_imodel0"
    return [("12.5", f"{base}_M12p5"), ("13.0", base),
            ("13.5", f"{base}_M13p5"), ("14.0", f"{base}_M14p0")]


def mean_ndens(outdir):
    """Mean number density from the per-box caches."""
    ns = [int(np.load(f)["n"]) for f in sorted(Path("data/measurements", outdir).glob("box_*.npz"))]
    return np.mean(ns) / BOX ** 3 if ns else np.nan


def main(gravity):
    CUTS = cuts_for(gravity)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    for col, (lab, outdir) in enumerate(CUTS):
        ndens = f"{mean_ndens(outdir):.1e}".replace("e-0", r"\times10^{-") + "}"
        s, x2, e2, x0, e0, G, T, N = models_for(outdir)
        preds = {"Gaussian": G, "skew-t": T, "NIG (GH)": N}
        top, bot = axes[0, col], axes[1, col]
        top.errorbar(s, s**2 * x2, yerr=s**2 * e2, fmt="o", ms=3.5, capsize=2,
                     color="k", label="Measured", zorder=6)
        bot.fill_between(s, -s**2 * e2, s**2 * e2, color="0.8", zorder=0)
        bot.axhline(0, color="k", lw=0.6)
        bot.axvspan(3, 5.5, color="C3", alpha=0.07, zorder=-1)
        for name, _, c, ls, lw in STYLE:
            top.plot(s, s**2 * preds[name][2], ls, color=c, lw=lw, label=name)
            bot.plot(s, s**2 * (preds[name][2] - x2), ls, color=c, lw=lw)
        top.set_xscale("log"); bot.set_xscale("log")
        top.set_title(rf"$\log_{{10}}M\geq{lab}$" "\n" rf"$\bar n={ndens}$", fontsize=11)
        bot.set_xlabel(r"$s\ [\mathrm{Mpc}/h]$")
        bot.set_xlim(s.min() * 0.9, s.max() * 1.1)
        if col == 0:
            top.set_ylabel(r"$s^2\,\xi_2(s)\ [(\mathrm{Mpc}/h)^2]$")
            bot.set_ylabel(r"$s^2(\xi_2^{\rm model}-\xi_2^{\rm meas})$")
            top.legend(fontsize=9, loc="lower left")
    fig.suptitle(rf"Quadrupole vs velocity-PDF choice across halo bias "
                 rf"({gravity}, $z=0.25$, 100 boxes). Ranking Gaussian $<$ skew-t $<$ NIG "
                 rf"holds at all masses; at the rarest, shot-noise-limited sample they converge.",
                 fontsize=12)
    fig.tight_layout()
    out = f"plots/pdf_comparison_massbins_{gravity}.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gravity", default="LCDM", help="LCDM or fRn1")
    main(ap.parse_args().gravity)
