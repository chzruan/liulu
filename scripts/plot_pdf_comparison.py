"""Plot the fiducial-cosmology (LCDM imodel=0, 100 boxes) redshift-space
multipoles for the four velocity-PDF choices: Gaussian, skew-t, NIG, and the
scale-dependent lambda(r) GHD, against the measurement.

Top row: s^2 xi_0, s^2 xi_2 with 100-box error bars and the four models.
Bottom row: residual s^2 (model - measured) with the +/- s^2 error band.
"""
import sys
from pathlib import Path
import numpy as np
import warnings
warnings.simplefilter("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from liulu import StreamingModel
from liulu.physics.velocity_pdf import (
    GaussianPDF, SkewTPDF, NIGPDF, TabulatedGHPDF, scale_dependent_lambda)
from empirical_pdf_test import build_skewt_and_xi, DATA, S_EDGES

Y_MAX = 120.0


def main():
    th = get_cosmology("LCDM", 0); Om0, h = float(th["Omega_m"]), float(th["h"])
    aH = (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(0.25).value / h
    xi_real, mm = build_skewt_and_xi(aH, Y_MAX)

    S = np.loadtxt(DATA / "xi_S024.dat")
    s = S[:, 0]
    x0, x2 = S[:, 1], S[:, 2]
    e0, e2 = S[:, 4], S[:, 5]

    lt = np.load(DATA / "gh_lambda_table.npz")
    lam_call = scale_dependent_lambda(lt["rp_c"], lt["rpar_c"], lt["lam"], fill=-0.5)

    # bin-averaged over the measurement's s bins (estimator-consistent)
    mk = lambda pdf: StreamingModel(xi_real, pdf, aH=aH,
                                    y_max=Y_MAX).multipoles_binned(S_EDGES, ell_max=4)
    models = {
        "Gaussian":        (mk(GaussianPDF(mm)),                       "C1", ":",  1.5),
        "skew-t":          (mk(SkewTPDF(mm)),                          "C3", "--", 1.8),
        "NIG (GH, λ=−½)": (mk(NIGPDF(mm)),                              "C0", "-",  2.0),
        "scale-dep GHD λ(r)": (mk(TabulatedGHPDF(mm, lam=lam_call)),       "C2", "-",  2.2),
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for col, (ell, idx, meas, err) in enumerate([(0, 0, x0, e0), (2, 2, x2, e2)]):
        top, bot = axes[0, col], axes[1, col]
        top.errorbar(s, s**2 * meas, yerr=s**2 * err, fmt="o", ms=4, capsize=2,
                     color="k", label="Measured (100 boxes)", zorder=6)
        bot.fill_between(s, -s**2 * err, s**2 * err, color="0.8", zorder=0,
                         label=r"$\pm s^2\sigma$")
        bot.axhline(0, color="k", lw=0.6)
        for name, (mp, c, ls, lw) in models.items():
            top.plot(s, s**2 * mp[ell], ls, color=c, lw=lw, label=name)
            bot.plot(s, s**2 * (mp[ell] - meas), ls, color=c, lw=lw)
        top.set_xscale("log")
        top.set_ylabel(rf"$s^2\,\xi_{{{ell}}}(s)\ \ [(\mathrm{{Mpc}}/h)^2]$")
        top.set_title(rf"$\ell={ell}$")
        bot.set_xscale("log")
        bot.set_xlabel(r"$s\ [\mathrm{Mpc}/h]$")
        bot.set_ylabel(rf"$s^2(\xi_{{{ell}}}^{{\rm model}}-\xi_{{{ell}}}^{{\rm meas}})$")
        if col == 1:
            bot.axvspan(3, 5.5, color="C3", alpha=0.07, zorder=-1)  # the dip
        bot.set_xlim(s.min() * 0.9, s.max() * 1.1)   # trim empty low-s range
    axes[0, 0].legend(fontsize=9, loc="best")
    fig.suptitle("Fiducial LCDM (imodel=0, z=0.25, log$_{10}M\\geq$13, 100 boxes): "
                 "streaming model vs velocity-PDF choice", fontsize=13)
    fig.tight_layout()
    out = "plots/pdf_comparison_fiducial.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
