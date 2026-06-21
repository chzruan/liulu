"""Show the gain from a scale-dependent lambda(r) GHD over a constant lambda.

Left:  the calibrated lambda(r_par) at two r_perp slices vs the constant choices
       (NIG lambda=-1/2, and the best single lambda).
Right: the xi2 residual s^2(model - measured) for NIG, the best-constant-lambda
       GHD, and the scale-dependent lambda(r) GHD, with the +/- s^2 sigma band.
LCDM fiducial, imodel=0, log10M>=13, 100 boxes.
"""
import sys
import numpy as np
import warnings
warnings.simplefilter("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology

sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from liulu import StreamingModel
from liulu.physics.velocity_pdf import NIGPDF, TabulatedGHPDF, scale_dependent_lambda
from empirical_pdf_test import build_skewt_and_xi, DATA

Y = 120.0
th = get_cosmology("LCDM", 0); Om0, h = float(th["Omega_m"]), float(th["h"])
aH = (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(0.25).value / h
xi_real, mm = build_skewt_and_xi(aH, Y)
S = np.loadtxt(DATA / "xi_S024.dat"); s, x2, e2 = S[:, 0], S[:, 2], S[:, 5]
lt = np.load(DATA / "gh_lambda_table.npz"); rp_c, rpar_c, lam_grid = lt["rp_c"], lt["rpar_c"], lt["lam"]

mk = lambda pdf: StreamingModel(xi_real, pdf, aH=aH, y_max=Y).multipoles(s, ell_max=4)[2]
chi2 = lambda p: np.sum(((p - x2) / e2) ** 2) / len(s)

# NIG (constant lambda = -1/2)
nig = mk(NIGPDF(mm)); c_nig = chi2(nig)
# best single constant lambda
consts = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
const_chi = {L: chi2(mk(TabulatedGHPDF(mm, lam=L))) for L in consts}
Lbest = min(const_chi, key=const_chi.get)
xc = mk(TabulatedGHPDF(mm, lam=Lbest)); c_const = const_chi[Lbest]
# scale-dependent lambda(r)
lam_call = scale_dependent_lambda(rp_c, rpar_c, lam_grid, fill=-0.5)
xsd = mk(TabulatedGHPDF(mm, lam=lam_call)); c_sd = chi2(xsd)
print(f"xi2 chi2/ndof: NIG(lam=-0.5)={c_nig:.0f}  best-const(lam={Lbest})={c_const:.0f}  scale-dep lam(r)={c_sd:.0f}")
print("const scan:", {L: round(v) for L, v in const_chi.items()})

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))
# left: lambda(r_par) slices + constant lines
for ip, lab, col in [(np.argmin(np.abs(rp_c - 0.6)), r"$r_\perp\simeq0.6$", "C2"),
                     (np.argmin(np.abs(rp_c - 3.0)), r"$r_\perp\simeq3.0$", "C4")]:
    m = rpar_c <= 14
    axL.plot(rpar_c[m], lam_grid[ip][m], "-o", ms=3, color=col, label=lab)
axL.axhline(-0.5, ls=":", color="C0", label=r"NIG ($\lambda=-1/2$)")
axL.axhline(Lbest, ls="--", color="C3", label=rf"best const ($\lambda={Lbest}$)")
axL.set_xlabel(r"$r_\parallel\ [\mathrm{Mpc}/h]$"); axL.set_ylabel(r"calibrated $\lambda$")
axL.set_title(r"Calibrated $\lambda$ drifts with separation"); axL.legend(fontsize=9)
# right: xi2 residual
axR.fill_between(s, -s**2 * e2, s**2 * e2, color="0.85", zorder=0, label=r"$\pm s^2\sigma$")
axR.axhline(0, color="k", lw=0.6); axR.axvspan(3, 5.5, color="C3", alpha=0.07, zorder=-1)
axR.plot(s, s**2 * (nig - x2), ":",  color="C0", lw=1.8, label=rf"NIG $\lambda=-1/2$ ($\chi^2/N$={c_nig:.0f})")
axR.plot(s, s**2 * (xc - x2),  "--", color="C3", lw=1.8, label=rf"const $\lambda={Lbest}$ ($\chi^2/N$={c_const:.0f})")
axR.plot(s, s**2 * (xsd - x2), "-",  color="C2", lw=2.4, label=rf"scale-dep $\lambda(r)$ ($\chi^2/N$={c_sd:.0f})")
axR.set_xscale("log"); axR.set_xlim(s.min() * 0.9, s.max() * 1.1)
axR.set_xlabel(r"$s\ [\mathrm{Mpc}/h]$"); axR.set_ylabel(r"$s^2(\xi_2^{\rm model}-\xi_2^{\rm meas})$")
axR.set_title(r"$\xi_2$ residual: scale-dependent vs constant $\lambda$"); axR.legend(fontsize=9)
fig.suptitle("Scale-dependent vs constant GH shape (LCDM, log$_{10}M\\geq$13, 100 boxes)", fontsize=12)
fig.tight_layout()
fig.savefig("plots/lambda_improvement.pdf", bbox_inches="tight")
print("Saved plots/lambda_improvement.pdf")
