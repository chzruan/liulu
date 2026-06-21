"""Plot the result of calibrating lambda against the xi2 observable.

Reads <outdir>/xi2_lambda_fit.json produced by calibrate_gh_lambda_xi2.py
(run with --save) for several samples.

Left:  LCDM log10M>=13 -- xi2 residual s^2(model-meas) for NIG (lambda=-1/2),
       the best constant lambda, and the best xi2-calibrated scale-dependent
       lambda(r), with the +/- s^2 sigma band.
Right: per-sample xi2 chi^2/ndof for NIG / best-constant / best scale-dependent,
       i.e. does the observable-calibrated lambda(r) beat a constant, and does
       it generalise across bias and gravity?
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from calibrate_gh_lambda_xi2 import FORMS

MEAS = Path("data/measurements")
SAMPLES = [("LCDM 12.5", "halos_LCDM_imodel0_M12p5"), ("LCDM 13.0", "halos_LCDM_imodel0"),
           ("LCDM 13.5", "halos_LCDM_imodel0_M13p5"), ("LCDM 14.0", "halos_LCDM_imodel0_M14p0"),
           ("fRn1 13.0", "halos_fRn1_imodel0")]
SCALEDEP = [k for k in FORMS if k != "const"]


def load(outdir):
    fp = MEAS / outdir / "xi2_lambda_fit.json"
    return json.loads(fp.read_text()) if fp.is_file() else None


def best_scaledep(out):
    cands = [(k, out["fits"][k]) for k in SCALEDEP if k in out["fits"]]
    return min(cands, key=lambda kv: kv[1]["chi2_full"])


labels, c_nig, c_const, c_sd, sd_names = [], [], [], [], []
for lab, od in SAMPLES:
    out = load(od)
    if out is None:
        continue
    labels.append(lab)
    c_nig.append(out["baselines"]["NIG"]["chi2_full"])
    c_const.append(out["fits"]["const"]["chi2_full"])
    k, r = best_scaledep(out)
    c_sd.append(r["chi2_full"]); sd_names.append(k)

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))

# left panel: LCDM 13.0 residual
out = load("halos_LCDM_imodel0")
if out is not None:
    s = np.array(out["s"]); x2 = np.array(out["x2_meas"]); e2 = np.array(out["e2"])
    nig = np.array(out["baselines"]["NIG"]["x2"]); cn = out["baselines"]["NIG"]["chi2_full"]
    con = np.array(out["fits"]["const"]["x2"]); cc = out["fits"]["const"]["chi2_full"]
    cl = out["fits"]["const"]["params"][0]
    k, r = best_scaledep(out); sd = np.array(r["x2"]); cs = r["chi2_full"]
    axL.fill_between(s, -s**2 * e2, s**2 * e2, color="0.85", zorder=0, label=r"$\pm s^2\sigma$")
    axL.axhline(0, color="k", lw=0.6); axL.axvspan(3, 5.5, color="C3", alpha=0.07, zorder=-1)
    axL.plot(s, s**2 * (nig - x2), ":",  color="C0", lw=1.8, label=rf"NIG $\lambda=-1/2$ ($\chi^2/N$={cn:.0f})")
    axL.plot(s, s**2 * (con - x2), "--", color="C3", lw=1.8, label=rf"best const $\lambda={cl:.2f}$ ($\chi^2/N$={cc:.0f})")
    axL.plot(s, s**2 * (sd - x2),  "-",  color="C2", lw=2.4, label=rf"$\xi_2$-cal. $\lambda(r)$ [{k}] ($\chi^2/N$={cs:.0f})")
    axL.set_xscale("log"); axL.set_xlim(s.min() * 0.9, s.max() * 1.1)
    axL.set_xlabel(r"$s\ [\mathrm{Mpc}/h]$"); axL.set_ylabel(r"$s^2(\xi_2^{\rm model}-\xi_2^{\rm meas})$")
    axL.set_title(r"LCDM $\log_{10}M\geq13$: $\xi_2$ residual"); axL.legend(fontsize=9)

# right panel: per-sample chi2/ndof bars (log scale)
x = np.arange(len(labels)); w = 0.26
axR.bar(x - w, c_nig, w, color="C0", label=r"NIG ($\lambda=-1/2$)")
axR.bar(x,     c_const, w, color="C3", label=r"best constant $\lambda$")
axR.bar(x + w, c_sd, w, color="C2", label=r"$\xi_2$-calibrated $\lambda(r)$")
for xi, (cc, cs, nm) in enumerate(zip(c_const, c_sd, sd_names)):
    axR.annotate(nm, (xi + w, cs), textcoords="offset points", xytext=(0, 2),
                 ha="center", fontsize=7, rotation=90)
axR.set_yscale("log"); axR.set_xticks(x); axR.set_xticklabels(labels, rotation=20, fontsize=9)
axR.set_ylabel(r"$\xi_2\ \chi^2/\mathrm{ndof}$ (full range)")
axR.set_title(r"Observable-calibrated $\lambda(r)$ vs constant, across samples")
axR.legend(fontsize=9)

fig.suptitle(r"Calibrating the GH index $\lambda$ against $\xi_2$ (not the PDF shape)", fontsize=12)
fig.tight_layout()
fig.savefig("plots/lambda_xi2_calibration.pdf", bbox_inches="tight")
print("Saved plots/lambda_xi2_calibration.pdf")
print("\nsample        NIG   const  scale-dep(form)")
for lab, a, b, c, nm in zip(labels, c_nig, c_const, c_sd, sd_names):
    print(f"{lab:>10}  {a:6.0f} {b:6.0f}  {c:6.0f} ({nm})")
