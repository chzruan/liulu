"""Linear-Kaiser check: from what scales does the Kaiser/Hamilton limit
reproduce the measured halo monopole and quadrupole?

Background
----------
The streaming model should reduce to the linear Kaiser prediction on large
scales. In configuration space (Hamilton 1992), for a real-space tracer
correlation xi(r) and beta = f / b,

    xi_0^s(s) = (1 + 2 beta/3 + beta^2/5) xi(s)
    xi_2^s(s) = (4 beta/3 + 4 beta^2/7) [xi(s) - xibar(s)]
    xi_4^s(s) = (8 beta^2/35) [xi(s) + 5/2 xibar(s) - 7/2 xibarbar(s)]

with the volume averages

    xibar(s)    = (3 / s^3) int_0^s xi(r) r^2 dr
    xibarbar(s) = (5 / s^5) int_0^s xi(r) r^4 dr.

Both the monopole and quadrupole amplitudes depend on the *single* parameter
beta, so a joint fit is a genuine consistency test of the Kaiser limit.

This script
-----------
For each measured sample it
  1. averages xi(r), xi_0(s), xi_2(s) over the 100 boxes (matching
     test_streaming_vs_halos.py: simple mean, error = std/sqrt(N)),
  2. builds the Kaiser templates from the *measured* (nonlinear) xi(r) using
     liulu's own log-log TabulatedXi interpolant for the xibar integrals,
  3. fits beta jointly to (xi_0, xi_2) on large scales (s >= S_ANCHOR),
  4. with that beta fixed, walks inward to find the smallest scale at which
     Kaiser still matches the measurement within the stated tolerance,
  5. prints a per-sample table and writes a diagnostic figure.

It reads only the cached measurements and modifies nothing else.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology
from liulu.physics.real_space import TabulatedXi

REDSHIFT = 0.25
# bin edges used by test_streaming_vs_halos.py
R_EDGES = np.geomspace(0.5, 60.0, 25)
S_EDGES = np.geomspace(1.0, 50.0, 19)
ELLS = (0, 2, 4)

# scale (Mpc/h) above which we *assume* Kaiser holds and anchor the beta fit
S_ANCHOR = 20.0
# accuracy tolerances defining "Kaiser reproduces the data".  With 100 boxes the
# statistical errors are ~sub-percent, so a 2-sigma gate is meaningless (a 1.5%
# bias is many sigma); the meaningful question is the *accuracy* floor, so the
# convergence scale is defined by a fractional-residual tolerance instead.
FRAC_TOL_TIGHT = 0.02   # 2%
FRAC_TOL_LOOSE = 0.05   # 5%


def geo_centres(edges):
    return np.sqrt(edges[:-1] * edges[1:])


def growth_rate(gravity):
    th = get_cosmology(gravity, 0)
    Om0, h = float(th["Omega_m"]), float(th["h"])
    Omz = Om0 * (1 + REDSHIFT) ** 3 / FlatLambdaCDM(H0=100 * h, Om0=Om0).efunc(REDSHIFT) ** 2
    return Omz ** 0.55, Om0, h


def load_sample(outdir, box_ids):
    """Mean +/- std/sqrt(N) of xi(r), xi_0(s), xi_2(s) over the boxes."""
    xiR, xiS = [], []
    for ib in box_ids:
        z = np.load(Path(outdir) / f"box_{ib}.npz", allow_pickle=True)
        xiR.append(z["xiR"]); xiS.append(z["xiS"])
    xiR = np.stack(xiR); xiS = np.stack(xiS)
    n = len(box_ids)
    return {
        "r": geo_centres(R_EDGES),
        "s": geo_centres(S_EDGES),
        "xiR": xiR.mean(0), "xiR_err": xiR.std(0, ddof=1) / np.sqrt(n),
        "xi0": xiS[:, 0].mean(0), "xi0_err": xiS[:, 0].std(0, ddof=1) / np.sqrt(n),
        "xi2": xiS[:, 1].mean(0), "xi2_err": xiS[:, 1].std(0, ddof=1) / np.sqrt(n),
        "n_boxes": n,
    }


def build_xi_real(r, xiR):
    """liulu's log-log TabulatedXi, edge-extended exactly as the SM driver."""
    valid = np.isfinite(xiR) & (xiR > -1 + 1e-12)
    rv, xv = r[valid], xiR[valid]
    # edge below r_min, -> 0 above r_max (same policy as test_streaming_vs_halos)
    r_lo, r_hi = 1e-4, 200.0
    rp_lo = np.geomspace(r_lo, rv[0], 32)[:-1]
    rp_hi = np.geomspace(rv[-1], r_hi, 32)[1:]
    rr = np.concatenate([rp_lo, rv, rp_hi])
    xx = np.concatenate([np.full_like(rp_lo, xv[0]), xv, np.zeros_like(rp_hi)])
    return TabulatedXi(rr, xx)


def xibar_integrals(xi_real, s):
    """xibar(s) and xibarbar(s) via dense log-grid quadrature from 0 to s."""
    xibar = np.empty_like(s)
    xibarbar = np.empty_like(s)
    for i, si in enumerate(s):
        rr = np.geomspace(1e-4, si, 4000)
        xr = xi_real(rr)
        xibar[i] = 3.0 / si ** 3 * np.trapezoid(xr * rr ** 2, rr)
        xibarbar[i] = 5.0 / si ** 5 * np.trapezoid(xr * rr ** 4, rr)
    return xibar, xibarbar


def kaiser_multipoles(beta, xi_s, xibar, xibarbar):
    k0 = (1.0 + 2.0 * beta / 3.0 + beta ** 2 / 5.0) * xi_s
    k2 = (4.0 * beta / 3.0 + 4.0 * beta ** 2 / 7.0) * (xi_s - xibar)
    k4 = (8.0 * beta ** 2 / 35.0) * (xi_s + 2.5 * xibar - 3.5 * xibarbar)
    return k0, k2, k4


def fit_beta(mask, xi_s, xibar, xibarbar, d, use=("xi0", "xi2")):
    """Joint chi^2 fit of beta over the masked s-bins."""
    def chi2(beta):
        k0, k2, _ = kaiser_multipoles(beta, xi_s, xibar, xibarbar)
        tot = 0.0
        if "xi0" in use:
            tot += np.sum(((k0[mask] - d["xi0"][mask]) / d["xi0_err"][mask]) ** 2)
        if "xi2" in use:
            tot += np.sum(((k2[mask] - d["xi2"][mask]) / d["xi2_err"][mask]) ** 2)
        return tot
    res = minimize_scalar(chi2, bounds=(0.01, 2.5), method="bounded")
    ndof = mask.sum() * len(use) - 1
    return res.x, res.fun / max(ndof, 1)


def analyse(name, gravity, outdir, box_ids):
    d = load_sample(outdir, box_ids)
    f, Om0, h = growth_rate(gravity)
    s = d["s"]
    xi_real = build_xi_real(d["r"], d["xiR"])
    xi_s = xi_real(s)
    xibar, xibarbar = xibar_integrals(xi_real, s)

    anchor = s >= S_ANCHOR
    # joint beta on large scales, plus mono-only / quad-only for an f/b cross-check
    beta_j, chi2_j = fit_beta(anchor, xi_s, xibar, xibarbar, d, use=("xi0", "xi2"))
    beta_0, _ = fit_beta(anchor, xi_s, xibar, xibarbar, d, use=("xi0",))
    beta_2, _ = fit_beta(anchor, xi_s, xibar, xibarbar, d, use=("xi2",))

    k0, k2, k4 = kaiser_multipoles(beta_j, xi_s, xibar, xibarbar)
    fr0 = (k0 - d["xi0"]) / d["xi0"]
    fr2 = (k2 - d["xi2"]) / d["xi2"]
    nsig0 = (k0 - d["xi0"]) / d["xi0_err"]
    nsig2 = (k2 - d["xi2"]) / d["xi2_err"]

    def conv_scale(tol):
        # smallest s at which BOTH multipoles stay within tol for all larger bins
        ok = (np.abs(fr0) < tol) & (np.abs(fr2) < tol)
        for i in range(len(s)):
            if ok[i:].all():
                return s[i]
        return np.nan

    return dict(name=name, d=d, f=f, beta_j=beta_j, beta_0=beta_0, beta_2=beta_2,
                chi2_j=chi2_j, b=f / beta_j, xi_s=xi_s, xibar=xibar,
                k0=k0, k2=k2, k4=k4, fr0=fr0, fr2=fr2, nsig0=nsig0, nsig2=nsig2,
                s_tight=conv_scale(FRAC_TOL_TIGHT), s_loose=conv_scale(FRAC_TOL_LOOSE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boxes", type=int, default=100)
    ap.add_argument("--out", default="plots/kaiser_multipole_check.pdf")
    args = ap.parse_args()
    box_ids = list(range(1, args.n_boxes + 1))

    base = "data/measurements"
    samples = [
        ("LCDM  logM>=13.0", "LCDM", f"{base}/halos_LCDM_imodel0"),
        ("LCDM  logM>=13.5", "LCDM", f"{base}/halos_LCDM_imodel0_M13p5"),
        ("LCDM  logM>=14.0", "LCDM", f"{base}/halos_LCDM_imodel0_M14p0"),
        ("fRn1  logM>=13.0", "fRn1", f"{base}/halos_fRn1_imodel0"),
    ]

    results = [analyse(nm, g, od, box_ids) for nm, g, od in samples]

    # ── printed summary ───────────────────────────────────────────────
    def fmt(x):
        return f"{x:.1f}" if np.isfinite(x) else ">50"
    print(f"\nLinear-Kaiser consistency (beta fit jointly to xi0,xi2 on s >= "
          f"{S_ANCHOR:.0f} Mpc/h; f_GR(z={REDSHIFT})={results[0]['f']:.3f})")
    print("s_K(x%) = smallest s above which BOTH xi0 and xi2 stay within x% for all larger bins\n")
    print(f"{'sample':18s} {'beta_joint':>10s} {'beta(xi0)':>9s} {'beta(xi2)':>9s} "
          f"{'b=f/beta':>9s} {'chi2/dof':>9s} {'s_K(2%)':>8s} {'s_K(5%)':>8s}")
    for R in results:
        print(f"{R['name']:18s} {R['beta_j']:10.3f} {R['beta_0']:9.3f} {R['beta_2']:9.3f} "
              f"{R['b']:9.2f} {R['chi2_j']:9.1f} {fmt(R['s_tight']):>8s} {fmt(R['s_loose']):>8s}")

    s = results[0]["d"]["s"]
    for lab, key in (("monopole xi0", "fr0"), ("quadrupole xi2", "fr2")):
        print(f"\nPer-scale {lab} frac. residual (Kaiser-meas)/meas, joint beta:")
        print("  s[Mpc/h]:  " + " ".join(f"{si:5.1f}" for si in s))
        for R in results:
            print(f"  {R['name'][:16]:16s}" + " ".join(f"{v:5.1%}" for v in R[key]))

    # ── figure: rows = samples, cols = (s^2 xi0, s^2 xi2, frac resid) ──
    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(15, 3.3 * n), squeeze=False)
    for row, R in enumerate(results):
        d = R["d"]; s = d["s"]
        axL, axM, axR = axes[row]
        # monopole
        axL.errorbar(s, s**2 * d["xi0"], yerr=s**2 * d["xi0_err"], fmt="o", ms=4,
                     capsize=2, color="C0", label="measured", zorder=3)
        axL.plot(s, s**2 * R["k0"], "-", lw=2, color="C3",
                 label=fr"Kaiser ($\beta$={R['beta_j']:.2f})")
        axL.set_ylabel(r"$s^2\xi_0$")
        axL.set_title(R["name"] + r"  ($\ell=0$)")
        # quadrupole
        axM.errorbar(s, s**2 * d["xi2"], yerr=s**2 * d["xi2_err"], fmt="o", ms=4,
                     capsize=2, color="C0", label="measured", zorder=3)
        axM.plot(s, s**2 * R["k2"], "-", lw=2, color="C3", label="Kaiser")
        axM.set_ylabel(r"$s^2\xi_2$"); axM.set_title(r"$\ell=2$")
        # fractional residuals for both multipoles
        axR.axhspan(-FRAC_TOL_LOOSE, FRAC_TOL_LOOSE, color="0.88", label="|frac|<5%")
        axR.axhspan(-FRAC_TOL_TIGHT, FRAC_TOL_TIGHT, color="0.75")
        axR.plot(s, R["fr0"], "o-", color="C3", ms=3, label=r"$\Delta\xi_0/\xi_0$")
        axR.plot(s, R["fr2"], "s-", color="C4", ms=3, label=r"$\Delta\xi_2/\xi_2$")
        axR.axhline(0, color="k", lw=0.5)
        if np.isfinite(R["s_loose"]):
            for ax in (axL, axM, axR):
                ax.axvline(R["s_loose"], color="C2", ls="--", lw=1.2)
            axR.text(0.97, 0.06, fr"$s_{{5\%}}\approx${R['s_loose']:.0f} Mpc/$h$",
                     transform=axR.transAxes, ha="right", color="C2")
        axR.set_ylim(-0.3, 0.3); axR.set_ylabel("frac. resid.")
        axR.set_title(r"residuals")
        for ax in (axL, axM, axR):
            ax.set_xscale("log"); ax.set_xlabel(r"$s$ [Mpc/$h$]")
            ax.axvline(S_ANCHOR, color="0.6", ls=":", lw=1)
        if row == 0:
            axL.legend(fontsize=8); axM.legend(fontsize=8); axR.legend(fontsize=8)
    fig.suptitle("Linear-Kaiser limit vs measured halo multipoles "
                 f"(z={REDSHIFT}, {results[0]['d']['n_boxes']} boxes)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    Path("plots").mkdir(exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
