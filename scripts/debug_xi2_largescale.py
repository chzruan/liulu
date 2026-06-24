"""Debug: why does the streaming-model xi_2 drift from the measurement at large s?

Builds the LCDM logM>=13 streaming model exactly as test_streaming_vs_halos.py,
then toggles, one at a time:
  (A) y_max integration limit (baseline-truncation anisotropy),
  (B) high-r extension of the velocity moments (edge-freeze vs physical taper),
and reports the large-s xi_2 residual against the measurement and against the
linear-Kaiser baseline.
"""

import numpy as np
import warnings
from astropy.cosmology import FlatLambdaCDM
from halocat.cosmology import get_cosmology

from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF, NIGPDF

warnings.simplefilter("ignore")

REDSHIFT = 0.25
R_EDGES = np.geomspace(0.5, 60.0, 25)
S_EDGES = np.geomspace(1.0, 50.0, 19)
MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")
OUTDIR = "data/measurements/halos_LCDM_imodel0"


def geo(e):
    return np.sqrt(e[:-1] * e[1:])


def load():
    xiR, xi0, xi2, mom = [], [], [], {k: [] for k in ("npairs",) + MOM_KEYS}
    for ib in range(1, 101):
        z = np.load(f"{OUTDIR}/box_{ib}.npz", allow_pickle=True)
        xiR.append(z["xiR"]); xi0.append(z["xiS"][0]); xi2.append(z["xiS"][1])
        for k in ("npairs",) + MOM_KEYS:
            mom[k].append(z[f"mom_{k}"])
    xiR = np.stack(xiR); xi0 = np.stack(xi0); xi2 = np.stack(xi2)
    w = np.stack(mom["npairs"]).astype(float)
    mavg = {}
    for k in MOM_KEYS:
        d = np.stack(mom[k]).astype(float); bad = ~np.isfinite(d)
        we = np.where(bad, 0.0, w); d = np.where(bad, 0.0, d)
        mavg[k] = (d * we).sum(0) / np.where(we.sum(0) > 0, we.sum(0), 1.0)
    return dict(r=geo(R_EDGES), s=geo(S_EDGES),
                xiR=xiR.mean(0),
                xi0=xi0.mean(0), xi0e=xi0.std(0, ddof=1) / 10.0,
                xi2=xi2.mean(0), xi2e=xi2.std(0, ddof=1) / 10.0, mom=mavg)


def extend(r, y, r_lo, r_hi, low, high, n=24):
    lo = y[0] if low == "edge" else float(low)
    rr, yy = [], []
    if r_lo < r[0]:
        rp = np.geomspace(r_lo, r[0], n + 1)[:-1]; rr.append(rp); yy.append(np.full_like(rp, lo))
    rr.append(r); yy.append(y)
    if r_hi > r[-1]:
        rp = np.geomspace(r[-1], r_hi, n + 1)[1:]; rr.append(rp)
        if high == "edge":
            yy.append(np.full_like(rp, y[-1]))
        elif high == "zero":
            yy.append(np.zeros_like(rp))
        elif high == "rise":
            # linear-in-r continuation of the local trend (last 4 points)
            sl = np.polyfit(r[-4:], y[-4:], 1)
            yy.append(np.maximum(sl[0] * rp + sl[1], y[-1]))
        elif high == "taper_r":
            # continue v_r ~ 1/r^2-ish decay from the last two points (smooth -> 0)
            yy.append(y[-1] * (r[-1] / rp) ** 2)
        else:
            yy.append(np.full_like(rp, float(high)))
    return np.concatenate(rr), np.concatenate(yy)


def build_inputs(d, r_hi, high_vr="edge", high_sig="edge", high_xi="zero"):
    m = d["mom"]
    c20, c02 = m["c20"], m["c02"]
    valid = (np.isfinite(d["xiR"]) & (d["xiR"] > -1 + 1e-12)
             & np.isfinite(c20) & (c20 > 0) & np.isfinite(c02) & (c02 > 0))
    rv = d["r"][valid]
    r_lo = 1e-3
    if high_xi == "power":
        # power-law tail fit to the last few positive points, then -> table
        xv = d["xiR"][valid]
        sl = np.polyfit(np.log(rv[-4:]), np.log(xv[-4:]), 1)
        rp_hi = np.geomspace(rv[-1], r_hi, 60)[1:]
        rxi = np.concatenate([np.geomspace(r_lo, rv[0], 24)[:-1], rv, rp_hi])
        xie = np.concatenate([np.full(23, xv[0]), xv,
                              np.exp(sl[1]) * rp_hi ** sl[0]])
        xi_real = TabulatedXi(rxi, xie)
    else:
        rxi, xie = extend(rv, d["xiR"][valid], r_lo, r_hi, "edge", "zero")
        xi_real = TabulatedXi(rxi, xie)

    rmom = extend(rv, c20[valid], r_lo, r_hi, "edge", high_sig)[0]

    def ext_sig(col):
        return extend(rv, col[valid], r_lo, r_hi, "edge", high_sig)[1]

    def ext_vr(col):
        return extend(rv, col[valid], r_lo, r_hi, "edge", high_vr)[1]

    def ext_e(col):  # higher moments: edge both ends
        return extend(rv, col[valid], r_lo, r_hi, "edge", "edge")[1]

    sr = np.sqrt(ext_sig(c20)); st = np.sqrt(ext_sig(c02))
    moments = TabulatedMoments(
        r_table=rmom, v_r=ext_vr(m["m10"]),
        sigma_r=sr, sigma_t=st,
        gamma_r=ext_e(m["c30"]) / ext_e(c20) ** 1.5,
        kappa_r=ext_e(m["c40"]) / ext_e(c20) ** 2 - 3.0,
        kappa_t=ext_e(m["c04"]) / ext_e(c02) ** 2 - 3.0,
        c_12_table=ext_e(m["c12"]), c_22_table=ext_e(m["c22"]))
    return xi_real, moments


def kaiser_xi2(d, beta=0.362):
    valid = np.isfinite(d["xiR"]) & (d["xiR"] > -1 + 1e-12)
    rv, xv = d["r"][valid], d["xiR"][valid]
    rr = np.concatenate([np.geomspace(1e-4, rv[0], 32)[:-1], rv,
                         np.geomspace(rv[-1], 200, 32)[1:]])
    xx = np.concatenate([np.full(31, xv[0]), xv, np.zeros(31)])
    xi = TabulatedXi(rr, xx)
    s = d["s"]; xis = xi(s); xibar = np.empty_like(s)
    for i, si in enumerate(s):
        g = np.geomspace(1e-4, si, 4000)
        xibar[i] = 3 / si**3 * np.trapezoid(xi(g) * g**2, g)
    return (4 * beta / 3 + 4 * beta**2 / 7) * (xis - xibar)


def run(d, label, xi_real, moments, aH, y_max, n_y, pdf="gauss"):
    P = GaussianPDF(moments) if pdf == "gauss" else NIGPDF(moments)
    mp = StreamingModel(xi_real, P, aH=aH, y_max=y_max, n_y=n_y).multipoles(d["s"], ell_max=4)
    return mp[2]


def run_full(d, xi_real, moments, aH, y_max, n_y, pdf="nig"):
    P = GaussianPDF(moments) if pdf == "gauss" else NIGPDF(moments)
    return StreamingModel(xi_real, P, aH=aH, y_max=y_max, n_y=n_y).multipoles(d["s"], ell_max=4)


def main():
    d = load()
    th = get_cosmology("LCDM", 0); Om0, h = float(th["Omega_m"]), float(th["h"])
    aH = (1 / 1.25) * FlatLambdaCDM(H0=100 * h, Om0=Om0).H(REDSHIFT).value / h
    s = d["s"]
    big = s > 12
    kx2 = kaiser_xi2(d)

    def report(tag, x2):
        fr = (x2 - d["xi2"]) / d["xi2"]
        print(f"  {tag:34s} " + " ".join(f"{v:6.1%}" for v in fr[big]))

    print(f"aH={aH:.2f}  s(>12 Mpc/h): " + " ".join(f"{si:6.1f}" for si in s[big]))
    print("\nfrac. residual (model - measured)/measured for xi_2:")
    report("MEASURED (ref=0)", d["xi2"])
    report("Kaiser (beta=0.362)", kx2)

    # baseline driver config
    xr, mom = build_inputs(d, r_hi=1.02 * np.sqrt(s.max()**2 + 120**2), high_vr="edge", high_sig="edge")
    report("SM Gauss  y_max=120 (driver)", run(d, "", xr, mom, aH, 120, 600))

    # (A) y_max sensitivity (baseline-truncation test)
    report("SM Gauss  y_max=200", run(d, "", xr, mom, aH, 200, 1000))
    report("SM Gauss  y_max=400", run(d, "", xr, mom, aH, 400, 2000))

    # (B) high-r moment extension
    xr2, mom2 = build_inputs(d, r_hi=1.02 * np.sqrt(s.max()**2 + 200**2),
                             high_vr="taper_r", high_sig="edge")
    report("SM Gauss  y200 + v_r taper->0", run(d, "", xr2, mom2, aH, 200, 1000))
    xr3, mom3 = build_inputs(d, r_hi=1.02 * np.sqrt(s.max()**2 + 200**2),
                             high_vr="zero", high_sig="edge")
    report("SM Gauss  y200 + v_r=0 beyond", run(d, "", xr3, mom3, aH, 200, 1000))

    # (C) xi(r) high-r tail: zero (driver) vs power-law extension
    xrp, momp = build_inputs(d, r_hi=1.02 * np.sqrt(s.max()**2 + 200**2),
                             high_vr="edge", high_sig="edge", high_xi="power")
    report("SM Gauss  y200 + xi power-tail", run(d, "", xrp, momp, aH, 200, 1000))

    # (D) dispersion high-r continuation (still rising at r_max): rise vs freeze
    xrs, moms_ = build_inputs(d, r_hi=1.02 * np.sqrt(s.max()**2 + 200**2),
                              high_vr="edge", high_sig="rise", high_xi="power")
    report("SM Gauss  y200 + xi-tail + sig-rise", run(d, "", xrs, moms_, aH, 200, 1000))

    # NIG baseline (the recommended default) for reference
    report("SM NIG    y_max=120 (driver)", run(d, "", xr, mom, aH, 120, 600, pdf="nig"))
    report("SM NIG    y200 + xi power-tail",
           run(d, "", xrp, momp, aH, 200, 1000, pdf="nig"))
    report("SM NIG    y200 + xi-tail + sig-rise",
           run(d, "", xrs, moms_, aH, 200, 1000, pdf="nig"))

    # ── full-range significance: NIG driver, both multipoles, in n-sigma ──
    mp = run_full(d, xr, mom, aH, 120, 600, pdf="nig")
    print("\nNIG driver vs measured, FULL s range:")
    print("  s[Mpc/h] :" + " ".join(f"{si:6.1f}" for si in s))
    for ell, key, ekey in ((0, "xi0", "xi0e"), (2, "xi2", "xi2e")):
        fr = (mp[ell] - d[key]) / d[key]
        ns = (mp[ell] - d[key]) / d[ekey]
        print(f"  xi{ell} frac :" + " ".join(f"{v:6.1%}" for v in fr))
        print(f"  xi{ell} nsig :" + " ".join(f"{v:6.1f}" for v in ns))

    # ── summary figure ────────────────────────────────────────────────
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mp_fix = run_full(d, xrs, moms_, aH, 200, 1000, pdf="nig")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[2, 1], sharex=True)
    a1.errorbar(s, s**2 * d["xi2"], yerr=s**2 * d["xi2e"], fmt="o", ms=4, capsize=2,
                color="C0", label="measured (halos)", zorder=4)
    a1.plot(s, s**2 * kx2, "-.", color="0.5", lw=1.5, label=r"linear Kaiser ($\beta$=0.36)")
    a1.plot(s, s**2 * mp[2], "--", color="C3", lw=2, label="SM NIG (driver: $\\xi$→0, $\\sigma$ frozen)")
    a1.plot(s, s**2 * mp_fix[2], "-", color="C2", lw=2, label="SM NIG ($\\xi$ power-tail + $\\sigma$ rise)")
    a1.set_xscale("log"); a1.set_ylabel(r"$s^2\,\xi_2(s)$")
    a1.legend(fontsize=9); a1.set_title("Large-scale $\\xi_2$ drift: cause = input extension beyond measured $r$")
    for mod, c, lab in ((mp[2], "C3", "driver"), (mp_fix[2], "C2", "fixed")):
        a2.plot(s, (mod - d["xi2"]) / d["xi2"], "o-", ms=3, color=c, label=lab)
    a2.axhspan(-0.02, 0.02, color="0.85"); a2.axhline(0, color="k", lw=0.5)
    a2.set_xscale("log"); a2.set_ylim(-0.1, 0.1)
    a2.set_xlabel(r"$s$ [Mpc/$h$]"); a2.set_ylabel(r"$\Delta\xi_2/\xi_2$"); a2.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("plots/debug_xi2_largescale.pdf", bbox_inches="tight")
    print("\nSaved -> plots/debug_xi2_largescale.pdf")


if __name__ == "__main__":
    main()
