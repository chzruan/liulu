"""Does the (NIG) streaming model perform better on a NARROW halo-mass bin
than on the corresponding mass-threshold sample?  (AbacusSummit c000, z=0.2.)

Motivation: a threshold sample is a pair-weighted MIXTURE over halo masses --
each mass pair contributes its own mean infall and dispersion, so the mixture
PDF is more leptokurtic than any single-mass component (the environmental
superposition of the report, with mass as an explicit mixing variable). A
four-moment closure (NIG/skew-t) should therefore do better per narrow bin
than on the mixture -- the question that decides how to compose an HOD galaxy
model (per-mass-pair streaming, then sum pair counts; vs mixing moments and
running one streaming integral).

Measures, per phase and per sample (thresholds AND the bins between them):
real-space xi(r) (pair-weighted separations) to r=40 Mpc/h, redshift-space
multipoles to s~27, and PairVel moments on the converged small-r grid to r=40
-- the FoG/transition question needs no larger r, which makes this ~30x
cheaper than the production r=130 runs. The streaming comparison uses the
estimator-consistent pipeline (multipoles_binned) with y_max=40.

Run:  --phase N   to measure one phase (shard across processes; caches are
                  resumable, one npz per sample per box)
      (no args)   to aggregate the cached phases and print the comparison.
JULIA_NUM_THREADS=1 is forced (PyJulia finalizer race).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("JULIA_NUM_THREADS", "1")
sys.path.insert(0, "scripts")
sys.path.insert(0, "/cosma8/data/dp203/dc-ruan1/pairvel/python")
import warnings
warnings.simplefilter("ignore")

from pycorr import TwoPointCorrelationFunction

import measure_abacus as MA
import streaming_vs_abacus as SVA
from liulu import StreamingModel
from liulu.physics.real_space import TabulatedXi
from liulu.physics.pairwise_velocity import TabulatedMoments
from liulu.physics.velocity_pdf import GaussianPDF, SkewTPDF, NIGPDF
from liulu.numerics.extrapolation import extend_table

OUTBASE = "data/measurements/abacus_narrowbin"
PHASES = list(range(5))
Y_MAX = 40.0
LOS = "z"
ELLS = (0, 2, 4)
MOM_KEYS = MA.MOM_KEYS

# converged small-r grid (as measure_abacus), truncated at r=40
R_EDGES = np.unique(np.concatenate(
    [np.geomspace(0.3, 25.0, 44), np.arange(25.0, 40.001, 2.5)]))
S_EDGES = np.geomspace(1.0, 30.0, 15)
MU_EDGES = np.linspace(-1.0, 1.0, 201)

# (name, logM_lo, logM_hi or None=threshold)
SAMPLES = [("thr13p0", 13.0, None), ("bin13p0_13p5", 13.0, 13.5),
           ("thr13p5", 13.5, None), ("bin13p5_14p0", 13.5, 14.0)]


def sample_dir(name):
    return Path(f"{OUTBASE}_{name}")


def measure_phase(ph):
    todo = [s for s in SAMPLES
            if not (sample_dir(s[0]) / f"box_ph{ph:03d}.npz").is_file()]
    if not todo:
        print(f"ph{ph:03d}: all samples cached", flush=True)
        return
    t0 = time.time()
    pos, vel, m_sel, box, z, Om0, H0 = MA.load_halos_min(ph, 13.0)
    aH = MA.cosmo_aH(z, Om0, H0)
    lm = np.log10(m_sel)
    print(f"ph{ph:03d}: N(>=13)={len(pos):,} loaded ({time.time()-t0:.0f}s)",
          flush=True)
    from pairvel import compute_moments   # lazy Julia start
    for name, lo, hi in todo:
        sel = (lm >= lo) if hi is None else ((lm >= lo) & (lm < hi))
        p, v = pos[sel], vel[sel]
        t1 = time.time()
        res = TwoPointCorrelationFunction(
            mode="s", edges=(R_EDGES,), boxsize=box, los=LOS,
            position_type="xyz", data_positions1=MA.xyz(p))
        r_sep, xr = res(return_sep=True)
        ps = p.copy()
        ps[:, 2] = np.mod(p[:, 2] + v[:, 2] / aH, box)
        res = TwoPointCorrelationFunction(
            mode="smu", edges=(S_EDGES, MU_EDGES), boxsize=box, los=LOS,
            position_type="xyz", data_positions1=MA.xyz(ps))
        _, poles = res(ells=ELLS, return_sep=True)
        t2 = time.time()
        mom = compute_moments(p, v, R_EDGES, box)
        od = sample_dir(name)
        od.mkdir(parents=True, exist_ok=True)
        np.savez(od / f"box_ph{ph:03d}.npz",
                 xiR=np.asarray(xr, float), r_sep=np.asarray(r_sep, float),
                 xiS=np.asarray(poles, float), n=int(sel.sum()),
                 r_c=MA.geo_centres(R_EDGES), s_c=MA.geo_centres(S_EDGES),
                 r_edges=R_EDGES, s_edges=S_EDGES,
                 aH=aH, box=box, z=z, Om0=Om0, H0=H0,
                 logM_min=lo, logM_max=(np.nan if hi is None else hi),
                 **{f"mom_{k}": np.asarray(mom[k])
                    for k in ("npairs",) + MOM_KEYS})
        print(f"ph{ph:03d} {name}: N={int(sel.sum()):,} "
              f"(xi={t2-t1:.0f}s mom={time.time()-t2:.0f}s)", flush=True)


def build_inputs_ymax(r_c, s_max, xiR_avg, mom_avg, xi_r, y_max):
    """The validated assembly recipe with a configurable y_max."""
    c20, c02 = mom_avg["c20"], mom_avg["c02"]
    r_lo, r_hi = 1e-3, 1.02 * np.sqrt(float(s_max) ** 2 + y_max ** 2)
    vx = np.isfinite(xiR_avg) & (xiR_avg > -1 + 1e-12)
    xi_real = TabulatedXi(xi_r[vx], xiR_avg[vx], tail="power")
    valid = np.isfinite(c20) & (c20 > 0) & np.isfinite(c02) & (c02 > 0)
    rv = r_c[valid]

    def ext(col, high="edge"):
        return extend_table(rv, col[valid], r_lo, r_hi, low="edge", high=high)[1]
    rmom_e = extend_table(rv, c20[valid], r_lo, r_hi, high="rise")[0]
    c20s, c02s = ext(c20, "rise"), ext(c02, "rise")
    c20n, c02n = ext(c20, "edge"), ext(c02, "edge")
    with np.errstate(invalid="ignore", divide="ignore"):
        moments = TabulatedMoments(
            r_table=rmom_e, v_r=ext(mom_avg["m10"]),
            sigma_r=np.sqrt(c20s), sigma_t=np.sqrt(c02s),
            gamma_r=ext(mom_avg["c30"]) / c20n ** 1.5,
            kappa_r=ext(mom_avg["c40"]) / c20n ** 2 - 3.0,
            kappa_t=ext(mom_avg["c04"]) / c02n ** 2 - 3.0,
            c_12_table=ext(mom_avg["c12"]), c_22_table=ext(mom_avg["c22"]))
    return xi_real, moments


def compare():
    print(f"\n{'='*100}\nNarrow mass bin vs threshold, AbacusSummit c000 "
          f"({len(PHASES)} boxes, r<=40, y_max={Y_MAX:g}, bin-averaged)\n{'='*100}")
    for name, lo, hi in SAMPLES:
        xiR, xiS, moms, ns, meta = SVA.load_boxes(sample_dir(name),
                                                  phases=PHASES)
        nb = len(ns)
        xiS_avg = xiS.mean(0)
        mom_avg = SVA.weighted_mean_moments(moms)
        r_c, s_c = meta["r"], meta["s"]
        xi_real, mm = build_inputs_ymax(r_c, meta["s_edges"][-1], xiR.mean(0),
                                        mom_avg, meta["r_xi"], Y_MAX)
        preds = {}
        for tag, pdf in (("Gauss", GaussianPDF), ("SkewT", SkewTPDF),
                         ("NIG", NIGPDF)):
            preds[tag] = StreamingModel(
                xi_real, pdf(mm), aH=meta["aH"],
                y_max=Y_MAX).multipoles_binned(meta["s_edges"], ell_max=2)

        # mixing diagnostics: dispersion and kurtosis at small r
        sig = np.sqrt(mom_avg["c20"])
        kap = mom_avg["c40"] / mom_avg["c20"] ** 2 - 3.0
        m_r = (r_c >= 1) & (r_c <= 3)
        lab = f">= {lo}" if hi is None else f"[{lo}, {hi})"
        print(f"\n--- {name}  logM {lab}   N/box={ns.mean():,.0f} "
              f"nbar={ns.mean()/meta['box']**3:.2e}")
        print(f"    sigma_r(1-3 Mpc/h) = {sig[m_r].mean():.0f} km/s   "
              f"max kappa_r(r<5) = {np.nanmax(kap[r_c < 5]):.2f}")
        regions = {"FoG(<6)": s_c < 6, "quasi(6-25)": (s_c >= 6) & (s_c <= 25)}
        for ell, mi in ((0, 0), (2, 1)):
            meas = xiS_avg[mi]
            for tag in ("SkewT", "NIG"):
                with np.errstate(invalid="ignore", divide="ignore"):
                    fr = np.abs((preds[tag][ell] - meas) /
                                np.where(np.abs(meas) > 0, meas, np.nan))
                cells = "  ".join(f"{k}={np.nanmedian(fr[m]):6.1%}"
                                  for k, m in regions.items())
                print(f"    xi_{ell} {tag:6s} {cells}")
        with np.errstate(invalid="ignore", divide="ignore"):
            frn = (preds["NIG"][2] - xiS_avg[1]) / xiS_avg[1] * 100
        cols = " ".join(f"{s_c[i]:.1f}:{frn[i]:+6.1f}%" for i in range(9))
        print(f"    NIG xi2 per-bin: {cols}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=None)
    a = ap.parse_args()
    if a.phase is not None:
        measure_phase(a.phase)
    else:
        compare()
