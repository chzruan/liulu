"""Empirical-PDF identity test on AbacusSummit c000 (the Abacus twin of
scripts/empirical_pdf_test.py).

The streaming equation is exact given the true pair-conditional PDF, so running
the empirically measured P(v_los | r_perp, r_par) through the identical
integral must reproduce the SAME boxes' measured multipoles up to histogram
statistics -- any residual a parametric PDF leaves on top of that is its
four-moment-closure error, and anything the empirical PDF itself misses would
be a numerics/geometry defect.

Result (2 boxes, default cylinder, ~3.6e7 pairs): the empirical PDF reproduces
xi0 to <~1% and xi2 to a few percent down to s~1.1 Mpc/h -- where NIG is off
by +61%/+37% (xi2 at s=1.1/1.4). The deep-FoG failure of the parametric models
is therefore entirely the four-moment closure, not the framework or its
numerics.

The cylinder geometry is configurable: --rp_max 15 --rpar_max 40 --s_max 10.5
extends the attribution through the FoG -> quasi-linear transition (s~6-10),
at ~2.5x the pair count.

Method: periodic cKDTree pair enumeration on the reduced halo catalogues,
histogram H[r_perp, r_par, v_los] in a cylinder (|v|<4500 km/s -- wider than
DEGRACE's 3000 because the Abacus FoG is stronger), wrapped by the edge-padded
EmpiricalPDF of empirical_pdf_test. The model multipoles are s^2-weighted bin
averages (multipoles_binned) and use the same-box xi(r) + PairVel moments from
the fine-grid caches, with y_max = rpar_max for every PDF (the histogram only
covers |y| < rpar_max).

Also cross-checks the PairVel -> LOS-projection moments against the
histogram's own moments (independent validation of the moment pipeline;
they agree to ~1-2%).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "scripts")
import warnings
warnings.simplefilter("ignore")

import measure_abacus as MA
import streaming_vs_abacus as SVA
from empirical_pdf_test import EmpiricalPDF
from liulu import StreamingModel
from liulu.physics.velocity_pdf import SkewTPDF, GaussianPDF, NIGPDF

VMAX, DV = 4500.0, 15.0
DRP, DRPAR = 0.5, 0.5
CHUNK = 20_000_000


def accumulate(phases, logM_min, rp_max, rpar_max, edges):
    """Histogram LOS pairwise velocities over real-space pairs, all phases."""
    rp_edges, rpar_edges, v_edges = edges
    H = np.zeros((len(rp_edges) - 1, len(rpar_edges) - 1, len(v_edges) - 1))
    r3d = float(np.sqrt(rp_max ** 2 + rpar_max ** 2))
    for ph in phases:
        t0 = time.time()
        pos, vel, m_sel, box, z, Om0, H0 = MA.load_halos_min(ph, logM_min)
        print(f"ph{ph:03d}: N={len(pos):,} loaded ({time.time()-t0:.0f}s)", flush=True)
        t1 = time.time()
        tree = cKDTree(pos, boxsize=box)
        pairs = tree.query_pairs(r3d, output_type="ndarray")
        kept = 0
        for k0 in range(0, len(pairs), CHUNK):     # chunked: bounds memory
            pi = pairs[k0:k0 + CHUNK]
            i, j = pi[:, 0], pi[:, 1]
            d = pos[i] - pos[j]
            d -= box * np.round(d / box)           # minimum image
            r_perp = np.sqrt(d[:, 0] ** 2 + d[:, 1] ** 2)
            dz = d[:, 2]
            dvz = (vel[i, 2] - vel[j, 2]) * np.sign(dz)   # r_par>=0 ordering
            m = (r_perp < rp_max) & (np.abs(dz) < rpar_max) & (np.abs(dvz) < VMAX)
            Hb, _ = np.histogramdd(
                np.column_stack([r_perp[m], np.abs(dz)[m], dvz[m]]),
                bins=(rp_edges, rpar_edges, v_edges))
            H += Hb
            kept += int(m.sum())
        print(f"  ph{ph:03d}: {len(pairs):,} pairs, {kept:,} in cylinder "
              f"({time.time()-t1:.0f}s)", flush=True)
        del pos, vel, tree, pairs
    return H


def main(outdir, phases, logM_min, rp_max, rpar_max, s_max):
    outdir = Path(outdir)
    rp_edges = np.arange(0, rp_max + 1e-9, DRP)
    rpar_edges = np.arange(0, rpar_max + 1e-9, DRPAR)
    v_edges = np.arange(-VMAX, VMAX + 1e-9, DV)
    rp_c = 0.5 * (rp_edges[:-1] + rp_edges[1:])
    rpar_c = 0.5 * (rpar_edges[:-1] + rpar_edges[1:])
    v_c = 0.5 * (v_edges[:-1] + v_edges[1:])

    tag = "-".join(f"{p:03d}" for p in phases)
    geom = "" if (rp_max, rpar_max) == (10.0, 30.0) else f"_rp{rp_max:g}_rpar{rpar_max:g}"
    cache = outdir / f"empirical_pdf_hist{geom}_ph{tag}.npz"
    # legacy cache (DRP=0.4 default geometry) from the first version
    legacy = outdir / f"empirical_pdf_hist_ph{tag}.npz"
    if cache.is_file():
        z = np.load(cache)
        H, rp_c, rpar_c, v_c = z["H"], z["rp_c"], z["rpar_c"], z["v_c"]
        print(f"loaded cached histogram ({int(H.sum()):,} pairs)")
    elif geom == "" and legacy.is_file():
        z = np.load(legacy)
        H, rp_c, rpar_c, v_c = z["H"], z["rp_c"], z["rpar_c"], z["v_c"]
        print(f"loaded legacy cached histogram ({int(H.sum()):,} pairs)")
    else:
        H = accumulate(phases, logM_min, rp_max, rpar_max,
                       (rp_edges, rpar_edges, v_edges))
        np.savez(cache, H=H, rp_c=rp_c, rpar_c=rpar_c, v_c=v_c)
    print(f"total pairs in cylinder = {int(H.sum()):,}")
    emp = EmpiricalPDF(H, rp_c, rpar_c, v_c, DV)

    # same-box inputs and multipoles from the per-box caches
    xiR, xiS, moms, ns, meta = SVA.load_boxes(outdir, phases=phases)
    xiS_avg = xiS.mean(0)
    mom_avg = SVA.weighted_mean_moments(moms)
    r_c, s_c, aH = meta["r"], meta["s"], meta["aH"]
    s_edges = meta["s_edges"]

    keep = s_c <= s_max          # stay interior to the r_perp<rp_max cylinder
    sk = s_c[keep]
    edges_keep = s_edges[: keep.sum() + 1]
    xi_real, mm = SVA.build_inputs(r_c, s_edges[-1], xiR.mean(0), mom_avg,
                                   meta["r_xi"])

    def binned(pdf):             # y_max = histogram extent, for every PDF
        return StreamingModel(xi_real, pdf, aH=aH, y_max=rpar_max,
                              n_y=1200).multipoles_binned(edges_keep, ell_max=4)
    mp = {"emp": binned(emp), "NIG": binned(NIGPDF(mm)),
          "SkewT": binned(SkewTPDF(mm)), "Gauss": binned(GaussianPDF(mm))}

    print(f"\naH={aH:.3f}  y_max={rpar_max}  phases={phases}  "
          f"cylinder rp<{rp_max}, rpar<{rpar_max}  (bin-averaged model multipoles)")
    print(f"\n{'s':>6} | {'xi0_meas':>9} {'emp':>9} {'NIG':>9} {'SkewT':>9} "
          f"| {'xi2_meas':>9} {'emp':>9} {'NIG':>9} {'SkewT':>9} {'Gauss':>9}")
    for i in range(len(sk)):
        print(f"{sk[i]:6.2f} | {xiS_avg[0][i]:9.4f} {mp['emp'][0][i]:9.4f} "
              f"{mp['NIG'][0][i]:9.4f} {mp['SkewT'][0][i]:9.4f} "
              f"| {xiS_avg[1][i]:9.4f} {mp['emp'][2][i]:9.4f} {mp['NIG'][2][i]:9.4f} "
              f"{mp['SkewT'][2][i]:9.4f} {mp['Gauss'][2][i]:9.4f}")
    for ell, mi in ((0, 0), (2, 1)):
        print(f"\nfrac resid xi_{ell} (pred-meas)/meas [%]:")
        print("   s:    " + " ".join(f"{s:>7.2f}" for s in sk))
        for t in ("emp", "NIG", "SkewT", "Gauss"):
            fr = (mp[t][ell] - xiS_avg[mi][: len(sk)]) / xiS_avg[mi][: len(sk)] * 100
            print(f"   {t:6s}" + " ".join(f"{x:7.1f}" for x in fr))

    # moment-pipeline cross-check: histogram moments vs PairVel + projection
    print("\n-- LOS-moment cross-check: histogram vs PairVel+projection --")
    st = SkewTPDF(mm)
    P = H / np.maximum(H.sum(axis=2, keepdims=True) * DV, 1e-300)
    print(f"{'rp':>5} {'rpar':>5} | {'mean_h':>8} {'mean_p':>8} | {'std_h':>7} {'std_p':>7} "
          f"| {'g1_h':>6} {'g1_p':>6} | {'g2_h':>6} {'g2_p':>6} | npairs")
    n_rp, n_rpar = len(rp_c), len(rpar_c)
    probe = [(2, 2), (2, n_rpar // 3), (5, 5), (n_rp // 2, 4),
             (n_rp // 2, 2 * n_rpar // 3), (4 * n_rp // 5, n_rpar // 3),
             (n_rp - 1, n_rpar - 1)]
    for (irp, irpar) in probe:
        rp, rpar = rp_c[irp], rpar_c[irpar]
        p, n = P[irp, irpar], H[irp, irpar].sum()
        if n < 100:
            continue
        m1 = (p * v_c).sum() * DV
        c2 = (p * (v_c - m1) ** 2).sum() * DV
        c3 = (p * (v_c - m1) ** 3).sum() * DV
        c4 = (p * (v_c - m1) ** 4).sum() * DV
        mean_p, std_p, g1_p, g2_p = st._los_moments(np.array([rp]), np.array([rpar]))
        print(f"{rp:5.1f} {rpar:5.2f} | {m1:8.1f} {float(mean_p):8.1f} | "
              f"{np.sqrt(c2):7.1f} {float(std_p):7.1f} | {c3/c2**1.5:6.2f} {float(g1_p):6.2f} "
              f"| {c4/c2**2-3:6.2f} {float(g2_p):6.2f} | {int(n):,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir",
                    default="data/measurements/abacus_c000_z0p2_fine_M13p0")
    ap.add_argument("--phases", default="0,1", help="comma list, e.g. '0,1'")
    ap.add_argument("--logM_min", type=float, default=13.0)
    ap.add_argument("--rp_max", type=float, default=10.0,
                    help="cylinder r_perp extent [Mpc/h]")
    ap.add_argument("--rpar_max", type=float, default=30.0,
                    help="cylinder |r_par| extent = y_max [Mpc/h]")
    ap.add_argument("--s_max", type=float, default=6.5,
                    help="compare multipole bins with s_c <= s_max")
    a = ap.parse_args()
    main(a.outdir, [int(x) for x in a.phases.split(",")], a.logM_min,
         a.rp_max, a.rpar_max, a.s_max)
