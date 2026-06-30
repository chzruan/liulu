"""Measure streaming-model inputs/outputs for AbacusSummit c000 boxes.

For each phase ph000..ph024 (2 Gpc/h periodic box, z=0.2, Planck c000) and each
requested mass threshold:
  1. load haloes (reduced HDF5) ONCE at the lowest needed cut
  2. for each cut: measure real-space xi(r), pairwise velocity central moments
     (PairVel.jl), and redshift-space xi(s,mu) -> multipoles (0,2,4)
  3. cache to {outbase}_M{cut}/box_ph0NN.npz (resumable; one --phase per process).

Doing several mass cuts per box load amortises the ~10 GB/box read (the
bottleneck); the higher cut adds only a cheap extra pair count.

This is the AbacusSummit twin of scripts/test_streaming_vs_halos.py (DEGRACE).
The streaming-model comparison itself lives in scripts/streaming_vs_abacus.py.

Velocity moments use PairVel.jl via PyJulia, which SEGFAULTS with
JULIA_NUM_THREADS>1 (PyCall finalizer race) -- run single-threaded and
parallelise ACROSS boxes (separate processes), see scripts/submit_abacus.slurm.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import h5py

from pycorr import TwoPointCorrelationFunction
from astropy.cosmology import FlatLambdaCDM

sys.path.insert(0, "/cosma8/data/dp203/dc-ruan1/pairvel/python")
# pairvel (PyJulia) is imported lazily in the compute path so a fully-cached
# rerun never starts the Julia runtime.

REDUCED = "/cosma8/data/dp203/dc-ruan1/abcs_haloes/reduced"
TEMPLATE = f"{REDUCED}/AbacusSummit_base_c000_ph{{:03d}}_z0.200.hdf5"
LOS = "z"
ELLS = (0, 2, 4)
MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")

# ── binning (see scripts/streaming_vs_abacus.py for how these feed the model) ─
# Small-r velocity moments vary rapidly (the radial skewness gamma_r flips sign
# near r~1.5) and the small-s quadrupole is sensitive to their r-resolution. A
# convergence test showed the original 16-point geomspace(0.5,25) UNDER-resolved
# them -- the small-s xi2 residual was ~2x too high -- converging only at ~44
# points extended down to r=0.3 (a further doubling changes xi2 by <2%). The grid
# below is the converged choice. NOTE: caches measured before this change use the
# coarser grid; re-measure for the converged small-s xi2 (quasi/large s unaffected).
R_EDGES = np.unique(np.concatenate([
    np.geomspace(0.3, 25.0, 44), np.arange(25.0, 130.001, 2.5)]))
S_EDGES = np.unique(np.concatenate([
    np.geomspace(1.0, 30.0, 15), np.arange(30.0, 67.501, 5.0)]))
MU_EDGES = np.linspace(-1.0, 1.0, 201)


def geo_centres(e):
    return np.sqrt(e[:-1] * e[1:])


def cosmo_aH(z, Om0, H0):
    h = H0 / 100.0
    a = 1.0 / (1.0 + z)
    return a * FlatLambdaCDM(H0=H0, Om0=Om0).H(z).value / h


def outdir_for(base, cut):
    return Path(f"{base}_M{cut:.1f}".replace(".", "p"))


def load_halos_min(phase, logM_min):
    """Load pos, vel, mass for haloes with log10(M) >= logM_min, pos in [0,L).

    Read each column sequentially then mask in numpy (boolean indexing into the
    gzip dataset is pathologically slow); free the full column before the next to
    keep peak memory ~6 GB. Masses are kept so higher cuts can sub-select.
    """
    path = TEMPLATE.format(phase)
    with h5py.File(path, "r") as f:
        box = float(f.attrs["BoxSize"])
        z = float(f.attrs["Redshift"])
        Om0 = float(f.attrs["Omega_M"])
        H0 = float(f.attrs["H0"])
        mass = f["mass"][:]
        sel = np.log10(mass) >= logM_min
        m_sel = mass[sel].astype(np.float64)
        del mass
        full = f["position"][:]
        # +box/2 maps box-centred [-L/2,L/2) -> [0,L); np.mod folds the handful of
        # float32 upper-edge coords that round to exactly L back to 0 (periodic
        # estimators expect [0,L), not the closed endpoint).
        pos = np.mod((full[sel] + box / 2.0).astype(np.float64), box)
        del full
        full = f["velocity"][:]
        vel = full[sel].astype(np.float64)
        del full
    return pos, vel, m_sel, box, z, Om0, H0


def xyz(p):
    return [p[:, 0], p[:, 1], p[:, 2]]


def measure_xi_real(pos, box):
    res = TwoPointCorrelationFunction(
        mode="s", edges=(R_EDGES,), boxsize=box, los=LOS,
        position_type="xyz", data_positions1=xyz(pos))
    sep, xi = res(return_sep=True)
    # Return the PAIR-WEIGHTED separation per bin (not the geometric centre):
    # xi in a bin is the pair-count-weighted average, whose effective r is `sep`.
    # For steep xi(r) in wide bins, assigning xi to the geo-centre under-estimates
    # xi(r) by ~2%, which fortuitously flattered the streaming-model monopole
    # (the true accuracy is ~1.7%, not sub-%). Tabulating xi against `sep` removes it.
    return np.asarray(sep, dtype=np.float64), np.asarray(xi, dtype=np.float64)


def measure_xi_redshift(pos, vel, box, aH):
    p = pos.copy()
    p[:, 2] = np.mod(pos[:, 2] + vel[:, 2] / aH, box)
    res = TwoPointCorrelationFunction(
        mode="smu", edges=(S_EDGES, MU_EDGES), boxsize=box, los=LOS,
        position_type="xyz", data_positions1=xyz(p))
    _, poles = res(ells=ELLS, return_sep=True)
    return np.asarray(poles, dtype=np.float64)   # (3, n_s)


def main(phases, logM_mins, outbase):
    logM_mins = sorted(logM_mins)
    for ph in phases:
        todo = [c for c in logM_mins
                if not (outdir_for(outbase, c) / f"box_ph{ph:03d}.npz").is_file()]
        if not todo:
            print(f"ph{ph:03d}: all cuts cached, skip", flush=True)
            continue
        t0 = time.time()
        pos, vel, m_sel, box, z, Om0, H0 = load_halos_min(ph, min(todo))
        aH = cosmo_aH(z, Om0, H0)
        lm = np.log10(m_sel)
        t_load = time.time() - t0
        from pairvel import compute_moments   # lazy: starts Julia only here
        for cut in todo:
            sub = lm >= cut
            p, v = pos[sub], vel[sub]
            t1 = time.time()
            r_sep, xr = measure_xi_real(p, box)
            xs = measure_xi_redshift(p, v, box, aH)
            t_xi = time.time() - t1
            t2 = time.time()
            mom = compute_moments(p, v, R_EDGES, box)
            t_mom = time.time() - t2
            od = outdir_for(outbase, cut)
            od.mkdir(parents=True, exist_ok=True)
            np.savez(
                od / f"box_ph{ph:03d}.npz", xiR=xr, r_sep=r_sep, xiS=xs,
                n=int(sub.sum()),
                r_c=geo_centres(R_EDGES), s_c=geo_centres(S_EDGES),
                r_edges=R_EDGES, s_edges=S_EDGES,
                aH=aH, box=box, z=z, Om0=Om0, H0=H0, logM_min=cut,
                **{f"mom_{k}": np.asarray(mom[k]) for k in ("npairs",) + MOM_KEYS})
            print(f"ph{ph:03d} M>={cut}: N={int(sub.sum()):,}  "
                  f"(xi={t_xi:.0f}s mom={t_mom:.0f}s)", flush=True)
        print(f"ph{ph:03d}: load={t_load:.0f}s total={time.time()-t0:.0f}s",
              flush=True)


def parse_phases(spec):
    if not spec:
        return list(range(25))
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=None, help="single phase 0..24")
    ap.add_argument("--phases", default=None, help="'lo-hi' or 'a,b,c'")
    ap.add_argument("--logM_mins", default="13.0,13.5",
                    help="comma list of mass thresholds")
    ap.add_argument("--outbase", default="data/measurements/abacus_c000_z0p2")
    a = ap.parse_args()
    phs = [a.phase] if a.phase is not None else parse_phases(a.phases)
    cuts = [float(x) for x in a.logM_mins.split(",")]
    main(phs, cuts, a.outbase)
