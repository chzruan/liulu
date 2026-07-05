"""Density-split clustering (DSC) measurement on AbacusSummit c000, the
ingredients for a per-quantile streaming-model prediction with liulu.

This is the Paillas, Cai, Padilla & Sanchez (2021), arXiv:2101.09854 method:
  1. throw N_seed RANDOM query points into the box (N_seed = N_tracer),
  2. measure the local tracer density 1+delta_R in a top-hat of radius R at
     each seed (density traced by the M>=logM tracer sample itself),
  3. sort seeds into n_q density quantiles DS1 (most underdense) .. DSn,
  4. for each quantile CROSS-correlate its seeds with the FULL tracer sample:
       - real-space   xi_R^q(r)          (pycorr, mode s)
       - redshift-space multipoles xi_l^q(s)   (pycorr, mode smu; only the
         tracers are displaced -- seeds are static, v=0)
       - pairwise velocity moments c_ij^q(r)   (PairVel cross, seeds as the
         left catalogue with zero velocity -> the tracer radial/tangential
         velocity moments conditioned on the seed environment)

Each quantile's (xi_R^q, c_ij^q) then feeds liulu's StreamingModel unchanged
(cross-correlation streaming) to PREDICT xi_l^q(s), compared to the measured
CCF in scripts/dsc_vs_abacus.py. Unlike the env-conditioned mixture, the split
here is on the full 2PCF (its own xi_R AND velocity moments per quantile), as
the user requested.

Velocity moments use PairVel.jl (JULIA_NUM_THREADS=1; parallelise across boxes,
see scripts/submit_dsc.slurm). Per-phase caches are resumable.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import fft as sfft

from pycorr import TwoPointCorrelationFunction

sys.path.insert(0, "scripts")
sys.path.insert(0, "/cosma8/data/dp203/dc-ruan1/pairvel/python")
import measure_abacus as MA   # load_halos_min, cosmo_aH, xyz, geo_centres

LOS = "z"
ELLS = (0, 2, 4)
MOM_KEYS = ("m10", "c20", "c02", "c12", "c30", "c40", "c04", "c22")

LOGM_MIN = 13.0
R_SMOOTH = 15.0          # top-hat smoothing radius (Paillas+21 use 15 Mpc/h)
N_QUANTILE = 5           # DS1..DS5 quintiles
NGRID = 512              # density-field FFT grid (cell = box/NGRID ~ 3.9 Mpc/h)

# xi_R(r) + velocity moments share this r-grid; it must reach r_hi ~ sqrt(s^2 +
# y_max^2) for the streaming integral (y_max=60 in dsc_vs_abacus), hence to 80.
# LOG-spaced at small r (the CCF exclusion zone is steep), linear beyond.
R_EDGES = np.unique(np.concatenate([
    np.geomspace(0.5, 30.0, 28), np.arange(30.0, 80.001, 2.5)]))
# redshift-space multipole grid: LOG-spaced at small s (better resolves the
# steep small-scale monopole/quadrupole), linear 2.5 Mpc/h beyond, out to 55
# (s>~45 is the sacrificial edge for the y-integral truncation).
S_EDGES = np.unique(np.concatenate([
    np.geomspace(0.8, 20.0, 18), np.arange(20.0, 55.001, 2.5)]))
MU_EDGES = np.linspace(-1.0, 1.0, 201)


def geo_centres(e):
    return np.sqrt(e[:-1] * e[1:])


def tophat_smooth(counts, box, R):
    """FFT spherical top-hat smoothing of a gridded counts field."""
    n = counts.shape[0]
    ck = sfft.rfftn(counts.astype(np.float32))
    k1 = 2 * np.pi * sfft.fftfreq(n, d=box / n)
    kz = 2 * np.pi * sfft.rfftfreq(n, d=box / n)
    KR = R * np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2
                     + kz[None, None, :] ** 2)
    KR = np.where(KR > 0, KR, 1e-12)
    W = 3.0 * (np.sin(KR) - KR * np.cos(KR)) / KR ** 3
    W[0, 0, 0] = 1.0
    return sfft.irfftn(ck * W.astype(np.complex64), s=counts.shape)


def density_at_seeds(tracer_pos, seeds, box, R, ngrid):
    """1+delta_R (top-hat, radius R) at each seed, traced by tracer_pos (NGP
    deposit -> FFT top-hat -> lookup at the seed cell)."""
    cellsz = box / ngrid
    idx = np.floor(tracer_pos / cellsz).astype(np.int64) % ngrid
    flat = (idx[:, 0] * ngrid + idx[:, 1]) * ngrid + idx[:, 2]
    counts = np.bincount(flat, minlength=ngrid ** 3).reshape(
        ngrid, ngrid, ngrid).astype(np.float32)
    del idx, flat
    mean_c = len(tracer_pos) / ngrid ** 3
    field = (tophat_smooth(counts, box, R) / mean_c).astype(np.float32)
    del counts
    gi = np.floor(seeds / cellsz).astype(np.int64) % ngrid
    return field[gi[:, 0], gi[:, 1], gi[:, 2]].astype(np.float64)


def xyz(p):
    return [p[:, 0], p[:, 1], p[:, 2]]


def cross_xi_real(seeds_q, halos, box):
    res = TwoPointCorrelationFunction(
        mode="s", edges=(R_EDGES,), boxsize=box, los=LOS, position_type="xyz",
        data_positions1=xyz(seeds_q), data_positions2=xyz(halos))
    sep, xi = res(return_sep=True)
    return np.asarray(sep, np.float64), np.asarray(xi, np.float64)


def cross_xi_redshift(seeds_q, halos, vel, box, aH):
    hz = halos.copy()
    hz[:, 2] = np.mod(halos[:, 2] + vel[:, 2] / aH, box)   # only tracers move
    res = TwoPointCorrelationFunction(
        mode="smu", edges=(S_EDGES, MU_EDGES), boxsize=box, los=LOS,
        position_type="xyz",
        data_positions1=xyz(seeds_q), data_positions2=xyz(hz))
    _, poles = res(ells=ELLS, return_sep=True)
    return np.asarray(poles, np.float64)


def main(phases, outbase, n_seed_mult=1.0):
    from pairvel import compute_moments   # lazy: starts Julia only here
    for ph in phases:
        out = Path(outbase)
        out.mkdir(parents=True, exist_ok=True)
        cache = out / f"box_ph{ph:03d}.npz"
        if cache.is_file():
            print(f"ph{ph:03d}: cached, skip", flush=True)
            continue
        t0 = time.time()
        pos, vel, m_sel, box, z, Om0, H0 = MA.load_halos_min(ph, LOGM_MIN)
        aH = MA.cosmo_aH(z, Om0, H0)
        n_tracer = len(pos)
        n_seed = int(round(n_seed_mult * n_tracer))
        rng = np.random.default_rng(ph)          # reproducible seeds per phase
        seeds = rng.uniform(0.0, box, size=(n_seed, 3))
        opd = density_at_seeds(pos, seeds, box, R_SMOOTH, NGRID)
        qedges = np.quantile(opd, np.linspace(0, 1, N_QUANTILE + 1))
        qid = np.clip(np.searchsorted(qedges, opd) - 1, 0, N_QUANTILE - 1)
        print(f"ph{ph:03d}: {n_tracer:,} tracers, {n_seed:,} seeds, "
              f"1+d_R in [{opd.min():.2f},{opd.max():.2f}] "
              f"({time.time()-t0:.0f}s)", flush=True)

        store = dict(r_c=geo_centres(R_EDGES), s_c=geo_centres(S_EDGES),
                     r_edges=R_EDGES, s_edges=S_EDGES, aH=aH, box=box, z=z,
                     Om0=Om0, H0=H0, logM_min=LOGM_MIN, R_smooth=R_SMOOTH,
                     n_tracer=n_tracer, n_seed=n_seed, qedges=qedges,
                     quantile_med=np.array([np.median(opd[qid == q])
                                            for q in range(N_QUANTILE)]))
        for q in range(N_QUANTILE):
            sq = seeds[qid == q]
            t1 = time.time()
            r_sep, xr = cross_xi_real(sq, pos, box)
            xs = cross_xi_redshift(sq, pos, vel, box, aH)
            t_xi = time.time() - t1
            t2 = time.time()
            mom = compute_moments(sq, np.zeros_like(sq), R_EDGES, box,
                                  positions_right=pos, velocities_right=vel)
            t_mom = time.time() - t2
            store[f"xiR_{q}"] = xr
            store[f"rsep_{q}"] = r_sep
            store[f"xiS_{q}"] = xs
            store[f"nseed_{q}"] = int((qid == q).sum())
            for k in ("npairs",) + MOM_KEYS:
                store[f"mom_{k}_{q}"] = np.asarray(mom[k])
            print(f"  DS{q+1}: n_seed={int((qid==q).sum()):,}  "
                  f"(xi={t_xi:.0f}s mom={t_mom:.0f}s)", flush=True)
        np.savez(cache, **store)
        print(f"ph{ph:03d}: total={time.time()-t0:.0f}s", flush=True)


def parse_phases(spec):
    if not spec:
        return list(range(25))
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec.split(",")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=None)
    ap.add_argument("--phases", default=None)
    ap.add_argument("--outbase", default="data/measurements/dsc_c000_z0p2_M13p0")
    ap.add_argument("--n_seed_mult", type=float, default=1.0,
                    help="N_seed / N_tracer (Paillas+21 use ~1)")
    a = ap.parse_args()
    phs = [a.phase] if a.phase is not None else parse_phases(a.phases)
    main(phs, a.outbase, a.n_seed_mult)
