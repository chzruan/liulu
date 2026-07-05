"""Per-phase partial empirical-PDF histograms for the 10-box env-split figure.

The velocity histogram H[r_perp, r_par, v_los] is ADDITIVE over phases, so we
build one partial per phase as an independent cKDTree pair enumeration (these
run in parallel on one exclusive node) and then sum them into the combined
cache that scripts/env_conditioned_pdf_abacus.py reads for the "empirical PDF"
baseline curve. This is the empirical twin of the mixture pair caches
(env_conditioned_pdf_abacus.py --phase N) -- both replace the earlier 2-box
result with 10 boxes.

Usage:
  --phase N           build the partial histogram for phase N
  --combine [--phases 0-9]  sum the per-phase partials into the 10-box cache
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts")
import warnings
warnings.simplefilter("ignore")

import empirical_pdf_abacus as EA   # accumulate(), DRP/DRPAR/VMAX/DV geometry

ABACUS_DIR = Path("data/measurements/abacus_c000_z0p2_fine_M13p0")
LOGM_MIN, RP_MAX, RPAR_MAX = 13.0, 15.0, 40.0


def _edges():
    rp = np.arange(0, RP_MAX + 1e-9, EA.DRP)
    rpar = np.arange(0, RPAR_MAX + 1e-9, EA.DRPAR)
    v = np.arange(-EA.VMAX, EA.VMAX + 1e-9, EA.DV)
    return rp, rpar, v


def _centres(rp, rpar, v):
    return (0.5 * (rp[:-1] + rp[1:]), 0.5 * (rpar[:-1] + rpar[1:]),
            0.5 * (v[:-1] + v[1:]))


def partial_path(ph):
    return ABACUS_DIR / f"empirical_partial_rp15_rpar40_ph{ph:03d}.npz"


def build_partial(ph):
    out = partial_path(ph)
    if out.is_file():
        print(f"ph{ph:03d}: partial cached", flush=True)
        return
    rp, rpar, v = _edges()
    H = EA.accumulate([ph], LOGM_MIN, RP_MAX, RPAR_MAX, (rp, rpar, v))
    rp_c, rpar_c, v_c = _centres(rp, rpar, v)
    np.savez(out, H=H, rp_c=rp_c, rpar_c=rpar_c, v_c=v_c)
    print(f"ph{ph:03d}: partial saved ({int(H.sum()):,} pairs)", flush=True)


def combine(phases):
    H = rp_c = rpar_c = v_c = None
    for ph in phases:
        zp = np.load(partial_path(ph))
        if H is None:
            rp_c, rpar_c, v_c = zp["rp_c"], zp["rpar_c"], zp["v_c"]
            H = np.zeros_like(zp["H"])
        else:
            assert zp["H"].shape == H.shape, (ph, zp["H"].shape, H.shape)
            assert (np.allclose(zp["rp_c"], rp_c)
                    and np.allclose(zp["rpar_c"], rpar_c)
                    and np.allclose(zp["v_c"], v_c)), f"grid mismatch ph{ph}"
        H = H + zp["H"]
    tag = "-".join(f"{p:03d}" for p in phases)
    out = ABACUS_DIR / f"empirical_pdf_hist_rp15_rpar40_ph{tag}.npz"
    np.savez(out, H=H, rp_c=rp_c, rpar_c=rpar_c, v_c=v_c)
    print(f"combined {len(phases)} boxes -> {out.name} "
          f"({int(H.sum()):,} pairs)", flush=True)


def _parse_phases(spec):
    lo, hi = spec.split("-")
    return list(range(int(lo), int(hi) + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=None)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--phases", default="0-9")
    a = ap.parse_args()
    if a.phase is not None:
        build_partial(a.phase)
    elif a.combine:
        combine(_parse_phases(a.phases))
    else:
        raise SystemExit("give --phase N or --combine")
