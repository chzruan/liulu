"""Re-measure real-space xi(r) on the ORIGINAL coarse grid, storing pycorr's
PAIR-WEIGHTED separation per bin (return_sep) instead of the geometric bin
centre. For steep xi(r) in wide bins the pair-weighted r differs from the
geo-centre, and using the geo-centre under-represents xi(r) by ~2% -- which
fortuitously flattered the streaming-model monopole. 2PCF only (no velocity
moments), so this is cheap; it writes companion caches {xiR, r_sep, r_geo} that
the analysis pairs with the existing velocity-moment caches.
"""
import argparse, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
import measure_abacus as MA
from pycorr import TwoPointCorrelationFunction

# the ORIGINAL production (coarse) grid -- the one whose monopole we are checking
COARSE = np.unique(np.concatenate([
    np.geomspace(0.5, 25.0, 16), np.arange(25.0, 130.001, 2.5)]))


def xi_with_sep(pos, box):
    res = TwoPointCorrelationFunction(
        mode="s", edges=(COARSE,), boxsize=box, los="z", position_type="xyz",
        data_positions1=[pos[:, 0], pos[:, 1], pos[:, 2]])
    sep, xi = res(return_sep=True)
    return np.asarray(sep, float), np.asarray(xi, float)


def run(phase, cuts, outbase):
    todo = [c for c in sorted(cuts)
            if not (Path(f"{outbase}_M{c:.1f}".replace(".", "p")) / f"box_ph{phase:03d}.npz").is_file()]
    if not todo:
        print(f"ph{phase:03d}: cached", flush=True); return
    pos, vel, m_sel, box, z, Om0, H0 = MA.load_halos_min(phase, min(todo))
    lm = np.log10(m_sel)
    for cut in todo:
        sub = lm >= cut
        sep, xi = xi_with_sep(pos[sub], box)
        od = Path(f"{outbase}_M{cut:.1f}".replace(".", "p")); od.mkdir(parents=True, exist_ok=True)
        np.savez(od / f"box_ph{phase:03d}.npz", xiR=xi, r_sep=sep,
                 r_geo=MA.geo_centres(COARSE), n=int(sub.sum()))
        print(f"ph{phase:03d} M>={cut}: N={int(sub.sum()):,}  "
              f"r_sep/r_geo[:3]={(sep[:3]/MA.geo_centres(COARSE)[:3]).round(3)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int)
    ap.add_argument("--logM_mins", default="13.0,13.5,14.0")
    ap.add_argument("--outbase", default="data/measurements/abacus_c000_z0p2_xisep")
    a = ap.parse_args()
    run(a.phase, [float(x) for x in a.logM_mins.split(",")], a.outbase)
