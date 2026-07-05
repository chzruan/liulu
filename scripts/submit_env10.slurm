#!/bin/bash -l
#SBATCH -J env10
#SBATCH -A dp004
#SBATCH -p cosma8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 06:00:00
#SBATCH -o /cosma8/data/dp203/dc-ruan1/liulu/data/measurements/abacus_envpdf/env10_%j.out
#SBATCH -e /cosma8/data/dp203/dc-ruan1/liulu/data/measurements/abacus_envpdf/env10_%j.err

# Take the density-split (env-split) figure from 2 boxes to 10.
#
# The underlying xi(r)+PairVel moment caches already exist for all 25 phases
# (data/.../abacus_c000_z0p2_fine_M13p0); what is missing at 10 boxes is:
#   (a) the mixture pair caches pairs_ph{2..9}_v2.npz  (slice weights+moments)
#   (b) the empirical-PDF partial histograms ph{0..9}   (baseline curve)
#   (c) the fine-log-s measured multipoles xiS_sfine38_ph{2..9}.npz (data pts)
# (a) and (b) are independent single-threaded cKDTree pair enumerations
# (radius ~42 Mpc/h on ~3.1M haloes) -> fan them out across the node; (c) is a
# handful of OMP-threaded pycorr calls run afterwards.

set -euo pipefail
cd /cosma8/data/dp203/dc-ruan1/liulu

MM="micromamba run -n cosemu python3"

# ---- stage 1: heavy pair enumerations, 1 thread each, packed by xargs -------
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 JULIA_NUM_THREADS=1

run_task() {         # $1 = mix|emp   $2 = phase
  cd /cosma8/data/dp203/dc-ruan1/liulu
  if [ "$1" = mix ]; then
    micromamba run -n cosemu python3 scripts/env_conditioned_pdf_abacus.py --phase "$2"
  else
    micromamba run -n cosemu python3 scripts/env10_empirical_partial.py --phase "$2"
  fi
}
export -f run_task

{ for ph in 2 3 4 5 6 7 8 9; do echo "mix $ph"; done
  for ph in 0 1 2 3 4 5 6 7 8 9; do echo "emp $ph"; done
} | xargs -P 10 -n 2 bash -c 'run_task "$@"' _

echo "=== stage 1 done: pair caches built ==="

# ---- stage 2: sum empirical partials into the 10-box histogram --------------
$MM scripts/env10_empirical_partial.py --combine --phases 0-9
echo "=== stage 2 done: empirical 10-box histogram combined ==="

# ---- stage 3: fine-log-s measured multipoles (OMP-threaded pycorr) ----------
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-128} OPENBLAS_NUM_THREADS=1 \
       MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
$MM scripts/env_conditioned_pdf_abacus.py --measure_fine
echo "=== stage 3 done: fine multipoles measured ==="

# ---- stage 4: regenerate the figure from the 10-box caches ------------------
$MM scripts/env_conditioned_pdf_abacus.py --plot
echo "=== all done: plots/env_split_streaming.pdf regenerated (10 boxes) ==="
