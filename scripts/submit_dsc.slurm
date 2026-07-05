#!/bin/bash -l
#SBATCH -J dsc_abacus
#SBATCH -A dp004
#SBATCH -p cosma8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 03:00:00
#SBATCH -o /cosma8/data/dp203/dc-ruan1/liulu/data/measurements/dsc_c000_z0p2_M13p0/slurm_%j.out
#SBATCH -e /cosma8/data/dp203/dc-ruan1/liulu/data/measurements/dsc_c000_z0p2_M13p0/slurm_%j.err

# Density-split clustering (Paillas+21) measurement on AbacusSummit c000.
# Per box: random seeds -> top-hat density -> 5 quintiles -> cross-correlate
# each quintile with the full tracer sample (real-space xi_R, redshift-space
# multipoles, PairVel cross velocity moments). PairVel is single-threaded
# (JULIA_NUM_THREADS=1); parallelise ACROSS boxes with xargs. Per-box caches
# are resumable.
#
# Validate on one box:   sbatch --export=ALL,PHASES="0",NPAR=1 scripts/submit_dsc.slurm
# Then a batch:          export PHASES="1-9"; sbatch --export=ALL,NPAR=6 scripts/submit_dsc.slurm

set -euo pipefail
cd /cosma8/data/dp203/dc-ruan1/liulu

PHASES="${PHASES:-0}"
NPAR="${NPAR:-1}"
OUTBASE="${OUTBASE:-data/measurements/dsc_c000_z0p2_M13p0}"
mkdir -p "$OUTBASE"

export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-128} \
       OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# expand PHASES ("a,b" or "lo-hi") to a list
if [[ "$PHASES" == *-* ]]; then
  IFS=- read -r lo hi <<< "$PHASES"; SEQ=$(seq "$lo" "$hi")
else
  SEQ=$(echo "$PHASES" | tr ',' ' ')
fi

# with NPAR>1 the pycorr OMP threads must shrink so the box-parallel processes
# don't oversubscribe the node
if [ "$NPAR" -gt 1 ]; then
  export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-128} / NPAR ))
fi

echo "$SEQ" | tr ' ' '\n' | xargs -P "$NPAR" -I{} \
  micromamba run -n cosemu python3 scripts/measure_dsc_abacus.py \
      --phase {} --outbase "$OUTBASE"

echo "=== DSC measurement done for phases: $PHASES ==="
