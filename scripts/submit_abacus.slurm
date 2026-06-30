#!/bin/bash -l
#SBATCH -J abacus_sm
#SBATCH -A dp004
#SBATCH -p cosma8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 04:00:00
#SBATCH -o /cosma8/data/dp203/dc-ruan1/liulu/data/measurements/abacus_c000_z0p2_M13p0/slurm_%j.out
#SBATCH -e /cosma8/data/dp203/dc-ruan1/liulu/data/measurements/abacus_c000_z0p2_M13p0/slurm_%j.err

# Measure streaming-model inputs for the 25 AbacusSummit c000 boxes.
# Velocity moments (PairVel.jl) are single-threaded (JULIA_NUM_THREADS=1, a
# PyCall finalizer race segfaults with >1), so parallelism is ACROSS boxes:
# xargs -P NPAR launches NPAR independent per-box processes on one exclusive
# 128-core node. Each process: load box -> pycorr xi(r)+xi(s,mu) (OMP threads)
# -> PairVel moments (1 thread). Per-box caches are resumable.
#
# Calibrate first on one box:   sbatch --export=ALL,PHASES="0",NPAR=1 -t 00:30:00 scripts/submit_abacus.slurm
# Then the rest (resumes ph0):  sbatch scripts/submit_abacus.slurm

set -euo pipefail

export JULIA_NUM_THREADS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OMP_PLACES=cores
export OMP_PROC_BIND=close

LIULU=/cosma8/data/dp203/dc-ruan1/liulu
cd "$LIULU"
mkdir -p data/measurements/abacus_c000_z0p2_M13p0

PHASES="${PHASES:-$(seq 0 24)}"
NPAR="${NPAR:-12}"
LOGM="${LOGM:-13.0,13.5}"
OUTBASE="${OUTBASE:-data/measurements/abacus_c000_z0p2}"

echo "host=$(hostname) start=$(date) NPAR=$NPAR OMP=$OMP_NUM_THREADS LOGM=$LOGM OUTBASE=$OUTBASE phases=[$PHASES]"
printf "%s\n" $PHASES | xargs -P "$NPAR" -I{} \
    micromamba run -n cosemu python3 scripts/measure_abacus.py --phase {} --logM_mins "$LOGM" --outbase "$OUTBASE"
echo "end=$(date)"
