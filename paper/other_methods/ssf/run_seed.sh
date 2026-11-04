#!/bin/bash
#SBATCH --job-name=ssh
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=15:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=cpu
#SBATCH --constraint=zen2

set -uo pipefail   # no `set -e`: timeouts return non-zero on purpose

RESULTS_ROOT=/scratch/users/k21189355/runtime_results
CAP_S=10800          # 3 h per (configuration, seed)
KILL_GRACE_S=60      # SIGKILL this long after SIGTERM
NSEEDS=5
K=10                 # configurations per method
MAX_PARALLEL=20      # array throttle (200 cores at once)


