#!/bin/bash
#SBATCH --job-name=fp_gbm
#SBATCH --output=fp_gbm_%j.out
#SBATCH --error=fp_gbm_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --partition=cpu
# Load environment
module load python/3.10.13-gcc-11.4.0
source /scratch/users/k21189355/lop_env/bin/activate

echo "Starting RF Compression job: $SLURM_JOB_ID"
echo "Allocated node: $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "RAM allocated: 32G"

export LOKY_MAX_CPU_COUNT=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

SECONDS=0


python fp_gbm.py

echo "All RF compression tasks completed."
echo "Total wrapper Wall-Clock Time: $SECONDS seconds"
