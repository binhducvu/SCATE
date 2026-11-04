#!/bin/bash
#SBATCH --job-name=ssf_cl
#SBATCH --output=ssf_cl%j.out
#SBATCH --error=ssf_cl%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=cpu
# Load environment
module load python/3.10.13-gcc-11.4.0
source /scratch/users/k21189355/lop_env/bin/activate

echo "Starting RF Compression job: $SLURM_JOB_ID"
echo "Allocated node: $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "RAM allocated: 64G"

export LOKY_MAX_CPU_COUNT=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

SECONDS=0


python ssf_cl.py

echo "All RF compression tasks completed."
echo "Total wrapper Wall-Clock Time: $SECONDS seconds"
