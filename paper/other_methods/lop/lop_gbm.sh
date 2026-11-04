#!/bin/bash
#SBATCH --job-name=lop_compress_gbm
#SBATCH --output=lop_compress_gbm%j.out
#SBATCH --error=lop_compress_gbm%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=cpu
module load python/3.10.13-gcc-11.4.0
source /scratch/users/k21189355/lop_env/bin/activate

echo "Starting job: $SLURM_JOB_ID"
echo "Allocated node: $(hostname)"
echo "CPUs allocated: $SLURMS_CPUS_PER_TASK"
echo "RAM allocated: 64G"

SECONDS=0

python lop_gbm.py

echo "All tasks completed."
echo "Total wrapper Wall-Clock Time: $SECONDS seconds"
