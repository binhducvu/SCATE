#!/bin/bash
#SBATCH --job-name=fpscate_rf
#SBATCH --output=fpscate_rf_%j.out
#SBATCH --error=fpscate_rf_%j.err
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1

# Load environment
module load python/3.10.13-gcc-11.4.0
source /scratch/users/k21189355/lop_env/bin/activate

echo "Starting FP+SCATE Compression job: $SLURM_JOB_ID"
echo "Allocated node: $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"
echo "RAM allocated: 64G"
echo "GPUs allocated: $SLURM_JOB_GPUS"

# Limit CPU threads for parallel libraries to prevent oversubscription
export LOKY_MAX_CPU_COUNT=$SLURM_CPUS_PER_TASK
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

SECONDS=0

# Execute FP+SCATE with oracle benchmark enabled
python fp_scate_big.py --run_oracle

echo "All FP+SCATE tasks completed."
echo "Total wrapper Wall-Clock Time: $SECONDS seconds"
