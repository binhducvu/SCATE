#!/bin/bash -l

#SBATCH --job-name=r2_k
#SBATCH --partition=drive_cdt_gpu
#SBATCH --gres=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16GB
#SBATCH --time=23:00:00

module load python/3.10.13-gcc-11.4.0
source /scratch/users/k21189355/lop_env/bin/activate
python -u r2_k.py
