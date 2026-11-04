#!/bin/bash
#SBATCH --output=../logs/%x_%A_%a.out
#SBATCH --error=../logs/%x_%A_%a.err
#SBATCH --time=2-00:00:00
#SBATCH --partition=cpu
#SBATCH --constraint=zen2
#SBATCH --ntasks=2                 
#SBATCH --cpus-per-task=5          
#SBATCH --mem=64G
#SBATCH --array=0-7                # tasks 0-3: RF, tasks 4-7: GBM

# Usage (always from paper/runtime_benchmark/scripts):
#   sbatch --job-name=lop runtime.sh
#   for m in scate fp_scate fp lop fire te; do sbatch --job-name=$m runtime.sh; done
#   sbatch --job-name=ssf --array=0-3 runtime.sh      # SSF is RF-only

METHOD=$SLURM_JOB_NAME             
CAP_S=10800                       
NRUNS=10
THREADS=5

cd "$SLURM_SUBMIT_DIR"
[[ -f "$METHOD.py" ]] || { echo "No $METHOD.py in $(pwd)" >&2; exit 1; }

DSGROUPS=("student diabetes spambase wq telco" "california" "magic" "diamonds")
declare -A TASK=( [student]=reg [wq]=reg [california]=reg [diamonds]=reg
                  [diabetes]=cls [spambase]=cls [telco]=cls [magic]=cls )
MODELS=(rf gbm)
MODEL=${MODELS[$(( SLURM_ARRAY_TASK_ID / 4 ))]}
read -r -a DATASETS <<< "${DSGROUPS[$(( SLURM_ARRAY_TASK_ID % 4 ))]}"
if [[ $METHOD == ssf && $MODEL == gbm ]]; then echo "SSF is RF-only; skipping."; exit 0; fi

module load python/3.10.13-gcc-11.4.0
source /scratch/users/k21189355/lop_env/bin/activate
export LOKY_MAX_CPU_COUNT=$THREADS OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export MKL_NUM_THREADS=$THREADS NUMEXPR_NUM_THREADS=$THREADS NUMBA_NUM_THREADS=$THREADS
export CUDA_VISIBLE_DEVICES=""     # CPU only, for every method
export PYTHONUNBUFFERED=1

run_one() {    # args: run index
  local r=$1 t0 rc wall n_done status
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=60 $CAP_S \
    srun --exact --ntasks=1 --cpus-per-task=$THREADS --mem=30G --cpu-bind=cores \
    python "$METHOD.py" --model "$MODEL" --dataset "$DATASET" --task "${TASK[$DATASET]}" \
      --run "$r" --n_threads "$THREADS" --out "$OUTDIR/run$r.csv" \
    > "$OUTDIR/run$r.log" 2>&1
  rc=$?
  wall=$(( $(date +%s) - t0 ))
  n_done=$(( $(cat "$OUTDIR/run$r.csv" 2>/dev/null | wc -l) - 1 )); (( n_done < 0 )) && n_done=0
  if (( rc == 0 )); then status=OK
  elif (( rc == 124 )) || (( rc == 137 && wall >= CAP_S )); then status=TIMEOUT
  else status=FAILED; fi       # includes OOM kills before the cap
  echo "$r,$status,$rc,$wall,$n_done" >> "$OUTDIR/status.csv"
}

for DATASET in "${DATASETS[@]}"; do
  OUTDIR=../results/$METHOD/${MODEL}_${DATASET}
  rm -rf "$OUTDIR"; mkdir -p "$OUTDIR"
  echo "run,status,exit_code,wall_s,n_done" > "$OUTDIR/status.csv"
  echo "host=$(hostname) cpu=$(lscpu | awk -F: '/Model name/{print $2; exit}' | xargs) start=$(date -Is)" \
    > "$OUTDIR/hardware.txt"
  echo "[$METHOD | $MODEL | $DATASET] on $(hostname)"

  for (( r=0; r<NRUNS; r+=2 )); do
    run_one $r & run_one $((r + 1)) & wait

    # Early stop: runs 0 and 1 both timed out with no configs completed
    if (( r == 0 )) && (( $(grep -c ',TIMEOUT,.*,0$' "$OUTDIR/status.csv") == 2 )); then
      echo "  runs 0 and 1 timed out with nothing completed: stopping"
      break
    fi
  done
  echo "end=$(date -Is)" >> "$OUTDIR/hardware.txt"
done