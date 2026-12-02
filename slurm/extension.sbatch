#!/bin/bash
#SBATCH --job-name=pc-extension
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:40:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%A_%a.log
set -eu
cd "$SLURM_SUBMIT_DIR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PC_SAVE_DEADLINE=$(( ${SLURM_JOB_END_TIME:-$(($(date +%s)+2400))} - 180 ))
py=${TRAIN_PYTHON:-python3}
rc=0
case "$1" in
 head_swap) "$py" -m pcstudy.experiments.run head_swap --index "$SLURM_ARRAY_TASK_ID" || rc=$? ;;
 head_dynamics) "$py" -m pcstudy.experiments.head_dynamics || rc=$? ;;
 probes_all)
   for seed_index in 0 1 2; do
     "$py" -m pcstudy.experiments.probes --seed-index "$seed_index" || { rc=$?; break; }
   done ;;
 probes) "$py" -m pcstudy.experiments.probes --seed-index "$SLURM_ARRAY_TASK_ID" || rc=$? ;;
 training) "$py" -m pcstudy.experiments.final_train --index "$SLURM_ARRAY_TASK_ID" || rc=$? ;;
 diagnostics) "$py" -m pcstudy.experiments.final_diagnostics --index "$SLURM_ARRAY_TASK_ID" || rc=$? ;;
 endpoints) "$py" -m pcstudy.experiments.final_endpoints || rc=$? ;;
 *) exit 2 ;;
esac
if [[ "$rc" == 75 && "${SLURM_RESTART_COUNT:-0}" -lt 8 ]]; then
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
else
  exit "$rc"
fi
