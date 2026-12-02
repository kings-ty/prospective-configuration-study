#!/bin/bash
#SBATCH --job-name=pc-final
#SBATCH --partition=tier1_gpu
#SBATCH --account=er_prj_eng_ecasis
#SBATCH --constraint=h200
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
py=${TRAIN_PYTHON:-/scratch/prj/eng_ecasis/openimages_v7_research/venv_phase3/bin/python}
rc=0
case "$1" in
 training) "$py" -m pcstudy.final_train --index "$SLURM_ARRAY_TASK_ID" || rc=$? ;;
 diagnostics) "$py" -m pcstudy.final_diagnostics --index "$SLURM_ARRAY_TASK_ID" || rc=$? ;;
 endpoints) "$py" -m pcstudy.final_endpoints || rc=$? ;;
 *) exit 2 ;;
esac
if [[ "$rc" == 75 && "${SLURM_RESTART_COUNT:-0}" -lt 8 ]]; then
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
else
  exit "$rc"
fi
