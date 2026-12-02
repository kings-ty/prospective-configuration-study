#!/bin/bash
#SBATCH --job-name=pc-cifar
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%A_%a.log
#SBATCH --requeue
set -eu
cd "$SLURM_SUBMIT_DIR"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
PYTHON=${TRAIN_PYTHON:-python3}
case "$1" in
  pilot)
    "$PYTHON" -m pcstudy.run baseline --seed-index 0
    "$PYTHON" -m pcstudy.run sensitivity --seed-index 0
    ;;
  study)
    for stage in baseline sensitivity fraction adaptation; do
      "$PYTHON" -m pcstudy.run "$stage"
    done
    ;;
  series)
    for stage in baseline sensitivity fraction adaptation; do
      "$PYTHON" -m pcstudy.run "$stage" --seed-index "$SLURM_ARRAY_TASK_ID"
    done
    ;;
  *) "$PYTHON" -m pcstudy.run "$1" --seed-index "$SLURM_ARRAY_TASK_ID" ;;
esac
