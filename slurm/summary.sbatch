#!/bin/bash
#SBATCH --job-name=pc-summary
#SBATCH --partition=cpu
#SBATCH --time=00:10:00
#SBATCH --mem=2G
#SBATCH --output=logs/%x-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
"${PLOT_PYTHON:-python3}" -m pcstudy.summarize
