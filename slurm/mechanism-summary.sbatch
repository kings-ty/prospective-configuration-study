#!/bin/bash
#SBATCH --job-name=pc-mech-summary
#SBATCH --partition=cpu
#SBATCH --time=00:10:00
#SBATCH --mem=2G
#SBATCH --output=logs/%x-%j.log
set -eu
cd "$SLURM_SUBMIT_DIR"
"${PLOT_PYTHON:-.plotenv/bin/python}" -m pcstudy.mechanism_report
