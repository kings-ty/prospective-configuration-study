#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
stage=${1:-series}
case "$stage" in
 pilot|study) array=0 ;;
 series|baseline|sensitivity|fraction|adaptation|published_horizon) array=0-2%1 ;;
 *) echo "Unknown experiment $stage" >&2; exit 2 ;;
esac
job=$(sbatch --parsable --array="$array" slurm/run.sbatch "$stage")
echo "$job"
sbatch --parsable --dependency="afterany:${job%%;*}" slurm/summary.sbatch
