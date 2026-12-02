# Reproducing the study

## Rebuild published summaries

Use Python 3.12 in the environment described in the README. Run from the repository root. The included epoch histories and individual intervention records are sufficient for offline analysis. These commands regenerate figures, CSVs and two supplementary Markdown tables. The manuscript is maintained separately.

```bash
python -m pcstudy.analysis.summarize
python -m pcstudy.analysis.mechanism_report
python -m pcstudy.analysis.final_tables
```

The final tables report test accuracy as a percentage. Machine-readable epoch histories generally store it as a fraction. Timing counts only the measured training interval. The archival GPU model and numerical library versions remain in the public results; hostnames, allocation identifiers and device serial numbers were removed. The two supplementary tables are generated on demand.

## Verify the learning rules

```bash
python -m unittest discover -s tests -v
```

These tests exercise finite differences, update and stopping counts, output gating, alignment geometry, local training with synthetic data, checkpoint resumption and stored numerical targets. The optional upstream comparison also needs the original source tree. Its trainer imports plotting dependencies even when plotting is disabled.

```bash
python -m pip install -r requirements-reference.txt
git clone --no-checkout https://github.com/YuhangSong/Prospective-Configuration.git vendor/pc
GIT_LFS_SKIP_SMUDGE=1 git -C vendor/pc checkout 625d52678b3d4cab2dbc403b1d6ee0cfc004aea0
export PYTHONPATH="$PWD:$PWD/vendor/pc${PYTHONPATH:+:$PYTHONPATH}"
python tests/upstream_parity.py
```

The expected maximum absolute output deviation on the fixed CPU test is zero for both rules. Upstream source data used for the trajectory checks are already in `reference/`. The CPU Figure 3a control is available as `python -m pcstudy.experiments.figure3_control`. It checks every coordinate in the published source table. [Source artifacts](reference/README.md)

## Independent reruns

Use a separate working directory for new measurements. The runners deliberately skip completed result files. The following setup uses the installed environment and the code in this checkout while writing data, checkpoints and outputs to a fresh directory. Run the setup once from the repository root.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir rerun
cp -r configs reference slurm rerun/
cd rerun
mkdir -p results logs
python -m pcstudy.experiments.toy
curl -fL -o cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
python -m pcstudy.data cifar-10-python.tar.gz
```

To match the original CUDA build, install `torch==2.5.1` from the [PyTorch CUDA 12.1 wheel index](https://download.pytorch.org/whl/cu121) before installing the main requirements.

The loader checks the Toronto archive’s MD5 before extracting the known batches. Data are stored as channel-first uint8 arrays; training scales pixels to [0, 1]. Use a CUDA-enabled build of PyTorch for the CNN. To reproduce the first published seed locally, run:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pcstudy.experiments.run published_horizon --seed-index 0
```

The following Slurm examples assume an activated environment and a shared filesystem. Set account, partition and GPU constraints according to the local scheduler. Pass them as submission options or via Slurm environment variables. The scripts request one GPU and a 40-minute allocation. Comparable timings require equivalent hardware. The original production measurements used H200 GPUs. Elapsed time, peak memory and numerical details can change on other systems.

| Stage | Example submission in the clean run directory |
|---|---|
| Original BP/ReLU and PC/linear | `sbatch --array=0-2%1 slurm/run.sbatch published_horizon` |
| Crossed output heads | `sbatch --array=0-5%1 slurm/extension.sbatch head_swap` |
| Short validation, profiling and alignment | `sbatch --array=0-2%1 slurm/extension.sbatch probes` |
| Full-horizon fixed and adaptive four-weight comparisons | `sbatch --array=0-5%1 slurm/extension.sbatch training` |
| Saved-head epoch-one dynamics | `sbatch --array=0 slurm/extension.sbatch head_dynamics` |
| Middle/terminal replay and E6 alignment checks | `sbatch --array=0-6%1 slurm/extension.sbatch diagnostics` |
| Standardized terminal interventions | `sbatch --array=0 slurm/extension.sbatch endpoints` |

Finish the original and crossed-head conditions before running diagnostics, and finish the full-horizon and diagnostics stages before the endpoint probes. Keep checkpoints from that same run. The small data-fraction, noise, adaptation and sensitivity experiments are grouped by `bash slurm/submit.sh series`. The CPU pilot uses `python -m pcstudy.experiments.run cpu_pilot --device cpu`. To regenerate all summaries in a fresh run, also run the Figure 3a control and copy the final results to the analysis tree or run the analysis commands from the run directory.

The extension worker can request requeue after its checkpoint deadline. Sites vary in whether they permit user requeue. If an allocation ends, resubmit the same index with the same working directory. The original published-horizon worker writes periodic checkpoints; a timed-out run resumes from the last completed write. The result JSON is authoritative for completed runs. Historical optimizer snapshots and raw CIFAR images are excluded from the release. Endpoint diagnostics can be inspected directly from the retained JSON, or reconstructed by rerunning the prerequisites.
