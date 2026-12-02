# Learning beyond backpropagation

This PyTorch study reproduces the authors’ two-weight credit-assignment experiment and evaluates the convolutional learning rules used in Figure 4i on CIFAR-10. The two experiments implement different plasticity schedules. See [REPORT.md](REPORT.md) for measurements, limitations, and the status of each experiment.

## Algorithms

For the two-weight example, input 1 drives hidden predictions w and the fixed output gains are (1, 2). Both output targets are 1. BP follows the gradient of half squared prediction error. PC initializes hidden activity x at w, then minimizes half the sum of squared hidden prediction errors and squared output errors. Only the last iteration changes w. At equilibrium each hidden unit has activity (wᵢ + gᵢ)/(1 + gᵢ²). The two rules use the authors’ different learning rates. The artifact records the weights *before* each of 15 successive training presentations, covering zero through 14 updates.

For the CIFAR network, two bias-free 3×3 stride-2 convolutions produce 64 and 128 channels. The flattened 8,192 features feed a 512-unit hidden layer and ten output scores. Each hidden block applies ReLU after the preactivation. Pixels lie in [0,1]. There is no augmentation or normalization beyond scaling. Targets are one-hot.

With input x₀ and detached, independently optimizable hidden preactivations x₁…x₃, the energy is

    E = ½ Σₗ ‖xₗ − predictionₗ‖² + ½ ‖scores(x₃) − target‖².

The sums include every element and example. At batch entry, a feedforward pass initializes activities. Every inner iteration computes all gradients at the same state, steps the activities with SGD, and updates weights with Adam (coupled weight decay 0.01). Activity SGD starts at 0.5 each minibatch. After applying the current activity step, a nondecreasing energy halves the rate for subsequent steps. PyTorch autograd differentiates each local energy. Detached activity leaves interrupt the chain between layers. Testing always uses ordinary feedforward predictions. BP differentiates the complete network.

## Protocol

- The reproduction profiles preserve the official output ReLU for BP, linear head for PC, and 16 steps per minibatch for **both**. The upstream subset function slices through index −1 when the requested count reaches class size. With batch size 200 and drop-last, training uses 49,800 examples and evaluation uses 9,800 per epoch. The independent sampler recreates these counts and draws new paired orders deterministically. Exact historical permutations and kernels can differ.
- The one-epoch baseline checks early learning at one of the authors’ six rates (0.0001). The optional published-horizon profile runs 80 epochs at this same rate. Source-data minima over 80 epochs must only be compared with matching horizons and metrics.
- Sensitivity uses a fixed 2,000-image training set, four epochs, and a fixed balanced 2,000-image test subset. Both heads are linear. Each rule runs at T = 1, 4, and 16. BP T = 1 is conventional minibatch BP. Larger T repeats Adam on the same minibatch for update-count controls. For PC, changing T changes both activity inference and weight-update count.
- Noise evaluation reuses the sensitivity models. Independent Gaussian noise with pixel-space standard deviation 0.1 or 0.3 is added and clipped to [0,1]. Each paired seed uses the same noise realization across rules and intensities.
- Data efficiency uses nested balanced subsets containing 10%, 50%, or 100% of the 50,000 training images. Each model gets one pass through its subset and uses all 10,000 test images. Increasing the fraction increases the update budget. This measures performance per presented example under a fixed epoch budget.
- Adaptation holds labels fixed and swaps red and blue channels beginning in epoch four of six. The same examples appear in both phases. Clean and swapped-domain accuracy are measured after every epoch, including immediately before the shift. Data-efficiency and adaptation compare conventional BP (T = 1) with PC (T = 4). The four-step schedule allows a supervised error to reach the first convolution.
- The three seeds are the original CIFAR seeds. Model initialization, subset membership, ordering and evaluation are paired across methods for each seed. Epoch timers include pixel conversion, transfers and optimizer updates, synchronize CUDA, and exclude evaluation, checkpointing and process startup. Peak memory is PyTorch allocated memory during training, including live model and optimizer tensors. It excludes driver overhead.

## Execution

Run commands from the project directory with Python 3.12. Use a CUDA-enabled PyTorch build on GPU nodes. Install dependencies in an isolated environment with `python -m pip install -r requirements.txt`. On this cluster the experiments use a pre-existing read-only PyTorch environment and an isolated plotting environment. No upstream trainer or Ray installation is required.

```bash
python -m unittest discover -s tests -v
python -m pcstudy.toy
curl -fL -o /tmp/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
python -m pcstudy.data /tmp/cifar-10-python.tar.gz
python -m pcstudy.run baseline --index 0 --device cuda
python -m pcstudy.run sensitivity --seed-index 0 --device cuda
python -m pcstudy.summarize
```

The loader verifies the canonical archive MD5 before reading the named batches. Data are stored as uint8 arrays. For a new installation, create the data and checkpoint directories on shared storage with sufficient space. A completed trial writes JSON and releases its intermediate checkpoint. Epoch-boundary checkpoints are written by atomic rename, hold the Adam state and metrics, and resume on a repeated command. The full 80-epoch profile checkpoints every fifth epoch to limit shared-filesystem I/O. Short profiles checkpoint every epoch. The epoch seed determines all permutations. A per-trial lock serializes duplicate invocations. A preemption may repeat work since the last checkpoint. Run different protocols in separate output directories or checkouts.

## Cluster execution

The inspected cluster exposes an interruptible GPU partition with a 90-day limit and L40S nodes. The supplied worker requests one L40S, two CPUs, 8 GiB host memory and 40 minutes. Each array processes one seed per task and permits one running task at a time. Submit from the shared repository. On another cluster, adjust the partition, constraint, account and time limit after checking `sinfo`. Re-submit the same stage to resume eligible checkpoints.

```bash
export TRAIN_PYTHON=/scratch/prj/eng_ecasis/openimages_v7_research/venv_phase3/bin/python
export PLOT_PYTHON="$PWD/.plotenv/bin/python"
bash slurm/submit.sh pilot
# After verifying the pilot, run remaining conditions (completed trials are reused).
bash slurm/submit.sh series
```

Each submission attaches an after-any CPU aggregation job so partial completions can be inspected. Per-seed JSON is authoritative. The summary counts completed seeds per condition, computes means and sample SD, and plots individual observations. The published-horizon profile has much larger compute requirements. Use checkpoint resumption to stay within the 40-minute allocation cap. Slurm logs are under `logs/`.

## Repository map and provenance

- [pcstudy/toy.py](pcstudy/toy.py), [learning.py](pcstudy/learning.py) and [data.py](pcstudy/data.py) implement the trajectory, convolutional rules and paired data pipeline.
- [configs/study.json](configs/study.json) specifies the conditions. [run.py](pcstudy/run.py) enumerates and executes them. [summarize.py](pcstudy/summarize.py) regenerates the comparison figures and tables.
- The implementation was independently written from the equations and inspected experiment settings. The reference directory contains the upstream Figure 4i source table, numeric columns extracted from the archived trajectory, and the upstream AGPL-3.0 license. See [reference/README.md](reference/README.md) for exact sources and artifact checksums.
- Song, Millidge, Salvatori, Lukasiewicz, Xu and Bogacz, *Nature Neuroscience* 27 (2024), 348–358. [Paper](https://doi.org/10.1038/s41593-023-01514-1) · [Pinned official code](https://github.com/YuhangSong/Prospective-Configuration/tree/625d52678b3d4cab2dbc403b1d6ee0cfc004aea0)

For an optional direct check against the original CNN trainer, add the pinned official checkout to PYTHONPATH along with this project, install the upstream plotting dependencies (pandas, seaborn, Matplotlib and tqdm), then run `python tests/upstream_parity.py`. Both models use the same initialization and two batches of synthetic data. The default test suite also compares every reproduced toy coordinate with the archived values.

The site run grouped all short profiles in one sequential allocation with `slurm/run.sbatch study` to keep hardware fixed across comparisons. The initial eligible GPU constraint included L40S, A100, A40, A30 and H100. Scheduling estimates favored the authorized project H200 queue, so the single pending allocation was moved to tier1_gpu with an H200 constraint and a 40-minute time limit. The Slurm arrays are provided for independent repeats. The aggregator refreshes the measured section of REPORT.md from completed trial JSON.

The CPU pilot is a small independent CIFAR-10 sensitivity check using 200 training images, 500 test images, batch size 20 and two epochs. It runs conventional BP and PC with 1, 4 and 16 steps. Its CPU timing belongs to this profile only. Use `python -m pcstudy.run cpu_pilot --device cpu` on a CPU compute node.

For a closer Figure 4i check, `python -m pcstudy.run published_horizon --seed-index 0` runs the original 80-epoch duration, one published seed, one original learning rate and both rules. Each trial has 318,720 Adam steps. Compare the **minimum error** column with the matching upstream seed and learning rate. The early-horizon baseline and the independent final-accuracy studies answer different questions.

## Mechanism and computation study

[MECHANISM_REPORT.md](MECHANISM_REPORT.md) contains the three-seed Figure 4i reproduction, output-head factorial, component profiling, controlled schedules, stopping policies and output-space target alignment. Original result JSONs remain the source of the two historical head conditions. `head_swap` inherits its data, seeds and optimizer settings from `published_horizon`. Its BP/linear and PC/ReLU trials have a separate output directory. ReLU applies during PC energy computation and feedforward evaluation. Completed new head trials keep final weights under `checkpoints/head_swap`.

```bash
python -m unittest discover -s tests -v
# Six missing 80-epoch trials, serialised on the original GPU model
sbatch --parsable --array=0-5%1 slurm/mechanism.sbatch head_swap
# One allocation for the three independent short validation and profiling runs
sbatch --parsable --array=0 slurm/mechanism.sbatch probes_all
# Regenerate the extension report and figures from available records
python -m pcstudy.mechanism_report
```

The extension worker requests 40 minutes and sets a save deadline three minutes before allocation end. The head study commits an atomic model/Adam/history checkpoint each epoch. Completed trials return immediately. Near the deadline the worker requeues its own array element, up to eight times. After a hard timeout or site-specific requeue rejection, the same command resumes from the latest committed epoch. The short probe suite saves individual four-epoch trials, selection decisions and component profiles separately and skips completed units. A hard interruption can repeat one such unit. Training clocks exclude queue, checkpoint, validation and plotting time. Slurm administrative limits take precedence over any earlier wall-time examples in this README.

[configs/mechanism.json](configs/mechanism.json) fixes the independent study design. Validation selection uses seed 1975 before opening the test endpoint for the chosen policy. Three evaluation seeds then use paired training, validation and test indices. [pcstudy/schedules.py](pcstudy/schedules.py) defines independent activity and weight budgets, energy- and activity-based stopping, and cosine target alignment. The fixed all-update gradient and Adam state are regression-tested against the production trainer. The original toy and Figure 4i paths retain their update schedules.

The four-head diagnostic replays one historical minibatch per seed to recover comparable gradient traces without retraining the original baselines. The alignment and schedule experiments use much shorter horizons than Figure 4i. The utilisation profile samples the assigned device while repeating an on-device minibatch, with per-section CUDA events collected in a separate pass. The complete per-seed raw measurements live under `results/mechanism/cuda`. To run the same smaller learning experiments on a CPU for debugging, use `python -m pcstudy.probes --device cpu --seed-index 0`; this keeps CPU measurements separate and skips CUDA profiling.

To define another schedule study, copy the mechanism JSON, change `head` (linear or relu), `schedules` (rule, maximum inner steps, exact Adam updates), or the stopping thresholds, then pass `--config FILE --output NEW_DIRECTORY` to `pcstudy.probes`. The output directory records the protocol and rejects incompatible cached measurements. Each PC schedule divides the activity budget evenly into weight-update windows; fixed BP comparisons use equal step and weight counts.

For learned-head diagnostics, `sbatch --array=0 --time=00:20:00 slurm/mechanism.sbatch head_dynamics` records the first, middle and last minibatches of epoch one for all four conditions. This one-epoch replay measures information absent from the original accuracy curves. It uses the same image order and optimizer schedule, records gradient norms before Adam, and makes free output predictions on a fixed 200-image probe. The report checks replayed epoch-one accuracy against the corresponding archived trial. Run `python -m pcstudy.mechanism_report` after these measurements complete.

## Final investigation

[Final research report](FINAL_REPORT.md) · [Per-seed training results](results/final_summary/runs.csv) · [Time to thresholds](results/final_summary/thresholds.csv) · [Per-step diagnostic table](results/final_summary/diagnostics.csv.gz)

The full-horizon comparison reuses completed BP/linear and PC/linear baselines. Its six additional trials use the two schedules in [configs/final.json](configs/final.json). Published-horizon sampling, optimizer, initial weights and evaluation conventions apply to every run. The `schedule` field in each new result gives the executed activity and Adam budgets. The nested `config` records the inherited baseline. Epoch records contain actual counts.

From the repository root, on the inspected HPC cluster, use the following commands to reproduce a missing stage. Existing full-training results are cached. An external checkout of commit `625d52678b3d4cab2dbc403b1d6ee0cfc004aea0` supplies predictive_coding for the Figure 3a command. Use the training Python for torch commands and the plotting environment for tables.

```bash
python -m unittest discover -s tests
sbatch --array=0-5%2 slurm/final.sbatch training
sbatch --array=0-6%1 slurm/final.sbatch diagnostics
# After training and diagnostics complete
sbatch --array=0 slurm/final.sbatch endpoints
PYTHONPATH=".:$UPSTREAM:$PYTHONPATH" python -m pcstudy.figure3_control
.plotenv/bin/python -m pcstudy.final_tables
```

[Training](pcstudy/final_train.py) saves model, Adam moments and history atomically at epoch boundaries. [Trajectory reconstruction](pcstudy/final_diagnostics.py) uses independent directories, reuses archived endpoints and saves progress every five epochs. Both honor the 40-minute allocation. [Counterfactual probes](pcstudy/final_probe.py) compute free-output movement around weight updates and save internal PC activities and local errors. [Endpoint probes](pcstudy/final_endpoints.py) compare terminal models with fresh Adam. The report distinguishes these interventions from observations made during training.

The raw reconstruction directory is on project scratch. A portable [archive of the diagnostic JSONs](results/final_summary/diagnostic-json.tar.gz) is included. On another machine, extract it with `tar -xzf results/final_summary/diagnostic-json.tar.gz -C results` in a checkout with no existing `results/final_diagnostics` path. Tables and figures can then be regenerated without training.
# prospective-configuration-study
# prospective-configuration-study
