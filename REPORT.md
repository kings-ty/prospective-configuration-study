# Prospective configuration and backpropagation

[Final investigation](FINAL_REPORT.md) covers output gating, target alignment and full-horizon efficiency.

The follow-up [mechanism and computation report](MECHANISM_REPORT.md) contains the full three-seed reproduction, crossed output heads, component profiles, controlled update schedules and target alignment.

## Questions and endpoints

Does inferring hidden activity before the weight update reduce the number of weight updates required to approach a target? Does that benefit survive accounting for training time, memory and repeated optimizer steps? We expected the two-weight circuit to approach its optimum with fewer weight updates under the published PC schedule. For CIFAR-10 we expected very short PC relaxation to restrict credit assignment to the early layers, and longer relaxation to cost more time. The direction of effects on noise robustness and adaptation was left open.

The two-weight experiment uses the complete published trajectory. The CIFAR reproduction target is Figure 4i at learning rate 0.0001. The early-horizon check uses one epoch, while the paper reports a minimum over 80 epochs. The independent experiments use final test accuracy, a common linear output layer and paired seeds. Repeated epoch observations and individual test images are not independent training replicates. [Protocol and implementation details](README.md)

## Reproduced weight trajectories

Both independent trajectories matched the authors’ saved weights through all 15 reported points. Across the two coordinates and 15 observations per rule, the maximum absolute difference was 5.96 × 10⁻⁸ for BP and 5.36 × 10⁻⁷ for PC. This comparison uses the stored coordinates directly. [Regression targets](reference/trajectory.csv) · [Run data](results/trajectory.csv)

| Rule and activity steps | Loss after 1 weight update | After 4 | After 14 |
|---|---:|---:|---:|
| BP, published | 0.3600 | 0.01680 | 6.14 × 10⁻⁷ |
| PC, 128, published | 0.05240 | 0.00003424 | 5.15 × 10⁻¹⁴ |
| PC, 1, independent | 1.0000 | 1.0000 | 1.0000 |
| PC, 4, independent | 0.2175 | 0.01782 | 4.27 × 10⁻⁶ |
| PC, 16, independent | 0.06008 | 0.00006396 | 7.11 × 10⁻¹⁴ |

The loss is half squared prediction error at the feedforward output. The first BP update overshoots the optimal second weight of 0.5 and reaches 0.8. The published PC update reaches 0.559. At T = 1, hidden activity still equals the forward prediction when the weight gradient is computed, so its prediction error and the weight update are zero. By T = 16 much of the 128-step benefit is present. PC and BP have different published learning rates, and PC performs extra activity updates. This deterministic circuit establishes a trajectory and mechanism, without estimating a population effect or a speed advantage.

![Weight trajectories and sensitivity to inference steps](results/trajectory.png)

## CIFAR-10 numerical validation and historical target

A direct CPU comparison with the pinned official CNN model factory and PCTrainer used three synthetic images, two consecutive batches and 16 inner iterations per batch. The maximum absolute difference between the two implementations’ final feedforward scores was zero for each rule. This checks signs, update ordering, repeated BP updates, output nonlinearity and persistent optimizer state on this input. It does not test historical data permutations or GPU kernels. [Parity check](tests/upstream_parity.py)

At learning rate 0.0001 the **authors’** mean minimum test errors were 31.19% for BP and 28.72% for PC (three seeds each over 80 epochs). The reproduction preserves the official class slicing, drop-last behavior, output-head difference and Adam update cadence. Every tie for the maximum output score counts as an error, as in the upstream metric. [Upstream measurements](reference/fig4-i.csv)

## CPU sensitivity pilot

With 200 balanced training images and two epochs, PC accuracy increased from 9.73% at T = 1 to 23.47% at T = 4 and 28.13% at T = 16 (three seeds, 500 test images per seed). Mean training time rose from 1.33 s to 6.49 s and 25.93 s respectively. Conventional BP reached 14.20% in 1.93 s. T changes the number of Adam updates as well as inference depth. Fixed run order and process warm-up can affect short timings. The larger sensitivity profile includes repeated-update BP controls.

## What the independent GPU experiments showed

All four short profiles finished on the same H200 across the same three seeds. With 2,000 training examples, increasing PC from 4 to 16 inner steps raised mean final accuracy from 38.62% to 40.42%, while mean training time increased from 0.48 s to 1.78 s. Repeated-update BP attained 41.47% and 43.67% at the same respective update counts. At T = 16, PC used 221.12 MiB of peak allocated GPU memory versus 182.84 MiB for BP. At T = 1, CIFAR PC can train its output layer, but all hidden prediction errors are initially zero, so the first three weight blocks receive only Adam weight decay on that step. Some first trials include CUDA initialization overhead, particularly BP T = 1. Small differences in wall time should be interpreted in light of that variability.

After one epoch, four-step PC led conventional BP by 5.41 percentage points with 10% of CIFAR-10 and by 3.64 points with 50%. At 100% it trailed by 0.98 points. PC received four optimizer updates per batch in these comparisons. With strong Gaussian noise (σ = 0.3), the 16-step models reached 19.22% for PC and 21.38% for BP. Accuracy drops from clean inputs were similar (21.20 and 22.28 points). The near-chance one-step PC model had little accuracy left to lose.

Both methods adapted to the red/blue swap. From immediately before the switch to the end of training, swapped-domain accuracy increased by 18.72 points for PC and 18.33 for BP. PC started higher on the shifted domain and ended higher. Its clean-domain accuracy also fell more, by 11.30 points versus 7.75. The measured gains provide little separation in adaptation speed under this schedule. [Adaptation by epoch](results/adaptation-curve.png)

## Interpretation limits and future experiments

The sensitivity study varies both the time allowed for inference and the number of weight updates. BP controls at matching T help identify the value of repeated minibatch optimization. A follow-up could hold plasticity to the final inner step and match either elapsed time or forward/backward evaluations. That would constitute a separate CIFAR learning rule. The official output-head difference also prevents attributing the historical BP–PC gap solely to credit assignment. The independent profiles match the heads but change other aspects of the protocol. A shared learning rate simplifies comparisons and may favor one method. Rate selection on a held-out validation set followed by a locked test evaluation would support a stronger claim.

The data-fraction study fixes epochs, so sample diversity and update count vary together. A complementary fixed-update design could isolate diversity. Synthetic noise and channel reversal test specific shifts and do not establish performance on natural corruptions. Three paired seeds describe variation in training, with limited precision for generalization across random initializations.

<!-- generated CIFAR results -->
## Full-horizon Figure 4i comparison

Each row uses the minimum test error across all 80 epochs, at learning rate 0.0001. The difference is the reproduced error minus the authors’ value for that rule and seed.

| Rule | Seed | Best epoch | Reproduced error (%) | Authors’ error (%) | Difference (pp) |
|---|---:|---:|---:|---:|---:|
| BP | 1482555873 | 7 | 30.74 | 31.27 | -0.52 |
| PC | 1482555873 | 64 | 28.48 | 28.98 | -0.50 |
| BP | 2283198659 | 7 | 30.63 | 31.60 | -0.97 |
| PC | 2283198659 | 71 | 28.29 | 29.13 | -0.85 |
| BP | 698841058 | 16 | 31.08 | 30.69 | +0.39 |
| PC | 698841058 | 55 | 28.26 | 28.05 | +0.20 |

Across 3 matched seeds the mean BP-minus-PC minimum-error difference was +2.48 percentage points here and +2.47 in the published source data. A positive difference favors PC.

[Per-seed source comparison](results/reproduction.csv) · [80-epoch learning curves](results/reproduction-curve.png)

## Measured CIFAR-10 results

Values are means ± sample SD across completed seeds. Time is summed across training epochs. The memory column is the largest training allocation per trial, averaged across seeds.

| Profile | Images per class | Device | Rule | T | Seeds | Accuracy (%) | Training (s) | Peak (MiB) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| adaptation | 200 | NVIDIA H200 | BP | 1 | 3 | 23.22 ± 2.57 | 0.34 ± 0.13 | 182.84 ± 0.00 |
| adaptation | 200 | NVIDIA H200 | PC | 4 | 3 | 26.20 ± 1.90 | 0.77 ± 0.07 | 221.12 ± 0.00 |
| baseline | 4999 | NVIDIA H200 | BP | 16 | 3 | 58.30 ± 1.48 | 10.45 ± 6.45 | 182.84 ± 0.00 |
| baseline | 4999 | NVIDIA H200 | PC | 16 | 3 | 50.67 ± 0.44 | 10.60 ± 0.09 | 221.12 ± 0.00 |
| cpu_pilot | 20 | CPU | BP | 1 | 3 | 14.20 ± 3.27 | 1.93 ± 0.58 | — |
| cpu_pilot | 20 | CPU | PC | 1 | 3 | 9.73 ± 1.15 | 1.33 ± 0.78 | — |
| cpu_pilot | 20 | CPU | PC | 4 | 3 | 23.47 ± 1.97 | 6.49 ± 0.32 | — |
| cpu_pilot | 20 | CPU | PC | 16 | 3 | 28.13 ± 0.70 | 25.93 ± 2.55 | — |
| fraction | 500 | NVIDIA H200 | BP | 1 | 3 | 30.31 ± 1.07 | 0.17 ± 0.14 | 182.84 ± 0.00 |
| fraction | 500 | NVIDIA H200 | PC | 4 | 3 | 35.72 ± 1.62 | 0.29 ± 0.02 | 221.12 ± 0.00 |
| fraction | 2500 | NVIDIA H200 | BP | 1 | 3 | 42.21 ± 1.11 | 0.43 ± 0.01 | 182.84 ± 0.00 |
| fraction | 2500 | NVIDIA H200 | PC | 4 | 3 | 45.85 ± 0.86 | 1.46 ± 0.05 | 221.12 ± 0.00 |
| fraction | 5000 | NVIDIA H200 | BP | 1 | 3 | 47.72 ± 0.63 | 0.84 ± 0.01 | 182.84 ± 0.00 |
| fraction | 5000 | NVIDIA H200 | PC | 4 | 3 | 46.74 ± 0.15 | 2.88 ± 0.05 | 221.12 ± 0.00 |
| published_horizon | 4999 | NVIDIA H200 | BP | 16 | 3 | 66.27 ± 0.20 | 551.75 ± 3.00 | 182.84 ± 0.00 |
| published_horizon | 4999 | NVIDIA H200 | PC | 16 | 3 | 70.52 ± 0.82 | 853.77 ± 19.35 | 226.56 ± 9.42 |
| sensitivity | 200 | NVIDIA H200 | BP | 1 | 3 | 34.67 ± 1.33 | 0.77 ± 1.06 | 182.84 ± 0.00 |
| sensitivity | 200 | NVIDIA H200 | BP | 4 | 3 | 41.47 ± 0.60 | 0.38 ± 0.03 | 182.84 ± 0.00 |
| sensitivity | 200 | NVIDIA H200 | BP | 16 | 3 | 43.67 ± 2.03 | 1.08 ± 0.01 | 182.84 ± 0.00 |
| sensitivity | 200 | NVIDIA H200 | PC | 1 | 3 | 10.58 ± 0.64 | 0.26 ± 0.19 | 221.12 ± 0.00 |
| sensitivity | 200 | NVIDIA H200 | PC | 4 | 3 | 38.62 ± 0.45 | 0.48 ± 0.00 | 221.12 ± 0.00 |
| sensitivity | 200 | NVIDIA H200 | PC | 16 | 3 | 40.42 ± 1.90 | 1.78 ± 0.12 | 221.12 ± 0.00 |

### Paired effects

PC accuracy minus BP accuracy in percentage points. Each difference uses the same seed, device, data fraction and horizon.

| Profile | Images per class | PC T | BP T | Pairs | Difference (pp) |
|---|---:|---:|---:|---:|---:|
| adaptation | 200 | 4 | 1 | 3 | 2.98 ± 1.30 |
| baseline | 4999 | 16 | 16 | 3 | -7.63 ± 1.85 |
| cpu_pilot | 20 | 1 | 1 | 3 | -4.47 ± 4.20 |
| cpu_pilot | 20 | 4 | 1 | 3 | 9.27 ± 4.01 |
| cpu_pilot | 20 | 16 | 1 | 3 | 13.93 ± 3.19 |
| fraction | 500 | 4 | 1 | 3 | 5.41 ± 0.55 |
| fraction | 2500 | 4 | 1 | 3 | 3.64 ± 1.20 |
| fraction | 5000 | 4 | 1 | 3 | -0.98 ± 0.59 |
| published_horizon | 4999 | 16 | 16 | 3 | 4.25 ± 1.02 |
| sensitivity | 200 | 1 | 1 | 3 | -24.08 ± 1.96 |
| sensitivity | 200 | 4 | 4 | 3 | -2.85 ± 0.26 |
| sensitivity | 200 | 16 | 16 | 3 | -3.25 ± 1.74 |

### Noise robustness

Final sensitivity models on the same test images. Decreases relative to clean accuracy are paired within model.

| Rule | T | Seeds | σ = 0.1 accuracy (%) | Drop (pp) | σ = 0.3 accuracy (%) | Drop (pp) |
|---|---:|---:|---:|---:|---:|---:|
| BP | 1 | 3 | 33.12 ± 2.58 | 1.55 ± 1.78 | 18.65 ± 4.19 | 16.02 ± 3.21 |
| BP | 4 | 3 | 37.78 ± 1.10 | 3.68 ± 0.93 | 18.43 ± 3.15 | 23.03 ± 2.70 |
| BP | 16 | 3 | 38.32 ± 1.73 | 5.35 ± 1.70 | 21.38 ± 1.48 | 22.28 ± 2.61 |
| PC | 1 | 3 | 10.42 ± 0.58 | 0.17 ± 0.08 | 10.07 ± 0.20 | 0.52 ± 0.55 |
| PC | 4 | 3 | 36.45 ± 1.64 | 2.17 ± 1.25 | 16.75 ± 1.73 | 21.87 ± 1.46 |
| PC | 16 | 3 | 36.52 ± 1.36 | 3.90 ± 0.57 | 19.22 ± 0.46 | 21.20 ± 1.79 |

[Noise-response curves with between-seed SD](results/noise.png)

### Adaptation

The switch follows epoch 3. Gain compares swapped-domain accuracy in epoch 6 with its pre-switch value. Retention is clean accuracy at epoch 6 minus clean accuracy at epoch 3.

| Rule | Seeds | Pre-switch swapped (%) | Final swapped (%) | Gain (pp) | Retention (pp) |
|---|---:|---:|---:|---:|---:|
| BP | 3 | 15.70 ± 3.06 | 34.03 ± 1.79 | 18.33 ± 1.71 | -7.75 ± 5.03 |
| PC | 3 | 19.25 ± 1.43 | 37.97 ± 1.33 | 18.72 ± 1.89 | -11.30 ± 1.52 |

[Individual trials](results/trials.csv) · [Condition summaries](results/summary.csv)
 · [Adaptation figure](results/adaptation.png)
 · [Baseline figure](results/baseline.png)
 · [Cpu_pilot figure](results/cpu_pilot.png)
 · [Fraction figure](results/fraction.png)
 · [Published_horizon figure](results/published_horizon.png)
 · [Sensitivity figure](results/sensitivity.png)
