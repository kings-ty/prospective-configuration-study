# Prospective configuration and backpropagation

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

## Interpretation limits and future experiments

The sensitivity study varies both the time allowed for inference and the number of weight updates. BP controls at matching T help identify the value of repeated minibatch optimization. A follow-up could hold plasticity to the final inner step and match either elapsed time or forward/backward evaluations. That would constitute a separate CIFAR learning rule. A shared learning rate simplifies comparisons and may favor one method. Rate selection on a held-out validation set followed by a locked test evaluation would support a stronger claim.

The data-fraction study fixes epochs, so sample diversity and update count vary together. A complementary fixed-update design could isolate diversity. Synthetic noise and channel reversal test specific shifts and do not establish performance on natural corruptions. Three paired seeds describe variation in training, with limited precision for generalization across random initializations.

<!-- generated CIFAR results -->
## Measured CIFAR-10 results

Values are means ± sample SD across completed seeds. Time is summed across training epochs. The memory column is the largest training allocation per trial, averaged across seeds.

| Profile | Images per class | Device | Rule | T | Seeds | Accuracy (%) | Training (s) | Peak (MiB) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| cpu_pilot | 20 | CPU | BP | 1 | 3 | 14.20 ± 3.27 | 1.93 ± 0.58 | — |
| cpu_pilot | 20 | CPU | PC | 1 | 3 | 9.73 ± 1.15 | 1.33 ± 0.78 | — |
| cpu_pilot | 20 | CPU | PC | 4 | 3 | 23.47 ± 1.97 | 6.49 ± 0.32 | — |
| cpu_pilot | 20 | CPU | PC | 16 | 3 | 28.13 ± 0.70 | 25.93 ± 2.55 | — |

### Paired effects

PC accuracy minus BP accuracy in percentage points. Each difference uses the same seed, device, data fraction and horizon.

| Profile | Images per class | PC T | BP T | Pairs | Difference (pp) |
|---|---:|---:|---:|---:|---:|
| cpu_pilot | 20 | 1 | 1 | 3 | -4.47 ± 4.20 |
| cpu_pilot | 20 | 4 | 1 | 3 | 9.27 ± 4.01 |
| cpu_pilot | 20 | 16 | 1 | 3 | 13.93 ± 3.19 |

[Individual trials](results/trials.csv) · [Condition summaries](results/summary.csv)
 · [Cpu_pilot figure](results/cpu_pilot.png)
