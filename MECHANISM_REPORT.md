# Mechanism and computation in prospective configuration

This report separates the original Figure 4i reproduction from independent head, schedule and stopping experiments. All tables are regenerated from saved measurements. Uncertainty is sample SD across seeds unless specified.

## Findings

- **Reproduction.** At the selected Figure 4i learning rate, PC gained 2.48 ± 0.30 percentage points in peak accuracy over BP (paired seeds).
- **Mechanism depends on the head.** In 3 complete four-way pairs the mean PC-minus-BP contrast was -0.42 pp with ReLU and +2.70 pp with a linear output. Changing only the head changes the estimated benefit of the learning rule.
- **Cost trade-off.** With four Adam updates, energy stopping took 1.27 s versus 1.51 s for 16 fixed activity steps and reached 38.28% versus 36.55% mean test accuracy. Four fixed activity steps took 0.42 s and reached 38.62%. The original 16-weight-update schedule reached 40.42%. These are four-epoch measurements.


## E1 · Figure 4i at learning rate 0.0001

Peak accuracy is the complement of the authors’ minimum test error across 80 epochs. Values are percentages. SD uses seeds as replicates.

| Seed | BP + ReLU | PC + linear | Paired PC − BP (pp) | Published gap (pp) |
|---|---|---|---|---|
| 698841058 | 68.92 | 71.74 | +2.83 | +2.64 |
| 1482555873 | 69.26 | 71.52 | +2.27 | +2.29 |
| 2283198659 | 69.37 | 71.71 | +2.35 | +2.47 |
| Mean ± SD | 69.18 ± 0.23 | 71.66 ± 0.12 | 2.48 ± 0.30 | 2.47 ± 0.18 |

## E2 · Crossed output heads

The original six accuracy histories are reused in place. The six new trials change only the output activation. All four cells use the same three model seeds, batches, class counts, 80 epochs, coupled Adam decay, squared loss and 16 optimizer updates per batch.

| Condition | Completed | Peak accuracy (%) | Final accuracy (%) | Training seconds |
|---|---|---|---|---|
| BP ReLU | 3 | 69.18 ± 0.23 | 66.27 ± 0.20 | 551.75 ± 3.00 |
| BP linear | 3 | 68.96 ± 0.32 | 65.04 ± 0.90 | 544.29 ± 4.01 |
| PC linear | 3 | 71.66 ± 0.12 | 70.52 ± 0.82 | 853.77 ± 19.35 |
| PC ReLU | 3 | 68.76 ± 0.32 | 67.10 ± 0.69 | 842.58 ± 1.27 |

[All head-ablation runs by seed](results/head_ablation.csv)

| Seed | PC − BP, ReLU | PC − BP, linear | Interaction¹ | Linear − ReLU, BP | Linear − ReLU, PC |
|---|---|---|---|---|---|
| 698841058 | -0.53 | +3.15 | +3.68 | -0.33 | +3.36 |
| 1482555873 | -0.28 | +2.38 | +2.65 | -0.11 | +2.54 |
| 2283198659 | -0.46 | +2.58 | +3.04 | -0.23 | +2.81 |
| Mean ± SD | -0.42 ± 0.13 | 2.70 ± 0.40 | 3.13 ± 0.52 | -0.22 ± 0.11 | 2.90 ± 0.42 |

On the 3 complete four-way pairs, changing BP from ReLU to linear shifted its mean peak accuracy by -0.22 pp. The same head change shifted PC by +2.90 pp. The within-linear-head rule difference was +2.70 pp; the within-ReLU difference was -0.42 pp. The published cross-head gap therefore combines mechanism and head effects.
¹Difference of the two same-head rule contrasts, in percentage points. These paired comparisons use only seeds with all four completed conditions. With three seeds, effect sizes are descriptive.
[Paired head interaction](results/mechanism_figures/paired_head_interaction.png)

[Head learning curves](results/mechanism_figures/head_learning_curves.png)

## E3 · Cost

E2 timing synchronizes CUDA and includes minibatch preprocessing, transfers and optimization. Queue time, evaluation and checkpoint writes are outside the timer. The chart above averages each seed’s cumulative training time at the same epoch. Early CUDA warm-up affects short timings. Epoch memory is the PyTorch allocated peak, including live optimizer and resume-related tensors. Component-profile timings use a fresh model and optimizer after warm-up.

| Condition | s/epoch | ms/minibatch | Peak allocated MiB | s/checkpoint | Timed writes |
|---|---|---|---|---|---|
| BP ReLU | 6.90 ± 0.04 | 27.70 ± 0.15 | 182.84 ± 0.00 | unrecorded | 0 |
| BP linear | 6.80 ± 0.05 | 27.32 ± 0.20 | 182.84 ± 0.00 | 0.425 | 240 |
| PC linear | 10.67 ± 0.24 | 42.86 ± 0.97 | 226.56 ± 9.42 | unrecorded | 0 |
| PC ReLU | 10.53 ± 0.02 | 42.30 ± 0.06 | 221.12 ± 0.00 | 0.332 | 240 |

Warm device-resident batch profiling uses independent equally initialized linear heads. Each measurement includes three warm-up batches, a four-second throughput window and eight instrumented batches. CUDA event sections count device timeline intervals, including stream idle gaps. GPU utilisation is sampled by nvidia-smi; it is device-wide. The table averages per-run values.

| Condition | n | Uninstrumented ms | Forward/energy ms | Backward ms | Activity ms | Adam ms | GPU use (%) | Peak MiB |
|---|---|---|---|---|---|---|---|---|
| bp-16-16-fixed-0.0 | 3 | 25.15 ± 0.07 | 4.99 ± 0.01 | 17.00 ± 0.09 | 0.00 ± 0.00 | 2.82 ± 0.06 | 97.66 ± 0.07 | 182.84 ± 0.00 |
| pc-16-16-fixed-0.0 | 3 | 40.11 ± 0.13 | 9.30 ± 0.05 | 26.50 ± 0.05 | 0.76 ± 0.00 | 4.96 ± 0.07 | 67.86 ± 0.23 | 221.12 ± 0.00 |
| pc-16-4-activity-0.001 | 3 | 24.97 ± 0.15 | 5.85 ± 0.02 | 16.20 ± 0.03 | 1.30 ± 0.00 | 1.18 ± 0.00 | 69.92 ± 0.21 | 221.12 ± 0.00 |
| pc-16-4-energy-0.01 | 3 | 35.37 ± 0.18 | 9.74 ± 0.05 | 26.24 ± 0.07 | 1.12 ± 0.01 | 1.19 ± 0.00 | 68.67 ± 0.21 | 221.12 ± 0.00 |
| pc-16-4-fixed-0.0 | 3 | 36.78 ± 0.06 | 9.61 ± 0.02 | 26.25 ± 0.07 | 0.75 ± 0.00 | 1.20 ± 0.00 | 68.98 ± 0.13 | 221.12 ± 0.00 |

For bp-16-16-fixed-0.0, differentiate was the largest measured section (17.00 ms per minibatch; 68.5% of summed event time).
For pc-16-16-fixed-0.0, differentiate was the largest measured section (26.50 ms per minibatch; 63.8% of summed event time).

### E2 output and gradient diagnostics

All four cells use a matched replay of just the first Figure 4i training batch at initialization for each seed. Reported output quantiles use free predictions after 16 updates. Gradient norms are raw loss-gradient L2 norms immediately before Adam and exclude coupled decay. These measurements describe the initial update. Historical baseline weights were not retained after training.

| Rule/head | n | P10 | Median | P90 | Zero scores (%) | Final conv1 grad norm | Final head grad norm |
|---|---|---|---|---|---|---|---|
| bp_linear | 3 | 0.019 | 0.093 | 0.199 | 0.00 ± 0.00 | 9.900 | 15.621 |
| bp_relu | 3 | 0.000 | 0.053 | 0.189 | 30.48 ± 22.84 | 8.074 | 14.668 |
| pc_linear | 3 | 0.025 | 0.052 | 0.089 | 0.00 ± 0.00 | 104.928 | 30.197 |
| pc_relu | 3 | 0.000 | 0.037 | 0.087 | 23.72 ± 22.77 | 134.450 | 23.502 |

[Head diagnostics](results/mechanism_figures/head_diagnostics.png)


### Learned outputs and gradients during epoch one

For each head/rule/seed we replayed the first epoch using the original shuffled image IDs. At batches 1, 125 and 249 we recorded gradient norms at every inner update and output quantiles on the same 200 evaluation images before and after the update sequence. The evaluation images were used for description only. The table shows the last probe, after batch 249; gradient columns are the last inner step before Adam.

| Rule/head | n | Target score median | Other score median | Scores at zero (%) | Conv1 grad norm | Head grad norm |
|---|---|---|---|---|---|---|
| bp linear | 3 | 0.42 ± 0.01 | 0.03 ± 0.00 | 0.00 ± 0.00 | 67.84 ± 29.62 | 18.18 ± 1.00 |
| bp relu | 3 | 0.40 ± 0.07 | 0.00 ± 0.00 | 77.32 ± 1.89 | 47.26 ± 2.01 | 25.68 ± 2.48 |
| pc linear | 3 | 0.27 ± 0.01 | 0.07 ± 0.00 | 0.00 ± 0.00 | 21.82 ± 10.05 | 2.21 ± 0.16 |
| pc relu | 3 | 0.24 ± 0.04 | 0.00 ± 0.00 | 52.42 ± 1.57 | 18.74 ± 15.53 | 4.58 ± 3.57 |

The largest absolute epoch-one accuracy difference across 12 matched saved/replayed endpoints was 0.0000 pp.
[Learned output distributions](results/mechanism_figures/learned_output_distributions.png)

## E4–E6 · Controlled schedules, adaptive stopping and alignment

Independent CIFAR-10 study with linear heads, 2,000 balanced training images, 1,000 disjoint validation images and four epochs. The test endpoint uses a fixed balanced 2,000-image subset per seed. A/W denotes maximum inner steps and exact Adam updates per minibatch. Each of W windows ends with one weight update. Fixed A=16/W=16 is numerically equivalent to the original PC update schedule.

Adaptive policies have four windows of up to four steps. Checking starts on the second step of each window. Energy uses absolute relative change within the window. Activity uses the relative norm of the proposed activity move. Both preserve four Adam updates per batch. Activity-rate discounting remains active independently. Validation chooses among tolerances 0.001 and 0.01 on a separate tuning seed, preferring fewer iterations within one percentage point of fixed A16/W4 validation accuracy. If neither qualifies, the best validation candidate is flagged exploratory.
Independent cross-check of the Figure 3 output-space definition on the previously saved deterministic toy trajectory. This uses the first weight update, target (1, 1) and the free output (w1, 2w2).

| Toy rule | T | First-update target alignment |
|---|---|---|
| BP | 1 | 0.85749 |
| PC | 128 | 0.97438 |
| PC | 1 | undefined (zero move) |
| PC | 4 | 0.90045 |
| PC | 16 | 0.97068 |


| Policy | Selected tolerance | Met validation margin |
|---|---|---|
| energy | 0.01 | True |
| activity | 0.001 | True |


| Rule-A-W-policy-tolerance | n | Final test (%) | Training (s) | Executed steps/batch | Adam updates/batch | Alignment |
|---|---|---|---|---|---|---|
| bp-1-1-fixed-0.0 | 3 | 34.67 ± 1.33 | 0.09 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.147 ± 0.010 |
| bp-16-16-fixed-0.0 | 3 | 43.67 ± 2.03 | 1.03 ± 0.00 | 16.00 ± 0.00 | 16.00 ± 0.00 | 0.585 ± 0.022 |
| pc-16-1-fixed-0.0 | 3 | 33.22 ± 1.58 | 1.47 ± 0.01 | 16.00 ± 0.00 | 1.00 ± 0.00 | 0.158 ± 0.014 |
| pc-16-16-fixed-0.0 | 3 | 40.42 ± 1.90 | 1.64 ± 0.01 | 16.00 ± 0.00 | 16.00 ± 0.00 | 0.386 ± 0.016 |
| pc-16-4-activity-0.001 | 3 | 37.33 ± 0.28 | 1.20 ± 0.04 | 12.15 ± 0.38 | 4.00 ± 0.00 | 0.212 ± 0.015 |
| pc-16-4-energy-0.01 | 3 | 38.28 ± 0.78 | 1.27 ± 0.01 | 13.35 ± 0.12 | 4.00 ± 0.00 | 0.218 ± 0.016 |
| pc-16-4-fixed-0.0 | 3 | 36.55 ± 1.72 | 1.51 ± 0.01 | 16.00 ± 0.00 | 4.00 ± 0.00 | 0.218 ± 0.014 |
| pc-4-1-fixed-0.0 | 3 | 34.88 ± 0.73 | 0.39 ± 0.01 | 4.00 ± 0.00 | 1.00 ± 0.00 | 0.152 ± 0.018 |
| pc-4-4-fixed-0.0 | 3 | 38.62 ± 0.45 | 0.42 ± 0.01 | 4.00 ± 0.00 | 4.00 ± 0.00 | 0.249 ± 0.019 |

[Schedule cost and alignment](results/mechanism_figures/schedule_cost_and_alignment.png)

Figure 3 defines alignment in output space. For each example we compute the cosine between target minus free prediction before learning and free prediction after learning minus free prediction before learning. We measure the first real minibatch each epoch and exclude zero-norm vectors. The upstream Figure 3 configuration uses batch size one and takes the first output vector. Our CNN extension computes that same cosine separately for each image after a shared minibatch update. The report averages defined examples within seed and then reports between-seed SD. [Song et al., Figure 3](https://doi.org/10.1038/s41593-023-01514-1) · [Upstream calculation, lines 184–210](https://github.com/YuhangSong/Prospective-Configuration/blob/625d52678b3d4cab2dbc403b1d6ee0cfc004aea0/experiments/nature_target_alignment/base.yaml#L184-L210)

| Paired change | n | Change in accuracy (pp) | Change in alignment |
|---|---|---|---|
| Relaxation budget 4 → 16 at W=4 | 3 | -2.07 ± 2.09 | -0.03 ± 0.01 |
| Relaxation budget 4 → 16 at W=1 | 3 | -1.67 ± 1.55 | 0.01 ± 0.00 |
| Weight budget 1 → 4 at A=16 | 3 | 3.33 ± 3.23 | 0.06 ± 0.01 |
| Weight budget 4 → 16 at A=16 | 3 | 3.87 ± 2.28 | 0.17 ± 0.01 |
| BP → PC at 16 Adam steps | 3 | -3.25 ± 1.74 | -0.20 ± 0.03 |
| BP → PC at one Adam step | 3 | -1.45 ± 0.83 | 0.01 ± 0.02 |
| activity stopping vs original A16/W16 | 3 | -3.08 ± 2.14 | -0.17 ± 0.02 |
| activity stopping vs short fixed A4/W4 | 3 | -1.28 ± 0.72 | -0.04 ± 0.01 |
| energy stopping vs original A16/W16 | 3 | -2.13 ± 1.40 | -0.17 ± 0.01 |
| energy stopping vs short fixed A4/W4 | 3 | -0.33 ± 0.40 | -0.03 ± 0.01 |
| activity stopping vs fixed W=4 | 3 | 0.78 ± 1.62 | -0.01 ± 0.00 |
| energy stopping vs fixed W=4 | 3 | 1.73 ± 2.20 | -0.00 ± 0.00 |

The matched 16-update CNN comparison gave mean alignment 0.386 for PC and 0.585 for BP. The toy circuit’s higher PC alignment did not carry over to this short CNN protocol. The adaptive comparisons therefore measure preservation of the fixed PC control’s alignment, and cannot establish a CNN advantage over BP.
Against fixed A16/W4, pc-16-4-activity-0.001 changed final test accuracy by 0.78 ± 1.62 pp and achieved a training speed ratio of 1.26 ± 0.04× (fixed time divided by adaptive time).
Against fixed A16/W4, pc-16-4-energy-0.01 changed final test accuracy by 1.73 ± 2.20 pp and achieved a training speed ratio of 1.19 ± 0.02× (fixed time divided by adaptive time).

## Interpretation

The short schedule study separates two effects that were coupled in Figure 4i. At four weight updates, increasing the number of activity steps can be tested directly against fixed A4/W4. Adaptive speedups are measured against fixed A16/W4 with the same plasticity budget. The schedule table also includes the cheaper fixed A4/W4 control and the original A16/W16 budget. Higher mean accuracy on a three-seed pilot does not establish equivalence at the 80-epoch endpoint.

The deterministic toy and the CNN probe measure the same output-space cosine on different tasks. A fixed 16-step CNN comparison tests whether the toy alignment advantage generalizes to minibatch learning. The adaptive comparison tests the change from the fixed four-weight-update control. Neither metric measures forgetting across subsequent tasks.

## Limitations

The E1/E2 endpoint selects the best test epoch to match the paper. New thresholds are selected on validation data only. Reduced-budget schedule results cannot establish 80-epoch equivalence. Three seeds give limited precision for interactions or equivalence claims. Timing includes implementation and hardware effects. No DDP or mixed precision was introduced.

## Reproducibility

The original trainer retained zero maximum output deviation against the pinned upstream CPU parity example. The extension checks fixed-schedule parameter and Adam-moment parity, the ReLU energy gradient gate, a finite-difference activity derivative, the number of Adam steps after early stopping, alignment geometry, and exact head-model weights after simulated interruption and resume. The first-epoch replay is also checked against saved GPU endpoints. [Tests](tests) · [Protocol](configs/mechanism.json) · [Execution instructions](README.md)
