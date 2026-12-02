# What changes when neural activity is inferred before plasticity?

On the Figure 4i CIFAR-10 task, 16-step PC with a linear head reached the highest peak and final accuracy. Three follow-up investigations explain different parts of this result. A backward-only intervention establishes how the output gate changes PC’s activity and weight gradients. Target alignment depends strongly on when and on which examples it is measured. Both tested ways of reducing the Adam budget sacrificed accuracy over 80 epochs.

The historical reproduction used three published seeds, paired initialization and minibatch order, and the authors’ minimum-test-error-over-training endpoint. The original cross-head peak advantage was 2.48 ± 0.30 percentage points, close to 2.47 ± 0.18 in the published source table at this learning rate. The four-way factorial, intervention experiments and computational comparisons below are independent extensions. All ± values below denote sample SD across three training seeds. [Original study](https://www.nature.com/articles/s41593-023-01514-1) · [Protocol configurations](configs) · [Per-seed measurements](results/trials.csv)

## Reproduction and independent implementation

The Figure 4i reproduction uses two stride-two convolutions (64 and 128 channels), a 512-unit hidden layer and ten outputs. The original BP condition applies ReLU after the output affine map. PC uses a linear output. The seed-specific class slices contain 4,999 train and 999 test examples per class. Dropping the incomplete minibatch gives 249 train batches and 49 test batches of 200 per epoch. A tie for the maximum score counts as an error. The reported peak comes from selecting the best test epoch, mirroring the source endpoint. This selection is optimistic for deployment. The seeds pair the runs within this project; independent permutations and software versions can affect agreement with the published values.

| Seed | BP/ReLU peak | PC/linear peak | Reproduced gap | Published gap |
|---|---:|---:|---:|---:|
| 1482555873 | 69.26% | 71.52% | 2.27 pp | 2.29 pp |
| 698841058 | 68.92% | 71.74% | 2.83 pp | 2.64 pp |
| 2283198659 | 69.37% | 71.71% | 2.35 pp | 2.47 pp |

BP differentiates half the sum of squared output residuals end to end. For PC, let $z_l$ be the hidden preactivation state, $p_l$ the affine prediction from the preceding activated state, $a$ the output and $y$ the one-hot target. The implemented energy is

$$E = \tfrac12 \sum_l \lVert z_l-p_l\rVert^2 + \tfrac12 \lVert a-y\rVert^2.$$

The sums run over the whole minibatch. At initialization each state equals its detached feedforward prediction. One differentiation at the current state and weights supplies both gradients. Activities move by gradient descent (initial step size 0.5); weights move with Adam using the parameter gradient from the same evaluation. A nondecreasing energy halves the subsequent activity step size. The baseline repeats this 16 times, as does BP for its weight updates. The adaptive extension changes when a relaxation window ends. [Implementation](pcstudy/learning.py) · [Update schedules](pcstudy/schedules.py)

The independent trainer matched the upstream CNN’s feedforward outputs after two consecutive synthetic batches for each rule (maximum absolute difference zero). The separate 1–2–2 trajectory reproduction matched the authors’ saved coordinates to within 5.4 × 10⁻⁷. The Figure 3a control below directly uses the pinned upstream trainer. [Parity measurements](results/upstream-parity.json) · [Trajectory verification](results/verification.json) · [Provenance](NOTICE.md)

## Independent short-horizon experiments

The one-epoch data-fraction experiments gave four-step PC a 5.41 pp advantage over one-step BP at 10% of the training data and 3.64 pp at 50%. At 100%, BP led by 0.98 pp. Update count changes with sample count and differs between rules. Under Gaussian input noise (σ = .3), the 16-step models reached 19.22% for PC and 21.38% for BP. Following a red/blue channel swap, shifted-domain accuracy gained 18.72 pp for PC and 18.33 pp for BP, while clean accuracy fell 11.30 and 7.75 pp. These perturbations test specific forms of distribution shift. [Trial table](results/trials.csv) · [Adaptation curves](results/adaptation-curve.png)

In the four-epoch schedule experiment, fixed 16-activity/4-weight PC reached 36.55%, energy stopping reached 38.28%, and fixed 4-activity/4-weight PC reached 38.62%. The original 16/16 condition reached 40.42%. Profiling on H200 attributed 26.50 ms per PC16 minibatch to differentiation, versus 9.30 ms to forward/energy, .76 ms to activity updates and 4.96 ms to Adam. These short experiments motivated the full-horizon test in F3. [Per-seed profiles and validation](results/mechanism/cuda)

## F1. Does the output ReLU block a signal that PC needs?

**Hypothesis and design.** For squared error against a one-hot target, a negative correct-class logit has activation zero and output residual −1. Its ReLU derivative removes that residual from the gradient entering the network. From identical weights and minibatches we added a backward-only derivative of one at negative correct-class logits. Forward scores are identical at the point of intervention. Each 16-update counterfactual starts with fresh Adam. At initialization and epochs 40 and 80 we crossed update rule and head at each of four source models for seed 1482555873. The probe uses the same 200 training images at all phases. All eight mid/final replay or endpoint accuracy checks matched their archived values exactly. Two available terminal source models per seed also support three-seed interventions. Crossed heads evaluated at weights learned with a different head measure acute effects.

| Source and phase | Negative preactivations, all | Correct-class zero gradient, original → rescue | Mean free-output loss reduction, original → rescue |
|---|---:|---:|---:|
| BP/ReLU, initialization | 46.1% | 41.5% → 0% | .0938 → .1012 |
| PC/ReLU, initialization | 46.1% | 41.5% → 0% | .0425 → .0526 |
| BP/ReLU, epoch 40 | 85.3% | 3.5% → 0% | .0194 → .0362 |
| PC/ReLU, epoch 40 | 67.2% | 2.0% → 0% | .0531 → .0533 |
| BP/ReLU, epoch 80 | 85.9% | 2.5% → 0% | .0205 → .0315 |
| PC/ReLU, epoch 80 | 71.0% | 1.0% → 0% | .0460 → .0463 |

The table pairs each source with its own learning rule. For all six intact rows the correct-class gradient upstream of the gate was nonzero on every example. The fraction of zero preactivation gradients across all outputs equaled the fraction gated at the first step. The initial preactivation 5th/50th/95th percentiles were −.038/.001/.040. At epoch 80 they were −2.880/−.858/.929 for BP/ReLU and −.891/−.211/.726 for PC/ReLU. ReLU maps both lower percentiles to zero in both mature models. A large fraction of silent nontarget outputs is compatible with very few silenced correct-class outputs.

**Where the signal goes.** At initialization, rescue changed BP’s three hidden gradient norms from 5.90/19.62/76.20 to 8.12/29.98/122.53. In PC all three first-step hidden weight gradients were exactly zero with either derivative. Feedforward-initialized activities have zero local prediction error. Both rules’ output weight-and-bias gradient norm rose from 42.59 to 67.72. In PC the last hidden activity update RMS rose from .00713 to .00933, with the first two activity updates still zero. On step two the last hidden prediction-error RMS rose from .00716 to .00935 and its weight gradient norm rose from 40.57 to 62.69. The two lower-layer error RMS values at that step were .00025 and .00035 in both branches at the displayed precision. Total energy started at 98.46 in both and became 92.14 versus 88.73. Concurrent weight updates, coupled decay and local state movement all contribute to subsequent errors. The per-step table includes gradients, local-error RMS and activity update RMS for every hidden layer.

**Supported interpretation.** ReLU causally suppresses a correct-class signal in both rules. BP carries the change to hidden weights immediately. PC first changes the drift of hidden activities, then the local errors that train hidden weights. This establishes a different transmission mechanism. It does **not** establish that correct-class gating explains the entire peak interaction of 3.13 ± .52 pp. Across the three trained PC/ReLU endpoints, only 1.0% of target gradients were blocked on average. On those same weights rescue changed loss reduction from .04375 to .04377 under PC and .08577 to .08931 under BP. The mature PC probes do not support a disproportionately large immediate rescue benefit. The early training trajectory, effects of clipping nontarget scores and repeated gating remain plausible contributors. Inferring long-run mediation would require a longitudinal intervention. [Three-seed factorial](results/head_ablation.csv) · [Stepwise data](results/final_summary/diagnostics.csv.gz)

![Correct-class gating, loss reduction and PC activity movement across training](results/final_summary/gating.png)

## F2. Why was target alignment lower in the CNN?

**Definition and design.** For each input, evaluate the unconstrained feedforward prediction before and after learning. Compute the cosine of the displacement with the initial residual toward the target. A model’s output activation remains part of its prediction. The authors index the first example of a batch of one. For a batch of 200 we report the mean of defined per-example cosines and separately the cosine of flattened batch vectors. Zero denominators are excluded and counted. A displacement norm at most 10⁻⁶ is flagged separately. We replayed the four first-minibatch observations per seed and rule from E6, retaining the natural Adam history and observing both sides of each weight update. All 24 complete-minibatch means reproduced the saved values with zero numerical difference. [Original metric implementation](https://github.com/YuhangSong/Prospective-Configuration/blob/625d52678b3d4cab2dbc403b1d6ee0cfc004aea0/experiments/nature_target_alignment/base.yaml#L184-L211)

| E6 measurement, mean of 12 minibatches per rule | BP | PC |
|---|---:|---:|
| Per-sample cosine, weight updates 1 / 8 / 16 individually | .189 / .239 / .303 | .150 / .182 / .497 |
| Complete 16-update cosine, per sample | .585 | .386 |
| Complete 16-update cosine, concatenated | .585 | .390 |
| Complete cosine by epoch 1 / 2 / 3 / 4 | .503 / .529 / .611 / .696 | .416 / .357 / .384 / .387 |
| Mean displacement norm | .273 | .114 |
| Mean per-image reduction in half squared loss | .091 | .033 |
| Mean change in trained-minibatch accuracy | +23.6 pp | +12.2 pp |
| Mean within-batch correlation with loss gain / change in correctness | .829 / .392 | .900 / .328 |

All 2,400 sample observations per rule had defined complete-minibatch cosine and none had near-zero displacement. The final individual update favored PC although the net path favored BP. A net cosine uses the sum of displacements and the initial residual. Averaging individual cosines uses changing residuals and discards lengths. The loss gain for a single example equals residual norm × displacement norm × cosine minus half the squared displacement norm. Cosine therefore measures direction, and classification also depends on the decision margin. Minibatch gains measure fit to examples just trained on.

**Controlled changes.** In fresh-Adam probes of the native linear-head models, whole-minibatch cosine at initialization/middle/end was .477/.980/.973 for BP and .405/.645/.794 for PC. Using four updates at the endpoint yielded .893 and .470. PC with 16 activity steps but only a final Adam step yielded .343. On the first example alone, fitting and evaluating that example gave .995 and .983 at epoch 80. Holding the trained PC/linear source fixed at epoch 80, changing only its evaluation/training head from linear to ReLU shifted the cosine from .794 to .886 for PC and .956 to .977 for BP. Updating only the readout on each native linear source yielded .299 and .223. In a single update on the native terminal weights, replacing fresh Adam by SGD matched to the first parameter displacement norm changed BP from .831 to .425 and PC from −.198 to .150. The latter comparison probes an initially unrelaxed PC state; coupled decay can move weights with zero local data gradient. These one-seed branches demonstrate sensitivity to schedule, shared-example interference, trainable layers, head and optimizer. A single-example branch changes the sample composition and gradient scale together. It does not identify the effect of CIFAR labels or architecture independently.

**Figure 3a positive control.** We reconstructed the authors’ 1–1–2 linear network with input 1, target (0, 1), all weights initialized to one and SGD learning rate .2. BP takes one update. PC performs 128 activity steps before one weight update. The upstream PCTrainer reproduced all 92 published trajectory coordinates exactly. First-step free output moved from (1, 1) to (.640, .800) with BP and (.850, .975) with PC. Target cosine was .874 and .986, respectively. PC disturbed the already-correct second output less. The CNN experiments thus establish a dependence on the experimental regime. They do not isolate a single architectural cause for the difference. [Verified control and all 64 updates](results/final_summary/figure3a.json) · [Published coordinates](reference/fig3-a.csv)

![Per-update direction, net direction over training, and loss reduction on the probed examples](results/final_summary/alignment.png)

## F3. Does reducing the PC update budget preserve efficiency at 80 epochs?

**Design.** All four linear-head conditions use identical CIFAR-10 samples, the three Figure 4i seeds, 249 minibatches per epoch, 80 epochs, FP32 and H200 GPUs. Each epoch tests 9,800 examples under the historical drop-last convention. We reused all six existing linear-head baseline histories. Fixed4 applies four joint activity/Adam steps. Energy4 executes four windows, each with up to four activity steps and one final Adam update. It can end a window when the relative change in energy is at most .01. E5 selected that tolerance using a separate validation seed. No full-horizon test outcome was used for selection. One gradient evaluation is one backward call, which can compute activity and parameter gradients together. BP has zero explicit activity updates.

| Condition | Peak accuracy (%) | Epoch 80 (%) | Train s/seed | Adam updates | Activity steps/seed | Backward calls/seed | Training GPU-h, summed over seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| BP16 | 68.96 ± .32 | 65.04 ± .90 | 544.3 ± 4.0 | 318,720 | 0 | 318,720 | .454 |
| PC16 | 71.66 ± .12 | 70.52 ± .82 | 853.8 ± 19.3 | 318,720 | 318,720 | 318,720 | .711 |
| Fixed4 | 60.86 ± .39 | 60.79 ± .43 | 224.0 ± 5.8 | 79,680 | 79,680 | 79,680 | .187 |
| Energy4 | 31.02 ± .11 | 20.12 ± 2.64 | 774.5 ± 5.6 | 79,680 | 314,559 mean | 314,559 mean | .645 |

![Accuracy versus epoch, time, Adam updates and backward evaluations. Bands are one sample SD.](results/final_summary/efficiency.png)

| First observed test accuracy | BP16 | PC16 | Fixed4 | Energy4 |
|---|---:|---:|---:|---:|
| 50% | 9 s | 11 s | 15 s | — |
| 60% | 9 s | 95 s | 181 s | — |
| 65% | 16 s | 250 s | — | — |
| 68% | 34 s | 369 s | — | — |
| 70% | — | 506 s | — | — |

Times average first epoch-end crossings. Numeric cells were reached by all three seeds, dashes by none within 80 epochs. BP crossed 50% and 60% in the same observed epoch. A crossing need not persist. CUDA-synchronized training times exclude queue, epoch evaluation and checkpoint writes. The new first-minibatch alignment observations are timed outside the reported training interval. The three-seed checkpoint totals were 101.9 s for BP16, 68.0 s for Fixed4 and 77.4 s for Energy4. PC16 checkpoint durations were unrecorded. Including evaluation, initialization, checkpointing and other job time, the scheduler allocated .337 GPU-h to the three Fixed4 jobs and .731 GPU-h to Energy4. Historical allocations combined multiple activities, so no per-condition allocation is inferred for the reused jobs. Hardware class was matched, but colocation and filesystem load could vary. [Allocation durations](results/final_summary/allocations.csv) · [Individual results](results/final_summary/runs.csv) · [Each epoch](results/final_summary/epochs.csv) · [Thresholds by seed](results/final_summary/thresholds.csv)

**Interpretation.** Fixed4 cut training time by 74% versus PC16 and lost 10.80 pp of peak accuracy. Energy4 removed 75% of Adam updates but only 1.31% of backward calls, consistent with differentiation dominating the original profile. It saved only 9.3% of training time and lost 40.64 pp of peak accuracy. Its mean test accuracy fell from 30.79% at epoch 1 to 13.72% at epoch 20 and ended at 20.12%. Fixed4 rose from 45.83% to 60.79%. With identical weight budgets, increasing the number of state updates per Adam step under this policy hurt full-training performance. The experiment establishes failure of transfer from short-horizon validation; it cannot distinguish the effects of delayed plasticity, changed state trajectories and Adam moment history throughout training. E4’s fixed 16-activity/4-weight short control remains relevant to that distinction.

**Alignment at full horizon.** With natural optimizer state on the first minibatch of epoch 80, full-update alignment averaged .438 for Fixed4 and .081 for Energy4. A second comparison used each model’s terminal weights, the same first training minibatch per seed, its native schedule and a fresh Adam in every branch. Cosines averaged .973 for BP16 (3 seeds), .794 for PC16 (1 available terminal model), .502 for Fixed4 (3), and .037 for Energy4 (3). The archived baseline histories lacked natural per-epoch alignment observations. Fresh-Adam probes isolate a standardized response; they cannot reconstruct the missing optimizer trajectories. The combination of weak alignment and weak accuracy in Energy4 warrants further work on delayed weight updates, but changing the stopping tolerance based on these test results would require independent validation.

**Conclusion.** For a goal of 68% test accuracy the fastest tested method was BP16. For 70%, only PC16 reached the threshold. Neither cheaper PC schedule preserved the original PC accuracy. The relevant choice depends on the required accuracy and horizon.
