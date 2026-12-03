# Prospective configuration on CIFAR-10

A PyTorch reproduction of Song et al.’s comparison of **backpropagation (BP)** and **prospective configuration (PC)**. PC reached the highest accuracy. Its advantage depended on the output head and came at a measurable cost in training time.

[Research report](REPORT.md) · [Reproduce the results](REPRODUCING.md) · [Original paper](https://doi.org/10.1038/s41593-023-01514-1)

![Left: switching from ReLU to a linear output raises PC peak accuracy from 68.76% to 71.66%, while BP changes from 69.18% to 68.96%. Right: over 80 epochs, 16-step PC finishes highest; the cheaper PC schedules finish below BP.](results/final_summary/overview.png)

*Left: thin lines show the three paired seeds; bold lines show their means. Right: each point averages the accuracy and elapsed training time at the same epoch. All four time curves use a linear output head.*

## How one minibatch updates the network

```mermaid
flowchart TB
    subgraph BP["Backpropagation (BP)"]
        B1["Forward pass"] --> B2["Output loss"]
        B2 --> B3["Backpropagate weight gradients"]
        B3 --> B4["Update weights with Adam"]
        B4 -->|"Next step"| B1
    end
    subgraph PC["Prospective configuration (PC)"]
        P1["Forward pass"] --> P2["Initialize hidden states once"]
        P2 --> P3["Energy from output and hidden prediction errors"]
        P3 --> P4["Compute state and weight gradients together"]
        P4 --> P5["Step states by gradient descent<br/>and weights by Adam"]
        P5 -->|"Next step: keep hidden states"| P3
    end
```

In the Figure 4i reproduction, both loops take **16 Adam steps on the same minibatch**. BP recomputes hidden activations on every forward pass. PC carries its hidden states into the next step and initializes fresh ones for the next minibatch. [Training loop and energy function](pcstudy/learning.py)

## What explains the accuracy gap?

The original comparison paired BP/ReLU with PC/linear. PC led by **2.48 ± 0.30 percentage points**, close to the published 2.47 ± 0.18 (mean ± SD, three paired seeds). With a shared ReLU head, BP led by 0.42 points. With a shared linear head, PC led by 2.70. [Per-seed results](results/head_ablation.csv)

BP propagates the output loss gradient backwards through the network. PC first adjusts hidden activities; their local prediction errors drive weight changes. Restoring blocked correct-class gradients at initialization altered BP’s hidden weight gradients immediately. In PC, the last hidden activity changed first. The intervention explains the signal path, but its long-term contribution remains open. [Gradient intervention](results/final_summary/gating.png)

## When does a prediction move toward its target?

Alignment is 1 when the prediction moves directly toward the target. In the small circuit, PC disturbed an already-correct output less. In the CNN, the ranking reversed when we measured only the last update.

| Free-output displacement | BP | PC |
|---|---:|---:|
| Figure 3a circuit · first update | 0.874 | **0.986** |
| CIFAR-10 CNN · all 16 updates on a minibatch | **0.585** | 0.386 |
| Same CNN minibatches · final update alone | 0.303 | **0.497** |

## What did the extra computation buy?

Across three seeds, BP reached **68%** test accuracy in **34 seconds** on average. Only 16-step PC reached **70%**, at **506 seconds**. Four-step PC finished sooner but lost 10.80 points of peak accuracy relative to 16-step PC. Adaptive stopping cut Adam updates by 75% yet saved only 1.31% of backward evaluations. [Times to threshold](results/final_summary/thresholds.csv) · [Compute and accuracy by seed](results/final_summary/runs.csv)

<details>
<summary>View the learning curves by epoch, time, weight updates and gradient evaluations</summary>

![Four views of the full-horizon efficiency comparison](results/final_summary/efficiency.png)

</details>

## Run the analysis

From the repository root on Linux with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m pcstudy.analysis.overview
```

The overview uses the included measurements and runs on CPU. The 21 tests cover learning rules, numerical checks and checkpoint resumption. Dataset setup, the upstream parity check and Slurm examples are in the [reproduction guide](REPRODUCING.md).

<details>
<summary>Study design and repository map</summary>

The Figure 4i reproduction uses 80 epochs, batches of 200, one-hot squared loss, and 16 Adam updates per minibatch for both rules. Peak accuracy selects the best test epoch to match the paper. Three training seeds and one complete set of early/middle/late intervention checkpoints limit the mechanistic conclusions. A longitudinal gating intervention would test whether the immediate gradient effect accumulates over training.

| Location | Contents |
|---|---|
| [Core implementation](pcstudy/) | CNN, PC energy, relaxation and weight updates |
| [Experiments](pcstudy/experiments/) · [Configurations](configs/) | Reproduction protocols and controlled interventions |
| [Analysis](pcstudy/analysis/) · [Results](results/) | Plotting code, measurements and figures |
| [Tests](tests/) · [Slurm](slurm/) | Numerical checks and portable job scripts |

</details>

## Attribution

Song et al., *Inferring neural activity before plasticity as a foundation for learning beyond backpropagation*, Nature Neuroscience 27, 348–358 (2024). The authors supplied the reference implementation and numerical targets. The CNN trainer and follow-up experiments were implemented independently. [Upstream repository](https://github.com/YuhangSong/Prospective-Configuration/tree/625d52678b3d4cab2dbc403b1d6ee0cfc004aea0) · [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [License](LICENSE) · [Provenance](NOTICE.md)
