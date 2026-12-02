"""Draw the README overview from the released CIFAR-10 measurements."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("results")
BLUE = "#265790"
TEAL = "#007865"
INK = "#182C38"
MUTED = "#51646D"


def output_heads(ax):
    trials = pd.read_csv(RESULTS / "head_ablation.csv")
    trials[["rule", "head"]] = trials.condition.str.split(expand=True)
    for rule, color in [("PC", TEAL), ("BP", BLUE)]:
        paired = trials[trials.rule == rule].pivot(
            index="seed", columns="head", values="peak_accuracy_pct"
        )[["ReLU", "linear"]]
        ax.plot([0, 1], paired.T, color=color, lw=1, alpha=.28)
        means = paired.mean()
        ax.plot([0, 1], means, color=color, lw=3, marker="o", ms=6)
        for x, value in enumerate(means):
            label = f"{rule}  {value:.2f}" if x == 0 else f"{value:.2f}"
            ax.annotate(label, (x, value), (8 if x else -8, 0),
                        textcoords="offset points", ha="left" if x else "right",
                        va="center", weight="bold", color=color)
    ax.set(xlim=(-.5, 1.35), ylim=(68, 72.3), yticks=[68, 69, 70, 71, 72],
           xticks=[0, 1], xticklabels=["ReLU head", "Linear head"])
    ax.set_title("Peak test accuracy (%)", loc="left", pad=15)


def time_curves(ax):
    epochs = pd.read_csv(RESULTS / "final_summary/epochs.csv")
    conditions = [
        ("PC16", "PC · 16 steps", TEAL, "-"),
        ("BP16", "BP · 16 steps", BLUE, "-"),
        ("fixed4", "PC · 4 steps", "#925619", "--"),
        ("energy4", "PC · adaptive", "#755B7E", ":"),
    ]
    for key, label, color, line in conditions:
        epochs_for_rule = epochs[epochs.condition == key]
        curve = epochs_for_rule.groupby("epoch")[["cumulative_seconds", "accuracy"]].mean()
        x, y = curve.cumulative_seconds / 60, curve.accuracy
        ax.plot(x, y, color=color, lw=1.9, linestyle=line)
        ax.plot(x.iloc[-1], y.iloc[-1], "o", ms=4, color=color)
        ax.annotate(label, (x.iloc[-1], y.iloc[-1]), (5, 5 if key=="fixed4" else 1),
                    textcoords="offset points", color=color, va="center",
                    fontsize=9, weight="bold")
    ax.set(xlim=(0, 18), ylim=(8, 76), yticks=[20, 40, 60, 70],
           xticks=[0, 3, 6, 9, 12, 15], xlabel="Training time on H200 (min)")
    ax.set_title("Test accuracy by epoch (%)", loc="left", pad=15)


def main():
    plt.rcParams.update({"font.size": 10, "axes.titleweight": "bold",
                         "axes.titlesize": 13, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"width_ratios": [1, 1.35]})
    fig.subplots_adjust(left=.045, right=.99, top=.84, bottom=.21, wspace=.18)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DBE2E4", lw=.7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=7)
    output_heads(axes[0])
    time_curves(axes[1])
    fig.savefig(RESULTS / "final_summary/overview.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
