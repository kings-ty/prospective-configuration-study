"""Compare matching seeds at the published 80-epoch endpoint."""
import csv
import json
from collections import defaultdict
from statistics import mean
import matplotlib.pyplot as plt


def compare_reference(root):
    with open("reference/fig4-i.csv") as f:
        original = {(r["Rule"].lower(),int(r["seed"]),float(r["learning rate"])):
                    float(r["Min of test__classification_error"]) for r in csv.DictReader(f)}
    rows = []
    trajectories = defaultdict(list)
    for file in sorted((root/"published_horizon").glob("*/result.json")):
        trial = json.loads(file.read_text())
        c, history = trial["config"], trial["history"]
        if c["epochs"] != 80 or len(history) != 80:
            raise ValueError("Reference comparison requires 80 evaluated epochs")
        key = c["rule"], c["seed"], c["lr"]
        values = [1-e["clean"] for e in history]
        best = min(values)
        rows.append(dict(rule=key[0], seed=key[1], lr=key[2], best_epoch=values.index(best)+1,
                         min_error=best, source_error=original[key], difference=best-original[key]))
        trajectories[c["rule"]].append(values)
    if not rows:
        return ""
    with (root/"reproduction.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(layout="constrained")
    for rule, curves in sorted(trajectories.items()):
        color = {"bp":"#166078","pc":"#b0492e"}[rule]
        for curve in curves:
            ax.plot(range(1,81),curve,color=color,alpha=.22,linewidth=.8)
        ax.plot(range(1,81),list(map(mean,zip(*curves))),color=color,label=rule.upper())
    ax.set(xlabel="Training epoch",ylabel="Test classification error",title="Figure 4i protocol at learning rate 0.0001")
    ax.legend()
    fig.savefig(root/"reproduction-curve.png",dpi=160)
    plt.close(fig)
    lines = ["## Full-horizon Figure 4i comparison", "",
             "Each row uses the minimum test error across all 80 epochs, at learning rate 0.0001. "
             "The difference is the reproduced error minus the authors’ value for that rule and seed.", "",
             "| Rule | Seed | Best epoch | Reproduced error (%) | Authors’ error (%) | Difference (pp) |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['rule'].upper()} | {r['seed']} | {r['best_epoch']} | {100*r['min_error']:.2f} | "
                     f"{100*r['source_error']:.2f} | {100*r['difference']:+.2f} |")
    common = set(r["seed"] for r in rows if r["rule"]=="bp") & set(r["seed"] for r in rows if r["rule"]=="pc")
    if common:
        gaps = []
        for metric in ["min_error","source_error"]:
            groups = {rule:[r[metric] for r in rows if r["rule"]==rule and r["seed"] in common] for rule in trajectories}
            gaps.append(100*(mean(groups["bp"])-mean(groups["pc"])))
        lines += ["", f"Across {len(common)} matched seeds the mean BP-minus-PC minimum-error difference was "
                  f"{gaps[0]:+.2f} percentage points here and {gaps[1]:+.2f} in the published source data. "
                  "A positive difference favors PC."]
    lines += ["","[Per-seed source comparison](results/reproduction.csv) · [80-epoch learning curves](results/reproduction-curve.png)","",""]
    return "\n".join(lines)
