from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def interval(values, scale=1):
    m = mean(values) * scale
    sd = f" ± {stdev(values)*scale:.2f}" if len(values)>1 else ""
    return f"{m:.2f}{sd}"


def measurements(data, histories):
    lines = ["## Measured CIFAR-10 results", "",
             "Values are means ± sample SD across completed seeds. Time is summed across training epochs. "
             "The memory column is the largest training allocation per trial, averaged across seeds.", "",
             "| Profile | Images per class | Device | Rule | T | Seeds | Accuracy (%) | Training (s) | Peak (MiB) |",
             "|---|---:|---|---|---:|---:|---:|---:|---:|"]
    groups = defaultdict(list)
    for r in data:
        groups[r["stage"], r["per_class"], r["device"], r["rule"], r["T"]].append(r)
    for (stage,n,dev,rule,t), trials in sorted(groups.items()):
        mem = [r["peak_mib"] for r in trials if r["peak_mib"] is not None]
        lines.append(f"| {stage} | {n} | {dev} | {rule.upper()} | {t} | {len(trials)} | "
                     f"{interval([r['accuracy'] for r in trials],100)} | "
                     f"{interval([r['seconds'] for r in trials])} | {interval(mem) if mem else '—'} |")
    lines += ["", "### Paired effects", "",
              "PC accuracy minus BP accuracy in percentage points. Each difference uses the same seed, device, data fraction and horizon.", "",
              "| Profile | Images per class | PC T | BP T | Pairs | Difference (pp) |",
              "|---|---:|---:|---:|---:|---:|"]
    for (stage,n,dev,rule,t), trials in sorted(groups.items()):
        if rule != "pc":
            continue
        bp_t = 1 if stage in ("fraction","adaptation","cpu_pilot") else t
        base = {r["seed"]:r for r in groups.get((stage,n,dev,"bp",bp_t),[])}
        diffs = [r["accuracy"]-base[r["seed"]]["accuracy"] for r in trials if r["seed"] in base]
        if diffs:
            lines.append(f"| {stage} | {n} | {t} | {bp_t} | {len(diffs)} | {interval(diffs,100)} |")
    if any(r["noise_0.1"] is not None for r in data):
        lines += ["", "### Noise robustness", "",
                  "Final sensitivity models on the same test images. Decreases relative to clean accuracy are paired within model.",
                  "", "| Rule | T | Seeds | σ = 0.1 accuracy (%) | Drop (pp) | σ = 0.3 accuracy (%) | Drop (pp) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for (stage,n,dev,rule,t), trials in sorted(groups.items()):
            if trials[0]["noise_0.1"] is None:
                continue
            cells = []
            for name in ["noise_0.1","noise_0.3"]:
                cells += [interval([r[name] for r in trials],100),
                          interval([r["accuracy"]-r[name] for r in trials],100)]
            lines.append(f"| {rule.upper()} | {t} | {len(trials)} | " + " | ".join(cells) + " |")
        lines += ["", "[Noise-response curves with between-seed SD](results/noise.png)"]
    if histories:
        lines += ["", "### Adaptation", "",
                  "The switch follows epoch 3. Gain compares swapped-domain accuracy in epoch 6 with its pre-switch value. "
                  "Retention is clean accuracy at epoch 6 minus clean accuracy at epoch 3.", "",
                  "| Rule | Seeds | Pre-switch swapped (%) | Final swapped (%) | Gain (pp) | Retention (pp) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for rule, hs in sorted(histories.items()):
            cols = [[h[2]["shifted"] for h in hs], [h[-1]["shifted"] for h in hs],
                    [h[-1]["shifted"]-h[2]["shifted"] for h in hs], [h[-1]["clean"]-h[2]["clean"] for h in hs]]
            lines.append(f"| {rule.upper()} | {len(hs)} | " + " | ".join(interval(vals,100) for vals in cols) + " |")
    lines += ["", "[Individual trials](results/trials.csv) · [Condition summaries](results/summary.csv)"]
    for stage in sorted({r["stage"] for r in data}):
        lines.append(f" · [{stage.capitalize()} figure](results/{stage}.png)")
    return "\n".join(lines) + "\n"


def update_report(data, histories, reference_table=""):
    marker = "<!-- generated CIFAR results -->"
    path = Path("STUDY_TABLES.md")
    original = "# Supplementary CIFAR-10 measurements"
    if data:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(original+"\n\n"+marker+"\n"+reference_table+measurements(data,histories))
        tmp.replace(path)
