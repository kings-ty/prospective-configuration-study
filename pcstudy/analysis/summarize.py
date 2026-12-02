"""Rebuild all summaries from completed trials and pinned reference tables."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pcstudy.analysis.reporting import update_report
from pcstudy.analysis.reproduction import compare_reference

ROOT = Path("results")
STAGES = ["cpu_pilot", "baseline", "sensitivity", "fraction", "adaptation", "published_horizon"]


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write_csv(path, records, columns):
    with open(path, "w") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def toy_summary():
    ref = {(r["rule"], int(r["updates"])): r for r in rows("reference/trajectory.csv")}
    data = rows(ROOT / "trajectory.csv")
    curves = defaultdict(list)
    errors = defaultdict(list)
    for r in data:
        rule, t, step = r["rule"], int(r["T"]), int(r["updates"])
        curves[rule,t].append(r)
        if (rule,t) in [("pc",128), ("bp",1)]:
            for axis in ["w1","w2"]:
                errors[rule].append(abs(float(r[axis])-float(ref[rule,step][axis])))
    fig, axes = plt.subplots(1,2, figsize=(10,4), layout="constrained")
    for (rule,t), series in curves.items():
        label = f"{rule.upper()} T={t}"
        if (rule,t) in [("pc",128),("bp",1)]:
            axes[0].plot([float(r["w1"]) for r in series], [float(r["w2"]) for r in series], ".-", label=label)
        axes[1].plot([int(r["updates"]) for r in series],
                     [max(float(r["prediction_loss"]),1e-16) for r in series], label=label)
    axes[0].plot(1,.5,"k+",ms=12,label="Optimum")
    axes[0].set(xlabel="First weight", ylabel="Second weight", title="Weight trajectory")
    axes[1].set(xlabel="Weight updates", ylabel="Half squared prediction error", yscale="log",
                title="Sensitivity to activity steps")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(ROOT / "trajectory.png", dpi=160)
    plt.close(fig)
    return {k:max(v) for k,v in errors.items()}


def collect():
    records = []
    histories = defaultdict(list)
    for stage in STAGES:
        for file in sorted((ROOT / stage).glob("*/result.json")):
            r = json.loads(file.read_text())
            c, h = r["config"], r["history"]
            if len(h) != c["epochs"]:
                raise ValueError(f"Incomplete final record {file}")
            row = dict(stage=stage, rule=c["rule"], T=c["steps"], seed=c["seed"], per_class=c["per_class"],
                       device=r["device"], accuracy=h[-1]["clean"], best_error=1-max(e["clean"] for e in h),
                       seconds=sum(e["train_s"] for e in h), peak_mib=max((e["peak_mib"] or 0 for e in h)) or None,
                       examples=sum(e["examples"] for e in h), updates=sum(e["updates"] for e in h))
            row.update({k:h[-1].get(k) for k in ["noise_0.1","noise_0.3","shifted"]})
            records.append(row)
            if stage == "adaptation":
                histories[c["rule"]].append(h)
    return records, histories


def summarize():
    errors = toy_summary()
    data, histories = collect()
    metrics = ["accuracy","best_error","seconds","peak_mib","noise_0.1","noise_0.3","shifted"]
    groups = defaultdict(list)
    for r in data:
        groups[r["stage"],r["per_class"],r["rule"],r["T"],r["device"]].append(r)
    output = []
    for (stage,n,rule,t,device), records in sorted(groups.items()):
        for m in metrics:
            values = [r[m] for r in records if r[m] is not None]
            if values:
                output.append(dict(stage=stage,per_class=n,rule=rule,T=t,device=device,metric=m,n=len(values),
                                   mean=mean(values),sd=stdev(values) if len(values)>1 else None))
    write_csv(ROOT/"summary.csv",output,["stage","per_class","rule","T","device","metric","n","mean","sd"])
    if data:
        write_csv(ROOT/"trials.csv",data,list(data[0]))
    for stage in STAGES:
        stage_groups = [(k,records) for k,records in sorted(groups.items()) if k[0]==stage]
        if not stage_groups:
            continue
        gpu = any(r["peak_mib"] is not None for _, rs in stage_groups for r in rs)
        fig, axes = plt.subplots(1,3 if gpu else 2,figsize=(12 if gpu else 8,4.4),layout="constrained")
        for ax, metric, title in zip(axes, ["accuracy","seconds","peak_mib"],
                                     ["Final clean accuracy","Training time (s)","Peak allocated GPU memory (MiB)"]):
            labels = []
            for i, (key, records) in enumerate(stage_groups):
                _,n,rule,t,dev = key
                labels.append(f"{rule.upper()} T{t}\n{n*10:,} images")
                values = [r[metric] for r in records if r[metric] is not None]
                if values:
                    ax.scatter([i]*len(values),values,s=22,alpha=.7)
                    ax.plot(i,mean(values),"k_",ms=14)
            ax.set_xticks(range(len(labels)),labels,rotation=40,ha="right",fontsize=8)
            ax.set_title(title,fontsize=10)
        fig.savefig(ROOT/f"{stage}.png",dpi=160)
        plt.close(fig)
    noisy = [(k,rs) for k,rs in sorted(groups.items()) if rs[0]["noise_0.1"] is not None]
    if noisy:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
        for ax, rule in zip(axes, ("bp", "pc")):
            for key, trials in noisy:
                if key[2] != rule:
                    continue
                metrics = ["accuracy", "noise_0.1", "noise_0.3"]
                means = [mean(r[m] for r in trials)*100 for m in metrics]
                deviations = [stdev(r[m] for r in trials)*100 if len(trials)>1 else 0 for m in metrics]
                ax.errorbar([0,.1,.3], means, yerr=deviations, marker="o", capsize=3, label=f"T = {key[3]}")
            ax.set(xlabel="Gaussian noise SD (pixel scale)", title=rule.upper(), xticks=[0,.1,.3])
            ax.legend()
        axes[0].set_ylabel("Test accuracy (%)")
        fig.savefig(ROOT/"noise.png",dpi=160)
        plt.close(fig)
    if histories:
        fig, ax = plt.subplots(layout="constrained")
        for rule, runs in sorted(histories.items()):
            for metric,style in [("clean","-"),("shifted","--")]:
                pairs = list(zip(*runs))
                ax.plot(range(1,len(pairs)+1), [mean(e[metric] for e in p) for p in pairs],style,
                        label=f"{rule.upper()} on {metric}")
        ax.axvline(3.5, color="gray", linestyle=":")
        ax.set(xlabel="Training epoch",ylabel="Test accuracy",title="Red and blue channels swapped after epoch 3")
        ax.legend()
        fig.savefig(ROOT/"adaptation-curve.png",dpi=160)
        plt.close(fig)
    reference_table = compare_reference(ROOT)
    update_report(data, histories, reference_table)
    (ROOT/"verification.json").write_text(json.dumps(dict(trajectory_max_abs_error=errors,
                                                          completed_trials=len(data)),indent=2)+"\n")


if __name__ == "__main__":
    summarize()
