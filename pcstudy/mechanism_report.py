"""Build the E1–E6 report using only available completed measurements."""
import csv
import json
from collections import defaultdict
from itertools import accumulate
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results")
FIG = ROOT/"mechanism_figures"
HEADS = ["BP ReLU","BP linear","PC linear","PC ReLU"]


def read(p):
    return json.loads(p.read_text())


def summary(xs, digits=2):
    xs = list(xs)
    if not xs:
        return "—"
    out = f"{mean(xs):.{digits}f}"
    return out + (f" ± {stdev(xs):.{digits}f}" if len(xs)>1 else "")


def line_table(lines, headers, rows):
    lines += ["", "| "+" | ".join(headers)+" |","|"+"---|"*len(headers)]
    lines += ["| "+" | ".join(map(str,r))+" |" for r in rows]
    lines.append("")


def figure(fig,name,lines):
    fig.savefig(FIG/(name+".png"),dpi=155)
    plt.close(fig)
    lines += [f"[{name.replace('_',' ').capitalize()}](results/mechanism_figures/{name}.png)",""]


def head_results(lines):
    all_runs = defaultdict(dict)
    for stage in ["published_horizon","head_swap"]:
        for p in sorted((ROOT/stage).glob("*/result.json")):
            r = read(p)
            c = r["config"]
            if len(r["history"])!=80:
                raise ValueError(f"Incomplete final record {p}")
            rule = c["rule"]
            head = c.get("head","relu" if rule=="bp" else "linear")
            label = rule.upper()+" "+("ReLU" if head=="relu" else head)
            all_runs[label][c["seed"]] = r
    peak = {k:{s:100*max(e["clean"] for e in r["history"]) for s,r in d.items()} for k,d in all_runs.items()}
    shared = sorted(set(peak["BP ReLU"]) & set(peak["PC linear"]))
    with open("reference/fig4-i.csv") as f:
        orig={(r["Rule"],int(r["seed"])):100*(1-float(r["Min of test__classification_error"]))
              for r in csv.DictReader(f) if float(r["learning rate"])==.0001}
    lines += ["## E1 · Figure 4i at learning rate 0.0001","",
              "Peak accuracy is the complement of the authors’ minimum test error across 80 epochs. Values are percentages. SD uses seeds as replicates."]
    rows=[]
    for s in shared:
        bp,pc=peak["BP ReLU"][s],peak["PC linear"][s]
        rows.append([s,f"{bp:.2f}",f"{pc:.2f}",f"{pc-bp:+.2f}",f"{orig['PC',s]-orig['BP',s]:+.2f}"])
    rows.append(["Mean ± SD",summary(peak["BP ReLU"].values()),summary(peak["PC linear"].values()),
                 summary(peak["PC linear"][s]-peak["BP ReLU"][s] for s in shared),
                 summary(orig["PC",s]-orig["BP",s] for s in shared)])
    line_table(lines,["Seed","BP + ReLU","PC + linear","Paired PC − BP (pp)","Published gap (pp)"],rows)
    lines += ["## E2 · Crossed output heads","",
        "The original six accuracy histories are reused in place. The six new trials change only the output activation. All four cells use the same three model seeds, batches, class counts, 80 epochs, coupled Adam decay, squared loss and 16 optimizer updates per batch."]
    rows=[]
    for k in HEADS:
        trials=list(all_runs[k].values())
        rows.append([k,len(trials),summary(peak.get(k,{}).values()),summary(100*r["history"][-1]["clean"] for r in trials),
                     summary(sum(e["train_s"] for e in r["history"]) for r in trials)])
    line_table(lines,["Condition","Completed","Peak accuracy (%)","Final accuracy (%)","Training seconds"],rows)
    with (ROOT/"head_ablation.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["condition","seed","best_epoch","peak_accuracy_pct","final_accuracy_pct","train_s","peak_mib"])
        for k in HEADS:
            for seed,run in sorted(all_runs[k].items()):
                h=run["history"]
                best=max(h,key=lambda e:e["clean"])
                writer.writerow([k,seed,best["epoch"],100*best["clean"],100*h[-1]["clean"],
                                 sum(e["train_s"] for e in h),max(e["peak_mib"] for e in h)])
    lines.append("[All head-ablation runs by seed](results/head_ablation.csv)")
    paired=sorted(set.intersection(*(set(all_runs[k]) for k in HEADS)))
    if paired:
        rows=[]
        for s in paired:
            rel=peak["PC ReLU"][s]-peak["BP ReLU"][s]
            lin=peak["PC linear"][s]-peak["BP linear"][s]
            rows.append([s,rel,lin,lin-rel,peak["BP linear"][s]-peak["BP ReLU"][s],peak["PC linear"][s]-peak["PC ReLU"][s]])
        line_table(lines,["Seed","PC − BP, ReLU","PC − BP, linear","Interaction¹","Linear − ReLU, BP","Linear − ReLU, PC"],
                   [[r[0],*(f"{v:+.2f}" for v in r[1:])] for r in rows]+[["Mean ± SD",*(summary(r[i] for r in rows) for i in range(1,6))]])
        lines.append(f"On the {len(rows)} complete four-way pairs, changing BP from ReLU to linear shifted its mean peak accuracy by {mean(r[4] for r in rows):+.2f} pp. The same head change shifted PC by {mean(r[5] for r in rows):+.2f} pp. The within-linear-head rule difference was {mean(r[2] for r in rows):+.2f} pp; the within-ReLU difference was {mean(r[1] for r in rows):+.2f} pp. The published cross-head gap therefore combines mechanism and head effects.")
        lines.append("¹Difference of the two same-head rule contrasts, in percentage points. These paired comparisons use only seeds with all four completed conditions. With three seeds, effect sizes are descriptive.")
    if paired:
        fig,ax=plt.subplots(figsize=(5,3.5),layout="constrained")
        for rule,color in [("BP","#166078"),("PC","#b0492e")]:
            curves=[[peak[rule+" ReLU"][seed],peak[rule+" linear"][seed]] for seed in paired]
            for curve in curves:
                ax.plot([0,1],curve,color=color,alpha=.30,linewidth=1)
            ax.plot([0,1],np.mean(curves,axis=0),".-",color=color,linewidth=2.5,label=rule)
        ax.set(xticks=[0,1],xticklabels=["ReLU","Linear"],xlabel="Output activation",ylabel="Peak test accuracy (%)")
        ax.legend()
        figure(fig,"paired_head_interaction",lines)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for k in HEADS:
        vals=list(all_runs[k].values())
        if not vals:
            continue
        ys=np.array([[100*e["clean"] for e in r["history"]] for r in vals])
        xs=np.array([list(accumulate(e["train_s"] for e in r["history"])) for r in vals])
        axes[0].plot(range(1,81),ys.mean(axis=0),label=k)
        axes[1].plot(xs.mean(axis=0),ys.mean(axis=0),label=k)
    for ax,xlabel in zip(axes,["Epoch","Cumulative training time (s)"]):
        ax.set(xlabel=xlabel,ylabel="Test accuracy (%)");ax.legend(fontsize=8)
    figure(fig,"head_learning_curves",lines)
    lines += ["## E3 · Cost","",
              "E2 timing synchronizes CUDA and includes minibatch preprocessing, transfers and optimization. Queue time, evaluation and checkpoint writes are outside the timer. The chart above averages each seed’s cumulative training time at the same epoch. Early CUDA warm-up affects short timings. Epoch memory is the PyTorch allocated peak, including live optimizer and resume-related tensors. Component-profile timings use a fresh model and optimizer after warm-up."]
    rows=[]
    for k in HEADS:
        vals=list(all_runs[k].values())
        if not vals:
            continue
        timing=[mean(e["train_s"] for e in r["history"]) for r in vals]
        writes=[e["checkpoint_s"] for r in vals for e in r["history"] if "checkpoint_s" in e]
        rows.append([k,summary(timing),summary(t*1000/249 for t in timing),summary(max(e["peak_mib"] for e in r["history"]) for r in vals),f"{mean(writes):.3f}" if writes else "unrecorded",len(writes)])
    line_table(lines,["Condition","s/epoch","ms/minibatch","Peak allocated MiB","s/checkpoint","Timed writes"],rows)


def trained_head_diagnostics(lines):
    groups=defaultdict(list)
    errors=[]
    for f in sorted((ROOT/"head_dynamics").glob("*.json")):
        d=read(f)
        groups[d["rule"]+" "+d["head"]].append(d)
        original_head = (d["rule"],d["head"]) in {("bp","relu"),("pc","linear")}
        stage="published_horizon" if original_head else "head_swap"
        name=f"seed{d['seed']}-4999-{d['rule']}16"
        record=ROOT/stage/name/"result.json"
        if record.exists():
            errors.append(abs(d["accuracy"]-read(record)["history"][0]["clean"]))
    if not groups:
        return
    lines += ["","### Learned outputs and gradients during epoch one","",
              "For each head/rule/seed we replayed the first epoch using the original shuffled image IDs. At batches 1, 125 and 249 we recorded gradient norms at every inner update and output quantiles on the same 200 evaluation images before and after the update sequence. The evaluation images were used for description only. The table shows the last probe, after batch 249; gradient columns are the last inner step before Adam."]
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for key,vs in sorted(groups.items()):
        last=[v["probes"][-1] for v in vs]
        rows.append([key,len(vs),summary(r["after"]["target_quantiles"][3] for r in last),
                     summary(r["after"]["other_quantiles"][3] for r in last),
                     summary(100*r["after"]["zero_fraction"] for r in last),
                     summary(r["grad_norms"][-1][0] for r in last),summary(r["grad_norms"][-1][-1] for r in last)])
        indices=[r["batch"] for r in vs[0]["probes"]]
        for ax,field in zip(axes,["target_quantiles","other_quantiles"]):
            ax.plot(indices,np.mean([[r["after"][field][3] for r in v["probes"]] for v in vs],axis=0),marker="o",label=key)
    line_table(lines,["Rule/head","n","Target score median","Other score median","Scores at zero (%)","Conv1 grad norm","Head grad norm"],rows)
    if errors:
        lines.append(f"The largest absolute epoch-one accuracy difference across {len(errors)} matched saved/replayed endpoints was {100*max(errors):.4f} pp.")
    for ax,title in zip(axes,["Correct-label score","Other-label scores"]):
        ax.set(title=title,xlabel="Minibatch within first epoch",ylabel="Mean of within-seed median")
        ax.legend(fontsize=8)
    figure(fig,"learned_output_distributions",lines)


def probe_results(lines):
    folder=ROOT/"mechanism"/"cuda"
    profiles=defaultdict(list)
    groups=defaultdict(list)
    heads=defaultdict(list)
    for p in sorted(folder.glob("[0-9]*/*.json")):
        r=read(p)
        if p.name=="heads.json":
            for k,v in r.items():heads[k].append(v)
        elif p.name.startswith("profile-"):
            profiles[p.stem[8:]].append(r)
        elif "schedule" in r:
            groups[p.stem].append(r)
    if profiles:
        lines += ["Warm device-resident batch profiling uses independent equally initialized linear heads. Each measurement includes three warm-up batches, a four-second throughput window and eight instrumented batches. CUDA event sections count device timeline intervals, including stream idle gaps. GPU utilisation is sampled by nvidia-smi; it is device-wide. The table averages per-run values."]
        rows=[]
        for k,vs in sorted(profiles.items()):
            util=[mean(r["utilization"]) for r in vs if r["utilization"]]
            rows.append([k,len(vs),summary(r["batch_s"]*1000 for r in vs),
                         *(summary(r["section_ms"].get(m,0) for r in vs) for m in
                           ["forward_energy","differentiate","activity_update","weight_update"]),
                         summary(util),summary(r["peak_mib"] for r in vs)])
        line_table(lines,["Condition","n","Uninstrumented ms","Forward/energy ms","Backward ms","Activity ms","Adam ms","GPU use (%)","Peak MiB"],rows)
        for k in ["bp-16-16-fixed-0.0","pc-16-16-fixed-0.0"]:
            if k in profiles:
                ds=profiles[k]
                times={m:mean(r["section_ms"][m] for r in ds) for m in ds[0]["section_ms"]}
                largest=max(times,key=times.get)
                lines.append(f"For {k}, {largest} was the largest measured section ({times[largest]:.2f} ms per minibatch; {100*times[largest]/sum(times.values()):.1f}% of summed event time).")
    else:
        lines.append("Component timings and GPU utilisation have no completed records yet.")
    if heads:
        lines += ["","### E2 output and gradient diagnostics","",
                  "All four cells use a matched replay of just the first Figure 4i training batch at initialization for each seed. Reported output quantiles use free predictions after 16 updates. Gradient norms are raw loss-gradient L2 norms immediately before Adam and exclude coupled decay. These measurements describe the initial update. Historical baseline weights were not retained after training."]
        rows=[]
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for k,vs in sorted(heads.items()):
            qs=np.mean([r["score_quantiles"] for r in vs],axis=0)
            grads=np.mean([r["layer_gradient_norms"] for r in vs],axis=0)
            axes[0].plot([0,10,25,50,75,90,100],qs,marker=".",label=k)
            axes[1].plot(range(1,17),grads[:,-1],label=k)
            rows.append([k,len(vs),f"{qs[1]:.3f}",f"{qs[3]:.3f}",f"{qs[5]:.3f}",
                         summary(100*r["zero_fraction"] for r in vs),f"{grads[-1,0]:.3f}",f"{grads[-1,-1]:.3f}"])
        line_table(lines,["Rule/head","n","P10","Median","P90","Zero scores (%)","Final conv1 grad norm","Final head grad norm"],rows)
        axes[0].set(xlabel="Percentile",ylabel="Output score")
        axes[1].set(xlabel="Inner step",ylabel="Head gradient norm")
        for ax in axes:ax.legend(fontsize=8)
        figure(fig,"head_diagnostics",lines)
    trained_head_diagnostics(lines)
    lines += ["## E4–E6 · Controlled schedules, adaptive stopping and alignment","",
              "Independent CIFAR-10 study with linear heads, 2,000 balanced training images, 1,000 disjoint validation images and four epochs. The test endpoint uses a fixed balanced 2,000-image subset per seed. A/W denotes maximum inner steps and exact Adam updates per minibatch. Each of W windows ends with one weight update. Fixed A=16/W=16 is numerically equivalent to the original PC update schedule.",
              "",
              "Adaptive policies have four windows of up to four steps. Checking starts on the second step of each window. Energy uses absolute relative change within the window. Activity uses the relative norm of the proposed activity move. Both preserve four Adam updates per batch. Activity-rate discounting remains active independently. Validation chooses among tolerances 0.001 and 0.01 on a separate tuning seed, preferring fewer iterations within one percentage point of fixed A16/W4 validation accuracy. If neither qualifies, the best validation candidate is flagged exploratory."]
    # The saved 1-2-2 weights give free output (w1, 2*w2) for input one.
    toy=defaultdict(list)
    with (ROOT/"trajectory.csv").open() as f:
        for row in csv.DictReader(f):
            if int(row["updates"]) < 2:
                toy[row["rule"],int(row["T"])].append(np.array([float(row["w1"]),2*float(row["w2"])]))
    toy_rows=[]
    for (rule,t),(before,after) in toy.items():
        direction=after-before
        target=np.ones(2)-before
        denominator=np.linalg.norm(direction)*np.linalg.norm(target)
        toy_rows.append([rule.upper(),t,f"{float(direction@target)/denominator:.5f}" if denominator else "undefined (zero move)"])
    lines.append("Independent cross-check of the Figure 3 output-space definition on the previously saved deterministic toy trajectory. This uses the first weight update, target (1, 1) and the free output (w1, 2w2).")
    line_table(lines,["Toy rule","T","First-update target alignment"],toy_rows)
    selection=folder/"tuning"/"selection.json"
    if selection.exists():
        line_table(lines,["Policy","Selected tolerance","Met validation margin"],[[k,v["schedule"]["tolerance"],v["met_margin"]] for k,v in read(selection).items()])
    if not groups:
        lines.append("Schedule and target-alignment results are pending.")
        return
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for k,vs in sorted(groups.items()):
        hs=[r["history"] for r in vs]
        times=[sum(e["seconds"] for e in h) for h in hs]
        alignment=[sum(e["alignment"]["mean"]*e["alignment"]["n"] for e in h)/sum(e["alignment"]["n"] for e in h) for h in hs]
        acc=[100*r["test"] for r in vs]
        rows.append([k,len(vs),summary(acc),summary(times),summary(sum(e["executed_steps"] for e in h)/sum(e["batches"] for e in h) for h in hs),
                     summary(sum(e["weight_updates"] for e in h)/sum(e["batches"] for e in h) for h in hs),summary(alignment,3)])
        axes[0].scatter(times,acc,label=k,s=22)
        axes[1].plot(range(1,len(hs[0])+1),np.mean([[e["alignment"]["mean"] for e in h] for h in hs],axis=0),label=k)
    line_table(lines,["Rule-A-W-policy-tolerance","n","Final test (%)","Training (s)","Executed steps/batch","Adam updates/batch","Alignment"],rows)
    axes[0].set(xlabel="Training seconds",ylabel="Final test accuracy (%)")
    axes[1].set(xlabel="Epoch",ylabel="Target alignment")
    axes[1].legend(fontsize=7)
    figure(fig,"schedule_cost_and_alignment",lines)
    lines += ["Figure 3 defines alignment in output space. For each example we compute the cosine between target minus free prediction before learning and free prediction after learning minus free prediction before learning. We measure the first real minibatch each epoch and exclude zero-norm vectors. The upstream Figure 3 configuration uses batch size one and takes the first output vector. Our CNN extension computes that same cosine separately for each image after a shared minibatch update. The report averages defined examples within seed and then reports between-seed SD. [Song et al., Figure 3](https://doi.org/10.1038/s41593-023-01514-1) · [Upstream calculation, lines 184–210](https://github.com/YuhangSong/Prospective-Configuration/blob/625d52678b3d4cab2dbc403b1d6ee0cfc004aea0/experiments/nature_target_alignment/base.yaml#L184-L210)"]
    def seed_alignment(r):
        h=r["history"]
        return sum(e["alignment"]["mean"]*e["alignment"]["n"] for e in h)/sum(e["alignment"]["n"] for e in h)
    comparisons=[
        ("Relaxation budget 4 → 16 at W=4","pc-4-4-fixed-0.0","pc-16-4-fixed-0.0"),
        ("Relaxation budget 4 → 16 at W=1","pc-4-1-fixed-0.0","pc-16-1-fixed-0.0"),
        ("Weight budget 1 → 4 at A=16","pc-16-1-fixed-0.0","pc-16-4-fixed-0.0"),
        ("Weight budget 4 → 16 at A=16","pc-16-4-fixed-0.0","pc-16-16-fixed-0.0"),
        ("BP → PC at 16 Adam steps","bp-16-16-fixed-0.0","pc-16-16-fixed-0.0"),
        ("BP → PC at one Adam step","bp-1-1-fixed-0.0","pc-16-1-fixed-0.0")]
    for key in sorted(groups):
        if "-energy-" in key or "-activity-" in key:
            comparisons.append((key.split("-")[3]+" stopping vs original A16/W16","pc-16-16-fixed-0.0",key))
            comparisons.append((key.split("-")[3]+" stopping vs short fixed A4/W4","pc-4-4-fixed-0.0",key))
    comparisons.extend((key.split("-")[3]+" stopping vs fixed W=4","pc-16-4-fixed-0.0",key)
                       for key in groups if "-energy-" in key or "-activity-" in key)
    rows=[]
    for label,base,variant in comparisons:
        left={r["seed"]:r for r in groups.get(base,[])}
        right={r["seed"]:r for r in groups.get(variant,[])}
        pairs=[(left[s],right[s]) for s in sorted(left.keys() & right.keys())]
        if pairs:
            rows.append([label,len(pairs),summary(100*(b["test"]-a["test"]) for a,b in pairs),
                         summary(seed_alignment(b)-seed_alignment(a) for a,b in pairs)])
    line_table(lines,["Paired change","n","Change in accuracy (pp)","Change in alignment"],rows)
    bp16=groups.get("bp-16-16-fixed-0.0",[])
    pc16=groups.get("pc-16-16-fixed-0.0",[])
    if len(bp16)==len(pc16)==3:
        lines.append(f"The matched 16-update CNN comparison gave mean alignment {mean(map(seed_alignment,pc16)):.3f} for PC and {mean(map(seed_alignment,bp16)):.3f} for BP. The toy circuit’s higher PC alignment did not carry over to this short CNN protocol. The adaptive comparisons therefore measure preservation of the fixed PC control’s alignment, and cannot establish a CNN advantage over BP.")
    ref={r["seed"]:r for r in groups.get("pc-16-4-fixed-0.0",[])}
    for key,vals in sorted(groups.items()):
        if "-energy-" not in key and "-activity-" not in key:
            continue
        paired=[(r,ref[r["seed"]]) for r in vals if r["seed"] in ref]
        if paired:
            diff=[100*(a["test"]-b["test"]) for a,b in paired]
            gain=[sum(e["seconds"] for e in b["history"])/sum(e["seconds"] for e in a["history"]) for a,b in paired]
            lines.append(f"Against fixed A16/W4, {key} changed final test accuracy by {summary(diff)} pp and achieved a training speed ratio of {summary(gain)}× (fixed time divided by adaptive time).")


def main():
    FIG.mkdir(parents=True,exist_ok=True)
    lines=["# Mechanism and computation in prospective configuration","",
           "This report separates the original Figure 4i reproduction from independent head, schedule and stopping experiments. All tables are regenerated from saved measurements. Uncertainty is sample SD across seeds unless specified.",""]
    head_results(lines)
    probe_results(lines)
    findings=[]
    if (ROOT/"reproduction.csv").exists():
        with (ROOT/"reproduction.csv").open() as f:
            baseline=list(csv.DictReader(f))
        paired=defaultdict(dict)
        for row in baseline:
            paired[row["seed"]][row["rule"]]=float(row["min_error"])
        gaps=[100*(v["bp"]-v["pc"]) for v in paired.values() if len(v)==2]
        if gaps:
            findings.append(f"- **Reproduction.** At the selected Figure 4i learning rate, PC gained {summary(gaps)} percentage points in peak accuracy over BP (paired seeds).")
    peak=defaultdict(dict)
    for stage in ["published_horizon","head_swap"]:
        for file in (ROOT/stage).glob("*/result.json"):
            trial=read(file)
            c=trial["config"]
            head=c.get("head","relu" if c["rule"]=="bp" else "linear")
            peak[c["seed"]][c["rule"],head]=max(e["clean"] for e in trial["history"])
    pairs=[p for p in peak.values() if len(p)==4]
    if pairs:
        gaps=[100*mean(p["pc",head]-p["bp",head] for p in pairs) for head in ("relu","linear")]
        findings.append(f"- **Mechanism depends on the head.** In {len(pairs)} complete four-way pairs the mean PC-minus-BP contrast was {gaps[0]:+.2f} pp with ReLU and {gaps[1]:+.2f} pp with a linear output. Changing only the head changes the estimated benefit of the learning rule.")
    probe_root=ROOT/"mechanism"/"cuda"
    def measured(key):
        return [read(f) for f in probe_root.glob(f"[0-9]*/{key}.json")]
    ref=measured("pc-16-4-fixed-0.0")
    short=measured("pc-4-4-fixed-0.0")
    original=measured("pc-16-16-fixed-0.0")
    opts=sorted(probe_root.glob("[0-9]*/pc-16-4-energy-*.json"))
    if len(opts)==len(ref)==len(short)==len(original)==3:
        energy=[read(f) for f in opts]
        def seconds(rs):return mean(sum(r["seconds"] for r in trial["history"]) for trial in rs)
        def accuracy(rs):return 100*mean(r["test"] for r in rs)
        findings.append(f"- **Cost trade-off.** With four Adam updates, energy stopping took {seconds(energy):.2f} s versus {seconds(ref):.2f} s for 16 fixed activity steps and reached {accuracy(energy):.2f}% versus {accuracy(ref):.2f}% mean test accuracy. Four fixed activity steps took {seconds(short):.2f} s and reached {accuracy(short):.2f}%. The original 16-weight-update schedule reached {accuracy(original):.2f}%. These are four-epoch measurements.")
    if findings:
        lines[3:3]=["","## Findings","",*findings,""]
    lines+=["","## Interpretation","",
        "The short schedule study separates two effects that were coupled in Figure 4i. At four weight updates, increasing the number of activity steps can be tested directly against fixed A4/W4. Adaptive speedups are measured against fixed A16/W4 with the same plasticity budget. The schedule table also includes the cheaper fixed A4/W4 control and the original A16/W16 budget. Higher mean accuracy on a three-seed pilot does not establish equivalence at the 80-epoch endpoint.",
        "",
        "The deterministic toy and the CNN probe measure the same output-space cosine on different tasks. A fixed 16-step CNN comparison tests whether the toy alignment advantage generalizes to minibatch learning. The adaptive comparison tests the change from the fixed four-weight-update control. Neither metric measures forgetting across subsequent tasks.",
        "","## Limitations","",
            "The E1/E2 endpoint selects the best test epoch to match the paper. New thresholds are selected on validation data only. Reduced-budget schedule results cannot establish 80-epoch equivalence. Three seeds give limited precision for interactions or equivalence claims. Timing includes implementation and hardware effects. No DDP or mixed precision was introduced."]
    lines += ["", "## Reproducibility", "",
              "The original trainer retained zero maximum output deviation against the pinned upstream CPU parity example. The extension checks fixed-schedule parameter and Adam-moment parity, the ReLU energy gradient gate, a finite-difference activity derivative, the number of Adam steps after early stopping, alignment geometry, and exact head-model weights after simulated interruption and resume. The first-epoch replay is also checked against saved GPU endpoints. [Tests](tests) · [Protocol](configs/mechanism.json) · [Execution instructions](README.md)"]
    p=Path("MECHANISM_REPORT.md")
    tmp=p.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(p)


if __name__=="__main__":
    main()
