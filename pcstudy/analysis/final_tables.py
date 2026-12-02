"""Regenerate final-investigation tables and figures from saved observations."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path("results")
out=root/"final_summary"


def read(p):
    return json.loads(p.read_text())


def savefigure(fig,name):
    fig.tight_layout()
    fig.savefig(out/(name+".png"),dpi=180,bbox_inches="tight")
    plt.close(fig)


def training():
    records=[]
    checks=[]
    for stage,name,rule in [("head_swap","BP16","bp"),("published_horizon","PC16","pc"),
                            ("final_training","fixed4",None),("final_training","energy4",None)]:
        paths=sorted((root/stage).glob("*"+(rule+"16" if rule else "-"+name)+"/result.json"))
        assert len(paths)==3
        for path in paths:
            d=read(path)
            assert d["device"]=="NVIDIA H200" and len(d["history"])==80
            seed=d.get("config",d.get("spec",{}).get("config",{}))["seed"]
            ck=path.parent/"checkpoint_times.jsonl"
            wt=[json.loads(s)["seconds"] for s in ck.read_text().splitlines()] if ck.exists() else [
                r["checkpoint_s"] for r in d["history"] if "checkpoint_s" in r]
            checks.append(dict(condition=name,seed=seed,writes=len(wt),checkpoint_s=sum(wt) if wt else None))
            for r in d["history"]:
                records.append(dict(condition=name,seed=seed,epoch=r["epoch"],accuracy=r["clean"]*100,
                    seconds=r["train_s"],weights=r["updates"],activity=r.get("activity_steps",0 if name=="BP16" else r["updates"]),
                    gradients=r.get("gradient_evaluations",r["updates"]),alignment=r.get("alignment")))
    df=pd.DataFrame(records)
    metrics=["seconds","weights","activity","gradients"]
    group=["condition","seed"]
    for col in metrics:
        df["cumulative_"+col]=df.groupby(group)[col].cumsum()
    df.to_csv(out/"epochs.csv",index=False)
    agg=df.groupby(group).agg(final=("accuracy","last"),peak=("accuracy","max"),
        seconds=("seconds","sum"),activity=("activity","sum"),weights=("weights","sum"),gradients=("gradients","sum")).reset_index()
    agg=agg.merge(pd.DataFrame(checks),on=group)
    agg["train_gpu_hours"]=agg.seconds/3600
    agg.to_csv(out/"runs.csv",index=False)
    thresh=[]
    for (name,seed),g in df.groupby(group):
        for t in read(Path("configs/final.json"))["thresholds"]:
            hits=g[g.accuracy>=t*100]
            h=hits.iloc[0] if len(hits) else {}
            thresh.append(dict(condition=name,seed=seed,threshold=t,epoch=h.get("epoch"),seconds=h.get("cumulative_seconds")))
    pd.DataFrame(thresh).to_csv(out/"thresholds.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharey=True)
    for ax,key,label in zip(axes.flat,["epoch","cumulative_seconds","cumulative_weights","cumulative_gradients"],
                            ["Epoch","Training time (s)","Adam updates","Gradient evaluations"]):
        for name,g in df.groupby("condition",sort=False):
            means=g.groupby("epoch")[[key,"accuracy"]].mean()
            ax.plot(means[key],means.accuracy,label=name)
            sd=g.groupby("epoch").accuracy.std()
            ax.fill_between(means[key],means.accuracy-sd,means.accuracy+sd,alpha=.12)
        ax.set(xlabel=label,ylabel="Test accuracy (%)")
    axes[0,0].legend(fontsize=8)
    savefigure(fig,"efficiency")


def diagnostics():
    rows=[]
    for folder in sorted((root/"final_diagnostics").iterdir()):
        for p in sorted(folder.glob("e*.json")):
            if p.name.startswith("check"):
                continue
            parts=p.stem.split("-")
            if folder.name.startswith("e6-"):
                _,seed,rule=folder.name.split("-")
                source,head,mode="e6","linear","intact"
            else:
                seed,*src=folder.name.split("-")
                source="-".join(src)
                _,rule,head,mode=parts
            epoch=int(parts[0][1:])
            data=read(p)
            for t,step in enumerate(data["steps"],1):
                scalar={k:v for k,v in step.items() if isinstance(v,(int,float))}
                vectors={f"{k}_{i+1}":value for k,v in step.items() if isinstance(v,list)
                         for i,value in enumerate(v)}
                rows.append(dict(seed=seed,source=source,rule=rule,head=head,mode=mode,epoch=epoch,
                                 step=t,**scalar,**vectors,**step["alignment"]))
            rows.append(dict(seed=seed,source=source,rule=rule,head=head,mode=mode,epoch=epoch,
                             step=0,**data["full"]))
    df=pd.DataFrame(rows)
    df.to_csv(out/"diagnostics.csv.gz",index=False)
    gate=df[(df.source==df.rule+"-relu")&(df["mode"].isin(["intact","rescue"]))&(df["head"]=="relu")]
    fig,axes=plt.subplots(1,3,figsize=(10,3))
    for (rule,mode),g in gate.groupby(["rule","mode"]):
        for ax,col,t,label in zip(axes,["target_zero","gain","activity_3"],[1,0,1],
                ["Correct-class zero gradient","Mean loss reduction","Last hidden activity update (RMS)"]):
            g1=g[g.step==t].sort_values("epoch")
            if g1[col].notna().any():
                ax.plot(g1.epoch,g1[col],marker="o",label=rule+" "+mode)
            ax.set(xlabel="Checkpoint epoch",ylabel=label,xticks=[0,40,80])
    axes[0].legend(fontsize=7)
    savefigure(fig,"gating")
    e6=df[df.source=="e6"]
    assert len(e6[(e6.step==0)])==24
    fig,axes=plt.subplots(1,3,figsize=(10,3))
    for rule,g in e6.groupby("rule"):
        inner=g[g.step>0].groupby("step").cos.mean()
        axes[0].plot(inner.index,inner,label=rule)
        net=g[g.step==0].groupby("epoch")
        axes[1].plot(net.cos.mean().index+1,net.cos.mean(),marker="o",label=rule)
        axes[2].scatter(g[g.step==0].cos,g[g.step==0].gain,s=16,label=rule)
    for ax,(x,y) in zip(axes,[("Adam update within batch","Per-update cosine"),("Epoch","Full-batch cosine"),
                              ("Full-batch cosine","Mean loss reduction")]):
        ax.set(xlabel=x,ylabel=y)
    axes[0].legend()
    savefigure(fig,"alignment")


if __name__=="__main__":
    out.mkdir(exist_ok=True)
    training()
    diagnostics()
