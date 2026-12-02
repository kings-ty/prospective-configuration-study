"""Record diagnostics on the actual Figure 4i first epoch, checking its endpoint."""
import os
from pathlib import Path
import torch
from torch.nn.functional import one_hot

from pcstudy.data import balanced,load,pixels
from pcstudy.experiments.run import cases,shuffled,evaluate
from pcstudy.learning import train_batch
from pcstudy.experiments.probes import cached,make
from pcstudy.schedules import batch,Schedule


@torch.no_grad()
def outputs(model,x,y):
    scores=model(x)
    t=one_hot(y,10).bool()
    quantiles=torch.tensor([0.,.1,.25,.5,.75,.9,1.],device=x.device)
    return dict(
        score_quantiles=scores.flatten().quantile(quantiles).tolist(),
        target_quantiles=scores[t].quantile(quantiles).tolist(),
        other_quantiles=scores[~t].quantile(quantiles).tolist(),
        zero_fraction=float(scores.eq(0).float().mean()),
        negative_fraction=float(scores.lt(0).float().mean()),
        all_zero_examples=float(scores.eq(0).all(dim=1).float().mean()))


def replay(c,train,test,device):
    seed=c["seed"]
    rule=c["rule"]
    head=c.get("head","relu" if rule=="bp" else "linear")
    model,opt=make(seed,head=="relu",c,device)
    tr=balanced(train[1],c["per_class"],seed)
    te=balanced(test[1],c["test_per_class"],seed+1)
    batches=shuffled(tr,seed+100,c["batch"],True)
    test_batches=shuffled(te,seed+20000,c["batch"],True)
    idx=test_batches[0]
    xprobe,yprobe=pixels(test[0][idx]).to(device),test[1][idx].to(device)
    records=[]
    for i,idx in enumerate(batches,1):
        x,y=pixels(train[0][idx]).to(device),train[1][idx].to(device)
        if i in (1,(len(batches)+1)//2,len(batches)):
            before=outputs(model,xprobe,yprobe)
            _,_,norms=batch(model,opt,x,y,rule,Schedule(c["steps"],c["steps"]),inspect=True)
            records.append(dict(batch=i,before=before,after=outputs(model,xprobe,yprobe),grad_norms=norms))
        else:
            train_batch(model,opt,x,y,rule,c["steps"])
    acc=evaluate(model,test,test_batches,device,seed)
    return dict(seed=seed,rule=rule,head=head,accuracy=acc,probes=records,
                gpu=torch.cuda.get_device_name() if device.type=="cuda" else "CPU")


def main():
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK","2")))
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    root=Path("results/head_dynamics")
    root.mkdir(exist_ok=True)
    train,test=load("train"),load("test")
    for stage in ["published_horizon","head_swap"]:
        for c in cases(stage):
            head=c.get("head","relu" if c["rule"]=="bp" else "linear")
            name=f"{c['seed']}-{c['rule']}-{head}.json"
            cached(root/name,lambda:replay(c,train,test,torch.device("cuda")))

if __name__=="__main__":
    main()
