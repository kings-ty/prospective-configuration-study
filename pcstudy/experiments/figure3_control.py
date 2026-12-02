"""Replay Figure 3a with the pinned upstream PCTrainer on CPU."""
import hashlib
import csv
from pathlib import Path
import torch
from torch import nn
import predictive_coding as pc
from pcstudy.experiments.run import save_json


def trajectory(rule):
    torch.manual_seed(1482555873)
    first,last=nn.Linear(1,1,bias=False),nn.Linear(1,2,bias=False)
    with torch.no_grad():
        first.weight.fill_(1)
        last.weight.fill_(1)
    model=nn.Sequential(first,*([pc.PCLayer()] if rule=="pc" else []),nn.Identity(),last)
    trainer=pc.PCTrainer(model,T=128 if rule=="pc" else 1,update_x_at="all",update_p_at="last",
        optimizer_x_fn=torch.optim.SGD,optimizer_x_kwargs=dict(lr=.1),x_lr_discount=.5,x_lr_amplifier=1.,
        optimizer_p_fn=torch.optim.SGD,optimizer_p_kwargs=dict(lr=.2),plot_progress_at=[])
    x=torch.ones(1,1)
    target=torch.tensor([[0.,1.]])
    history=[]
    for i in range(64):
        model.eval()
        before=model(x).detach()
        model.train()
        trainer.train_on_batch(x,lambda a:(a-target).square().sum()/2,is_log_progress=False,
                is_return_results_every_t=False,is_checking_after_callback_after_t=False)
        model.eval()
        after=model(x).detach()
        d,r=after-before,target-before
        den=d.norm()*r.norm()
        history.append(dict(update=i+1,before=before.tolist()[0],after=after.tolist()[0],
                            alignment=float((d*r).sum()/den) if den else None))
    return history


if __name__=="__main__":
    torch.set_num_threads(1)
    dest=Path("results/final_summary")
    dest.mkdir(exist_ok=True)
    data={r:trajectory(r) for r in ("bp","pc")}
    reference=Path("reference/fig3-a.csv")
    assert hashlib.sha256(reference.read_bytes()).hexdigest()=="90e19f906618c1ac04801a9ebe499afd8ca4dcef18d1d50722a66ac8813d0f2d"
    with reference.open() as f:
        diffs=[]
        for row in csv.DictReader(f):
            pred=data[row["Rule"].lower()][int(row["training_iteration"])-1]["before"]
            diffs.extend(abs(v-float(row[f"x_{i}"])) for i,v in enumerate(pred))
    data["verification"]=dict(coordinates=len(diffs),max_abs_error=max(diffs))
    save_json(dest/"figure3a.json",data)
    assert max(diffs)<1e-5
