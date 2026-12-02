"""Replay only missing states, or load an archived endpoint. Never modify E1–E6."""
import argparse
import json
import os
import time
from pathlib import Path
import torch
from pcstudy.data import balanced,load,pixels
from pcstudy.final_probe import inspect_batch
from pcstudy.experiments.final_train import setup,atomic_weights
from pcstudy.learning import train_batch
from pcstudy.experiments.probes import make
from pcstudy.experiments.run import cases,shuffled,evaluate,save_json


def probes(model,c,x,y,folder,epoch):
    source=model.state_dict()
    for head in ["linear","relu"]:
        for rule in ["bp","pc"]:
            options=[("intact",16,False,False),("four",4,False,False)]
            if head=="relu":
                options.append(("rescue",16,True,False))
            if rule=="pc":
                options.append(("last",16,False,True))
            if head=="linear":
                options.extend([("single",16,False,False),("readout",16,False,False),
                                ("one_adam",1,False,False),("one_sgd",1,False,False)])
            for name,steps,rescue,last in options:
                path=folder/f"e{epoch}-{rule}-{head}-{name}.json"
                if path.exists():
                    continue
                m,opt=make(c["seed"],head=="relu",c,x.device)
                m.load_state_dict(source)
                if name=="readout":
                    opt=torch.optim.Adam(m.head.parameters(),lr=c["lr"],weight_decay=c["decay"])
                if name=="one_sgd":
                    # Match first-step parameter displacement with coupled decay.
                    target=torch.nn.functional.one_hot(y,10).to(x.dtype)
                    loss=(m.energy(x,target,[]) if rule=="pc" else (m(x)-target).square().sum()/2)
                    grads=torch.autograd.grad(loss,tuple(m.parameters()))
                    with torch.no_grad():
                        directions=[g+c["decay"]*p for g,p in zip(grads,m.parameters())]
                        norm=torch.stack([g.norm() for g in directions]).norm()
                        adam_norm=torch.stack([(g/(g.abs()+1e-8)).norm() for g in directions]).norm()
                        lr=float(c["lr"]*adam_norm/norm)
                    opt=torch.optim.SGD(m.parameters(),lr=lr,weight_decay=c["decay"])
                n=1 if name=="single" else len(x)
                save_json(path,inspect_batch(m,opt,x[:n],y[:n],rule,steps,rescue,last))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index",type=int,required=True)
    i=p.parse_args().index
    setup()
    tr,te=load("train"),load("test")
    device=torch.device("cuda")
    cfg=json.loads(Path("configs/final.json").read_text())
    if i>=4:
        # Reconstruct E6's four original minibatch observations with per-step geometry.
        seed=cfg["seeds"][i-4]
        c=cases("published_horizon")[0]
        idx=balanced(tr[1],300,seed).reshape(10,-1)[:,:200].flatten()
        for rule in ("bp","pc"):
            folder=Path("results/final_diagnostics")/f"e6-{seed}-{rule}"
            folder.mkdir(exist_ok=True,parents=True)
            m,opt=make(seed,False,c,device)
            for e in range(4):
                for j,b in enumerate(shuffled(idx,seed+100+e,200,True)):
                    x,y=pixels(tr[0][b]).to(device),tr[1][b].to(device)
                    if j==0:
                        save_json(folder/f"e{e}.json",inspect_batch(m,opt,x,y,rule))
                    else:
                        train_batch(m,opt,x,y,rule,16)
        return
    c=(cases("published_horizon")[:2]+cases("head_swap")[:2])[i]
    seed=c["seed"]
    rule=c["rule"]
    head=c.get("head","relu" if rule=="bp" else "linear")
    folder=Path("results/final_diagnostics")/f"{seed}-{rule}-{head}"
    storage=Path("checkpoints/final_diagnostics")/folder.name
    for d in (folder,storage):
        d.mkdir(exist_ok=True,parents=True)
    model,opt=make(seed,head=="relu",c,device)
    train_idx=balanced(tr[1],c["per_class"],seed)
    test_idx=balanced(te[1],c["test_per_class"],seed+1)
    # Identical fixed 200 examples from training for all counterfactuals and phases.
    idx=shuffled(train_idx,seed+100,200,True)[0]
    x,y=pixels(tr[0][idx]).to(device),tr[1][idx].to(device)
    key=f"seed{seed}-4999-{rule}16"
    archive=Path("checkpoints")/c["stage"]/key/"weights.pt"
    historical=json.loads((Path("results")/c["stage"]/key/"result.json").read_text())
    end=40 if archive.exists() else 80
    ck=storage/"resume.pt"
    start=0
    if ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start=state["epoch"]
        del state
    if not start:
        probes(model,c,x,y,folder,0)
    def observe(e):
        b=shuffled(test_idx,seed+20000+e-1,200,True)
        acc=evaluate(model,te,b,device,seed)
        save_json(folder/f"check{e}.json",dict(replay=acc,original=historical["history"][e-1]["clean"]))
        probes(model,c,x,y,folder,e)
    for e in range(start+1,end+1):
        for b in shuffled(train_idx,seed+100+e-1,200,True):
            train_batch(model,opt,pixels(tr[0][b]).to(device),tr[1][b].to(device),rule,16)
        if e in cfg["diagnostic_epochs"]:
            observe(e)
        if e%5==0:
            atomic_weights(ck,dict(epoch=e,model=model.state_dict(),opt=opt.state_dict()))
            if time.time()>float(os.getenv("PC_SAVE_DEADLINE","inf")) and e<end:
                raise SystemExit(75)
    if archive.exists():
        model.load_state_dict(torch.load(archive,map_location="cpu",weights_only=True))
        observe(80)


if __name__=="__main__":
    main()
