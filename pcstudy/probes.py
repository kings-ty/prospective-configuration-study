"""Held-out schedule selection and instrumented minibatches on real CIFAR-10."""
import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import subprocess
import time

import torch
from torch.nn.functional import one_hot

from .data import load, balanced, pixels
from .learning import ConvNet
from .run import shuffled, evaluate, save_json
from .schedules import Schedule, batch, target_alignment, CudaTimes


def make(seed, relu, cfg, device):
    torch.manual_seed(seed)
    model = ConvNet(relu).to(device)
    return model, torch.optim.Adam(model.parameters(),lr=cfg["lr"],weight_decay=cfg["decay"])


def diagnostic(seed, x, y, cfg, device):
    out = {}
    for rule, head in itertools.product(["bp","pc"],["relu","linear"]):
        model,opt = make(seed,head=="relu",cfg,device)
        with torch.no_grad():
            before = model(x)
        _, _, norms = batch(model,opt,x,y,rule,Schedule(16,16),inspect=True)
        with torch.no_grad():
            scores = model(x)
            cos, valid = target_alignment(before,scores,one_hot(y,10))
            q = torch.tensor([0.,.1,.25,.5,.75,.9,1.],device=device)
            out[rule+"_"+head] = dict(score_quantiles=scores.flatten().quantile(q).tolist(),
                zero_fraction=float(scores.eq(0).float().mean()), negative_fraction=float(scores.lt(0).float().mean()),
                layer_gradient_norms=norms, alignment=float(cos.mean()), defined=int(valid.sum()))
    return out


def profiling(seed,x,y,cfg,device,rule,schedule):
    model,opt = make(seed,cfg.get("head","linear") == "relu",cfg,device)
    for _ in range(3):
        batch(model,opt,x,y,rule,schedule)
    torch.cuda.synchronize()
    # Sample only the assigned GPU. Discard the initial sample covering earlier work.
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    proc = subprocess.Popen(["nvidia-smi","-i",uuid,"--query-gpu=utilization.gpu",
                             "--format=csv,noheader,nounits","-lms","200"],
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    n = 0
    try:
        while time.perf_counter()-start < 4:
            batch(model,opt,x,y,rule,schedule)
            torch.cuda.synchronize()
            n += 1
        seconds = time.perf_counter()-start
    finally:
        proc.terminate()
        output, errors = proc.communicate()
    samples = [int(l.strip()) for l in output.splitlines() if l.strip().isdigit()][1:]
    peak = torch.cuda.max_memory_allocated()/2**20
    timer = CudaTimes()
    for _ in range(8):
        batch(model,opt,x,y,rule,schedule,timer=timer)
    return dict(batches=n,batch_s=seconds/n,peak_mib=peak,gpu_uuid=uuid,utilization=samples,
                smi_error=errors.strip(),section_ms={k:v/8 for k,v in timer.totals().items()})


def experiment(seed,rule,sched,cfg,train,test,device,run_test):
    model,opt = make(seed,cfg.get("head","linear") == "relu",cfg,device)
    train_count, val_count = cfg["train_per_class"], cfg["validation_per_class"]
    split = balanced(train[1],train_count+val_count,seed).reshape(10,-1)
    tr = split[:,:train_count].flatten()
    va = split[:,train_count:].flatten().split(cfg["batch"])
    history = []
    for epoch in range(cfg["epochs"]):
        batches = shuffled(tr,seed+100+epoch,cfg["batch"],True)
        seconds = steps = 0
        alignments = []
        for j,idx in enumerate(batches):
            x = pixels(train[0][idx]).to(device)
            y = train[1][idx].to(device)
            if j==0:
                with torch.no_grad():
                    before = model(x)
            if device.type=="cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            loss,n,_ = batch(model,opt,x,y,rule,sched)
            if device.type=="cuda":
                torch.cuda.synchronize()
            seconds += time.perf_counter()-start
            steps += n
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite objective")
            if j==0:
                with torch.no_grad():
                    cos,valid = target_alignment(before,model(x),one_hot(y,10))
                    alignments.append(dict(mean=float(cos.mean()),n=int(valid.sum())))
        history.append(dict(validation=evaluate(model,train,va,device,seed),seconds=seconds,
                            executed_steps=steps,weight_updates=len(batches)*sched.weights,
                            batches=len(batches),alignment=alignments[0]))
    result = dict(seed=seed,rule=rule,schedule=vars(sched),history=history)
    if run_test:
        idx = balanced(test[1],cfg["test_per_class"],seed+1)
        result["test"] = evaluate(model,test,idx.split(cfg["batch"]),device,seed)
    return result


def label(rule,s):
    return f"{rule}-{s.steps}-{s.weights}-{s.criterion}-{s.tolerance}"


def cached(path,fn):
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            if time.time() > float(os.getenv("PC_SAVE_DEADLINE", "inf")):
                raise SystemExit(75)
            save_json(path, fn())
        return json.loads(path.read_text())


def select(cfg,train,device,folder):
    seed = cfg["tuning_seed"]
    steps,weights = cfg["adaptive_steps"],cfg["adaptive_weight_updates"]
    def trial(s):
        return cached(folder/(label("pc",s)+".json"),
                      lambda:experiment(seed,"pc",s,cfg,train,None,device,False))
    baseline = trial(Schedule(steps,weights))["history"][-1]["validation"]
    chosen = {}
    for criterion in ["energy","activity"]:
        options = [Schedule(steps,weights,criterion,t) for t in cfg["tolerances"]]
        candidates = [(s,trial(s)["history"]) for s in options]
        eligible = [(s,h) for s,h in candidates if h[-1]["validation"] >= baseline-cfg["validation_margin"]]
        # If neither candidate qualifies, report the best validation candidate as exploratory.
        picked = min(eligible,key=lambda v:(sum(e["executed_steps"] for e in v[1]),-v[1][-1]["validation"])) if eligible else max(candidates,key=lambda v:v[1][-1]["validation"])
        chosen[criterion]=dict(schedule=vars(picked[0]),met_margin=bool(eligible))
    return chosen


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed-index",type=int,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--config",default="configs/mechanism.json")
    p.add_argument("--output",type=Path,default=Path("results/mechanism"))
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if cfg.get("head","linear") not in {"linear","relu"}:
        p.error("head must be linear or relu")
    seed=cfg["seeds"][args.seed_index]
    device=torch.device(args.device)
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK","2")))
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    train=load("train")
    root=args.output/args.device
    tuning=root/"tuning"
    tuning.mkdir(exist_ok=True,parents=True)
    with (tuning/"selection.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        recorded=cached(root/"protocol.json",lambda:cfg)
        if recorded!=cfg:
            raise ValueError("Output contains a different protocol. Choose a new --output directory.")
        selected=cached(tuning/"selection.json",lambda:select(cfg,train,device,tuning))
    test=load("test")
    folder=root/str(seed)
    folder.mkdir(exist_ok=True)
    save_json(folder/"environment.json",dict(config=cfg,seed=seed,torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device.type=="cuda" else "CPU",job=os.getenv("SLURM_JOB_ID")))
    idx=shuffled(balanced(train[1],4999,seed),seed+100,cfg["batch"],True)[0]
    x,y=pixels(train[0][idx]).to(device),train[1][idx].to(device)
    cached(folder/"heads.json",lambda:diagnostic(seed,x,y,cfg,device))
    schedules=[(rule,Schedule(n,w)) for rule,n,w in cfg["schedules"]]
    schedules += [("pc",Schedule(**v["schedule"])) for v in selected.values()]
    for rule,s in schedules:
        cached(folder/(label(rule,s)+".json"),lambda:experiment(seed,rule,s,cfg,train,test,device,True))
        if device.type=="cuda" and (s.weights==16 or s.criterion!="fixed" or (s.steps,s.weights)==(16,4)):
            cached(folder/("profile-"+label(rule,s)+".json"),lambda:profiling(seed,x,y,cfg,device,rule,s))


if __name__=="__main__":
    main()
