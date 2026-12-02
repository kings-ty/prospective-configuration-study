"""Full-horizon continuation of two pre-specified PC schedules."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import torch
from torch.nn.functional import one_hot

from pcstudy.data import balanced, load, pixels
from pcstudy.learning import train_batch
from pcstudy.experiments.probes import make
from pcstudy.experiments.run import cases, shuffled, evaluate, save_json
from pcstudy.schedules import Schedule, batch, target_alignment


def setup():
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True


def atomic_weights(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def full_run(c, name, schedule, data, folder, storage, device, stop=None):
    if schedule.criterion == "fixed" and schedule.steps != schedule.weights:
        raise ValueError("The fixed full-horizon runner requires one Adam update per activity step")
    folder.mkdir(exist_ok=True, parents=True)
    storage.mkdir(exist_ok=True, parents=True)
    end = folder/"result.json"
    spec = dict(config=c, name=name, schedule=vars(schedule))
    if end.exists():
        if json.loads(end.read_text())["spec"] != spec:
            raise ValueError("Existing result has a different protocol")
        return
    model, opt = make(c["seed"], False, c, device)
    ckpt = storage/"resume.pt"
    history = []
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved["spec"] != spec:
            raise ValueError("Checkpoint protocol mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        history = saved["history"]
        del saved
    tr, te = data
    seed = c["seed"]
    tr_idx = balanced(tr[1], c["per_class"], seed)
    te_idx = balanced(te[1], c["test_per_class"], seed+1)
    sync = torch.cuda.synchronize if device.type=="cuda" else lambda: None
    for e in range(len(history),c["epochs"]):
        model.train()
        batches = shuffled(tr_idx, seed+100+e, c["batch"], True)
        steps = 0
        # Separate free-output observations from the measured training loop.
        idx = batches[0]
        probe = pixels(tr[0][idx]).to(device)
        yp = one_hot(tr[1][idx].to(device),10)
        with torch.no_grad():
            before = model(probe)
        sync()
        start = time.perf_counter()
        overhead = 0.
        for j, idx in enumerate(batches):
            x = pixels(tr[0][idx]).to(device)
            y = tr[1][idx].to(device)
            if schedule.criterion=="fixed":
                loss = train_batch(model,opt,x,y,"pc",schedule.steps)
                n = schedule.steps
            else:
                loss,n,_ = batch(model,opt,x,y,"pc",schedule)
            steps += n
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training energy")
            if j==0:
                sync()
                obs = time.perf_counter()
                with torch.no_grad():
                    cos, valid = target_alignment(before, model(probe), yp)
                    alignment = float(cos.mean()) if valid.any() else None
                    defined = int(valid.sum())
                sync()
                overhead = time.perf_counter()-obs
        sync()
        elapsed = time.perf_counter()-start-overhead
        test_batches = shuffled(te_idx,seed+20000+e,c["batch"],True)
        model.eval()
        acc = evaluate(model,te,test_batches,device,seed)
        row = dict(epoch=e+1,clean=acc,train_s=elapsed,updates=len(batches)*schedule.weights,
                   activity_steps=steps,gradient_evaluations=steps,alignment=alignment,defined=defined,
                   observation_s=overhead)
        history.append(row)
        # Separate durable timing journal so even the last write before a restart is counted.
        write_start = time.perf_counter()
        atomic_weights(ckpt,dict(spec=spec,model=model.state_dict(),opt=opt.state_dict(),history=history))
        journal = folder/"checkpoint_times.jsonl"
        with journal.open("a") as f:
            f.write(json.dumps(dict(epoch=e+1,seconds=time.perf_counter()-write_start))+"\n")
        if (stop==e+1 or time.time()>float(os.getenv("PC_SAVE_DEADLINE","inf"))) and e+1<c["epochs"]:
            raise SystemExit(75)
    save_json(end,dict(spec=spec,history=history,device=torch.cuda.get_device_name() if device.type=="cuda" else "CPU",
                       torch=str(torch.__version__)))
    # Keep the terminal state, including optimizer, for reproducible intervention probes.


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--index",type=int,required=True)
    args=p.parse_args()
    setup()
    settings=json.loads(Path("configs/final.json").read_text())
    trials=[(c,name,Schedule(*values)) for c in cases("published_horizon") if c["rule"]=="pc"
            for name,values in settings["schedules"].items()]
    c,name,s=trials[args.index]
    key=f"{c['seed']}-{name}"
    folder=Path("results/final_training")/key
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        full_run(c,name,s,(load("train"),load("test")),folder,Path("checkpoints/final_training")/key,torch.device("cuda"))


if __name__=="__main__":
    main()
