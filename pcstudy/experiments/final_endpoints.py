"""Free-output terminal probes on surviving weights. All branches reset Adam."""
import json
from pathlib import Path
import torch
from torch.nn.functional import one_hot
from pcstudy.data import balanced,load,pixels
from pcstudy.experiments.final_train import setup
from pcstudy.final_probe import geometry,inspect_batch
from pcstudy.experiments.probes import make
from pcstudy.experiments.run import cases,shuffled,save_json
from pcstudy.schedules import Schedule,batch


def main():
    setup()
    device=torch.device("cuda")
    cfg=json.loads(Path("configs/final.json").read_text())
    tr=load("train")
    out=Path("results/final_endpoints")
    out.mkdir(exist_ok=True)
    for c in cases("published_horizon"):
        seed,rule=c["seed"],c["rule"]
        idx=shuffled(balanced(tr[1],4999,seed),seed+100,200,True)[0]
        x,y=pixels(tr[0][idx]).to(device),tr[1][idx].to(device)
        head="linear" if rule=="bp" else "relu"
        key=f"seed{seed}-4999-{rule}16"
        src=Path("checkpoints/head_swap")/key/"weights.pt"
        weights=torch.load(src,map_location="cpu",weights_only=True)
        for method in ("bp","pc"):
            for rescue in (False,True):
                path=out/f"gate-{seed}-{rule}-{head}-{method}-{int(rescue)}.json"
                if not path.exists():
                    model,opt=make(seed,True,c,device)
                    model.load_state_dict(weights)
                    save_json(path,inspect_batch(model,opt,x,y,method,rescue=rescue))
        if rule!="bp":
            continue
        paths={"bp16":(src,Schedule(16,16))}
        original=Path(f"checkpoints/final_diagnostics/{seed}-pc-linear/resume.pt")
        if original.exists():
            paths["pc16"]=(original,Schedule(16,16))
        for name,s in cfg["schedules"].items():
            paths[name]=(Path(f"checkpoints/final_training/{seed}-{name}/resume.pt"),Schedule(*s))
        for name,(path,sched) in paths.items():
            state=torch.load(path,map_location="cpu",weights_only=True)
            if name=="pc16" and state["epoch"]!=80:
                raise ValueError("Expected terminal weights")
            m,opt=make(seed,False,c,device)
            m.load_state_dict(state if name=="bp16" else state["model"])
            with torch.no_grad():
                before=m(x)
            _,steps,_=batch(m,opt,x,y,"bp" if name=="bp16" else "pc",sched)
            with torch.no_grad():
                result=geometry(before,m(x),one_hot(y,10))
            save_json(out/f"alignment-{seed}-{name}.json",dict(result,steps=steps))


if __name__=="__main__":
    main()
