import argparse
import fcntl
import json
import os
import platform
import time
from pathlib import Path

import torch

from .data import balanced, generator, load, pixels
from .learning import ConvNet, train_batch


def cases(stage, path="configs/study.json"):
    spec = json.loads(Path(path).read_text())
    settings = spec[stage]
    if "extends" in settings:
        settings = {**spec[settings["extends"]], **settings}
    return [dict(stage=stage, rule=rule, steps=steps, seed=seed, per_class=count,
                 epochs=settings["epochs"], test_per_class=settings["test_per_class"],
                 paper=settings.get("paper", False), shift_after=settings.get("shift_after"),
                 batch=settings.get("batch", spec["batch"]), lr=spec["learning_rate"], decay=spec["weight_decay"],
                 **({"head": settings["heads"][rule]} if "heads" in settings else {}))
            for seed in spec["seeds"] for count in settings.get("per_class_grid", [settings.get("per_class")])
            for rule, steps in settings["rules"]]


def shuffled(indices, seed, batch, drop):
    indices = indices[torch.randperm(len(indices), generator=generator(seed))]
    if drop:
        indices = indices[:len(indices) // batch * batch]
    return indices.split(batch)


@torch.no_grad()
def evaluate(model, data, batches, device, seed, noise=0., shift=False):
    images, labels = data
    rng = generator(seed)
    correct = total = 0
    for idx in batches:
        scores = model(pixels(images[idx], noise, shift, rng).to(device))
        maxima = scores == scores.amax(1, keepdim=True)
        correct += int((maxima.sum(1).eq(1) & maxima.gather(1, labels[idx].to(device)[:, None]).squeeze(1)).sum())
        total += len(idx)
    return correct / total


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def run(c, data, device, folder, stop_after=None, checkpoint_dir=None):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return train(c, data, torch.device(device), folder, stop_after, checkpoint_dir)


def train(c, data, device, folder, stop_after, checkpoint_dir):
    cuda = device.type == "cuda"
    machine = torch.cuda.get_device_name(device) if cuda else "CPU"
    final = folder / "result.json"
    checkpoint_dir = checkpoint_dir or folder
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_dir / "checkpoint.pt"
    if final.exists():
        existing = json.loads(final.read_text())
        if existing["config"] != c:
            raise ValueError("Result configuration mismatch")
        return existing
    seed = c["seed"]
    torch.manual_seed(seed)
    head = c.get("head", "relu" if c["paper"] and c["rule"] == "bp" else "linear")
    model = ConvNet(head == "relu").to(device)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c["decay"])
    tr, te = data
    train_idx = balanced(tr[1], c["per_class"], seed)
    test_idx = balanced(te[1], c["test_per_class"], seed + 1)
    history = []
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=device, weights_only=True)
        if saved["config"] != c or saved["machine"] != machine:
            raise ValueError("Checkpoint configuration or device mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history = saved["history"]
    for epoch in range(len(history), c["epochs"]):
        model.train()
        batches = shuffled(train_idx, seed + 100 + epoch, c["batch"], True)
        shifted = c["shift_after"] is not None and epoch >= c["shift_after"]
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for idx in batches:
            loss = train_batch(model, opt, pixels(tr[0][idx], shift=shifted).to(device),
                               tr[1][idx].to(device), c["rule"], c["steps"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in epoch {epoch + 1}")
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        row = dict(epoch=epoch+1, train_s=elapsed, examples=sum(map(len, batches)),
                   updates=len(batches)*c["steps"],
                   peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None)
        model.eval()
        test = shuffled(test_idx, seed + 20000 + (epoch if c["paper"] else 0), c["batch"], c["paper"])
        row["test_examples"] = sum(map(len, test))
        row["clean"] = evaluate(model, te, test, device, seed)
        if c["stage"] == "adaptation":
            row["shifted"] = evaluate(model, te, test, device, seed, shift=True)
        if c["stage"] == "sensitivity" and epoch+1 == c["epochs"]:
            for noise in [.1, .3]:
                row[f"noise_{noise}"] = evaluate(model, te, test, device, seed+30000, noise=noise)
        history.append(row)
        interval = 5 if c["stage"] == "published_horizon" else 1
        if (epoch + 1) % interval == 0 or stop_after == epoch + 1:
            checkpoint_start = time.perf_counter()
            temp = ckpt.with_suffix(".tmp")
            torch.save(dict(config=c, machine=machine, model=model.state_dict(), optimizer=opt.state_dict(),
                            history=history), temp)
            temp.replace(ckpt)
            if c["stage"] == "head_swap":
                row["checkpoint_s"] = time.perf_counter() - checkpoint_start
        print(json.dumps(row), flush=True)
        if c["stage"] == "head_swap" and epoch + 1 < c["epochs"]:
            if time.time() >= float(os.getenv("PC_SAVE_DEADLINE", "inf")):
                raise SystemExit(75)
        if stop_after == epoch+1 and epoch+1 < c["epochs"]:
            return
    result = dict(config=c, device=machine, torch=str(torch.__version__), cuda=torch.version.cuda,
                  python=platform.python_version(), host=platform.node(), job=os.getenv("SLURM_JOB_ID"),
                  history=history)
    if c["stage"] == "head_swap":
        temp = checkpoint_dir / "weights.tmp"
        torch.save(model.state_dict(), temp)
        temp.replace(checkpoint_dir / "weights.pt")
    save_json(final, result)
    ckpt.unlink(missing_ok=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("--index", type=int)
    p.add_argument("--seed-index", type=int)
    p.add_argument("--device", default="cuda", choices=["cpu","cuda"])
    args = p.parse_args()
    torch.set_num_threads(int(os.getenv("SLURM_CPUS_PER_TASK", "2")))
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    data = load("train"), load("test")
    trials = cases(args.stage)
    seeds = list(dict.fromkeys(c["seed"] for c in trials))
    if args.index is not None and not 0 <= args.index < len(trials):
        p.error(f"--index must be in [0, {len(trials)-1}]")
    if args.seed_index is not None and not 0 <= args.seed_index < len(seeds):
        p.error(f"--seed-index must be in [0, {len(seeds)-1}]")
    for i, c in enumerate(trials):
        if args.index is not None and i != args.index:
            continue
        if args.seed_index is not None and c["seed"] != seeds[args.seed_index]:
            continue
        folder = Path("results") / args.stage / f"seed{c['seed']}-{c['per_class']}-{c['rule']}{c['steps']}"
        run(c, data, args.device, folder, checkpoint_dir=Path("checkpoints") / args.stage / folder.name)


if __name__ == "__main__":
    main()
