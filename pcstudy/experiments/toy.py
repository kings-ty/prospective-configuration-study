"""Reproduce the 1-2-2 diagonal network in the authors' trajectory experiment."""
import csv
from pathlib import Path
import torch


def trajectory(rule, steps=128):
    gain = torch.tensor([1., 2.])
    w = torch.zeros(2, requires_grad=True)
    for iteration in range(15):
        loss = (gain * w - 1).square().sum() / 2
        yield iteration, *w.detach().tolist(), float(loss.detach())
        if rule == "bp":
            gradient, = torch.autograd.grad(loss, w)
            rate = .4
        else:
            x = w.detach().clone().requires_grad_()
            eta, previous = .1, float("inf")
            for _ in range(steps):
                energy = (gain * x - 1).square().sum()/2 + (.5 * (w-x).square()).sum()
                dx, gradient = torch.autograd.grad(energy, (x, w))
                with torch.no_grad():
                    x.add_(dx, alpha=-eta)
                current = float(energy.detach())
                if current >= previous:
                    eta *= .8
                previous = current
            rate = 1.3969543147208123
        with torch.no_grad():
            w.add_(gradient, alpha=-rate)


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    with open("results/trajectory.csv", "w") as file:
        writer = csv.writer(file)
        writer.writerow(["rule", "T", "updates", "w1", "w2", "prediction_loss"])
        for rule, steps in [("bp", 1), ("pc", 128), ("pc", 1), ("pc", 4), ("pc", 16)]:
            writer.writerows((rule, steps, *row) for row in trajectory(rule, steps))
