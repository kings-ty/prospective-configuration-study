"""Independent schedule experiments. One weight update closes each relaxation window."""
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from torch.nn.functional import one_hot


@dataclass(frozen=True)
class Schedule:
    steps: int
    weights: int
    criterion: str = "fixed"
    tolerance: float = 0.

    def __post_init__(self):
        if self.weights < 1 or self.steps < self.weights or self.steps % self.weights:
            raise ValueError("Activity budget must be a positive multiple of the weight budget")
        if self.criterion not in {"fixed","energy","activity"} or self.tolerance < 0:
            raise ValueError("Invalid stopping criterion")


class CudaTimes:
    def __init__(self):
        self.events = []

    @contextmanager
    def section(self, name):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.events.append((name,start,end))

    def totals(self):
        from collections import Counter
        torch.cuda.synchronize()
        result = Counter()
        for k, start, end in self.events:
            result[k] += start.elapsed_time(end)
        return dict(result)


def target_alignment(before, after, target):
    """Return defined per-example free-output cosines and their validity mask."""
    residual, change = target-before, after-before
    denominator = residual.norm(dim=1)*change.norm(dim=1)
    valid = denominator > 0
    return (residual*change).sum(dim=1)[valid]/denominator[valid], valid


def batch(model, opt, x, labels, rule, schedule, timer=None, inspect=False):
    """Relax activities within each window, then take one parameter step.

    Adaptive checks start at the second activity evaluation of a window.
    Return the last energy, executed gradient evaluations and optional norms.
    """
    from contextlib import nullcontext
    section = timer.section if timer else lambda _: nullcontext()
    target = one_hot(labels,10).to(x.dtype)
    states, previous, eta = [], None, .5
    grad_norms = []
    steps = 0
    for _ in range(schedule.weights):
        window_previous = None
        for i in range(schedule.steps // schedule.weights):
            with section("forward_energy"):
                opt.zero_grad(set_to_none=True)
                for state in states:
                    state.grad = None
                loss = (model.energy(x,target,states) if rule=="pc" else
                        (model(x)-target).square().sum()/2)
            with section("differentiate"):
                loss.backward()
            stop = False
            if rule=="pc":
                with section("activity_update"):
                    with torch.no_grad():
                        if schedule.criterion=="activity" and i:
                            # Relative size of this SGD move, before applying it.
                            num = sum(s.grad.square().sum() for s in states).sqrt()*eta
                            den = sum(s.square().sum() for s in states).sqrt().clamp_min(1e-12)
                            stop = bool(num/den <= schedule.tolerance)
                        for s in states:
                            s.add_(s.grad,alpha=-eta)
                    current = loss.detach()
                    if schedule.criterion=="energy" and i:
                        stop = bool((current-window_previous).abs() <= schedule.tolerance*window_previous.abs().clamp_min(1e-12))
                    if previous is not None and current >= previous:
                        eta *= .5
                    previous = window_previous = current
            steps += 1
            if stop:
                break
        if inspect:
            grad_norms.append([float(p.grad.norm()) for p in
                               (model.blocks[0].weight,model.blocks[1].weight,model.blocks[2][1].weight,model.head.weight)])
        with section("weight_update"):
            opt.step()
    return loss.detach(),steps,grad_norms
