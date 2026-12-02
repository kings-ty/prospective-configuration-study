import torch
from torch import nn
from torch.nn.functional import one_hot


class ConvNet(nn.Module):
    """Figure 4i CNN with three ReLU hidden stages and a selectable output head."""
    def __init__(self, output_relu=False):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Conv2d(3, 64, 3, 2, 1, bias=False),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.Sequential(nn.Flatten(), nn.Linear(8192, 512)),
        ])
        self.head = nn.Linear(512, 10)
        self.output_relu = output_relu

    def forward(self, x):
        for block in self.blocks:
            x = block(x).relu()
        scores = self.head(x)
        return scores.relu() if self.output_relu else scores

    def energy(self, x, target, states):
        """Sum half squared hidden prediction errors and one-hot output error.

        Each state is a minibatch of hidden preactivations. On the first call,
        initialize states to detached feedforward predictions. On later calls,
        reuse those independent gradient leaves at their current activity values.
        No averaging over examples, spatial positions or channels is applied.
        """
        penalty = x.new_zeros(())
        init = not states
        for i, block in enumerate(self.blocks):
            prediction = block(x)
            if init:
                states.append(prediction.detach().clone().requires_grad_())
            penalty = penalty + (states[i] - prediction).square().sum()
            x = states[i].relu()
        scores = self.head(x)
        if self.output_relu:
            scores = scores.relu()
        return (penalty + (scores - target).square().sum()) / 2


def train_batch(model, optimizer, images, labels, rule, steps):
    """Apply the published repeated-minibatch update and return its last loss.

    BP differentiates the free prediction loss end to end. PC differentiates
    joint energy at the current states and weights. Both the activity move and
    the optimizer step use derivatives from that same evaluation. A failure
    to decrease energy halves the rate for the next activity move. Every
    iteration performs one weight update, including the first.
    """
    states = []
    target = one_hot(labels, 10).to(images.dtype)
    eta, previous = .5, None
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for state in states:
            state.grad = None
        if rule == "pc":
            loss = model.energy(images, target, states)
        else:
            loss = (model(images) - target).square().sum() / 2
        loss.backward()
        if states:
            with torch.no_grad():
                for state in states:
                    state.add_(state.grad, alpha=-eta)
            current = loss.detach()
            if previous is not None and current >= previous:
                eta *= .5
            previous = current
        optimizer.step()
    return loss.detach()
