import unittest
import torch
from pcstudy.learning import ConvNet
from pcstudy.experiments.run import cases


class Heads(unittest.TestCase):
    def test_crossed_configs(self):
        for old, new in zip(cases("published_horizon"), cases("head_swap"), strict=True):
            self.assertEqual({k:new[k] for k in old if k!="stage"}, {k:v for k,v in old.items() if k!="stage"})
            self.assertEqual(new["head"], {"bp":"linear","pc":"relu"}[new["rule"]])

    def test_relu_energy_and_gradient_gate(self):
        model = ConvNet(True)
        with torch.no_grad():
            model.head.weight.zero_()
            model.head.bias.fill_(-1)
        images = torch.zeros(2,3,32,32)
        target = torch.ones(2,10)
        states = []
        loss = model.energy(images,target,states)
        torch.testing.assert_close(loss,(model(images)-target).square().sum()/2)
        loss.backward()
        self.assertEqual(float(model.head.bias.grad.norm()),0.)
