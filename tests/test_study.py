import csv
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import torch

from pcstudy.data import balanced, pixels
from pcstudy.learning import ConvNet, train_batch
from pcstudy.experiments.run import cases, run
from pcstudy.experiments.toy import trajectory


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_first_toy_update(self):
        bp = list(trajectory("bp"))
        pc = list(trajectory("pc"))
        self.assertAlmostEqual(bp[1][2], .8, places=6)
        # Stationary activity for each independent channel is g/(1+g^2).
        for i, gain in enumerate([1., 2.]):
            self.assertAlmostEqual(pc[1][1+i], 1.3969543147208123*gain/(1+gain**2), delta=.0001)

    def test_stored_trajectories(self):
        with open("reference/trajectory.csv") as source:
            ref = {(r["rule"],int(r["updates"])):r for r in csv.DictReader(source)}
        for rule in ("bp","pc"):
            for step, w1, w2, _ in trajectory(rule):
                for value, name in [(w1,"w1"), (w2,"w2")]:
                    self.assertAlmostEqual(value, float(ref[rule,step][name]), delta=1e-6)

    def test_local_gradients(self):
        model = ConvNet()
        states = []
        x = torch.rand(2, 3, 32, 32)
        target = torch.rand(2, 10)
        energy = model.energy(x, target, states)
        torch.testing.assert_close(energy, (model(x)-target).square().sum()/2)
        energy.backward()
        for block in model.blocks:
            self.assertTrue(all(torch.count_nonzero(p.grad) == 0 for p in block.parameters()))
        self.assertGreater(states[-1].grad.norm(), 0)
        self.assertEqual(states[0].grad.norm(), 0)
        initial = model.blocks[0].weight.detach().clone()
        train_batch(model, torch.optim.SGD(model.parameters(), lr=.0001), x,
                    torch.tensor([0, 1]), "pc", 4)
        self.assertFalse(torch.equal(model.blocks[0].weight, initial))

    def test_paired_data(self):
        labels = torch.arange(10).repeat(10)
        self.assertTrue(set(balanced(labels, 2, 9).tolist()) <= set(balanced(labels, 5, 9).tolist()))
        images = torch.randint(256, (3,3,32,32), dtype=torch.uint8)
        torch.testing.assert_close(pixels(images, shift=True)[:,[2,1,0]], pixels(images))
        noise = pixels(images, noise=.3, rng=torch.Generator().manual_seed(4))
        self.assertGreaterEqual(noise.min(), 0)
        self.assertLessEqual(noise.max(), 1)

    def test_checkpoint_resume_both_rules(self):
        labels = torch.arange(10)
        data = torch.randint(256, (10,3,32,32), dtype=torch.uint8), labels
        for rule in ("bp", "pc"):
            c = dict(cases("adaptation")[0], rule=rule, steps=2, per_class=1,
                     test_per_class=1, batch=10, epochs=2, shift_after=1)
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                a, b = Path(tmp)/"a", Path(tmp)/"b"
                direct = run(c, (data,data), "cpu", a)
                run(c, (data,data), "cpu", b, stop_after=1)
                resumed = run(c, (data,data), "cpu", b)
                for x, y in zip(direct["history"], resumed["history"]):
                    self.assertEqual(x["clean"], y["clean"])
                    self.assertEqual(x["shifted"], y["shifted"])
                self.assertEqual(run(c, (data,data), "cpu", b), resumed)
