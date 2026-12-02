import unittest
import torch
from pcstudy.final_probe import gated,geometry,inspect_batch
from pcstudy.experiments.probes import make
from pcstudy.learning import train_batch


class Probe(unittest.TestCase):
    def test_gate(self):
        z=torch.tensor([[-2.,-1.,3.]],requires_grad=True)
        a=gated(z,torch.tensor([[1.,0.,0.]]),True,True)
        torch.testing.assert_close(a,z.relu())
        a.sum().backward()
        torch.testing.assert_close(z.grad,torch.tensor([[1.,0.,1.]]))

    def test_geometry(self):
        a=torch.zeros(2,2)
        g=geometry(a,torch.tensor([[1.,0.],[0.,0.]]),torch.eye(2))
        self.assertEqual((g["defined"],g["near_zero"],g["cos"]),(1,1,1.))

    def test_instrumented_matches_original(self):
        torch.set_num_threads(1)
        x,y=torch.randn(3,3,32,32),torch.arange(3)
        for rule in ("pc","bp"):
            for relu in (True,False):
                args=91,relu,dict(lr=.0001,decay=.01),"cpu"
                m,opt=make(*args)
                n,ref=make(*args)
                inspect_batch(m,opt,x,y,rule,4)
                train_batch(n,ref,x,y,rule,4)
                for a,b in zip(m.parameters(),n.parameters()):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
