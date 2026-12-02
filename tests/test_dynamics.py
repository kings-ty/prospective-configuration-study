import torch
import unittest
from pcstudy.experiments.head_dynamics import replay
from pcstudy.learning import ConvNet,train_batch
from pcstudy.experiments.run import cases,shuffled,evaluate
from pcstudy.data import balanced,pixels


class Diagnostics(unittest.TestCase):
    def test_observations_leave_epoch_endpoint_unchanged(self):
        torch.set_num_threads(1)
        d=torch.randint(256,(30,3,32,32),dtype=torch.uint8),torch.arange(10).repeat(3)
        c=dict(cases("head_swap")[1],per_class=3,test_per_class=3,steps=2,batch=10)
        out=replay(c,d,d,torch.device("cpu"))
        torch.manual_seed(c["seed"])
        model=ConvNet(True);opt=torch.optim.Adam(model.parameters(),lr=c["lr"],weight_decay=c["decay"])
        idx=balanced(d[1],3,c["seed"])
        for b in shuffled(idx,c["seed"]+100,10,True):
            train_batch(model,opt,pixels(d[0][b]),d[1][b],"pc",2)
        test=shuffled(balanced(d[1],3,c["seed"]+1),c["seed"]+20000,10,True)
        self.assertEqual(out["accuracy"],evaluate(model,d,test,"cpu",0))
        self.assertEqual(len(out["probes"]),3)
