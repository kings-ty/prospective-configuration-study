import copy
import unittest
import torch
from pcstudy.learning import ConvNet,train_batch
from pcstudy.schedules import Schedule,batch,target_alignment


class Schedules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fixed_matches_existing_optimizer_and_parameters(self):
        for rule in ["bp","pc"]:
            m=ConvNet(rule=="bp")
            other=copy.deepcopy(m)
            a,b=[torch.optim.Adam(v.parameters(),lr=.0001,weight_decay=.01) for v in (m,other)]
            x,y=torch.rand(2,3,32,32),torch.tensor([2,1])
            for _ in range(2):
                train_batch(m,a,x,y,rule,4)
                batch(other,b,x,y,rule,Schedule(4,4))
            for p,q in zip(m.parameters(),other.parameters(),strict=True):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
                torch.testing.assert_close(a.state[p]["exp_avg"],b.state[q]["exp_avg"],rtol=0,atol=0)

    def test_stopping_preserves_optimizer_budget(self):
        for criterion in ["energy","activity"]:
            m=ConvNet()
            opt=torch.optim.Adam(m.parameters())
            _,n,_=batch(m,opt,torch.rand(2,3,32,32),torch.tensor([1,2]),"pc",Schedule(16,4,criterion,1e6))
            self.assertEqual(n,8)
            self.assertEqual(int(opt.state[m.head.weight]["step"]),4)

    def test_activity_gradient_finite_difference(self):
        torch.manual_seed(17)
        model=ConvNet().double()
        x=torch.rand(1,3,32,32,dtype=torch.double)
        target=torch.eye(10,dtype=torch.double)[:1]
        states=[]
        loss=model.energy(x,target,states)
        grad,=torch.autograd.grad(loss,states[-1])
        index=int(states[-1][0].argmax())
        self.assertGreater(float(states[-1][0,index]),1e-5)
        def shifted(sign):
            copied=[v.detach().clone() for v in states]
            copied[-1][0,index]+=sign*1e-6
            return model.energy(x,target,copied).item()
        diff=(shifted(1)-shifted(-1))/2e-6
        self.assertAlmostEqual(diff,grad[0,index].item(),places=7)

    def test_alignment_geometry(self):
        before=torch.zeros(4,2)
        after=torch.tensor([[2.,0],[0,2],[-1,0],[0,0]])
        target=torch.tensor([[1.,0]]).expand_as(after)
        cos,valid=target_alignment(before,after,target)
        torch.testing.assert_close(cos,torch.tensor([1.,0,-1.]))
        self.assertEqual(valid.tolist(),[True,True,True,False])
