import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from pcstudy.experiments.run import run,cases
from pcstudy.experiments.probes import experiment
from pcstudy.schedules import Schedule


class MechanismResume(unittest.TestCase):
    def test_swap_cross_allocation(self):
        torch.set_num_threads(1)
        x = torch.rand(10,3,32,32).mul(255).byte()
        d = x,torch.arange(10)
        c = dict(cases("head_swap")[1],per_class=1,test_per_class=1,epochs=2,batch=10,steps=2)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            a,b=Path(temp)/"one",Path(temp)/"two"
            run(c,(d,d),"cpu",a)
            with patch.dict("os.environ",{"PC_SAVE_DEADLINE":"0"}), self.assertRaises(SystemExit):
                run(c,(d,d),"cpu",b)
            self.assertTrue((b/"checkpoint.pt").exists())
            run(c,(d,d),"cpu",b)
            left,right=[torch.load(p/"weights.pt",weights_only=True) for p in (a,b)]
            for name in left:
                torch.testing.assert_close(left[name],right[name],rtol=0,atol=0)

    def test_validation_experiment(self):
        torch.set_num_threads(1)
        d = torch.randint(256,(30,3,32,32),dtype=torch.uint8),torch.arange(10).repeat(3)
        cfg=dict(train_per_class=1,validation_per_class=1,test_per_class=1,epochs=1,
                 batch=10,lr=.0001,decay=.01)
        result=experiment(7,"pc",Schedule(4,1,"activity",.01),cfg,d,None,torch.device("cpu"),False)
        self.assertEqual(result["history"][0]["weight_updates"],1)
        self.assertNotIn("test",result)
