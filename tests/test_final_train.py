import json
from pathlib import Path
import tempfile
import unittest
import torch
from pcstudy.experiments.final_train import full_run
from pcstudy.experiments.run import cases
from pcstudy.schedules import Schedule


class FinalTraining(unittest.TestCase):
    def test_resume_and_counts(self):
        torch.set_num_threads(1)
        c=dict(cases("published_horizon")[1],per_class=1,test_per_class=1,epochs=2,batch=10)
        d=torch.randint(256,(10,3,32,32),dtype=torch.uint8),torch.arange(10)
        with tempfile.TemporaryDirectory() as temp:
            for name,s in [("fixed4",Schedule(4,4)),("energy4",Schedule(16,4,"energy",.01))]:
                p=Path(temp)/name
                for mode in ["direct","resume"]:
                    args=c,name,s,(d,d),p/mode,p/(mode+"ckpt"),torch.device("cpu")
                    if mode=="resume":
                        with self.assertRaises(SystemExit):
                            full_run(*args,stop=1)
                    full_run(*args)
                states=[torch.load(p/(m+"ckpt")/"resume.pt",weights_only=True)["model"] for m in ("direct","resume")]
                for k in states[0]:
                    torch.testing.assert_close(states[0][k],states[1][k],atol=0,rtol=0)
                for r in json.loads((p/"resume"/"result.json").read_text())["history"]:
                    self.assertEqual(r["updates"],4)
                    self.assertLessEqual(r["gradient_evaluations"],s.steps)
