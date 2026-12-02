import unittest
from pcstudy.analysis.reporting import measurements


class PairingTest(unittest.TestCase):
    def test_incomplete_pairs(self):
        common = dict(stage="baseline", per_class=4999, device="CPU", T=16,
                      seconds=1., peak_mib=None)
        trials = [dict(common, rule="bp",seed=4,accuracy=.6),
                  dict(common, rule="bp",seed=5,accuracy=.4),
                  dict(common, rule="pc",seed=5,accuracy=.5)]
        for r in trials:
            r["noise_0.1"] = None
        self.assertIn("| baseline | 4999 | 16 | 16 | 1 | 10.00 |", measurements(trials,{}))
