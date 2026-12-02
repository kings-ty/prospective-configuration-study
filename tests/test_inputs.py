import pathlib
import tempfile
import unittest

import torch

from pcstudy.data import prepare
from pcstudy.experiments.run import cases, shuffled


class InputsTest(unittest.TestCase):
    def test_rejects_incomplete_download(self):
        with tempfile.TemporaryDirectory() as root:
            p = pathlib.Path(root) / "sample.tar.gz"
            p.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(p, pathlib.Path(root) / "data")

    def test_paper_counts_and_fraction_grid(self):
        c = cases("baseline")[0]
        for count, expected in [(c["per_class"],49800), (c["test_per_class"],9800)]:
            order = shuffled(torch.arange(count * 10), 17, c["batch"], True)
            self.assertEqual(sum(map(len,order)),expected)
        configs = cases("fraction")
        self.assertEqual({c["per_class"]*10 for c in configs},{5000,25000,50000})
        self.assertEqual(len(configs),18)
