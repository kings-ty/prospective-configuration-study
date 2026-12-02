"""Load CIFAR-10 only from the verified Toronto archive."""
import hashlib
import os
from tempfile import NamedTemporaryFile
import pickle
import tarfile
import sys
from pathlib import Path

import numpy as np
import torch


def prepare(path, dest):
    with open(path, "rb") as file:
        if hashlib.file_digest(file, "md5").hexdigest() != "c58f30108f718f92721af3b95e74349a":
            raise ValueError("CIFAR-10 archive checksum mismatch")
    dest.mkdir(exist_ok=True, parents=True)
    with tarfile.open(path) as archive:
        for split, files in [("train", [f"data_batch_{i}" for i in range(1, 6)]),
                             ("test", ["test_batch"])]:
            batches = [pickle.load(archive.extractfile("cifar-10-batches-py/" + name),
                                   encoding="bytes") for name in files]
            images = np.concatenate([b[b"data"] for b in batches]).reshape(-1, 3, 32, 32)
            labels = np.concatenate([b[b"labels"] for b in batches])
            for name, array in [("images", images), ("labels", labels)]:
                with NamedTemporaryFile(dir=dest, suffix=".npy", delete=False) as tmp:
                    np.save(tmp, array)
                os.replace(tmp.name, dest / f"{split}_{name}.npy")


def load(split, root="data"):
    return tuple(torch.from_numpy(np.load(Path(root) / f"{split}_{name}.npy", mmap_mode="c"))
                 for name in ("images", "labels"))


def generator(seed):
    return torch.Generator().manual_seed(seed)


def balanced(labels, count, seed):
    rng = generator(seed)
    groups = []
    for c in range(10):
        idx = torch.where(labels == c)[0]
        if count > len(idx):
            raise ValueError("Requested more samples than available")
        groups.append(idx[torch.randperm(len(idx), generator=rng)[:count]])
    return torch.cat(groups)


def pixels(images, noise=0., shift=False, rng=None):
    x = images.float() / 255
    if shift:
        x = x[:, [2, 1, 0]]
    if noise:
        x = (x + noise * torch.randn(x.shape, generator=rng)).clamp(0, 1)
    return x


if __name__ == "__main__":
    prepare(sys.argv[1], Path("data"))
