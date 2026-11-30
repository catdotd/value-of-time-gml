"""Seeds and environment details shared by every run."""

from __future__ import annotations

import platform
import random

import numpy as np

# Separate blocks of seeds. While the generator was designed, its noise level
# was tuned on graphs with seeds below about 2,300. The main experiments and
# the pilot use blocks far from those, so that neither the tuning nor the pilot
# could shape the reported results, for the same reason a test set is kept apart
# from the data used for tuning. The generator draws a graph's random numbers
# from seed + 1000 * distance, so the main graphs use 10000 to 12004 and the
# pilot graphs 20000 to 22004 (the blocks never overlap at any distance).

MAIN_SEEDS = (10000, 10001, 10002, 10003, 10004)
PILOT_SEEDS = (20000, 20001, 20002, 20003, 20004)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and, when installed, PyTorch on CPU and GPU.
    Identical seeds give closely matching but not always bit-identical
    results across PyTorch versions, platforms, or CPU and GPU, and some GPU
    operations are not deterministic (PyTorch reproducibility notes).
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)   # also seeds every GPU device


def environment() -> dict:
    """Library versions and hardware, recorded with every run."""
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "numpy": np.__version__}
    try:
        import torch
        import torch_geometric
        info.update(torch=torch.__version__, torch_geometric=torch_geometric.__version__,
                    cuda=torch.cuda.is_available(),
                    mps=bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()))
    except ImportError:
        pass
    return info


# Every random choice outside the generator draws from its own stream of
# random numbers, named by a short list of whole numbers: what the numbers
# are for, which dataset, and then the seed and any other index. Two
# different lists give independent streams, so adding a new random choice
# never changes the numbers drawn for an existing one.
PURPOSE = {"test set": 1, "pilot check set": 2, "labeled sets": 3, "subsample": 4, "random features": 5}
DATASET = {"synthetic": 0, "mooc": 1, "dgraphfin": 2}


def random_stream(purpose: str, dataset: str, *indices: int) -> np.random.Generator:
    """A random number generator for one purpose on one dataset.
    Example: random_stream("labeled sets", "mooc", seed, 0, draw) gives the
    numbers for one labeled set of one seed on MOOC.
    """
    return np.random.default_rng([PURPOSE[purpose], DATASET[dataset], *[int(i) for i in indices]])
