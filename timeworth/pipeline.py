"""One PyTorch Geometric data pipeline for the three datasets.

Every model reads a dataset in the same form, a `GraphData` object:

- `events`: PyTorch Geometric's `TemporalData`, with the events in the order
  the models process them. Events are sorted by time, and events with equal
  times keep the order of the source file, or of the generator on the
  synthetic graphs.
- `node_features`: one row of features per node, at the dataset's own width.
- The targets, their labels and their split into test set and training pool.
- `query_time`: the one time at which every label is read.

The synthetic graphs come from the generator, MOOC from PyTorch Geometric's
`JODIEDataset`, read at the cutoff three quarters of the way through the
course, and DGraphFin from the breadth-first subsample. The time conditions
are not applied here: each model applies them to the time gaps it reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch_geometric.data import TemporalData

from .realdata import (MOOC_TEST_SIZE, DGraphFinSubsample, Mooc, MoocTargets, mooc_events_before_cutoff,
                       mooc_split, mooc_targets)
from .reproducibility import random_stream
from .splits import LabelSplit, synthetic_split
from .synthetic import SyntheticGraph

MODEL_SIZE = 100          # hidden and memory size of every model


@dataclass
class GraphData:
    """A dataset as every model reads it."""

    name: str                          # "synthetic", "mooc" or "dgraphfin"
    events: TemporalData               # src, dst, t (float) and msg (event features), in processing order
    node_features: np.ndarray          # one row per node
    target_node: np.ndarray            # target_node[i] = node id of target i
    split: LabelSplit                  # test set and training pool, as target numbers
    query_time: float                  # every label is read at this time, after every event the models read
    padding: np.ndarray                # True for synthetic padding events (never warm-up examples); else all False
    info: dict = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return self.node_features.shape[0]

    @property
    def num_events(self) -> int:
        return int(self.events.num_events)

    def labels_of(self, targets: np.ndarray) -> np.ndarray:
        return self.split.labels[targets]


def _temporal_data(src, dst, t, msg) -> TemporalData:
    return TemporalData(src=torch.as_tensor(np.asarray(src), dtype=torch.long),
                        dst=torch.as_tensor(np.asarray(dst), dtype=torch.long),
                        t=torch.as_tensor(np.asarray(t), dtype=torch.float64),
                        msg=torch.as_tensor(np.asarray(msg), dtype=torch.float32))


def synthetic_graph_data(g: SyntheticGraph, node_features: str = "zeros") -> GraphData:
    """A synthetic graph, in the form every model can read.
    The events have no features, so each event gets a single feature equal to
    0, because the models expect a feature vector. With node_features="zeros",
    the design used in every main run, each node also gets a single 0. With
    "random", for the random-feature rerun, each node gets MODEL_SIZE values
    drawn from a standard normal distribution, from a random stream of its
    own for this seed and distance.
    """
    n = g.num_nodes
    if node_features == "zeros":
        x = np.zeros((n, 1), dtype=np.float32)
    elif node_features == "random":
        x = random_stream("random features", "synthetic", g.seed, g.distance).standard_normal((n, MODEL_SIZE))
        x = x.astype(np.float32)
    else:
        raise ValueError("node_features must be 'zeros' or 'random'")
    return GraphData(name="synthetic", events=_temporal_data(g.src, g.dst, g.t, np.zeros((g.num_events, 1))),
                     node_features=x, target_node=g.target_node, split=synthetic_split(g),
                     query_time=float(g.settings.query_time), padding=g.spine_of < 0,
                     info={"distance": g.distance, "seed": g.seed, "node features": node_features})


def mooc_from_pyg(data: TemporalData) -> Mooc:
    """MOOC as PyTorch Geometric's JODIEDataset loads it, in the form the real-data module uses."""
    users = data.src.numpy()
    num_users = int(users.max()) + 1
    items = data.dst.numpy() - num_users      # JODIEDataset numbers items after the students
    return Mooc(users=users, items=items, t=data.t.numpy().astype(float), state=data.y.numpy(),
                features=data.msg.numpy().astype(float), num_users=num_users, num_items=int(items.max()) + 1)


def load_mooc_pyg(jodie_root) -> Mooc:
    """Load MOOC through JODIEDataset from `jodie_root` (the folder that holds mooc/raw/mooc.csv)."""
    from torch_geometric.datasets import JODIEDataset
    return mooc_from_pyg(JODIEDataset(str(jodie_root), name="mooc")[0])


def mooc_graph_data(mooc: Mooc, targets: MoocTargets | None = None, test_size: int = MOOC_TEST_SIZE) -> GraphData:
    """MOOC read at the chosen cutoff: the events strictly before it, and one label per target student.
    Students and items have no node features, so every node gets a single
    zero. The 4 event features are kept. The labels are read at the cutoff.
    """
    targets = targets or mooc_targets(mooc)
    events = mooc_events_before_cutoff(mooc, targets.cutoff)
    n = events.num_nodes
    return GraphData(name="mooc", events=_temporal_data(events.src, events.dst, events.t, events.features),
                     node_features=np.zeros((n, 1), dtype=np.float32), target_node=np.arange(mooc.num_users),
                     split=mooc_split(targets, test_size), query_time=float(targets.cutoff),
                     padding=np.zeros(events.num_events, dtype=bool),
                     info={"cutoff": float(targets.cutoff)})


def dgraphfin_graph_data(sub: DGraphFinSubsample) -> GraphData:
    """A DGraphFin subsample, with standardized node features and each contact type as one of 11 categories.
    Each label is a user's final status, read once after the last event of
    the subsample, as on the synthetic graphs. DGraphFin's times are whole
    days, so the query time is one day after the last event.
    """
    e = sub.events
    return GraphData(name="dgraphfin", events=_temporal_data(e.src, e.dst, e.t, e.features),
                     node_features=sub.x, target_node=np.arange(len(sub.y)), split=sub.split,
                     query_time=float(e.t.max()) + 1.0, padding=np.zeros(e.num_events, dtype=bool),
                     info={"users": len(sub.y)})


def pick_device(preferred: str | None = None) -> torch.device:
    """The device to run on: an NVIDIA GPU if there is one, else the Apple GPU, else the CPU."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def summary(data: GraphData) -> dict:
    """The numbers that describe a dataset as the models read it."""
    test_counts = data.split.class_counts(data.split.test)
    pool_counts = data.split.class_counts(data.split.pool)
    return {"dataset": data.name, "nodes": data.num_nodes, "events": data.num_events,
            "node feature width": data.node_features.shape[1], "event feature width": int(data.events.msg.shape[1]),
            "first event time": float(data.events.t.min()), "last event time": float(data.events.t.max()),
            "query time": data.query_time,
            "test set (class 0 / 1)": f"{test_counts[0]:,} / {test_counts[1]:,}",
            "training pool (class 0 / 1)": f"{pool_counts[0]:,} / {pool_counts[1]:,}",
            "padding events": int(data.padding.sum())}