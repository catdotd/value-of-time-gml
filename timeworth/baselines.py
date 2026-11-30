"""Three baselines:
- The GRU reads the target's own events one at a time, in time order. It works
  like TGN's memory restricted to the target: it does not read the other node
  of each event. At each step it reads the event's features and the time since
  the target's previous event, encoded the same way as in TGN's memory. The
  first event's gap counts from time 0, as in TGN's memory for a node that has
  not been updated before. The time conditions change only this gap, so the
  GRU can run under all three.
- The features-only MLP reads one row of numbers per node, and no events.
- GraphSAGE reads the same rows on the graph with every timestamp removed:
  each pair of nodes that ever met is joined by one edge, in both directions.

The rows of numbers depend on the dataset:

- Synthetic graphs: structural counts per node. These are the number of
  distinct neighbors (once as degree and once as distinct neighbors, the same
  count), the number of events and the neighbors' mean degree, and the same
  four counts two steps out.
- MOOC: each node's average event features and number of events before the
  cutoff.
- DGraphFin: the 17 node features of the dataset.

Every column is standardized over all nodes (mean 0, standard deviation 1),
so no column dominates only because its values are large. This uses no
label. Every baseline returns a representation of 100 numbers, which the same
classifier as for the temporal models turns into a score.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence
from torch_geometric.nn import GraphSAGE
from torch_geometric.nn.models.tgn import TimeEncoder

from .pipeline import MODEL_SIZE, GraphData
from .realdata import standardize_features
from .time_conditions import CONDITIONS, gap_since_previous

DROPOUT = 0.1


# Inputs
def static_edge_index(data: GraphData) -> Tensor:
    """The graph with every timestamp removed: one edge, in each direction,
    for every pair of nodes that met."""
    src, dst = data.events.src.numpy(), data.events.dst.numpy()
    pairs = np.unique(np.stack([np.minimum(src, dst), np.maximum(src, dst)], axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    both = np.concatenate([pairs, pairs[:, ::-1]], axis=0).T
    return torch.as_tensor(np.ascontiguousarray(both), dtype=torch.long)


def structural_inputs(data: GraphData) -> np.ndarray:
    """Structural counts of every node, with timestamps ignored, in the columns
    of synthetic.structural_counts.
    Columns: degree, number of events, number of distinct neighbors and the
    neighbors' mean degree, then the same four counts two steps out. Degree
    counts distinct neighbors, so the first and third columns are equal.
    """
    n = data.num_nodes
    src, dst = data.events.src.numpy(), data.events.dst.numpy()
    neighbors = [[] for _ in range(n)]
    for a, b in zip(src.tolist(), dst.tolist()):
        neighbors[a].append(b)
        neighbors[b].append(a)
    degree = np.array([len(set(v)) for v in neighbors], dtype=float)
    rows = np.zeros((n, 8))
    for u in range(n):
        one = neighbors[u]
        two = [y for x in one for y in neighbors[x] if y != u]
        for k, hop in enumerate((one, two)):
            distinct = set(hop)
            rows[u, 4 * k:4 * k + 4] = [len(distinct), len(hop), len(distinct),
                                        degree[list(distinct)].mean() if distinct else 0.0]
    return rows


def event_feature_inputs(data: GraphData) -> np.ndarray:
    """Each node's average event features and its number of events (MOOC's features-only input)."""
    n, msg = data.num_nodes, data.events.msg.numpy().astype(float)
    total, count = np.zeros((n, msg.shape[1])), np.zeros(n)
    for side in (data.events.src.numpy(), data.events.dst.numpy()):
        np.add.at(total, side, msg)
        np.add.at(count, side, 1)
    average = np.divide(total, count[:, None], out=np.zeros_like(total), where=count[:, None] > 0)
    return np.hstack([average, count[:, None]])


def baseline_inputs(data: GraphData) -> np.ndarray:
    """The inputs of the features-only MLP and GraphSAGE, one standardized row per node."""
    if data.name == "synthetic":
        return standardize_features(structural_inputs(data))[0]
    if data.name == "mooc":
        return standardize_features(event_feature_inputs(data))[0]
    if data.name == "dgraphfin":
        return np.asarray(data.node_features, dtype=np.float32)       # already standardized
    raise ValueError(f"no baseline inputs defined for {data.name!r}")


# Features-only MLP and GraphSAGE
class FeatureMLP(torch.nn.Module):
    """Two layers of 100 units on each node's inputs."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(in_channels, MODEL_SIZE), torch.nn.ReLU(), torch.nn.Dropout(DROPOUT),
                                       torch.nn.Linear(MODEL_SIZE, MODEL_SIZE), torch.nn.ReLU(), torch.nn.Dropout(DROPOUT))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class StaticGraphSAGE(torch.nn.Module):
    """PyG's GraphSAGE, two layers of 100 units, on the graph with timestamps removed."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.sage = GraphSAGE(in_channels, hidden_channels=MODEL_SIZE, num_layers=2, out_channels=MODEL_SIZE,
                              dropout=DROPOUT)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        return self.sage(x, edge_index)


# GRU over the target's own events
def own_event_sequences(data: GraphData, nodes: np.ndarray) -> list[np.ndarray]:
    """For each node, the positions in the event stream of its own events before the query time, in order."""
    src, dst, t = data.events.src.numpy(), data.events.dst.numpy(), data.events.t.numpy()
    by_node: dict[int, list[int]] = {}
    for k, (a, b) in enumerate(zip(src.tolist(), dst.tolist())):
        if t[k] < data.query_time:
            by_node.setdefault(a, []).append(k)
            if b != a:
                by_node.setdefault(b, []).append(k)
    return [np.array(by_node.get(int(u), []), dtype=np.int64) for u in nodes]


class GRUBaseline(torch.nn.Module):
    """A GRU over the target's own events. At each step it reads the encoded time
    since the target's previous event and the event's features.
    """

    def __init__(self, data: GraphData, time_condition: str = "full", device: torch.device | str = "cpu"):
        super().__init__()
        if time_condition not in CONDITIONS:
            raise ValueError(f"unknown time condition {time_condition!r}")
        self.device_ = torch.device(device)
        self.time_condition = time_condition
        self.t = data.events.t.to(torch.float32).to(self.device_)
        self.msg = data.events.msg.to(torch.float32).to(self.device_)
        self.time_enc = TimeEncoder(MODEL_SIZE)     # the kind of time encoding TGN's memory uses
        self.gru = torch.nn.GRU(MODEL_SIZE + int(self.msg.shape[1]), MODEL_SIZE, batch_first=True)

        # PyTorch applies a GRU's own dropout argument only between stacked layers, so with one layer
        # the dropout is applied to the GRU's output.
        self.dropout = torch.nn.Dropout(DROPOUT)
        self.gap_log = None
        self.to(self.device_)

    def forward(self, sequences: list[np.ndarray]) -> Tensor:
        lengths = [len(s) for s in sequences]
        out = torch.zeros(len(sequences), MODEL_SIZE, device=self.device_)
        keep = [i for i, n in enumerate(lengths) if n > 0]          # a node with no events keeps a zero representation
        if not keep:
            return out
        longest = max(lengths[i] for i in keep)
        steps = torch.zeros(len(keep), longest, dtype=torch.long, device=self.device_)
        for row, i in enumerate(keep):
            steps[row, :lengths[i]] = torch.as_tensor(sequences[i], device=self.device_)
        times = self.t[steps]

        # The time since the previous event; the first event counts from time 0. Places after the end of a
        # shorter sequence are padding, which the GRU never reads, so their gaps are set to 0.
        real_gaps = times - torch.cat([torch.zeros(len(keep), 1, device=self.device_), times[:, :-1]], dim=1)
        real_place = torch.arange(longest, device=self.device_)[None, :] < torch.as_tensor(
            [lengths[i] for i in keep], device=self.device_)[:, None]
        real_gaps = torch.where(real_place, real_gaps, torch.zeros_like(real_gaps))
        gaps = gap_since_previous(real_gaps, self.time_condition)
        if self.gap_log is not None:
            self.gap_log.append((real_gaps[real_place].cpu(), gaps[real_place].cpu()))
        inputs = torch.cat([self.time_enc(gaps.reshape(-1)).reshape(len(keep), longest, -1), self.msg[steps]], dim=-1)
        packed = pack_padded_sequence(inputs, [lengths[i] for i in keep], batch_first=True, enforce_sorted=False)
        _, last = self.gru(packed)
        out[keep] = self.dropout(last[0])
        return out