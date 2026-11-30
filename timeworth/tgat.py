"""Connects DyGLib's TGAT to the PyTorch Geometric data that every model reads

DyGLib's TGAT and neighbor sampler (copied in timeworth/dyglib) read their own
data format. This module builds that format from a `GraphData` object, so
every model reads the same PyG `TemporalData`:
- DyGLib numbers nodes from 1 and uses 0 for an empty (padded) place, so PyG
  node i becomes DyGLib node i + 1. Event k of the event stream becomes
  DyGLib edge k + 1, and row 0 of the feature tables is a row of zeros.
- In DyGLib, TGAT's hidden size equals the width of the node features, and
  DyGLib pads node and event features with zeros to a common width (172).
  We pad both to the project's model size of 100 in the same way. Zeros add
  nothing to any sum the model computes, so padding changes no result.
- The sampler takes each node's most recent events strictly before the time
  asked, 10 per layer, the same number every model reads.
"""

from __future__ import annotations

import numpy as np
import torch

from .dyglib.sampler import NeighborSampler
from .dyglib.tgat import TGAT
from .pipeline import MODEL_SIZE, GraphData

NUM_NEIGHBORS = 10    # sampled events per node and layer, for every model
NUM_HEADS = 2         # DyGLib's default
DROPOUT = 0.1         # shared by every trained part


def dyglib_ids(data: GraphData) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Source ids, destination ids, edge ids and times of every event, in DyGLib's numbering"""
    src = data.events.src.numpy() + 1
    dst = data.events.dst.numpy() + 1
    edge = np.arange(1, data.num_events + 1)
    t = data.events.t.numpy().astype(np.float64)
    return src, dst, edge, t


def build_sampler(data: GraphData, strategy: str = "recent") -> NeighborSampler:
    """DyGLib's neighbor sampler for the events of `data`.
    Each event is listed for both of its endpoints, as in DyGLib's
    get_neighbor_sampler. The lists are built in event-stream order, and
    DyGLib sorts each list by time with a stable sort, so events with equal
    times keep the order of the event stream.
    """
    src, dst, edge, t = dyglib_ids(data)
    adj_list = [[] for _ in range(data.num_nodes + 1)]   # place 0 stays empty: it is DyGLib's padding
    for s, d, e, ti in zip(src.tolist(), dst.tolist(), edge.tolist(), t.tolist()):
        adj_list[s].append((d, e, ti))
        adj_list[d].append((s, e, ti))
    return NeighborSampler(adj_list=adj_list, sample_neighbor_strategy=strategy)


def pad_features(x: np.ndarray, width: int = MODEL_SIZE, add_padding_row: bool = True) -> np.ndarray:
    """Pad features with zeros to `width` columns and, for DyGLib, add a row of zeros in front."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape[1] > width:
        raise ValueError(f"{x.shape[1]} features do not fit in a width of {width}")
    out = np.zeros((x.shape[0] + int(add_padding_row), width), dtype=np.float32)
    out[int(add_padding_row):, :x.shape[1]] = x
    return out


def make_tgat(data: GraphData, num_layers: int, time_condition: str = "full", removed_group: str | None = None,
              sampler: NeighborSampler | None = None, device: torch.device | str = "cpu",
              num_neighbors: int = NUM_NEIGHBORS) -> TGAT:
    """DyGLib's TGAT for `data`, with the project's sizes, dropout and time condition.
    `num_neighbors` is how many recent events TGAT reads per node and layer
    (10 by default, as for every model).
    """
    node_features = pad_features(data.node_features)
    edge_features = pad_features(data.events.msg.numpy())
    model = TGAT(node_raw_features=node_features, edge_raw_features=edge_features,
                 neighbor_sampler=sampler or build_sampler(data), time_feat_dim=MODEL_SIZE,
                 num_layers=num_layers, num_heads=NUM_HEADS, dropout=DROPOUT, device=str(device),
                 time_condition=time_condition, removed_group=removed_group)
    model.num_neighbors = num_neighbors
    return model.to(device)


def embed(model: TGAT, nodes: np.ndarray, times: np.ndarray | float) -> torch.Tensor:
    """TGAT's representation of PyG nodes `nodes` at `times`, using events strictly before those times."""
    nodes = np.asarray(nodes, dtype=np.int64)
    times = np.broadcast_to(np.asarray(times, dtype=np.float64), nodes.shape).copy()
    return model.compute_node_temporal_embeddings(node_ids=nodes + 1, node_interact_times=times,
                                                  current_layer_num=model.num_layers,
                                                  num_neighbors=getattr(model, "num_neighbors", NUM_NEIGHBORS))


def embed_targets(model: TGAT, data: GraphData, targets: np.ndarray, batch_size: int = 200) -> torch.Tensor:
    """Representations of the given targets at the query time, computed in batches."""
    nodes = data.target_node[np.asarray(targets)]
    parts = [embed(model, nodes[i:i + batch_size], data.query_time) for i in range(0, len(nodes), batch_size)]
    return torch.cat(parts) if parts else torch.empty(0, MODEL_SIZE)


def sampled_events(sampler: NeighborSampler, node: int, time: float, num_layers: int,
                   num_neighbors: int = NUM_NEIGHBORS) -> set[int]:
    """Every event that TGAT with `num_layers` layers reads for a PyG node, as positions in the event stream.
    Layer 1 samples the node's own events before `time`. Each further layer
    samples, for every event already found, the other node's events before
    that event's time, which is how TGAT reads its neighbors (Xu et al.,
    2020, Sec. 3.4). Positions count from 0.
    """
    ids, times = np.array([node + 1]), np.array([float(time)])
    found: set[int] = set()
    for _ in range(num_layers):
        neighbor_ids, edge_ids, neighbor_times = sampler.get_historical_neighbors(ids, times, num_neighbors)
        real = neighbor_ids != 0
        found.update((edge_ids[real] - 1).tolist())
        ids, times = neighbor_ids[real], neighbor_times[real]
        if len(ids) == 0:
            break
    return found


def check_sampler_reaches_signal(g, data: GraphData, sampler: NeighborSampler | None = None,
                                 num_layers: int | None = None):
    """Check that DyGLib's sampler, run from every target at the query time, finds the class signal.
    The class signal is the four meetings of the class-carrying node: the
    target itself at distance 0, its neighbor at distance 1 and its
    neighbor's neighbor at distance 2. The check uses TGAT's minimum depth,
    d + 1 layers, unless `num_layers` is given.
    """
    from .checks import CheckResult

    sampler = sampler or build_sampler(data)
    num_layers = num_layers or g.distance + 1
    class_node = g.class_node
    signal = [np.flatnonzero((g.src == class_node[i]) & (g.spine_of == i)) for i in range(len(g.labels))]
    missing = 0
    for i, events in enumerate(signal):
        found = sampled_events(sampler, int(g.target_node[i]), data.query_time, num_layers)
        missing += int(not set(events.tolist()) <= found or len(events) != 4)
    return CheckResult(f"DyGLib's sampler with {num_layers} layer(s) finds the class signal of every target",
                       missing == 0, f"targets with a meeting missing: {missing} of {len(signal)}")
