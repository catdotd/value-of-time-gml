"""GraphMixer (Cong et al., 2023), built from PyTorch Geometric's modules, with the time conditions.

GraphMixer represents a node with two parts, joined end to end, as in the
paper (Sec. 3.1):

- The link encoder reads the node's K most recent events (K is 10 by default,
  as for every model). Each event becomes one row of numbers: an encoding of
  how long before the moment of the representation the event happened, joined
  to the event's features. A 1-layer MLP-mixer combines the rows, first across
  events and then across the numbers within each row, and summarizes them in
  one vector. This is PyTorch Geometric's `LinkEncoder`, which follows the
  paper's 1-layer mixer.
- The node encoder adds the node's own features to the mean features of the
  nodes it met before that moment, over its whole history (PyTorch
  Geometric's `NodeEncoder`).

The time conditions change only the gaps the link encoder encodes; which
events are read stays the same. Each node's events come from the same
neighbor sampler TGAT uses, so GraphMixer reads exactly the events TGAT reads,
all strictly before the moment of the representation. PyTorch Geometric's
encoders on their own would also accept an event at that very moment.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch_geometric.nn.models.graph_mixer import LinkEncoder, NodeEncoder
from torch_geometric.utils import to_dense_batch

from .dyglib.sampler import NeighborSampler
from .pipeline import MODEL_SIZE, GraphData
from .tgat import build_sampler
from .time_conditions import CONDITIONS, gap_to_cutoff_by_node

NUM_NEIGHBORS = 10
DROPOUT = 0.1


class TimedLinkEncoder(LinkEncoder):
    """PyG's LinkEncoder, with the gaps passed through the shared time condition before they are encoded."""

    def __init__(self, *args, time_condition: str = "full", **kwargs):
        super().__init__(*args, **kwargs)
        if time_condition not in CONDITIONS:
            raise ValueError(f"unknown time condition {time_condition!r}")
        self.time_condition = time_condition
        self.gap_log = None

    def forward(self, edge_index, edge_attr, edge_time, seed_time, e_id):
        # PyG's forward, with one added step: the gaps pass through the time condition (the line marked below).
        # The events given are already the node's most recent ones strictly before its seed time, most recent first.
        real = seed_time[edge_index[1]] - edge_time
        gaps = gap_to_cutoff_by_node(real, edge_index[1], e_id, self.time_condition)      # the time condition
        if self.gap_log is not None:
            self.gap_log.append((edge_index[1].cpu(), e_id.cpu(), real.detach().cpu(), gaps.detach().cpu()))
        time_enc = self.temporal_encoder(gaps)
        tokens = self.temporal_head(torch.cat([time_enc, edge_attr], dim=-1))
        # One row per node, its tokens from the most recent event on, padded with zeros up to K tokens.
        dense = to_dense_batch(tokens, edge_index[1], max_num_nodes=self.k, batch_size=seed_time.size(0))[0]
        return self.mlp_mixer(dense)


class GraphMixer(torch.nn.Module):
    """The GraphMixer model, with a link encoder and a node encoder over the shared event stream."""

    def __init__(self, data: GraphData, time_condition: str = "full", sampler: NeighborSampler | None = None,
                 device: torch.device | str = "cpu", num_neighbors: int = NUM_NEIGHBORS):
        super().__init__()
        self.device_ = torch.device(device)
        self.sampler = sampler or build_sampler(data)
        self.x = torch.as_tensor(data.node_features, dtype=torch.float32, device=self.device_)
        self.msg = data.events.msg.to(torch.float32).to(self.device_)
        self.time_condition = time_condition
        self.num_neighbors = num_neighbors          # recent events read per node: 10 in the study
        self.link_encoder = TimedLinkEncoder(k=num_neighbors, in_channels=int(self.msg.shape[1]),
                                             hidden_channels=MODEL_SIZE, out_channels=MODEL_SIZE,
                                             time_channels=MODEL_SIZE, is_sorted=True, dropout=DROPOUT,
                                             time_condition=time_condition)
        self.node_encoder = NodeEncoder(time_window=np.inf)     # the whole history
        self.out_channels = MODEL_SIZE + self.x.shape[1]
        self.to(self.device_)

    def _recent_events(self, nodes: np.ndarray, times: np.ndarray, how_many: int):
        # Each node's `how_many` most recent events strictly before its time, from the most recent, as flat lists.
        ids, edges, ev_times = self.sampler.get_historical_neighbors(nodes + 1, times, how_many)
        ids, edges, ev_times = ids[:, ::-1], edges[:, ::-1], ev_times[:, ::-1]      # most recent first
        row, col = np.nonzero(ids != 0)
        return row, ids[row, col] - 1, edges[row, col] - 1, ev_times[row, col]

    def forward(self, nodes: np.ndarray, times: np.ndarray) -> Tensor:
        """Representations of `nodes` at `times`: link encoding and node encoding joined end to end."""
        nodes = np.asarray(nodes, dtype=np.int64)
        times = np.broadcast_to(np.asarray(times, dtype=np.float64), nodes.shape).copy()
        dev = self.device_
        seed_time = torch.as_tensor(times, dtype=torch.float32, device=dev)

        # Link encoder: the K most recent events of every node.
        row, _, e_id, ev_time = self._recent_events(nodes, times, self.num_neighbors)
        e_id_t = torch.as_tensor(e_id, dtype=torch.long, device=dev)
        edge_index = torch.stack([e_id_t, torch.as_tensor(row, dtype=torch.long, device=dev)])
        link = self.link_encoder(
            edge_index, self.msg[e_id_t], torch.as_tensor(ev_time, dtype=torch.float32, device=dev), seed_time, e_id_t
        )

        # Node encoder: own features plus the mean features of every earlier contact.
        counts = [len(self.sampler.find_neighbors_before(int(n) + 1, float(t))[0]) for n, t in zip(nodes, times)]
        row, contact, _, _ = self._recent_events(nodes, times, max(1, max(counts, default=1)))
        x_local = torch.cat([self.x[torch.as_tensor(nodes, device=dev)], self.x[torch.as_tensor(contact, device=dev)]])
        contact_local = torch.arange(len(nodes), len(nodes) + len(contact), device=dev)
        edge_index = torch.stack([contact_local, torch.as_tensor(row, dtype=torch.long, device=dev)])

        # The contacts are already limited to events strictly before each node's time, so the node encoder's own
        # time filter must keep all of them: every contact gets time 0 and every node time 1, inside the window.
        node = self.node_encoder(x_local, edge_index, torch.zeros(len(contact), device=dev),
                                 torch.ones(len(x_local), device=dev))[:len(nodes)]
        return torch.cat([link, node], dim=-1)


def make_graphmixer(data: GraphData, time_condition: str = "full", sampler: NeighborSampler | None = None,
                    device: torch.device | str = "cpu", num_neighbors: int = NUM_NEIGHBORS) -> GraphMixer:
    return GraphMixer(data, time_condition=time_condition, sampler=sampler, device=device, num_neighbors=num_neighbors)


def embed_targets(model: GraphMixer, data: GraphData, targets: np.ndarray, batch_size: int = 200) -> Tensor:
    """Representations of the given targets at the query time."""
    nodes = data.target_node[np.asarray(targets)]
    parts = [model(nodes[i:i + batch_size], data.query_time) for i in range(0, len(nodes), batch_size)]
    return torch.cat(parts) if parts else torch.empty(0, model.out_channels)