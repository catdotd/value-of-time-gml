"""TGN (Rossi et al., 2020), built from PyTorch Geometric's modules, with the time conditions.

The model follows PyTorch Geometric's official TGN example (examples/tgn.py).
Each node has a memory of 100 numbers (`TGNMemory`), which a GRU updates from
messages built with `IdentityMessage` and `LastAggregator`.
`LastNeighborLoader` keeps each node's 10 most recent events, and one graph
attention layer (`TransformerConv`, 2 heads) reads a node's memory and its
recent events.

The model changes the example in four ways:
1. Update times are stored as fractions. PyG's `TGNMemory` stores them as
   whole numbers, which would cut the fractional times of the synthetic
   graphs. `TimedTGNMemory` stores them as 32-bit fractions, which keep
   MOOC's whole seconds and DGraphFin's whole days exact and the synthetic
   times to about 6 decimals.
2. The time conditions apply to both time gaps TGN reads: the time since a
   node's previous memory update, and the time from each recent event to the
   moment of the representation. Which events are read, and their order, do
   not change.
3. The attention layer reads the time from each recent event to the moment of
   the representation, as the TGN paper (Sec. 3.1), DyGLib's TGN and TGAT do.
   PyG's example reads the time from the event to the neighbor's last memory
   update.
4. Each message updates the memory once. PyG's memory never clears its stored
   messages, so a node that is the first node of one event and the second
   node of a later one reads its older message again at every later update.
   The TGN authors' code clears a node's messages once they have updated its
   memory (model/tgn.py in github.com/twitter-research/tgn), and
   `TimedTGNMemory` does the same. On MOOC this changes nothing, because
   students and course items always stay on their own side of an event. On
   DGraphFin, a message read again produced a negative time gap.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch_geometric.nn import TransformerConv
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, LastNeighborLoader, TGNMemory

from .pipeline import MODEL_SIZE, GraphData
from .time_conditions import CONDITIONS, gap_since_previous, gap_to_cutoff_by_node

NUM_NEIGHBORS = 10
NUM_HEADS = 2
DROPOUT = 0.1
BATCH_SIZE = 200   # events per batch, as in the TGN paper and PyG's example


class TimedTGNMemory(TGNMemory):
    """PyG's TGN memory, with fractional update times and the time condition on the time since the last update."""
    def __init__(self, *args, time_condition: str = "full", **kwargs):
        if time_condition not in CONDITIONS:
            raise ValueError(f"unknown time condition {time_condition!r}")
        self.time_condition = time_condition
        self.gap_log = None   # set to a list to record (real gaps, gaps read) of every message
        super().__init__(*args, **kwargs)
        # Change 1: last update times as fractions instead of whole numbers. (A "buffer" is a stored table
        # that moves with the model to the GPU but is not learned)
        self.register_buffer("last_update", torch.zeros(self.num_nodes, dtype=torch.float32))

    def _reset_message_store(self):
        # As in PyG, with an empty time tensor of fractions so stored times are never cut to whole numbers
        i = self.memory.new_empty((0,), device=self.device, dtype=torch.long)
        t = self.memory.new_empty((0,), device=self.device, dtype=torch.float32)
        msg = self.memory.new_empty((0, self.raw_msg_dim), device=self.device)
        self.msg_s_store = {j: (i, i, t, msg) for j in range(self.num_nodes)}
        self.msg_d_store = {j: (i, i, t, msg) for j in range(self.num_nodes)}

    def _clear_messages(self, n_id: Tensor):
        # Change 4: messages that have updated a node's memory are removed, so each is used once
        i = self.memory.new_empty((0,), device=self.device, dtype=torch.long)
        t = self.memory.new_empty((0,), device=self.device, dtype=torch.float32)
        msg = self.memory.new_empty((0, self.raw_msg_dim), device=self.device)
        for j in n_id.tolist():
            self.msg_s_store[j] = (i, i, t, msg)
            self.msg_d_store[j] = (i, i, t, msg)

    def update_state(self, src: Tensor, dst: Tensor, t: Tensor, raw_msg: Tensor):
        # PyG's code, with change 4 marked. In training mode, the memory first reads the messages stored
        # from earlier batches and then stores this batch's; in evaluation mode it stores this batch's first
        # and reads them at once. Either way, the messages just read are then cleared
        n_id = torch.cat([src, dst]).unique()
        if self.training:
            self._update_memory(n_id)
            self._clear_messages(n_id)                                       # change 4
            self._update_msg_store(src, dst, t, raw_msg, self.msg_s_store)
            self._update_msg_store(dst, src, t, raw_msg, self.msg_d_store)
        else:
            self._update_msg_store(src, dst, t, raw_msg, self.msg_s_store)
            self._update_msg_store(dst, src, t, raw_msg, self.msg_d_store)
            self._update_memory(n_id)
            self._clear_messages(n_id)                                       # change 4

    def _compute_msg(self, n_id: Tensor, msg_store, msg_module):
        # PyG's code, with change 2 marked: the time since the node's previous update
        # passes the time condition
        data = [msg_store[i] for i in n_id.tolist()]
        src, dst, t, raw_msg = list(zip(*data))
        src = torch.cat(src, dim=0).to(self.device)
        dst = torch.cat(dst, dim=0).to(self.device)
        t = torch.cat(t, dim=0).to(self.device)
        raw_msg = [m for i, m in enumerate(raw_msg) if m.numel() > 0 or i == 0]
        raw_msg = torch.cat(raw_msg, dim=0).to(self.device)
        t_rel_real = t - self.last_update[src]
        t_rel = gap_since_previous(t_rel_real, self.time_condition)          # change 2
        if self.gap_log is not None:
            self.gap_log.append((t_rel_real.detach().cpu(), t_rel.detach().cpu()))
        t_enc = self.time_enc(t_rel.to(raw_msg.dtype))
        msg = msg_module(self.memory[src], self.memory[dst], raw_msg, t_enc)
        return msg, t, src, dst


class TGNEmbedding(torch.nn.Module):
    """PyG's attention layer, reading the time from each recent event to the moment of the representation."""

    def __init__(self, in_channels: int, out_channels: int, msg_dim: int, time_enc, time_condition: str = "full"):
        super().__init__()
        self.time_enc = time_enc
        self.time_condition = time_condition
        self.gap_log = None    # set to a list to record (center nodes, event ids, real gaps, gaps read)
        self.conv = TransformerConv(in_channels, out_channels // NUM_HEADS, heads=NUM_HEADS, dropout=DROPOUT,
                                    edge_dim=msg_dim + time_enc.out_channels)

    def forward(self, x, center_time, edge_index, edge_time, msg, e_id):
        # edge_index[0] is the neighbor and edge_index[1] the node whose representation is computed.
        real = center_time[edge_index[1]] - edge_time  # change 3: the paper's gap
        gaps = gap_to_cutoff_by_node(real, edge_index[1], e_id, self.time_condition)   # change 2
        if self.gap_log is not None:
            self.gap_log.append((edge_index[1].cpu(), e_id.cpu(), real.detach().cpu(), gaps.detach().cpu()))
        edge_attr = torch.cat([self.time_enc(gaps.to(x.dtype)), msg], dim=-1)
        return self.conv(x, edge_index, edge_attr)


class TGN(torch.nn.Module):
    """The TGN model, which combines the memory, the store of recent events and the attention layer."""

    def __init__(self, data: GraphData, time_condition: str = "full", device: torch.device | str = "cpu",
                 num_neighbors: int = NUM_NEIGHBORS):
        super().__init__()
        self.device_ = torch.device(device)
        # A copy of the event stream on the model's device, with times as 32-bit fractions (the Apple GPU
        # has no 64-bit numbers); the shared GraphData object is left unchanged
        self.events = data.events.clone()
        self.events.t = self.events.t.to(torch.float32)
        self.events = self.events.to(self.device_)
        msg_dim = int(self.events.msg.shape[1])
        n = data.num_nodes
        self.memory = TimedTGNMemory(n, msg_dim, MODEL_SIZE, MODEL_SIZE,
                                     message_module=IdentityMessage(msg_dim, MODEL_SIZE, MODEL_SIZE),
                                     aggregator_module=LastAggregator(), time_condition=time_condition)
        self.embedding = TGNEmbedding(MODEL_SIZE, MODEL_SIZE, msg_dim, self.memory.time_enc, time_condition)
        self.neighbor_loader = LastNeighborLoader(n, size=num_neighbors, device=self.device_)
        self.time_condition = time_condition
        self.processed = 0      # how many events of the stream the memory and the store have seen
        self.to(self.device_)
        self.reset_state()    # creates the memory's message store on the model's device

    def reset_state(self):
        """Start from an empty memory and an empty graph, before a pass over the event stream."""
        self.memory.reset_state()
        self.neighbor_loader.reset_state()
        self.processed = 0

    def process(self, start: int, stop: int):
        """Feed events start .. stop - 1 to the memory and the recent-event store, as one batch."""
        if start != self.processed:
            raise ValueError("events must be processed in order, without gaps")
        e = self.events
        self.memory.update_state(e.src[start:stop], e.dst[start:stop], e.t[start:stop], e.msg[start:stop])
        self.neighbor_loader.insert(e.src[start:stop], e.dst[start:stop])
        self.processed = stop

    def process_all(self, batch_size: int = BATCH_SIZE):
        """Feed the whole event stream in batches of `batch_size`, in order."""
        for start in range(self.processed, int(self.events.num_events), batch_size):
            self.process(start, min(start + batch_size, int(self.events.num_events)))
            # Keep the memory's values but forget how they were computed, so training never tries to
            # correct the weights through every earlier batch (PyG's example does the same).
            self.memory.detach()

    def embed(self, nodes: Tensor, times: Tensor) -> Tensor:
        """Representations of distinct `nodes` at `times`, from the memory and the recent events seen so far"""
        nodes = torch.as_tensor(nodes, dtype=torch.long, device=self.device_)
        if len(torch.unique(nodes)) != len(nodes):
            raise ValueError("embed takes each node once")
        n_id, edge_index, e_id = self.neighbor_loader(nodes)
        assoc = torch.empty(self.memory.num_nodes, dtype=torch.long, device=self.device_)
        assoc[n_id] = torch.arange(len(n_id), device=self.device_)
        center_time = torch.zeros(len(n_id), device=self.device_)
        center_time[assoc[nodes]] = torch.as_tensor(times, dtype=torch.float32, device=self.device_)
        z, _ = self.memory(n_id)
        z = self.embedding(z, center_time, edge_index, self.events.t[e_id], self.events.msg[e_id], e_id)
        return z[assoc[nodes]]


def make_tgn(data: GraphData, time_condition: str = "full", device: torch.device | str = "cpu",
             num_neighbors: int = NUM_NEIGHBORS) -> TGN:
    """TGN for `data`, keeping `num_neighbors` recent events per node (10 by default, as for every model)"""
    return TGN(data, time_condition=time_condition, device=device, num_neighbors=num_neighbors)


def embed_targets(model: TGN, data: GraphData, targets: np.ndarray, batch_size: int = 200) -> Tensor:
    """Representations of the given targets at the query time, after the memory has read every event."""
    if model.processed != int(data.events.num_events):
        model.process_all()
    nodes = torch.as_tensor(data.target_node[np.asarray(targets)], dtype=torch.long)
    parts = [model.embed(nodes[i:i + batch_size], torch.full((len(nodes[i:i + batch_size]),), data.query_time))
             for i in range(0, len(nodes), batch_size)]
    return torch.cat(parts) if parts else torch.empty(0, MODEL_SIZE)


def last_event_time(data: GraphData) -> np.ndarray:
    """The time of each node's last event (0 for a node with none)"""
    t = data.events.t.numpy()
    out = np.zeros(data.num_nodes)
    for side in (data.events.src.numpy(), data.events.dst.numpy()):
        np.maximum.at(out, side, t)
    return out


def check_memory_up_to_date(model: TGN, data: GraphData):
    """At query time, every node's last memory update is at its last event: the memory has read every event"""
    from .checks import CheckResult

    _, last_update = model.memory(torch.arange(data.num_nodes, device=model.device_))
    expected = torch.as_tensor(last_event_time(data), dtype=torch.float32, device=model.device_)
    behind = int((last_update != expected).sum())
    return CheckResult("TGN's memory has read every event at query time", behind == 0,
                       f"nodes whose last update is not their last event: {behind}")
