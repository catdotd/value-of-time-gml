"""The three time conditions, applied in one place for every model.

A temporal model reads time in two forms:

- The gap to the cutoff: how long before a given moment each sampled event
  happened. For the target, that moment is the prediction. In TGAT's deeper
  layers, it is the moment the neighbor met the node it was reached through.
  TGAT uses this gap at every layer, and TGN's attention layer and GraphMixer
  use it for the target's recent events.
- The gap since the previous event of the same node: TGN's memory uses it
  when it updates a node, and the GRU uses it along the target's sequence of
  events.

The three conditions change only these numbers:

| Condition       | Gap to the cutoff                                        | Gap since the previous event |
|-----------------|----------------------------------------------------------|------------------------------|
| full            | the real gap                                             | the real gap                 |
| order           | the event's position among the node's sampled events,    | 1 for every step             |
|                 | counting from the most recent (1, 2, 3, ...)             |                              |
| removed         | 0                                                        | 0                            |

Nothing else changes. The events, the events each model samples and the
order in which TGN processes them stay real in every condition. "order" and
"removed" copy the two ablations in the TGAT paper, which replaced its time
encoding with a positional encoding or removed it.

The functions take PyTorch tensors, because they are called inside the
models. With "full" they return their input unchanged, so a model under full
timestamps behaves exactly as its original code.
"""

from __future__ import annotations

import torch

CONDITIONS = ("full", "order", "removed")


def _check(condition: str) -> None:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown time condition {condition!r}; use one of {CONDITIONS}")


def _no_negative_gaps(gaps: torch.Tensor) -> None:
    # A negative gap would mean a model reads an event from after the moment it is predicting for, which never
    # happens when events are read in time order. Every model's gaps pass through here on every run, so a
    # mistake anywhere in the code stops the run at once instead of quietly changing a result
    if gaps.numel() and bool((gaps < 0).any()):
        raise ValueError("a model received a negative time gap")


def gap_to_cutoff_padded(gaps: torch.Tensor, valid: torch.Tensor, condition: str) -> torch.Tensor:
    """Gaps to the cutoff for samplers that return a fixed-size table per node.

    `gaps` has one row per node and one column per sampled event, with the
    events in time order (oldest first, most recent last), which is how
    DyGLib's sampler returns them. Nodes with fewer events are padded, and
    `valid` is True where a real event sits.

    Under "order", the most recent real event of a row gets position 1, the
    one before it 2, and so on. Padded places get 0 under "order" and
    "removed"; under "full" the input is returned unchanged.
    """
    _check(condition)
    _no_negative_gaps(gaps[valid])
    if condition == "full":
        return gaps
    if condition == "removed":
        return torch.zeros_like(gaps)
    valid_count = valid.to(gaps.dtype)

    # Count the real events from each place to the end of the row: the most recent one counts 1.
    from_the_end = torch.flip(torch.cumsum(torch.flip(valid_count, dims=[1]), dim=1), dims=[1])
    return from_the_end * valid_count


def gap_to_cutoff_by_node(gaps: torch.Tensor, node: torch.Tensor, event_order: torch.Tensor,
                          condition: str) -> torch.Tensor:
    """Gaps to the cutoff for samplers that return a flat list of (node, event) pairs.

    PyTorch Geometric's TGN gets its neighbors this way: one entry per
    sampled event, `node` says which node the event was sampled for, and
    `event_order` is the event's position in the event stream (a larger
    value means a later event). Under "order", each node's most recent
    sampled event gets position 1, the one before it 2, and so on. Using the
    position in the stream also settles ties: events with the same timestamp
    keep the order of the event stream.
    """
    _check(condition)
    _no_negative_gaps(gaps)

    if condition == "full":
        return gaps
    if condition == "removed":
        return torch.zeros_like(gaps)
    # Sort the entries by node, and within each node from the most recent event to the oldest
    by_recency = torch.sort(-event_order, stable=True).indices
    by_node = by_recency[torch.sort(node[by_recency], stable=True).indices]
    sorted_node = node[by_node]
    # Position within each node: the place in the sorted list minus the place where that node starts, plus 1
    place = torch.arange(len(sorted_node), device=gaps.device)
    is_start = torch.ones_like(sorted_node, dtype=torch.bool)
    is_start[1:] = sorted_node[1:] != sorted_node[:-1]
    start_place = torch.cummax(torch.where(is_start, place, torch.zeros_like(place)), dim=0).values
    positions = torch.empty_like(gaps)
    positions[by_node] = (place - start_place + 1).to(gaps.dtype)
    return positions


def gap_since_previous(gaps: torch.Tensor, condition: str) -> torch.Tensor:
    """Gaps between a node's consecutive events: real, 1 for every step, or 0"""
    _check(condition)
    _no_negative_gaps(gaps)
    if condition == "full":
        return gaps
    if condition == "order":
        return torch.ones_like(gaps)
    return torch.zeros_like(gaps)


# Selective time removal (TGAT on the real data)
SELECTIVE_GROUPS = ("own", "beyond")


def own_events(src: torch.Tensor, dst: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """True for each sampled event the target took part in, as one of its two endpoints.

    `src` and `dst` give the two endpoints of each sampled event, at either
    of TGAT's layers, and `target` gives the target each event was sampled
    for (one value per row, broadcast across the row). Every other event is
    an event beyond the target.
    """
    target = target.reshape(-1, *([1] * (src.dim() - 1))) if src.dim() > 1 else target
    return (src == target) | (dst == target)


def selective_removal(gaps: torch.Tensor, own: torch.Tensor, removed_group: str) -> torch.Tensor:
    """Remove time on one group of a target's events, and keep the real gaps of the other group

    With removed_group="own", the gaps of the events the target took part in
    become 0; with "beyond", the gaps of every other event become 0. Which
    events are sampled stays the same, as in the three main conditions.

    This applies to TGAT only. TGAT builds a separate computation for each
    target from that target's sampled events (TGAT, Sec. 3.4), so time can be
    removed for one target without changing any other target's input. TGN
    keeps one memory per node, shared by every target that reads it (TGN,
    Sec. 3.1), and GraphMixer reads time only on the target's own links, so
    the split into two groups does not apply to them.
    """
    if removed_group not in SELECTIVE_GROUPS:
        raise ValueError(f"unknown group {removed_group!r}; use one of {SELECTIVE_GROUPS}")
    remove = own if removed_group == "own" else ~own
    return torch.where(remove, torch.zeros_like(gaps), gaps)
