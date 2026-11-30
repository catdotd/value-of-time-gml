"""Synthetic temporal graphs with the class signal placed at a chosen distance.

Every target node gets its own small chain of contacts (a "spine"):

    target u        meets 4 neighbors v1..v4 (v4 is the most recent)
    neighbor v4     meets 4 contacts  w1..w4 (w4 is the most recent)
    contact w4      meets 4 leaves    x1..x4

The nodes u, v4 and w4 each meet four contacts, and the pattern of times of
those four meetings is the node's rhythm. One of the three carries the class:
its rhythm is steady (equal gaps) for class 0 and speeding up (each gap
shorter than the one before) for class 1. That node is u at distance 0, v4 at
distance 1 and w4 at distance 2. The other two always have the same steady
rhythm with no noise, so the only thing that differs between targets is the
timing of the class-carrying node's meetings.

Time is divided into slots of one time unit. Every meeting has a fixed slot,
the same for every target and both classes, and the rhythm only moves the
meeting inside that slot. Odd slots hold padding events between nodes that
appear nowhere else, so that no node ever has two events in one of TGN's
batches of 200 events.

The module has no dependency on PyTorch; `to_temporal_data` converts a graph
to PyTorch Geometric's `TemporalData` when PyTorch is installed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass(frozen=True)
class GeneratorSettings:
    """Every setting of the generator, with the reason for its value."""

    # 1,000 targets per class: a test set of 500 per class, the size used by
    # Li et al. (2018), and a training pool of 500 per class, which clearly
    # exceeds the largest budget of 50 per class
    n_per_class: int = 1000
    n_test_per_class: int = 500

    # Each of u, v4 and w4 meets four contacts, two slots apart.
    contacts: int = 4

    # A speeding-up rhythm moves each meeting 0.3 away from the middle of its
    # slot: offsets 0.2, 0.8, 0.8 and 0.2, which give gaps of 2.6, 2.0 and 1.4.
    # While the generator was designed, a different size of this movement gave
    # the same results once the noise was set to the same difficulty.
    amplitude: float = 0.6

    # Standard deviation of the noise on each meeting of the class-carrying
    # node, in slots. At this level a rule that knows where the class is
    # (first gap minus last gap) reaches an AUROC of 0.85
    noise: float = 0.311

    # TGN processes events in batches of 200. A full slot of 250 padding
    # events always lies between two consecutive events of any node, so the
    # two can never share a batch wherever the batch boundaries fall. Any
    # number above 200 gives the same guarantee; 250 leaves a margin
    batch_size: int = 200
    pad_per_slot: int = 250

    # Every label is queried at the same time, after the last event.
    query_time: float = 24.0

    # Each distance draws its own random numbers (seed + offset * distance),
    # so graphs at different distances are independent, which the comparison
    # between distances assumes. Setting the offset to 0 would make the
    # distances share random numbers instead
    distance_seed_offset: int = 1000


# Slots in which each level of the spine meets its four contacts. Every node
# meets its own contacts before it meets its parent, because TGAT reads a
# neighbor's history only from before the moment the two met
LEVEL_SLOTS = {"w": (0, 2, 4, 6), "v": (8, 10, 12, 14), "u": (16, 18, 20, 22)}

# The three nodes of a spine that have a rhythm, and the contacts each one meets, in the order of the meetings
# In the code, names count from 0, so "v3" is the node called v4 above and "w33" is the node called w4
SPINE = (
    ("u", ("v0", "v1", "v2", "v3")),
    ("v3", ("w30", "w31", "w32", "w33")),
    ("w33", ("x330", "x331", "x332", "x333")),
)
OWNERS = tuple(owner for owner, _ in SPINE)

# The node that carries the class at each distance.
CLASS_OWNER = {0: "u", 1: "v3", 2: "w33"}

STEADY_OFFSETS = np.full(4, 0.5)


def speeding_offsets(amplitude: float) -> np.ndarray:
    """Offsets of a speeding-up rhythm: same span and mean gap as a steady one."""
    half = amplitude / 2
    return np.array([0.5 - half, 0.5 + half, 0.5 + half, 0.5 - half])


def _noisy(offsets: np.ndarray, rng: np.random.Generator, noise: float) -> np.ndarray:
    """Add normal noise to each offset; draw again any offset that leaves its slot"""
    out = offsets + rng.normal(0.0, noise, len(offsets))
    outside = (out <= 0) | (out >= 1)
    while outside.any():
        out[outside] = offsets[outside] + rng.normal(0.0, noise, outside.sum())
        outside = (out <= 0) | (out >= 1)
    return out


@dataclass
class SyntheticGraph:
    """One generated graph. Events are sorted by time. Targets are numbered 0 .. 2 * n_per_class - 1;
    `target_node[i]` is the node id of target i and `labels[i]` its class.
    `meet[i, k]` holds the four meeting times of node k of target i's spine
    (k = 0 for u, 1 for v4, 2 for w4).
    """

    src: np.ndarray
    dst: np.ndarray
    t: np.ndarray
    slot: np.ndarray
    spine_of: np.ndarray  # target index of each event, or -1 for a padding event
    num_nodes: int
    target_node: np.ndarray
    labels: np.ndarray
    meet: np.ndarray
    owner_node: np.ndarray  # owner_node[i, k]: node id of the k-th owner of target i
    test: np.ndarray
    pool: np.ndarray
    distance: int
    seed: int
    settings: GeneratorSettings = field(default_factory=GeneratorSettings)

    @property
    def num_events(self) -> int:
        return len(self.t)

    @property
    def class_node(self) -> np.ndarray:
        """Node id of the class-carrying node of every target."""
        return self.owner_node[:, OWNERS.index(CLASS_OWNER[self.distance])]


def generate_graph(distance: int, seed: int,
                   settings: GeneratorSettings = GeneratorSettings()) -> SyntheticGraph:
    """Build one graph with the class signal at `distance` (0, 1 or 2)."""
    if distance not in CLASS_OWNER:
        raise ValueError("distance must be 0, 1 or 2")
    s = settings
    rng = np.random.default_rng(seed + s.distance_seed_offset * distance)
    n_targets = 2 * s.n_per_class

    # Classes are assigned to targets in random order, so a target's number
    # (and its node ids) carries no information about its class
    labels = np.array([0] * s.n_per_class + [1] * s.n_per_class)
    rng.shuffle(labels)

    node_ids: dict = {}

    def node(key) -> int:
        if key not in node_ids:
            node_ids[key] = len(node_ids)
        return node_ids[key]

    speeding = speeding_offsets(s.amplitude)
    class_owner = CLASS_OWNER[distance]
    src, dst, t, slot, spine_of = [], [], [], [], []
    meet = np.zeros((n_targets, len(SPINE), s.contacts))
    owner_node = np.zeros((n_targets, len(SPINE)), dtype=np.int64)

    for target in range(n_targets):
        for k, (owner, contacts) in enumerate(SPINE):
            if owner == class_owner:
                base = speeding if labels[target] == 1 else STEADY_OFFSETS
                offsets = _noisy(base, rng, s.noise)
            else:
                offsets = STEADY_OFFSETS.copy()  # fixed steady rhythm, no noise
            slots = LEVEL_SLOTS[owner[0]]
            meet[target, k] = np.array(slots) + offsets
            owner_node[target, k] = node((target, owner))
            for contact, sl, off in zip(contacts, slots, offsets):
                src.append(node((target, owner)))
                dst.append(node((target, contact)))
                t.append(sl + off)
                slot.append(sl)
                spine_of.append(target)

    # Padding: each odd slot holds pad_per_slot events between two nodes that
    # appear nowhere else and connect to no spine.
    for sl in range(1, int(s.query_time), 2):
        for p in range(s.pad_per_slot):
            src.append(node(("pad", sl, p, 0)))
            dst.append(node(("pad", sl, p, 1)))
            t.append(sl + rng.random())
            slot.append(sl)
            spine_of.append(-1)

    # Sort by time. Events with equal times belong to different spines, and
    # the stable sort keeps them in target order, which is random by class.
    order = np.argsort(np.array(t), kind="stable")

    # A fixed test set of n_test_per_class targets per class; the rest of the
    # targets form the training pool.
    test = np.sort(np.concatenate([
        rng.permutation(np.flatnonzero(labels == c))[:s.n_test_per_class] for c in (0, 1)
    ]))
    pool = np.setdiff1d(np.arange(n_targets), test)

    return SyntheticGraph(
        src=np.array(src)[order], dst=np.array(dst)[order], t=np.array(t)[order],
        slot=np.array(slot)[order], spine_of=np.array(spine_of)[order],
        num_nodes=len(node_ids), target_node=owner_node[:, 0].copy(), labels=labels,
        meet=meet, owner_node=owner_node, test=test, pool=pool,
        distance=distance, seed=seed, settings=settings,
    )


def structural_counts(g: SyntheticGraph) -> np.ndarray:
    """Static structural counts of every target, with all timestamps ignored.

    Columns: degree, number of interactions, number of distinct neighbors,
    mean neighbor degree, and the same four counts two steps out. These are
    the inputs of the features-only classifier and GraphSAGE on the
    synthetic graphs. Degree is computed as the number of distinct neighbors,
    so the first and third columns always hold the same number; both are kept
    so the columns match the inputs used in every run.
    """
    neighbors: dict[int, list[int]] = {}
    for a, b in zip(g.src, g.dst):
        neighbors.setdefault(int(a), []).append(int(b))
        neighbors.setdefault(int(b), []).append(int(a))
    degree = {n: len(set(v)) for n, v in neighbors.items()}

    rows = []
    for u in g.target_node:
        one = neighbors[int(u)]
        two = [y for x in one for y in neighbors[x] if y != u]
        row = []
        for hop in (one, two):
            distinct = set(hop)
            row += [len(distinct), len(hop), len(distinct),
                    float(np.mean([degree[x] for x in distinct])) if distinct else 0.0]
        rows.append(row)
    return np.array(rows, dtype=float)


def reference_scores(g: SyntheticGraph) -> np.ndarray:
    """First gap minus last gap of the class-carrying node, for every target.
    It is about 0 for a steady rhythm and about 1.2 for a speeding-up one. With
    independent normal noise on each meeting time, this difference is the best
    single statistic for telling the two rhythms apart (apart from the rare
    offsets that are drawn again because they left their slot). Its AUROC,
    about 0.85, is therefore an upper limit for the models, which must also
    find the class-carrying node.
    """
    k = OWNERS.index(CLASS_OWNER[g.distance])
    gaps = np.diff(g.meet[:, k], axis=1)
    return gaps[:, 0] - gaps[:, -1]


def to_temporal_data(g: SyntheticGraph):
    """Convert to PyTorch Geometric's TemporalData.
    Events have no features, but PyG's TGN memory and DyGLib expect an edge
    feature vector, so every event gets a single feature equal to 0.
    """
    import torch
    from torch_geometric.data import TemporalData

    return TemporalData(
        src=torch.as_tensor(g.src, dtype=torch.long),
        dst=torch.as_tensor(g.dst, dtype=torch.long),
        t=torch.as_tensor(g.t, dtype=torch.float),
        msg=torch.zeros(g.num_events, 1),
    )


def save_graph(g: SyntheticGraph, path: str) -> None:
    """Save the arrays of a graph to a compressed .npz file."""
    np.savez_compressed(
        path, src=g.src, dst=g.dst, t=g.t, slot=g.slot, spine_of=g.spine_of,
        num_nodes=g.num_nodes, target_node=g.target_node, labels=g.labels,
        meet=g.meet, owner_node=g.owner_node, test=g.test, pool=g.pool,
        distance=g.distance, seed=g.seed,
        settings=json.dumps(asdict(g.settings)),
    )


def load_graph(path: str) -> SyntheticGraph:
    """Load a graph saved by `save_graph`."""
    z = np.load(path)
    arrays = {k: z[k] for k in z.files if k not in ("num_nodes", "distance", "seed", "settings")}
    return SyntheticGraph(
        **arrays, num_nodes=int(z["num_nodes"]), distance=int(z["distance"]),
        seed=int(z["seed"]), settings=GeneratorSettings(**json.loads(str(z["settings"]))),
    )