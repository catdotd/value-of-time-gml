"""Preparing the two real datasets, MOOC and DGraphFin.

MOOC (released with JODIE, Kumar et al., 2019) records students using course
items. Each event is (student, item, time, state label, 4 features), and a
student who drops out has a state label of 1 on their last event. Every
student is read at one cutoff, three quarters of the way through the time
span, as in standard dropout prediction, where a history period is followed
by a prediction period (Feng, Tang and Liu, 2019). A student is a target if
they have at least one event before the cutoff and have not dropped out
before it. The label is 1 if the student's dropout event comes at or after
the cutoff, and 0 otherwise. Models read only the events strictly before the
cutoff.

DGraphFin (Huang et al., 2022) is a financial graph of 3.7 million users. The
full graph is too large to train on, so it is subsampled by breadth-first
search, as PTCL did (Zhang et al., 2025): starting from one user, the search
adds all of its contacts, then all of their contacts, and so on, until the
subsample has the chosen number of users. Users with label 0 (normal) or 1
(fraud) are targets. Users with labels 2 and 3 are background users: they
stay in the graph for its structure but are never labeled or tested. Only the
users of the subsample keep their place in the official training and test
splits. The contact type of each event (1 to 11) becomes 11 categories, and
the 17 node features are standardized over the users of the subsample.

Node ids: on MOOC, students keep their ids (0 to 7,046) and item i becomes
node 7,047 + i, as in PyTorch Geometric's JODIEDataset. On a DGraphFin
subsample, users are renumbered 0, 1, 2, ... in the order the search reached
them.
"""

from __future__ import annotations

import io
import zipfile
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from .checks import CheckResult
from .reproducibility import random_stream
from .splits import LabelSplit, fixed_test_set

SECONDS_PER_DAY = 86_400
MOOC_CUTOFF_SHARE = 0.75      # 3 parts history to 1 part prediction, as in KDD Cup 2015 (30 days, then 10)
MOOC_TEST_SIZE = 1000         # test students, drawn within each class
NUM_CONTACT_TYPES = 11        # DGraphFin contact types run from 1 to 11; there is no type 0


# Events shared by both datasets
@dataclass
class EventStream:
    """Events in processing order: sorted by time, and by position in the file when times are equal."""

    src: np.ndarray
    dst: np.ndarray
    t: np.ndarray
    features: np.ndarray   # one row per event (MOOC: 4 features; DGraphFin: the contact type as 11 categories)
    num_nodes: int

    @property
    def num_events(self) -> int:
        return len(self.t)


def _sorted_stream(src, dst, t, features, num_nodes) -> EventStream:
    # A stable sort keeps the file order for events with equal timestamps, which gives TGN a fixed order.
    order = np.argsort(t, kind="stable")
    return EventStream(src=src[order], dst=dst[order], t=t[order], features=features[order], num_nodes=num_nodes)


# MOOC
@dataclass
class Mooc:
    """The raw MOOC events, as read from the file."""

    users: np.ndarray
    items: np.ndarray
    t: np.ndarray
    state: np.ndarray
    features: np.ndarray
    num_users: int
    num_items: int


def load_mooc(csv_path) -> Mooc:
    """Read mooc.csv the way JODIEDataset does.
    After a header line, each row holds a student, an item, a time, a state
    label and the event's features.
    """
    df = pd.read_csv(csv_path, skiprows=1, header=None)
    users, items = df[0].to_numpy(), df[1].to_numpy()
    return Mooc(users=users, items=items, t=df[2].to_numpy(dtype=float), state=df[3].to_numpy(),
                features=df.iloc[:, 4:].to_numpy(dtype=float),
                num_users=int(users.max()) + 1, num_items=int(items.max()) + 1)


@dataclass
class MoocTargets:
    """The students read at the cutoff and their labels."""

    cutoff: float
    targets: np.ndarray           # student ids
    labels: np.ndarray            # labels[student id]: 1 drops out at or after the cutoff, 0 stays, -1 not a target
    events_before: np.ndarray     # number of events before the cutoff, one per target
    days_since_last: np.ndarray   # days from each target's last event to the cutoff


def mooc_targets(mooc: Mooc, share: float = MOOC_CUTOFF_SHARE) -> MoocTargets:
    """Place the cutoff at `share` of the time span and find the targets and their labels."""
    cutoff = mooc.t.min() + share * (mooc.t.max() - mooc.t.min())
    first = pd.Series(mooc.t).groupby(mooc.users).min()
    started = first.index.to_numpy()[first.to_numpy() < cutoff]    # at least one event before the cutoff
    dropout = mooc.state == 1
    drop_user, drop_time = mooc.users[dropout], mooc.t[dropout]
    gone = drop_user[drop_time < cutoff]     # dropped out before the cutoff
    targets = np.setdiff1d(started, gone)
    labels = np.full(mooc.num_users, -1)
    labels[targets] = 0
    labels[np.intersect1d(targets, drop_user[drop_time >= cutoff])] = 1  # drops out at or after the cutoff
    before = mooc.t < cutoff
    events_before = np.bincount(mooc.users[before], minlength=mooc.num_users)[targets]
    last = pd.Series(mooc.t[before]).groupby(mooc.users[before]).max().reindex(targets).to_numpy()
    return MoocTargets(cutoff=cutoff, targets=targets, labels=labels, events_before=events_before,
                       days_since_last=(cutoff - last) / SECONDS_PER_DAY)


def mooc_events_before_cutoff(mooc: Mooc, cutoff: float) -> EventStream:
    """Every event strictly before the cutoff (what the model reads). Item i becomes node num_users + i."""
    keep = mooc.t < cutoff
    return _sorted_stream(mooc.users[keep], mooc.num_users + mooc.items[keep], mooc.t[keep],
                          mooc.features[keep], mooc.num_users + mooc.num_items)


def mooc_feature_inputs(events: EventStream) -> np.ndarray:
    """The input of the features-only classifier and GraphSAGE on MOOC, one row per node.
    Each node gets the average of its event features over its events before
    the cutoff, and the number of those events. A sum of the features would
    make a node with many events look like a node with large feature values,
    so the average and the count are kept as separate columns. The count is
    included because every temporal model can see how many events a node has.
    Nodes with no events get zeros.
    """
    n, f = events.num_nodes, events.features.shape[1]
    total = np.zeros((n, f))
    count = np.zeros(n)
    for side in (events.src, events.dst):
        np.add.at(total, side, events.features)
        np.add.at(count, side, 1)
    average = np.divide(total, count[:, None], out=np.zeros_like(total), where=count[:, None] > 0)
    return np.hstack([average, count[:, None]])


def mooc_split(targets: MoocTargets, size: int = MOOC_TEST_SIZE) -> LabelSplit:
    """The fixed MOOC test set of 1,000 students, with the classes in their natural proportions.
    Every other target is in the training pool.
    """
    return fixed_test_set(targets.targets, targets.labels, size, random_stream("test set", "mooc"))


def check_mooc_cutoff(mooc: Mooc, targets: MoocTargets, events: EventStream) -> list[CheckResult]:
    """No model input reaches the cutoff, and no target's dropout event is in the input."""
    before = bool((events.t < targets.cutoff).all())
    same_count = events.num_events == int((mooc.t < targets.cutoff).sum())
    # Dropout events of targets that fall among the events the models read (there must be none).
    read = mooc.t < targets.cutoff
    leaked = int((read & (mooc.state == 1) & np.isin(mooc.users, targets.targets)).sum())
    one_label = bool(np.isin(targets.labels[targets.targets], (0, 1)).all())
    counts = (int((targets.labels == 0).sum()), int((targets.labels == 1).sum()))
    return [
        CheckResult("every event the models read is strictly before the cutoff", before),
        CheckResult("the models read every event before the cutoff, and only those", same_count),
        CheckResult("no target's dropout event is in the input", leaked == 0, f"dropout events of targets before the cutoff: {leaked}"),
        CheckResult("every target has label 0 or 1", one_label),
        CheckResult("targets per class (stay / drop out)", None, f"{counts[0]:,} / {counts[1]:,}"),
    ]


# DGraphFin
@dataclass
class DGraphFin:
    """The DGraphFin arrays, as stored in dgraphfin.npz."""

    x: np.ndarray
    y: np.ndarray
    edge_index: np.ndarray        # one row per edge: (from, to)
    edge_time: np.ndarray         # whole days, 1 to 821
    edge_type: np.ndarray         # 1 to 11 (there is no type 0)
    train: np.ndarray             # node ids of the official training split
    valid: np.ndarray
    test: np.ndarray

    @property
    def num_nodes(self) -> int:
        return len(self.y)


def load_dgraphfin(zip_path) -> DGraphFin:
    """Read the Kaggle copy (a zip file holding dgraphfin.npz)."""
    with zipfile.ZipFile(zip_path) as z, np.load(io.BytesIO(z.read("dgraphfin.npz"))) as d:
        return DGraphFin(x=d["x"], y=d["y"], edge_index=d["edge_index"], edge_time=d["edge_timestamp"],
                         edge_type=d["edge_type"], train=d["train_mask"], valid=d["valid_mask"], test=d["test_mask"])


def _undirected_adjacency(edge_index: np.ndarray, num_nodes: int) -> sparse.csr_matrix:
    """Who is connected to whom, ignoring direction and time."""
    a, b = edge_index[:, 0], edge_index[:, 1]
    ones = np.ones(2 * len(a), dtype=np.int32)
    return sparse.csr_matrix((ones, (np.r_[a, b], np.r_[b, a])), shape=(num_nodes, num_nodes))


def breadth_first_sample(data: DGraphFin, size: int, rng: np.random.Generator) -> np.ndarray:
    """Original ids of `size` users, reached by breadth-first search.
    The search starts from a random labeled user. It visits the start, then
    all of its contacts, then all of their contacts, and so on, so every
    user's close neighborhood is kept whole. If the start's connected part of
    the graph has fewer than `size` users, the search continues from another
    random labeled user that it has not reached.
    """
    adjacency = _undirected_adjacency(data.edge_index, data.num_nodes)
    labeled = np.flatnonzero(np.isin(data.y, (0, 1)))
    reached = np.zeros(data.num_nodes, dtype=bool)
    order: list[int] = []
    starts = rng.permutation(labeled)
    s = 0
    if size > data.num_nodes:
        raise ValueError(f"cannot sample {size:,} users from a graph of {data.num_nodes:,}")
    while len(order) < size:
        while s < len(starts) and reached[starts[s]]:
            s += 1
        if s == len(starts):
            raise ValueError(f"only {len(order):,} users can be reached from labeled users, fewer than {size:,}")
        queue = deque([int(starts[s])])
        reached[starts[s]] = True
        while queue and len(order) < size:
            node = queue.popleft()
            order.append(node)
            for neighbor in adjacency.indices[adjacency.indptr[node]:adjacency.indptr[node + 1]]:
                if not reached[neighbor]:
                    reached[neighbor] = True
                    queue.append(int(neighbor))
    return np.array(order)


def contact_type_categories(edge_type: np.ndarray) -> np.ndarray:
    """Contact types 1 to 11 as 11 categories (one-hot): type k gets a 1 in column k - 1 and 0 elsewhere
    The types have no order, so a single number would wrongly tell a model
    that type 7 is larger than type 3. A type outside 1 to 11 stops the
    preparation, because it means the file is not the copy we checked.
    """
    index = np.asarray(edge_type).astype(np.int64) - 1
    if len(index) and (index.min() < 0 or index.max() >= NUM_CONTACT_TYPES):
        raise ValueError(f"contact types must run from 1 to {NUM_CONTACT_TYPES}; "
                         f"found {index.min() + 1} to {index.max() + 1}")
    categories = np.zeros((len(index), NUM_CONTACT_TYPES), dtype=np.float32)
    categories[np.arange(len(index)), index] = 1.0
    return categories


def standardize_features(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each feature minus its mean, divided by its standard deviation, over all users given.
    The official DGraphFin baseline standardizes the node features the same
    way (`x = (x-x.mean(0))/x.std(0)` in its gnn.py); we compute the mean and
    standard deviation over the users of the subsample, the graph the models
    read. No label is used, so nothing about the labels can leak, and the
    same numbers serve every time condition. A feature that is constant in
    the subsample carries no information, so it becomes 0 everywhere, which
    also avoids dividing by zero. Returns the standardized features, the means
    and the standard deviations.
    """
    x = np.asarray(x, dtype=np.float64)
    mean, std = x.mean(axis=0), x.std(axis=0)
    safe_std = np.where(std > 0, std, 1.0)
    return ((x - mean) / safe_std).astype(np.float32), mean, std


@dataclass
class DGraphFinSubsample:
    """A subsample with renumbered users, its events and its split."""

    original_id: np.ndarray       # original_id[new id] = id in the full graph
    x: np.ndarray                 # the 17 node features, standardized over the subsample's users
    x_raw: np.ndarray             # the same features as stored in the file
    y: np.ndarray
    events: EventStream           # features: the contact type as 11 categories
    edge_type: np.ndarray         # the contact type of each event, 1 to 11, in the order of `events`
    split: LabelSplit


def subsample_from_ids(data: DGraphFin, original_id: np.ndarray) -> DGraphFinSubsample:
    """Build a subsample from a list of users: every edge between two of them, and the official splits."""
    keep = np.asarray(original_id)
    new_id = np.full(data.num_nodes, -1)
    new_id[keep] = np.arange(len(keep))
    a, b = new_id[data.edge_index[:, 0]], new_id[data.edge_index[:, 1]]
    inside = (a >= 0) & (b >= 0)
    # Sort once by time (equal times keep file order) and use the same order for every per-event array.
    order = np.argsort(data.edge_time[inside], kind="stable")
    edge_type = data.edge_type[inside][order]
    events = EventStream(src=a[inside][order], dst=b[inside][order], t=data.edge_time[inside][order].astype(float),
                         features=contact_type_categories(edge_type), num_nodes=len(keep))
    y = data.y[keep]
    restrict = lambda ids: np.sort(new_id[ids][new_id[ids] >= 0])
    split = LabelSplit(test=restrict(data.test), pool=restrict(data.train), labels=y)
    x, _, _ = standardize_features(data.x[keep])
    return DGraphFinSubsample(original_id=keep, x=x, x_raw=data.x[keep], y=y, events=events,
                              edge_type=edge_type, split=split)


def make_subsample(data: DGraphFin, size: int) -> DGraphFinSubsample:
    """Build the subsample of `size` users reached by breadth-first search."""
    # The same random start for every size, so a smaller subsample is the beginning of a larger one.
    return subsample_from_ids(data, breadth_first_sample(data, size, random_stream("subsample", "dgraphfin")))


def save_subsample(sub: DGraphFinSubsample, path) -> None:
    """Save the subsample's list of users, in the order the search reached them, with how it was drawn.

    The list is enough to rebuild the subsample from the DGraphFin file
    (`subsample_from_ids`), and anyone who rebuilds it with
    `make_subsample` can compare their list with this one.
    """
    np.savez_compressed(path, original_id=sub.original_id, size=len(sub.original_id),
                        random_stream=np.array(["subsample", "dgraphfin"]))


def load_subsample_ids(path) -> np.ndarray:
    """The list of users saved by `save_subsample`."""
    with np.load(path) as saved:
        return saved["original_id"]


def degree_in_full_graph(data: DGraphFin) -> np.ndarray:
    """Number of distinct contacts of every user in the full graph."""
    adjacency = _undirected_adjacency(data.edge_index, data.num_nodes)
    adjacency.data[:] = 1
    adjacency.sum_duplicates()
    adjacency.data[:] = 1
    return np.diff(adjacency.indptr)


def subsample_report(data: DGraphFin, sub: DGraphFinSubsample) -> pd.DataFrame:
    """Fraud rate and degree of the subsample next to the full graph's."""
    full_degree = degree_in_full_graph(data)
    labeled_full = np.isin(data.y, (0, 1))
    labeled_sub = np.isin(sub.y, (0, 1))
    sub_degree = np.bincount(np.r_[sub.events.src, sub.events.dst], minlength=len(sub.y))
    rows = [
        ("users", data.num_nodes, len(sub.y)),
        ("events", len(data.edge_time), sub.events.num_events),
        ("labeled users (normal or fraud)", int(labeled_full.sum()), int(labeled_sub.sum())),
        ("fraud rate among labeled users", data.y[labeled_full].mean(), sub.y[labeled_sub].mean()),
        ("mean contacts per user, counted in the full graph", full_degree.mean(), full_degree[sub.original_id].mean()),
        ("median contacts per user, counted in the full graph", np.median(full_degree), np.median(full_degree[sub.original_id])),
        ("mean events per user, counted in the graph itself", 2 * len(data.edge_time) / data.num_nodes, sub_degree.mean()),
        ("training pool (normal / fraud)", f"{(data.y[data.train] == 0).sum():,} / {(data.y[data.train] == 1).sum():,}",
         "{:,} / {:,}".format(*sub.split.class_counts(sub.split.pool))),
        ("test set (normal / fraud)", f"{(data.y[data.test] == 0).sum():,} / {(data.y[data.test] == 1).sum():,}",
         "{:,} / {:,}".format(*sub.split.class_counts(sub.split.test))),
    ]
    return pd.DataFrame(rows, columns=["Quantity", "Full graph", "Subsample"])


def check_subsample(sub: DGraphFinSubsample, size: int) -> list[CheckResult]:
    """The subsample has the chosen size, every event joins two of its users, and background users are never targets."""
    in_range = bool(((sub.events.src < len(sub.y)) & (sub.events.dst < len(sub.y))).all())
    targets = np.r_[sub.split.test, sub.split.pool]
    background = int((~np.isin(sub.y[targets], (0, 1))).sum())
    sorted_time = bool((np.diff(sub.events.t) >= 0).all())
    return [
        CheckResult("the subsample has the chosen number of users", len(sub.y) == size, f"{len(sub.y):,} users"),
        CheckResult("every event joins two users of the subsample", in_range),
        CheckResult("events are sorted by time", sorted_time),
        CheckResult("no background user is a test or training target", background == 0, f"background targets: {background}"),
    ]


def check_dgraphfin_inputs(data: DGraphFin, sub: DGraphFinSubsample) -> list[CheckResult]:
    """Contact types map to exactly one of 11 categories, and the node features are standardized."""
    outside = int(((data.edge_type < 1) | (data.edge_type > NUM_CONTACT_TYPES)).sum())
    rows = sub.events.features
    one_each = bool(((rows == 0) | (rows == 1)).all() and (rows.sum(axis=1) == 1).all())
    matches = bool((rows.argmax(axis=1) + 1 == sub.edge_type).all())
    varying = sub.x_raw.std(axis=0) > 0
    means_zero = bool(np.allclose(sub.x.mean(axis=0), 0, atol=1e-4))
    stds_one = bool(np.allclose(sub.x.std(axis=0)[varying], 1, atol=1e-3))
    return [
        CheckResult("every contact type in the full graph is between 1 and 11", outside == 0,
                    f"edges outside 1 to 11: {outside}"),
        CheckResult("every event of the subsample has exactly one of the 11 contact categories", one_each and matches),
        CheckResult("standardized node features have mean 0 and standard deviation 1 over the subsample",
                    means_zero and stds_one, f"features that vary in the subsample: {int(varying.sum())} of {len(varying)}"),
    ]


# Reach counts (both datasets)
def reach_counts(src: np.ndarray, dst: np.ndarray, t: np.ndarray, targets: np.ndarray) -> pd.DataFrame:
    """How many targets have events at each distance, and how many of those TGAT can read.

    The table counts the targets that have:
    - at least one event (d = 0);
    - a neighbor that met someone else (d = 1);
    - a neighbor that met someone else before meeting the target (d = 1,
      readable by TGAT). TGAT reads a neighbor's history only from before the
      neighbor met the target, so this is the only d = 1 case it can read;
    - a neighbor's neighbor that met someone else (d = 2).
    """
    both = pd.DataFrame({"node": np.r_[src, dst], "partner": np.r_[dst, src], "t": np.r_[t, t]})
    both = both[both.node != both.partner]
    distinct = both.groupby("node").partner.nunique()
    n_distinct = np.zeros(int(both.node.max()) + 1, dtype=np.int64)
    n_distinct[distinct.index.values] = distinct.values

    # d = 1: some neighbor has a partner other than the target.
    pairs = both[["node", "partner"]].drop_duplicates()
    pairs = pairs.assign(v_has_other=n_distinct[pairs.partner.values] >= 2)
    d1 = pairs.groupby("node").v_has_other.any()

    # d = 1, readable by TGAT: the neighbor met someone other than the target strictly before meeting it.
    # Each node's two earliest distinct partners are enough to decide this.
    earliest = (both.groupby(["node", "partner"]).t.min().reset_index()
                .sort_values(["node", "t"]).groupby("node").head(2))
    earliest["rank"] = earliest.groupby("node").cumcount()
    e0 = earliest[earliest["rank"] == 0].set_index("node")
    e1 = earliest[earliest["rank"] == 1].set_index("node")
    meet = both.groupby(["node", "partner"]).t.max().reset_index()   # the last meeting gives TGAT the most history
    v = meet.partner.values
    p0, t0 = e0.partner.reindex(v).values, e0.t.reindex(v).values
    p1, t1 = e1.partner.reindex(v).values, e1.t.reindex(v).values
    readable = ((p0 != meet.node.values) & (t0 < meet.t.values)) | ((p1 != meet.node.values) & (t1 < meet.t.values))
    d1_time = pd.Series(readable, index=meet.node.values).groupby(level=0).any()

    # d = 2: some neighbor has a partner (other than the target) that itself has another partner.
    good = pairs.assign(w_good=n_distinct[pairs.partner.values] >= 2).groupby("node").w_good.sum()
    n_good = np.zeros_like(n_distinct)
    n_good[good.index.values] = good.values
    pairs = pairs.assign(v_good_excl_target=n_good[pairs.partner.values] - (n_distinct[pairs.node.values] >= 2))
    d2 = (pairs.v_good_excl_target >= 1).groupby(pairs.node).any()

    has_event = np.isin(targets, both.node.values)
    get = lambda s: s.reindex(targets, fill_value=False).values
    n = len(targets)
    return pd.DataFrame({
        "Targets with": ["at least one event (d = 0)",
                         "a neighbor that met someone else (d = 1)",
                         "a neighbor that met someone else before meeting the target (d = 1, readable by TGAT)",
                         "a neighbor's neighbor that met someone else (d = 2)"],
        "Count": [int(has_event.sum()), int(get(d1).sum()), int(get(d1_time).sum()), int(get(d2).sum())],
    }).assign(Share=lambda df: (df.Count / n).round(4))