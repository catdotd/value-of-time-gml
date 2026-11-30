"""Checks every synthetic graph must pass before any model is trained on it.

Each check returns a `CheckResult`. `passed` is True or False for checks with
a pass condition, and None for values that are only reported: the AUROC of the
reference reader, a rule that knows which node carries the class and scores
each target by that node's first gap minus its last gap. If any check fails,
the generator must be fixed and the graphs generated again, and
`assert_graph_ok` stops a run in that case.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .checks import CheckResult
from .synthetic import (CLASS_OWNER, LEVEL_SLOTS, OWNERS, SPINE, SyntheticGraph,
                        reference_scores, structural_counts)

# A model samples at most this many recent events per node and layer. If no
# node has more events than this, the sampler can never drop an informative one.
SAMPLED_PER_LAYER = 10


def _events_per_node(g: SyntheticGraph) -> list[list[int]]:
    """Positions, in the sorted event list, of every event of every node."""
    positions: list[list[int]] = [[] for _ in range(g.num_nodes)]
    for i, (a, b) in enumerate(zip(g.src, g.dst)):
        positions[a].append(i)
        positions[b].append(i)
    return positions


def check_tree(g: SyntheticGraph) -> CheckResult:
    """Every spine has 13 nodes and 12 events, no pair of nodes meets twice, and no node is in two spines."""
    spine = g.spine_of >= 0
    pairs = set()
    repeated = 0
    for a, b in zip(g.src[spine], g.dst[spine]):
        key = (min(a, b), max(a, b))
        repeated += key in pairs
        pairs.add(key)
    owner_of: dict[int, int] = {}
    shared = 0
    for a, b, target in zip(g.src[spine], g.dst[spine], g.spine_of[spine]):
        for n in (a, b):
            shared += owner_of.setdefault(int(n), int(target)) != target
    events = np.bincount(g.spine_of[spine], minlength=len(g.labels))
    nodes = np.bincount(np.array(list(owner_of.values())), minlength=len(g.labels))
    shape_ok = bool(np.all(events == 12) and np.all(nodes == 13))
    ok = repeated == 0 and shared == 0 and shape_ok
    return CheckResult("spine shape, no repeated pair, no shared node", ok,
                       f"repeated pairs {repeated}, shared nodes {shared}, "
                       f"events per spine {sorted(set(events.tolist()))}, nodes per spine {sorted(set(nodes.tolist()))}")


def check_slots(g: SyntheticGraph) -> CheckResult:
    """Events lie inside their slots, each node meets its contacts before its parent, and every event precedes
    the query."""
    inside = bool(np.all((g.t >= g.slot) & (g.t < g.slot + 1)))
    planned = all(
        np.array_equal(np.floor(g.meet[:, k]), np.tile(LEVEL_SLOTS[owner[0]], (len(g.labels), 1)))
        for k, owner in enumerate(OWNERS)
    )
    # v4 (owner 1) is u's last contact and w4 (owner 2) is v4's last contact:
    # each must finish its own meetings before meeting its parent.
    before_parent = bool(np.all(g.meet[:, 1].max(axis=1) < g.meet[:, 0, -1])
                         and np.all(g.meet[:, 2].max(axis=1) < g.meet[:, 1, -1]))
    before_query = bool(g.t.max() < g.settings.query_time)
    ok = inside and planned and before_parent and before_query
    return CheckResult("events in their slots, contacts before parent, all before the query", ok,
                       f"inside slots {inside}, planned slots {planned}, "
                       f"before parent {before_parent}, before query {before_query}")


def check_batches(g: SyntheticGraph) -> CheckResult:
    """No node has two events in the same batch of TGN's event stream."""
    b = g.settings.batch_size
    same = sum(sum(1 for x, y in zip(p, p[1:]) if x // b == y // b) for p in _events_per_node(g))
    return CheckResult(f"no node has two events in one batch of {b}", same == 0,
                       f"pairs sharing a batch: {same}")


def check_padding(g: SyntheticGraph) -> CheckResult:
    """Consecutive events of any node are more than one batch apart, at every batch alignment.

    If two consecutive events of a node are more than batch_size positions
    apart, no placement of the batch boundaries can put them in one batch.
    Padding nodes must have exactly one event and never touch a spine.
    """
    positions = _events_per_node(g)
    gaps = [y - x for p in positions for x, y in zip(p, p[1:])]
    smallest = min(gaps) if gaps else np.inf
    pad = g.spine_of < 0
    pad_nodes = np.concatenate([g.src[pad], g.dst[pad]])
    spine_nodes = set(np.concatenate([g.src[~pad], g.dst[~pad]]).tolist())
    one_event = all(len(positions[n]) == 1 for n in pad_nodes)
    apart = not spine_nodes.intersection(pad_nodes.tolist())
    ok = smallest > g.settings.batch_size and one_event and apart
    return CheckResult("padding guarantee", ok,
                       f"smallest distance between a node's consecutive events: {smallest} positions; "
                       f"padding nodes with one event {one_event}; padding apart from spines {apart}")


def check_sampler(g: SyntheticGraph) -> CheckResult:
    """No node has more events than a model samples per layer."""
    most = int(np.bincount(np.concatenate([g.src, g.dst]), minlength=g.num_nodes).max())
    return CheckResult(f"no node has more than {SAMPLED_PER_LAYER} events", most <= SAMPLED_PER_LAYER,
                       f"most events on one node: {most}")


def check_balance(g: SyntheticGraph) -> CheckResult:
    """Each class has n_per_class targets and n_test_per_class test targets; test and pool are disjoint."""
    s = g.settings
    counts = [int((g.labels == c).sum()) for c in (0, 1)]
    test_counts = [int((g.labels[g.test] == c).sum()) for c in (0, 1)]
    disjoint = len(np.intersect1d(g.test, g.pool)) == 0
    covers = len(g.test) + len(g.pool) == len(g.labels)
    ok = (counts == [s.n_per_class] * 2 and test_counts == [s.n_test_per_class] * 2
          and disjoint and covers)
    return CheckResult("balanced classes and test set", ok,
                       f"targets per class {counts}, test targets per class {test_counts}")


def check_structure(g: SyntheticGraph) -> CheckResult:
    """Every target has identical structural counts, so structure cannot reveal the class."""
    patterns = np.unique(structural_counts(g), axis=0)
    return CheckResult("identical structural counts for every target", len(patterns) == 1,
                       f"distinct patterns: {len(patterns)}")


def check_time_free(g: SyntheticGraph) -> CheckResult:
    """Once times are removed, every target's spine looks the same.

    For each target, the spine's events are listed in time order, each
    described only by structure: which of u, v4 and w4 takes part, and the
    role of the other node (another of u, v4 and w4, or a node with a single
    meeting). If the list is the same for every target, the order of events
    carries no class information, so a model given only the order, or no time
    at all, sees identical inputs for every target.
    """
    role = {}
    for nodes in g.owner_node:
        for k, n in enumerate(nodes):
            role[int(n)] = OWNERS[k]
    views: dict[int, list[tuple[str, str]]] = {}
    for i in np.flatnonzero(g.spine_of >= 0):
        a, b = int(g.src[i]), int(g.dst[i])
        views.setdefault(int(g.spine_of[i]), []).append((role.get(a, "single"), role.get(b, "single")))
    distinct = {tuple(v) for v in views.values()}
    return CheckResult("every target looks the same once times are removed", len(distinct) == 1,
                       f"distinct views: {len(distinct)}")


def check_own_meetings(g: SyntheticGraph) -> CheckResult | None:
    """At distances 1 and 2, every target's own meeting times are identical.

    The GRU and GraphMixer read only the target's own meetings, so at these
    distances they receive the same input for every target and can only give
    every target the same score. At distance 0 the target itself carries the
    class, so the check does not apply.
    """
    if g.distance == 0:
        return None
    patterns = np.unique(g.meet[:, 0], axis=0)
    return CheckResult("the target's own meeting times are identical for every target",
                       len(patterns) == 1, f"distinct patterns: {len(patterns)}")


def reference_auroc(g: SyntheticGraph) -> CheckResult:
    """AUROC of the reference reader, the first gap minus the last gap of the class-carrying node (about 0.85)."""
    auroc = roc_auc_score(g.labels, reference_scores(g))
    return CheckResult("reference reader AUROC", None, f"{auroc:.3f}, expected near 0.85")


def check_graph(g: SyntheticGraph) -> list[CheckResult]:
    """Run every check on one graph."""
    results = [check_tree(g), check_slots(g), check_batches(g), check_padding(g),
               check_sampler(g), check_balance(g), check_structure(g), check_time_free(g),
               check_own_meetings(g), reference_auroc(g)]
    return [r for r in results if r is not None]


def assert_graph_ok(g: SyntheticGraph) -> list[CheckResult]:
    """Run every check and raise if any fails, so no model trains on a faulty graph."""
    results = check_graph(g)
    failed = [r for r in results if r.passed is False]
    if failed:
        raise AssertionError("generator check failed:\n" + "\n".join(str(r) for r in failed))
    return results
