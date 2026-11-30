"""Which targets are tested, which can be labeled, and the labeled sets of each budget.

Every dataset is split the same way:
- A fixed test set. On the synthetic graphs the generator draws it (500
  targets per class) and on MOOC it is 1,000 students drawn within each class,
  so it keeps the natural ratio of the two classes. On DGraphFin it is the
  official test split, restricted to the subsample.
- A training pool: every other target that has a label. Labeled sets are
  drawn only from the pool, so no test target is ever used for training.
- During the pilot only, on the real data, a random 20% of the pool is set
  aside as a pilot check set. Pilot scores are measured on it, so the real
  test sets stay unused until the main experiments.

For each graph and seed, three labeled sets are drawn at every small budget
(1, 5, 20 and 50 labels per class). Each labeled set is nested: its 5 labels
per class include its 1, its 20 include its 5, and so on. Averaging over
three labeled sets reduces the noise that comes from which few targets
happen to be labeled. Full supervision uses the whole pool.

Targets are identified by whole numbers, called ids: target indices on the
synthetic graphs and node ids on the real data. `labels[i]` is the class of
id i, 0 or 1. For an id that is not a target, `labels[i]` can hold any other
value.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .checks import CheckResult
from .reproducibility import random_stream

SMALL_BUDGETS = (1, 5, 20, 50)    # labels per class
LABELED_SETS_PER_BUDGET = 3       # how many labeled sets are drawn per graph and seed
PILOT_CHECK_SHARE = 0.2           # share of the training pool set aside during the pilot


@dataclass
class LabelSplit:
    """The test set and training pool of one graph, and the pilot check set if there is one."""
    test: np.ndarray
    pool: np.ndarray
    labels: np.ndarray
    check: np.ndarray | None = None

    def class_counts(self, ids: np.ndarray) -> tuple[int, int]:
        """Number of ids in class 0 and in class 1."""
        y = self.labels[ids]
        return int((y == 0).sum()), int((y == 1).sum())


def _by_class(ids: np.ndarray, labels: np.ndarray) -> dict[int, np.ndarray]:
    """The ids of each class, in increasing order, so results never depend on the input order."""
    ids = np.sort(np.asarray(ids))
    return {c: ids[labels[ids] == c] for c in (0, 1)}


def _counts_with_natural_ratio(sizes: dict[int, int], total: int) -> dict[int, int]:
    """Split `total` between the classes in proportion to their sizes, rounding so the counts add up."""
    exact = {c: total * sizes[c] / sum(sizes.values()) for c in sizes}
    counts = {c: int(np.floor(v)) for c, v in exact.items()}
    # Give any leftover places to the class with the largest remainder.
    leftover = total - sum(counts.values())
    for c in sorted(exact, key=lambda c: exact[c] - counts[c], reverse=True)[:leftover]:
        counts[c] += 1
    return counts


def fixed_test_set(ids: np.ndarray, labels: np.ndarray, size: int, rng: np.random.Generator) -> LabelSplit:
    """Draw a test set of `size` ids in total, drawn within each class to keep the natural class ratio.

    Drawing within each class (a stratified split) keeps the share of each
    class in the test set the same as in the data, which average precision
    depends on. Every remaining id goes to the training pool.
    """
    groups = _by_class(ids, labels)
    counts = _counts_with_natural_ratio({c: len(g) for c, g in groups.items()}, size)
    test = np.concatenate([rng.permutation(groups[c])[:counts[c]] for c in (0, 1)])
    pool = np.setdiff1d(np.concatenate(list(groups.values())), test)
    return LabelSplit(test=np.sort(test), pool=pool, labels=labels)


def split_off_pilot_check_set(split: LabelSplit, rng: np.random.Generator,
                              share: float = PILOT_CHECK_SHARE) -> LabelSplit:
    """Set aside `share` of the pool, within each class, as the pilot check set.
    The returned split's pool is the remaining part, which the pilot uses as
    its full supervision. The main experiments use the original split.
    """
    groups = _by_class(split.pool, split.labels)
    check = np.concatenate([rng.permutation(g)[:int(round(share * len(g)))] for g in groups.values()])
    return replace(split, pool=np.setdiff1d(split.pool, check), check=np.sort(check))


def labeled_sets(split: LabelSplit, streams: list[np.random.Generator],
                 budgets: tuple[int, ...] = SMALL_BUDGETS) -> dict:
    """Draw one nested labeled set per random stream.
    The result is a dictionary. `sets[(draw, budget)]` holds the ids labeled
    for that draw and budget, and `sets["full"]` holds the whole pool. Within
    each draw, the ids of each class are shuffled once, and a budget of k
    labels per class takes the first k ids of each class. A larger budget
    therefore always contains the smaller ones.
    """
    groups = _by_class(split.pool, split.labels)
    largest = max(budgets)
    for c, g in groups.items():
        if len(g) < largest:
            raise ValueError(f"class {c} has only {len(g)} targets in the pool, fewer than the budget {largest}")
    sets: dict = {"full": split.pool.copy()}
    for draw, rng in enumerate(streams):
        order = {c: rng.permutation(g) for c, g in groups.items()}
        for k in budgets:
            sets[(draw, k)] = np.sort(np.concatenate([order[0][:k], order[1][:k]]))
    return sets


def check_split(split: LabelSplit) -> list[CheckResult]:
    """The test set, the pool and the pilot check set never share an id, and every id has a class."""
    parts = {"test": split.test, "pool": split.pool}
    if split.check is not None:
        parts["pilot check"] = split.check
    results = []
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = len(np.intersect1d(parts[a], parts[b]))
            results.append(CheckResult(f"{a} and {b} share no target", shared == 0, f"shared: {shared}"))
    ids = np.concatenate(list(parts.values()))
    has_class = bool(np.isin(split.labels[ids], (0, 1)).all())
    results.append(CheckResult("every test, pool and check target has class 0 or 1", has_class))
    counts = {name: split.class_counts(ids) for name, ids in parts.items()}
    results.append(CheckResult("targets per class", None,
                               ", ".join(f"{n}: {c[0]} / {c[1]}" for n, c in counts.items())))
    return results


def check_labeled_sets(sets: dict, split: LabelSplit, budgets: tuple[int, ...] = SMALL_BUDGETS) -> list[CheckResult]:
    """Every labeled set comes from the pool, has exactly its budget per class, and is nested."""
    draws = sorted({key[0] for key in sets if key != "full"})
    outside, wrong_size, not_nested = 0, 0, 0
    for draw in draws:
        for i, k in enumerate(budgets):
            ids = sets[(draw, k)]
            outside += int((~np.isin(ids, split.pool)).sum())
            wrong_size += split.class_counts(ids) != (k, k)
            if i > 0:
                not_nested += not np.isin(sets[(draw, budgets[i - 1])], ids).all()
    distinct = len({tuple(sets[(d, budgets[-1])]) for d in draws})
    return [
        CheckResult("every labeled set comes from the pool", outside == 0, f"ids outside the pool: {outside}"),
        CheckResult("every labeled set has exactly its budget in each class", wrong_size == 0,
                    f"sets with the wrong size: {wrong_size}"),
        CheckResult("each budget's set contains the smaller budget's set (nested)", not_nested == 0,
                    f"sets that are not nested: {not_nested}"),
        CheckResult("full supervision uses the whole pool", np.array_equal(np.sort(sets["full"]), np.sort(split.pool))),
        CheckResult("the labeled sets of different draws differ", distinct == len(draws),
                    f"distinct sets at {budgets[-1]} per class: {distinct} of {len(draws)}"),
    ]


def streams_for_labeled_sets(dataset: str, seed: int, distance: int = 0,
                             n_sets: int = LABELED_SETS_PER_BUDGET) -> list[np.random.Generator]:
    """One independent random stream per labeled set, named by dataset, seed, distance and draw."""
    return [random_stream("labeled sets", dataset, seed, distance, draw) for draw in range(n_sets)]


def synthetic_split(graph) -> LabelSplit:
    """The split of a synthetic graph: the generator already drew its test set and pool."""
    return LabelSplit(test=graph.test, pool=graph.pool, labels=graph.labels)