"""Tests for the label splits. Run with pytest"""

import numpy as np
import pytest

from timeworth.reproducibility import random_stream
from timeworth.splits import (LabelSplit, check_labeled_sets, check_split, fixed_test_set, labeled_sets,
                              split_off_pilot_check_set, streams_for_labeled_sets, synthetic_split)
from timeworth.synthetic import generate_graph


def all_pass(results):
    return all(r.passed is not False for r in results)


@pytest.fixture(scope="module")
def mooc_like():
    # 3,552 targets, 780 in class 1, like MOOC at the cutoff; ids are spread out like real node ids
    labels = np.full(10_000, -1)
    ids = np.random.default_rng(0).choice(10_000, 3552, replace=False)
    labels[ids[:780]] = 1
    labels[ids[780:]] = 0
    return ids, labels


def test_test_set_keeps_the_natural_ratio(mooc_like):
    ids, labels = mooc_like
    split = fixed_test_set(ids, labels, 1000, random_stream("test set", "mooc"))
    assert len(split.test) == 1000
    assert split.class_counts(split.test) == (780, 220)      # 22.0% of 1,000 is 219.6, rounded to 220
    assert len(split.test) + len(split.pool) == len(ids)
    assert all_pass(check_split(split))


def test_test_set_is_the_same_on_every_call(mooc_like):
    ids, labels = mooc_like
    a = fixed_test_set(ids, labels, 1000, random_stream("test set", "mooc"))
    b = fixed_test_set(ids[::-1], labels, 1000, random_stream("test set", "mooc"))  # input order does not matter
    assert np.array_equal(a.test, b.test)


def test_pilot_check_set(mooc_like):
    ids, labels = mooc_like
    split = fixed_test_set(ids, labels, 1000, random_stream("test set", "mooc"))
    pilot = split_off_pilot_check_set(split, random_stream("pilot check set", "mooc"))
    assert pilot.class_counts(pilot.check) == (398, 112)     # 20% of 1,992 and of 560
    assert len(pilot.pool) + len(pilot.check) == len(split.pool)
    assert all_pass(check_split(pilot))


def test_labeled_sets_are_nested_and_exact(mooc_like):
    ids, labels = mooc_like
    split = fixed_test_set(ids, labels, 1000, random_stream("test set", "mooc"))
    sets = labeled_sets(split, streams_for_labeled_sets("mooc", seed=10000))
    assert len([k for k in sets if k != "full"]) == 3 * 4
    assert all_pass(check_labeled_sets(sets, split))


def test_adding_a_draw_does_not_change_the_others(mooc_like):
    ids, labels = mooc_like
    split = fixed_test_set(ids, labels, 1000, random_stream("test set", "mooc"))
    three = labeled_sets(split, streams_for_labeled_sets("mooc", 10000, n_sets=3))
    four = labeled_sets(split, streams_for_labeled_sets("mooc", 10000, n_sets=4))
    for draw in range(3):
        for k in (1, 5, 20, 50):
            assert np.array_equal(three[(draw, k)], four[(draw, k)])


def test_synthetic_split():
    g = generate_graph(1, seed=0)
    split = synthetic_split(g)
    assert split.class_counts(split.test) == (500, 500) and split.class_counts(split.pool) == (500, 500)
    sets = labeled_sets(split, streams_for_labeled_sets("synthetic", seed=0, distance=1))
    assert all_pass(check_split(split)) and all_pass(check_labeled_sets(sets, split))


def test_checks_catch_problems(mooc_like):
    ids, labels = mooc_like
    split = fixed_test_set(ids, labels, 1000, random_stream("test set", "mooc"))
    leaky = LabelSplit(test=split.test, pool=np.union1d(split.pool, split.test[:3]), labels=labels)
    assert not all_pass(check_split(leaky))
    sets = labeled_sets(split, streams_for_labeled_sets("mooc", 10000))
    sets[(0, 5)] = sets[(0, 5)][1:]                                   # one label short
    sets[(1, 20)] = np.setdiff1d(sets[(1, 20)], sets[(1, 5)][:1])      # breaks nesting
    names = {r.name for r in check_labeled_sets(sets, split) if r.passed is False}
    assert "every labeled set has exactly its budget in each class" in names
    assert "each budget's set contains the smaller budget's set (nested)" in names


def test_too_small_pool_is_refused():
    labels = np.array([0] * 30 + [1] * 30)
    split = LabelSplit(test=np.array([], dtype=int), pool=np.arange(60), labels=labels)
    with pytest.raises(ValueError):
        labeled_sets(split, streams_for_labeled_sets("mooc", 0))
