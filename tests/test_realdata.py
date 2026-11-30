"""Tests for the real-data preparation, on tiny hand-made versions of MOOC
and DGraphFin. Run with pytest"""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from timeworth.realdata import (breadth_first_sample, check_dgraphfin_inputs, check_mooc_cutoff, check_subsample,
                                contact_type_categories, load_dgraphfin, load_mooc, load_subsample_ids,
                                make_subsample, mooc_events_before_cutoff, mooc_feature_inputs, mooc_targets,
                                reach_counts, save_subsample, standardize_features, subsample_from_ids)
from timeworth.reproducibility import random_stream
from timeworth.splits import check_split


@pytest.fixture
def tiny_mooc(tmp_path):
    # Time runs from 0 to 100, so the cutoff at three quarters of the span is 75
    rows = [  # student, item, time, state label (1 = dropout), then 4 features
        (0, 0, 10.0, 0, 1, 0, 0, 0), (0, 1, 20.0, 0, 3, 0, 0, 0),   # stays: label 0
        (1, 0, 10.0, 0, 0, 0, 0, 0), (1, 2, 80.0, 1, 0, 0, 0, 0),   # drops out after the cutoff: label 1
        (2, 1, 5.0, 0, 0, 0, 0, 0), (2, 1, 50.0, 1, 0, 0, 0, 0),    # dropped out before the cutoff: not a target
        (3, 2, 90.0, 0, 0, 0, 0, 0),                                 # no event before the cutoff: not a target
        (4, 0, 30.0, 0, 0, 0, 0, 0), (4, 2, 74.9, 0, 0, 0, 0, 0),   # stays: label 0
        (5, 1, 0.0, 0, 0, 0, 0, 0), (5, 0, 100.0, 1, 0, 0, 0, 0),   # drops out at the very end: label 1
    ]
    path = tmp_path / "mooc.csv"
    with open(path, "w") as f:
        f.write("user_id,item_id,timestamp,state_label,comma_separated_list_of_features\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    return load_mooc(path)


def test_mooc_targets_and_labels(tiny_mooc):
    targets = mooc_targets(tiny_mooc)
    assert targets.cutoff == 75.0
    assert targets.targets.tolist() == [0, 1, 4, 5]
    assert targets.labels[targets.targets].tolist() == [0, 1, 0, 1]
    assert targets.labels[[2, 3]].tolist() == [-1, -1]
    assert targets.events_before.tolist() == [2, 1, 2, 1]


def test_mooc_models_read_only_events_before_the_cutoff(tiny_mooc):
    targets = mooc_targets(tiny_mooc)
    events = mooc_events_before_cutoff(tiny_mooc, targets.cutoff)
    assert events.num_events == 8 and events.t.max() < 75.0
    assert events.dst.min() >= tiny_mooc.num_users   # items come after the students
    assert all(r.passed is not False for r in check_mooc_cutoff(tiny_mooc, targets, events))


def test_mooc_cutoff_check_catches_a_leak(tiny_mooc):
    targets = mooc_targets(tiny_mooc)
    leaky = mooc_events_before_cutoff(tiny_mooc, 200.0)    # reads every event, including after the cutoff
    names = {r.name for r in check_mooc_cutoff(tiny_mooc, targets, leaky) if r.passed is False}
    assert "every event the models read is strictly before the cutoff" in names


def test_mooc_feature_inputs(tiny_mooc):
    events = mooc_events_before_cutoff(tiny_mooc, mooc_targets(tiny_mooc).cutoff)
    inputs = mooc_feature_inputs(events)
    assert inputs.shape == (tiny_mooc.num_users + tiny_mooc.num_items, 5)
    assert inputs[0].tolist() == [2.0, 0.0, 0.0, 0.0, 2.0]    # student 0: features 1 and 3 averaged, 2 events
    assert inputs[3].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]     # student 3 has no event before the cutoff


@pytest.fixture
def tiny_dgraphfin(tmp_path):
    # Two separate groups of users: a chain 0-1-2-...-11 and a star around user 12 (users 13 to 19)
    edges = [(i, i + 1) for i in range(11)] + [(12, j) for j in range(13, 20)]
    y = np.array([0, 1, 2, 0, 3, 0, 0, 2, 0, 1, 0, 0, 0, 0, 3, 0, 1, 0, 0, 2])
    labeled = np.flatnonzero(np.isin(y, (0, 1)))
    arrays = dict(x=np.random.default_rng(0).normal(size=(20, 17)).astype(np.float32), y=y,
                  edge_index=np.array(edges), edge_timestamp=np.arange(1, len(edges) + 1)[::-1].copy(),
                  edge_type=np.arange(len(edges)) % 11 + 1, train_mask=labeled[::2], valid_mask=labeled[1::4],
                  test_mask=labeled[3::4])
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    path = tmp_path / "dgraphfin.npz.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("dgraphfin.npz", buffer.getvalue())
    return load_dgraphfin(path)


def test_breadth_first_sample_is_nested_and_complete(tiny_dgraphfin):
    small = breadth_first_sample(tiny_dgraphfin, 6, random_stream("subsample", "dgraphfin"))
    large = breadth_first_sample(tiny_dgraphfin, 15, random_stream("subsample", "dgraphfin"))
    assert len(small) == 6 and len(large) == 15 and len(set(large)) == 15
    assert np.array_equal(large[:6], small)      # a smaller subsample begins a larger one


def test_subsample(tiny_dgraphfin):
    sub = make_subsample(tiny_dgraphfin, 15)
    assert all(r.passed is not False for r in check_subsample(sub, 15))
    assert all(r.passed is not False for r in check_split(sub.split))
    # Every kept event joins two kept users in the full graph
    original = tiny_dgraphfin.edge_index
    kept = set(sub.original_id.tolist())
    expected = sum(1 for a, b in original if a in kept and b in kept)
    assert sub.events.num_events == expected


def test_reach_counts():
    # Target 0 meets 1 at time 5, and 1 met 2 at time 2: TGAT can read 1's history
    # Target 10 meets 11 at time 1, and 11 meets 12 only later, at time 3: TGAT cannot read it
    src = np.array([0, 1, 10, 11, 2])
    dst = np.array([1, 2, 11, 12, 3])
    t = np.array([5.0, 2.0, 1.0, 3.0, 1.0])
    table = reach_counts(src, dst, t, np.array([0, 10])).set_index("Targets with").Count
    assert table.iloc[0] == 2     # both have events
    assert table.iloc[1] == 2     # both have a neighbor that met someone else
    assert table.iloc[2] == 1     # only target 0's neighbor met someone else first


def test_contact_types_become_11_categories():
    categories = contact_type_categories(np.array([1, 7, 11]))
    assert categories.shape == (3, 11)
    assert categories.sum(axis=1).tolist() == [1, 1, 1]
    assert categories.argmax(axis=1).tolist() == [0, 6, 10]       # type k sits in column k - 1
    with pytest.raises(ValueError):
        contact_type_categories(np.array([0, 3]))      # there is no type 0 in this copy


def test_standardize_features():
    x = np.array([[1.0, 5.0, 2.0], [3.0, 5.0, 4.0], [5.0, 5.0, 9.0]])
    z, mean, std = standardize_features(x)
    assert np.allclose(z.mean(axis=0), 0) and np.allclose(z[:, [0, 2]].std(axis=0), 1)
    assert mean.tolist()[0] == 3.0 and std[1] == 0.0
    assert (z[:, 1] == 0).all()      # a constant feature becomes 0, not a division by zero


def test_subsample_inputs_and_saving(tiny_dgraphfin, tmp_path):
    sub = make_subsample(tiny_dgraphfin, 15)
    assert all(r.passed is not False for r in check_dgraphfin_inputs(tiny_dgraphfin, sub))
    assert sub.events.features.shape == (sub.events.num_events, 11)
    # every event's category matches its contact type in the full graph
    original = {(a, b): k for (a, b), k in zip(tiny_dgraphfin.edge_index.tolist(), tiny_dgraphfin.edge_type)}
    for s_, d_, row in zip(sub.events.src, sub.events.dst, sub.events.features):
        assert row.argmax() + 1 == original[(sub.original_id[s_], sub.original_id[d_])]
    # the saved list of users rebuilds the same subsample
    path = tmp_path / "subsample.npz"
    save_subsample(sub, path)
    again = subsample_from_ids(tiny_dgraphfin, load_subsample_ids(path))
    assert np.array_equal(again.original_id, sub.original_id)
    assert np.array_equal(again.events.src, sub.events.src) and np.array_equal(again.x, sub.x)
