"""Tests for the synthetic generator and its checks. Run with pytest"""

import dataclasses

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from timeworth.synthetic import (GeneratorSettings, generate_graph, load_graph,
                                 reference_scores, save_graph, to_temporal_data)
from timeworth.synthetic_checks import (assert_graph_ok, check_graph, check_own_meetings,
                                        check_padding, check_structure, check_tree)

DISTANCES = (0, 1, 2)


@pytest.fixture(scope="module")
def graphs():
    return {d: generate_graph(d, seed=0) for d in DISTANCES}


@pytest.mark.parametrize("d", DISTANCES)
def test_every_check_passes(graphs, d):
    results = assert_graph_ok(graphs[d])
    assert all(r.passed is not False for r in results)


def test_same_seed_gives_same_graph():
    a, b = generate_graph(1, seed=7), generate_graph(1, seed=7)
    for name in ("src", "dst", "t", "labels", "test", "pool"):
        assert np.array_equal(getattr(a, name), getattr(b, name))


def test_distances_draw_their_own_random_numbers(graphs):
    # With the default offset, distances 0 and 1 of the same seed get different class orders
    assert not np.array_equal(graphs[0].labels, graphs[1].labels)
    shared = GeneratorSettings(distance_seed_offset=0)
    assert np.array_equal(generate_graph(0, 0, shared).labels, generate_graph(1, 0, shared).labels)


def test_reference_reader_near_target():
    # Averaged over a few graphs, the rule that knows where the class is scores about 0.85
    scores = [roc_auc_score(g.labels, reference_scores(g))
              for g in (generate_graph(d, s) for d in DISTANCES for s in range(3))]
    assert 0.82 < np.mean(scores) < 0.88


def test_padding_check_fails_without_padding():
    # Without padding, a node's consecutive events can sit only a few positions apart
    g = generate_graph(0, seed=0, settings=GeneratorSettings(pad_per_slot=0))
    assert check_padding(g).passed is False


def test_own_meeting_check_fails_if_the_target_has_its_own_rhythm(graphs):
    g = dataclasses.replace(graphs[1], meet=graphs[1].meet.copy())
    g.meet[5, 0, 1] += 0.1  # move one of target 5's own meetings
    assert check_own_meetings(g).passed is False


def test_structure_checks_fail_if_an_event_is_removed(graphs):
    g = graphs[2]
    keep = np.ones(g.num_events, dtype=bool)
    keep[np.flatnonzero(g.spine_of == 3)[0]] = False  # drop one event of target 3's spine
    broken = dataclasses.replace(g, src=g.src[keep], dst=g.dst[keep], t=g.t[keep],
                                 slot=g.slot[keep], spine_of=g.spine_of[keep])
    assert check_tree(broken).passed is False
    assert check_structure(broken).passed is False


def test_save_and_load(tmp_path, graphs):
    path = tmp_path / "graph.npz"
    save_graph(graphs[1], str(path))
    loaded = load_graph(str(path))
    assert np.array_equal(loaded.t, graphs[1].t)
    assert loaded.settings == graphs[1].settings
    assert all(r.passed is not False for r in check_graph(loaded))


def test_temporal_data(graphs):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    data = to_temporal_data(graphs[0])
    assert data.num_events == graphs[0].num_events
    assert bool((data.t[1:] >= data.t[:-1]).all())  # TGN's batching assumes sorted events
    assert data.msg.shape == (graphs[0].num_events, 1) and float(data.msg.abs().sum()) == 0.0
