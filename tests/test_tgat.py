"""Tests for the PyG data pipeline and the TGAT adapter. Run with pytest"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from timeworth.pipeline import GraphData, _temporal_data, load_mooc_pyg, mooc_graph_data
from timeworth.realdata import load_mooc
from timeworth.splits import LabelSplit
from timeworth.tgat import build_sampler, embed, make_tgat, sampled_events
from timeworth.time_conditions import gap_to_cutoff_padded

# A hand-made graph of seven events between nodes 0 to 3 (PyG numbering), in time order
#    event 0: 0-2 at 0.02   an early meeting of the target 0 with node 2
#    event 1: 1-2 at 0.05
#    event 2: 0-1 at 0.1    the target meets node 1
#    event 3: 1-3 at 0.1    same time as event 2
#    event 4: 2-3 at 0.2
#    event 5: 0-2 at 0.3    the target meets node 2 again
#    event 6: 0-3 at 0.3    same time as event 5
EVENTS = [(0, 2, 0.02), (1, 2, 0.05), (0, 1, 0.1), (1, 3, 0.1), (2, 3, 0.2), (0, 2, 0.3), (0, 3, 0.3)]


def hand_made(query_time=1.0) -> GraphData:
    src, dst, t = (np.array(c) for c in zip(*EVENTS))
    labels = np.array([0, 1, 0, 1])
    return GraphData(name="hand-made", events=_temporal_data(src, dst, t, np.zeros((len(t), 1))),
                     node_features=np.zeros((4, 1), dtype=np.float32), target_node=np.arange(4),
                     split=LabelSplit(test=np.array([2, 3]), pool=np.array([0, 1]), labels=labels),
                     query_time=query_time, padding=np.zeros(len(t), dtype=bool))


def test_sampler_matches_the_events_worked_out_by_hand():
    sampler = build_sampler(hand_made())
    # Layer 1: the target's events strictly before 1.0, oldest first, padded at the front with 0
    ids, edges, times = sampler.get_historical_neighbors(np.array([1]), np.array([1.0]), 6)
    assert ids.tolist() == [[0, 0, 3, 2, 3, 4]]        # DyGLib ids: PyG node + 1
    assert edges.tolist() == [[0, 0, 1, 3, 6, 7]]      # DyGLib edge ids: event position + 1
    assert times.tolist() == [[0, 0, 0.02, 0.1, 0.3, 0.3]]
    # Layer 2: each neighbor's events strictly before the time it met the target
    ids, edges, _ = sampler.get_historical_neighbors(np.array([2, 3, 4]), np.array([0.1, 0.3, 0.3]), 3)
    assert ids.tolist() == [[0, 0, 3],     # node 1 before 0.1: only event 1 (events 2 and 3 are at 0.1)
                            [1, 2, 4],     # node 2 before 0.3: events 0, 1 and 4 (event 0 is the target)
                            [0, 2, 3]]     # node 3 before 0.3: events 3 and 4
    assert edges.tolist() == [[0, 0, 2], [1, 2, 5], [0, 4, 5]]


def test_sampled_times_are_not_rounded_into_the_future():
    # 0.1 rounded to float32 is 0.10000000149, just above 0.1. If the sampled time were rounded, node 1's
    # history "before 0.1" would include the events at 0.1, among them the meeting with the target itself
    sampler = build_sampler(hand_made())
    _, _, times = sampler.get_historical_neighbors(np.array([1]), np.array([1.0]), 6)
    assert times.dtype == np.float64
    assert sampled_events(sampler, node=0, time=1.0, num_layers=2) == {0, 1, 2, 3, 4, 5, 6}
    ids, _, _ = sampler.get_historical_neighbors(np.array([2]), times[:, 3], 3)
    assert ids.tolist() == [[0, 0, 3]]


@pytest.mark.parametrize("condition", ["full", "order", "removed"])
def test_time_conditions_change_only_the_gaps(condition):
    data = hand_made()
    logs = {}
    for c in ("full", condition):
        model = make_tgat(data, num_layers=2, time_condition=c)
        model.eval()
        model.gap_log = []
        embed(model, np.array([0, 1]), data.query_time)
        logs[c] = model.gap_log
    for full, other in zip(logs["full"], logs[condition]):
        assert np.array_equal(full[2], other[2])           # the same neighbors are sampled in every condition
        layer, _, neighbors, real_gaps, gaps = other
        valid = torch.from_numpy(neighbors != 0)
        assert torch.equal(gaps, gap_to_cutoff_padded(real_gaps, valid, condition))   # the shared function
        assert (gaps[valid] >= 0).all()    # no negative gap
        if condition == "order":
            assert set(gaps[valid].tolist()) <= set(range(1, 11))
        if condition == "removed":
            assert torch.count_nonzero(gaps) == 0


def test_selective_removal_inside_tgat():
    data = hand_made()
    model = make_tgat(data, num_layers=2, removed_group="own")
    model.eval()
    model.gap_log = []
    embed(model, np.array([0]), data.query_time)
    by_layer = {layer: (nodes, neighbors, real, gaps) for layer, nodes, neighbors, real, gaps in model.gap_log}
    # The top layer reads the target's own events: all of them lose their time
    nodes, neighbors, real, gaps = by_layer[2]
    assert torch.count_nonzero(gaps[torch.from_numpy(neighbors != 0)]) == 0
    # The layer below reads the neighbors' histories. Node 2's history holds its early meeting with the
    # target (event 0, an own event), which loses its time, and its events with others, which keep it.
    nodes, neighbors, real, gaps = by_layer[1]
    row = np.flatnonzero(nodes == 3)[-1]       # DyGLib id of PyG node 2, read at time 0.3
    own = neighbors[row] == 1                 # DyGLib id of the target
    assert own.any() and (gaps[row][torch.from_numpy(own)] == 0).all()
    keep = (neighbors[row] != 0) & ~own
    assert torch.equal(gaps[row][torch.from_numpy(keep)], real[row][torch.from_numpy(keep)])


def test_removed_time_gives_the_same_output_for_targets_that_differ_only_in_timing():
    # Two copies of one small structure with different times. With zero features and time removed,
    # TGAT receives the same input for both targets, so it must give them the same representation
    a = [(0, 1, 1.0), (1, 2, 0.5), (0, 3, 2.0)]
    b = [(4, 5, 1.7), (5, 6, 0.1), (4, 7, 2.9)]
    src, dst, t = (np.array(c) for c in zip(*sorted(a + b, key=lambda e: e[2])))
    data = GraphData(name="pair", events=_temporal_data(src, dst, t, np.zeros((len(t), 1))),
                     node_features=np.zeros((8, 1), dtype=np.float32), target_node=np.array([0, 4]),
                     split=LabelSplit(test=np.array([0]), pool=np.array([1]), labels=np.array([0, 1])),
                     query_time=3.0, padding=np.zeros(len(t), dtype=bool))
    torch.manual_seed(0)
    for condition, same in (("removed", True), ("order", True), ("full", False)):
        model = make_tgat(data, num_layers=2, time_condition=condition)
        model.eval()
        with torch.no_grad():
            out = embed(model, np.array([0, 4]), 3.0)
        assert torch.allclose(out[0], out[1], atol=1e-6) == same, condition


def test_mooc_through_jodie_dataset_matches_our_reader(tmp_path):
    rows = [(0, 0, 10, 0, 1, 0, 0, 0), (1, 0, 10, 0, 0, 0, 0, 0), (0, 1, 20, 0, 3, 0, 0, 0),
            (1, 2, 80, 1, 0, 0, 0, 0), (2, 1, 5, 0, 0, 0, 0, 0), (2, 1, 100, 1, 0, 0, 0, 0)]
    raw = tmp_path / "mooc" / "raw"
    raw.mkdir(parents=True)
    with open(raw / "mooc.csv", "w") as f:
        f.write("user_id,item_id,timestamp,state_label,comma_separated_list_of_features\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")
    ours, pyg = load_mooc(raw / "mooc.csv"), load_mooc_pyg(tmp_path)
    for name in ("users", "items", "t", "state", "features"):
        assert np.array_equal(getattr(ours, name), getattr(pyg, name)), name
    data = mooc_graph_data(pyg, test_size=2)
    assert data.num_events == 4 and float(data.events.t.max()) < data.query_time


def test_dyglib_sampler_reaches_the_signal_only_at_the_minimum_depth():
    from timeworth.pipeline import synthetic_graph_data
    from timeworth.synthetic import generate_graph
    from timeworth.tgat import check_sampler_reaches_signal

    g = generate_graph(1, 20000)
    data = synthetic_graph_data(g)
    assert check_sampler_reaches_signal(g, data).passed    # 2 layers at distance 1
    assert not check_sampler_reaches_signal(g, data, num_layers=1).passed  # 1 layer cannot reach it
