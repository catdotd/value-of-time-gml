"""Tests for TGN, GraphMixer and the baselines. Run with pytest"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from test_tgat import hand_made  #(the seven-event graph worked out by hand)

from timeworth.baselines import (GRUBaseline, own_event_sequences, static_edge_index,
                                 structural_inputs)
from timeworth.graphmixer import make_graphmixer
from timeworth.tgn import check_memory_up_to_date, last_event_time, make_tgn
from timeworth.time_conditions import gap_since_previous, gap_to_cutoff_by_node

CONDITIONS = ("full", "order", "removed")


def run_tgn(data, condition, batch_size=2):
    # Feed the stream in small batches, then represent nodes 0 and 1 at the query time, recording every gap
    torch.manual_seed(0)
    model = make_tgn(data, condition)
    model.eval()
    model.memory.gap_log, model.embedding.gap_log = [], []
    with torch.no_grad():
        model.process_all(batch_size=batch_size)
        model.embed(torch.tensor([0, 1]), torch.full((2,), data.query_time))
    return model


def test_tgn_memory_keeps_fractional_times():
    data = hand_made()
    model = run_tgn(data, "full")
    expected = torch.as_tensor(last_event_time(data), dtype=torch.float32)
    assert torch.equal(model.memory.last_update, expected)            # 0.3 stays 0.3, not 0
    assert check_memory_up_to_date(model, data).passed


def _memory_on(events, n_nodes, clear=True, training=False):
    # Feed a stream to a fresh TGN memory in batches of 200, then read every node's memory
    from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator
    from timeworth.tgn import TimedTGNMemory
    torch.manual_seed(0)
    memory = TimedTGNMemory(n_nodes, 4, 16, 16, message_module=IdentityMessage(4, 16, 16),
                            aggregator_module=LastAggregator())
    if not clear:
        memory._clear_messages = lambda n_id: None    # PyG's behavior: messages are never cleared
    memory.train(training)
    memory.reset_state()
    memory.gap_log = []
    src, dst, t = events
    with torch.no_grad():
        for start in range(0, len(src), 200):
            memory.update_state(src[start:start + 200], dst[start:start + 200], t[start:start + 200],
                                torch.zeros(len(src[start:start + 200]), 4))
        z, last = memory(torch.arange(n_nodes))
    return z, last, torch.cat([g[0] for g in memory.gap_log])


def _stream(both_sides: bool, n=300, events=6000, seed=0):
    rng = np.random.default_rng(seed)
    if both_sides:   # any node can be first or second, as on DGraphFin
        src, dst = rng.integers(0, n, events), rng.integers(0, n, events)
    else:      # students and items, as on MOOC
        src, dst = rng.integers(0, n - 50, events), rng.integers(n - 50, n, events)
    t = np.sort(rng.random(events) * 1000)
    return torch.tensor(src), torch.tensor(dst), torch.tensor(t, dtype=torch.float32)


@pytest.mark.parametrize("training", [False, True])
def test_tgn_uses_each_message_once(training):
    # Nodes on both sides of their events: every event's two messages update the memory once, never again,
    # so the time since a node's previous update is never negative (PyG's own store reuses old messages)
    events = _stream(both_sides=True)
    _, _, gaps = _memory_on(events, 300, training=training)
    assert (gaps >= 0).all()
    if not training:
        assert len(gaps) == 2 * len(events[0])        # two messages per event, each read once
    with pytest.raises(ValueError, match="negative time gap"):  # without the change, old messages come back
        _memory_on(events, 300, clear=False, training=training)


@pytest.mark.parametrize("training", [False, True])
def test_tgn_change_alters_nothing_when_nodes_stay_on_one_side(training):
    # On a stream like MOOC's, where every node is always on the same side, the memory is exactly PyG's
    events = _stream(both_sides=False)
    new, old = _memory_on(events, 300, training=training), _memory_on(events, 300, clear=False, training=training)
    assert torch.equal(new[0], old[0]) and torch.equal(new[1], old[1])


def test_tgn_memory_check_catches_unread_events():
    data = hand_made()
    model = make_tgn(data)
    model.eval()
    with torch.no_grad():
        model.process(0, 4)       # the last three events are never read
    assert not check_memory_up_to_date(model, data).passed


@pytest.mark.parametrize("condition", CONDITIONS)
def test_tgn_time_conditions_change_only_the_gaps(condition):
    data = hand_made()
    full, other = run_tgn(data, "full"), run_tgn(data, condition)
    # Same recent events stored, in the same order, under every condition
    assert torch.equal(full.neighbor_loader.e_id, other.neighbor_loader.e_id)
    stored = full.neighbor_loader.e_id >= 0                           # places without an event hold no neighbor
    assert torch.equal(full.neighbor_loader.neighbors[stored], other.neighbor_loader.neighbors[stored])
    # the memory's gaps: the shared function of the real gaps, never negative
    for (real, read), (real_full, _) in zip(other.memory.gap_log, full.memory.gap_log):
        assert torch.equal(real, real_full)
        assert torch.equal(read, gap_since_previous(real, condition)) and (read >= 0).all()
    # the attention layer's gaps: the same events, and the shared function of their real gaps
    for (center, e_id, real, read), (_, e_id_full, _, _) in zip(other.embedding.gap_log, full.embedding.gap_log):
        assert torch.equal(e_id, e_id_full)
        assert torch.equal(read, gap_to_cutoff_by_node(real, center, e_id, condition)) and (read >= 0).all()
        if condition == "order":
            assert set(read.tolist()) <= set(range(1, 11))


def test_tgn_attention_reads_the_gap_to_the_moment_of_the_representation():
    data = hand_made()
    model = run_tgn(data, "full")
    center, e_id, real, _ = model.embedding.gap_log[-1]
    event_time = data.events.t.numpy()[e_id.numpy()]
    assert np.allclose(real.numpy(), data.query_time - event_time)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_graphmixer_reads_events_strictly_before_and_changes_only_the_gaps(condition):
    data = hand_made()
    logs = {}
    for c in ("full", condition):
        model = make_graphmixer(data, c)
        model.eval()
        model.link_encoder.gap_log = []
        with torch.no_grad():
            model(np.array([0, 2]), np.array([1.0, 0.3]))
        logs[c] = model.link_encoder.gap_log[0]
    center, e_id, real, read = logs[condition]
    assert torch.equal(e_id, logs["full"][1])     # the same events in every condition
    # Node 2 at time 0.3 reads events 4, 1 and 0, most recent first; event 5, at 0.3 itself, is not read
    assert e_id[center == 1].tolist() == [4, 1, 0]
    assert torch.equal(read, gap_to_cutoff_by_node(real, center, e_id, condition)) and (read >= 0).all()


@pytest.mark.parametrize("condition", CONDITIONS)
def test_gru_gaps(condition):
    data = hand_made()
    model = GRUBaseline(data, condition)
    model.eval()
    model.gap_log = []
    sequences = own_event_sequences(data, np.array([0]))
    assert sequences[0].tolist() == [0, 2, 5, 6]     # the target's own events, in order
    with torch.no_grad():
        model(sequences)
    real, read = model.gap_log[0]
    assert np.allclose(real.numpy(), [0.02, 0.08, 0.2, 0.0])       # the first gap counts from time 0
    assert torch.equal(read, gap_since_previous(real, condition))


def test_static_graph_and_structural_inputs():
    data = hand_made()
    edges = static_edge_index(data)
    pairs = {tuple(sorted(p)) for p in edges.T.tolist()}
    assert pairs == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)}   # the two meetings of 0 and 2 become one edge
    assert edges.shape[1] == 12             # each edge in both directions
    counts = structural_inputs(data)
    assert counts[0, :4].tolist() == [3, 4, 3, 3.0]   # node 0: 3 neighbors, 4 events


def test_structural_inputs_match_the_generator_counts():
    from timeworth.pipeline import synthetic_graph_data
    from timeworth.synthetic import generate_graph, structural_counts

    g = generate_graph(0, 20000)
    assert np.array_equal(structural_inputs(synthetic_graph_data(g))[g.target_node], structural_counts(g))
