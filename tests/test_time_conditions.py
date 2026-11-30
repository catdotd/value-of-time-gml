"""Tests for the shared time conditions. Run with pytest"""

import pytest

torch = pytest.importorskip("torch")

from timeworth.time_conditions import (CONDITIONS, gap_since_previous, gap_to_cutoff_by_node,
                                       gap_to_cutoff_padded)

# Two nodes, a table of 4 sampled events each, oldest first. Node 0 has 3 real events and one padded
# place at the start (as DyGLib pads); node 1 has 4 real events
GAPS = torch.tensor([[0.0, 7.0, 4.5, 2.4],
                     [9.0, 6.0, 3.0, 1.0]])
VALID = torch.tensor([[False, True, True, True],
                      [True, True, True, True]])


def test_full_returns_the_input_unchanged():
    assert torch.equal(gap_to_cutoff_padded(GAPS, VALID, "full"), GAPS)
    assert torch.equal(gap_since_previous(GAPS, "full"), GAPS)


def test_order_gives_positions_from_the_most_recent():
    out = gap_to_cutoff_padded(GAPS, VALID, "order")
    assert out.tolist() == [[0.0, 3.0, 2.0, 1.0], [4.0, 3.0, 2.0, 1.0]]


def test_removed_gives_zeros():
    assert torch.count_nonzero(gap_to_cutoff_padded(GAPS, VALID, "removed")) == 0
    assert torch.count_nonzero(gap_since_previous(GAPS, "removed")) == 0


def test_order_gives_one_for_every_step():
    assert torch.equal(gap_since_previous(GAPS, "order"), torch.ones_like(GAPS))


def test_every_gap_is_zero_or_positive():
    for condition in CONDITIONS:
        assert (gap_to_cutoff_padded(GAPS, VALID, condition) >= 0).all()
        assert (gap_since_previous(GAPS, condition) >= 0).all()


def test_positions_never_exceed_the_number_sampled():
    gaps = torch.rand(50, 10) * 30
    valid = torch.rand(50, 10) > 0.3
    out = gap_to_cutoff_padded(gaps, valid, "order")
    assert out.max() <= 10
    assert torch.equal(out[valid].sort().values.unique(), torch.arange(1, int(out.max()) + 1, dtype=out.dtype))


def test_flat_list_matches_the_table():
    # The same sampled events as GAPS and VALID, given as a flat list in a shuffled order
    node = torch.tensor([0, 0, 0, 1, 1, 1, 1])
    event_order = torch.tensor([11, 15, 20, 3, 8, 12, 30])    # positions in the event stream
    gaps = torch.tensor([7.0, 4.5, 2.4, 9.0, 6.0, 3.0, 1.0])
    shuffle = torch.tensor([4, 0, 6, 2, 5, 1, 3])
    out = gap_to_cutoff_by_node(gaps[shuffle], node[shuffle], event_order[shuffle], "order")
    expected = torch.tensor([3.0, 2.0, 1.0, 4.0, 3.0, 2.0, 1.0])[shuffle]
    assert torch.equal(out, expected)


def test_ties_keep_the_event_stream_order():
    # Two events of node 0 share a timestamp (equal gaps); the later one in the stream is more recent
    out = gap_to_cutoff_by_node(torch.tensor([2.0, 2.0]), torch.tensor([0, 0]), torch.tensor([5, 9]), "order")
    assert out.tolist() == [2.0, 1.0]


def test_unknown_condition_is_refused():
    with pytest.raises(ValueError):
        gap_since_previous(GAPS, "shuffled")


def test_selective_removal_splits_events_into_own_and_beyond():
    from timeworth.time_conditions import own_events, selective_removal
    # Target 0 at layer 1 reads its events with 5 and 6; at layer 2, node 5's events with 7 and with 0 (an earlier
    # meeting with the target, which counts as one of the target's own events)
    src = torch.tensor([[0, 6], [5, 0]])
    dst = torch.tensor([[5, 0], [7, 5]])
    gaps = torch.tensor([[3.0, 1.0], [4.0, 2.0]])
    own = own_events(src, dst, torch.tensor([0, 0]))
    assert own.tolist() == [[True, True], [False, True]]
    assert selective_removal(gaps, own, "own").tolist() == [[0.0, 0.0], [4.0, 0.0]]
    assert selective_removal(gaps, own, "beyond").tolist() == [[3.0, 1.0], [0.0, 2.0]]
    # removing both groups is the removed condition; together the two groups cover every event exactly once
    both = selective_removal(selective_removal(gaps, own, "own"), own, "beyond")
    assert torch.count_nonzero(both) == 0
    with pytest.raises(ValueError):
        selective_removal(gaps, own, "everything")


def test_a_negative_gap_stops_the_run():
    with pytest.raises(ValueError):
        gap_since_previous(torch.tensor([1.0, -0.5]), "removed")
    # padded places of a DyGLib table are not checked only real events are
    assert gap_to_cutoff_padded(torch.tensor([[-3.0, 1.0]]), torch.tensor([[False, True]]), "full").shape == (1, 2)
