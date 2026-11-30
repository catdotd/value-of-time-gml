"""Tests for the training procedure. Run with pytest"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from test_tgat import hand_made

from timeworth.reproducibility import set_seed
from timeworth.training import (GUESS_LIMIT, LABEL_RULE, LinkScorer, StoppingRule, guess_level,
                                log_run, make_classifier, make_encoder, read_log, replacement_nodes,
                                train_on_labels, warm_up_pass)


def reference_stop_pass(losses, window=20, threshold=1e-4, patience=100):
    # reference_stop_pass implements the rule of StoppingRule (timeworth/training.py) in a second way. It
    # averages the losses over a moving window of 20 passes, and then it counts the passes without improvement.
    # The tests check that both versions stop at the same pass.
    smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
    best, since = np.inf, 0
    for i, loss in enumerate(smoothed):
        if loss < best - threshold:
            best, since = loss, 0
        else:
            since += 1
        if since >= patience:
            return i + window
    return None


@pytest.mark.parametrize("seed", range(5))
def test_stopping_rule_matches_a_second_version_of_it(seed):
    rng = np.random.default_rng(seed)
    losses = 1 / np.sqrt(np.arange(1, 3000)) + rng.normal(0, 0.002, 2999)  # a noisy loss that levels off
    rule = StoppingRule()
    stop = next((rule.passes for loss in losses if rule.update(loss)), None)
    assert stop == reference_stop_pass(losses)


def test_earliest_stop_is_pass_120():
    rule = StoppingRule()
    assert next(rule.passes for _ in range(1000) if rule.update(1.0)) == 120


def test_test_labels_never_enter_the_loss():
    data = hand_made()
    data.name = "synthetic"        # baselines read structural counts
    encoder = make_encoder(data, "features-only MLP")
    with pytest.raises(ValueError):
        train_on_labels(encoder, np.array([0, 2]), seed=0, max_passes=1)      # target 2 is in the test set
    with pytest.raises(ValueError):
        train_on_labels(encoder, np.array([0]), seed=0, eval_targets=np.array([0, 2]), max_passes=1)


def warm_up_once(data, model="TGAT", record=None):
    set_seed(0)
    encoder = make_encoder(data, model, num_layers=2)
    scorer = LinkScorer(encoder.out_channels)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(scorer.parameters()), lr=1e-4)
    return warm_up_pass(encoder, scorer, optimizer, torch.Generator().manual_seed(0), record=record)


@pytest.mark.parametrize("model", ["TGAT", "TGN", "GraphMixer"])
def test_warm_up_reads_no_labels(model):
    data = hand_made()
    first = warm_up_once(data, model)
    data.split.labels[:] = 1 - data.split.labels       # flip every label
    assert warm_up_once(data, model) == first


def test_padding_events_are_never_warm_up_examples_or_replacements():
    data = hand_made()
    data.padding[[1, 4]] = True      # pretend events 1 and 4 are padding
    record = []
    warm_up_once(data, "TGAT", record)
    examples = torch.cat([r["event positions"] for r in record]).tolist()
    replacements = torch.cat([r["made-up second nodes"] for r in record]).tolist()
    assert 1 not in examples and 4 not in examples and len(examples) == 5
    assert set(replacements) <= set(replacement_nodes(data).tolist())
    assert set(replacement_nodes(data).tolist()) == {1, 2, 3}     # second nodes of the real events


def test_label_loss_reaches_tgn_memory_update():
    data = hand_made()
    set_seed(0)
    encoder = make_encoder(data, "TGN")
    classifier = make_classifier(encoder)
    encoder.train()
    encoder.start_pass()
    z = encoder.represent(data.split.pool)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        classifier(z).view(-1), torch.as_tensor(data.split.labels[data.split.pool], dtype=torch.float32))
    loss.backward()
    gru = encoder.model.memory.gru
    assert gru.weight_ih.grad is not None and gru.weight_ih.grad.abs().sum() > 0


def test_stopping_quality_run_and_the_log(tmp_path):
    data = hand_made()
    data.name = "synthetic"   # baselines read structural counts
    encoder = make_encoder(data, "features-only MLP")
    result = train_on_labels(encoder, data.split.pool, seed=0, max_passes=2, continue_factor=3)
    assert result["stopping pass"] == 2 and result["passes in the longer run"] == math.ceil(3 * 2)
    assert "AUROC at the stop" in result and "AUROC at the end of the longer run" in result
    log_run(tmp_path / "runs.jsonl", {"model": "features-only MLP", "seed": 0, **result})
    record = read_log(tmp_path / "runs.jsonl")[0]
    assert record["stopping pass"] == 2 and "environment" in record and "process peak memory (MB)" in record


def test_run_script_logs_every_step(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_one.py"
    log = tmp_path / "runs.jsonl"
    subprocess.run([sys.executable, str(script), "--dataset", "synthetic", "--distance", "1", "--seed", "20000",
                    "--model", "GRU", "--budgets", "1,full", "--sets", "2", "--max-passes", "1", "--device", "cpu",
                    "--log", str(log)], check=True, capture_output=True)
    rows = [json.loads(line) for line in open(log)]
    assert rows[-1]["step"] == "setting finished" and rows[-1]["trainings logged"] == 3   # always the last line
    rows = rows[:-1]
    assert [(r["step"], r["budget"], r["labeled set"]) for r in rows] == [
        ("end to end", "full", 0), ("end to end", 1, 0), ("end to end", 1, 1)]
    assert all(r["scored on"] == "test set" and r["stopping pass"] == 1 for r in rows)
    assert len({r["attempt"] for r in rows}) == 1 and all(len(r["code fingerprint"]) == 12 for r in rows)


def test_pilot_stage1_runs_every_setting():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from pilot_stage1 import settings

    s = settings()
    assert len(s) == 32 and len({tuple(sorted(x.items())) for x in s}) == 32    # no setting twice
    tgat = {(x["layers"], x["distance"]) for x in s if x["model"] == "TGAT"}
    assert tgat == {(1, 0), (2, 1)}     # 3-layer TGAT gets the input check
    every = settings(include_three_layer_training=True)
    assert len(every) == 38               # with 3-layer TGAT training, when asked for
    assert {(x["layers"], x["distance"]) for x in every if x["model"] == "TGAT"} == {
        (1, 0), (2, 1), (3, 0), (3, 1), (3, 2)}
    from pilot_stage1 import input_checks
    assert len(input_checks()) == 18             # 3 distances, 2 conditions, 3 weight sets
    full = {(x["model"], x["distance"]) for x in s if x["condition"] == "full"}
    assert full == {("GRU", 1), ("GRU", 2), ("GraphMixer", 1), ("GraphMixer", 2)} | {
        (m, d) for m in ("features-only MLP", "GraphSAGE") for d in (0, 1, 2)}
    assert s[0]["model"] == "features-only MLP" and s[-1]["model"] == "TGAT"   # quickest first


def stop_of(rule, losses):
    return next((rule.passes for loss in losses if rule.update(loss)), None)


def test_the_loss_of_a_guess():
    assert guess_level(np.array([0, 1, 0, 1])) == pytest.approx(math.log(2))
    assert guess_level(np.array([0, 0, 0, 1])) == pytest.approx(-(0.25 * math.log(0.25) + 0.75 * math.log(0.75)))


@pytest.mark.parametrize("seed", range(5))
def test_training_on_labels_stops_where_the_warm_up_rule_does_once_the_loss_leaves_the_level_of_a_guess(seed):
    # A loss that starts at the level of a guess and falls, as when a model learns from the start
    rng = np.random.default_rng(seed)
    losses = math.log(2) / np.sqrt(np.arange(1, 3000) / 20 + 1) + rng.normal(0, 0.002, 2999)
    current = StoppingRule(math.log(2))
    assert stop_of(current, losses) == stop_of(StoppingRule(), losses) == reference_stop_pass(losses)
    assert current.left_guess_level_at is not None and not current.stopped_at_limit


def test_training_on_labels_waits_at_the_level_of_a_guess_and_stops_at_the_limit():
    rng = np.random.default_rng(0)
    flat = math.log(2) + rng.normal(0, 0.001, 6000)
    rule = StoppingRule(math.log(2))
    assert stop_of(rule, flat) == GUESS_LIMIT and rule.stopped_at_limit and rule.left_guess_level_at is None
    assert stop_of(StoppingRule(), flat) < 200    # the warm-up rule stops this loss early
    # The loss stays flat for 600 passes and then falls. The warm-up rule stops during the flat stretch, and the
    # rule of training on labels stops after the loss falls
    late = np.concatenate([math.log(2) + rng.normal(0, 0.001, 600), 0.5 + 0.19 * np.exp(-np.arange(3000) / 100)])
    current = StoppingRule(math.log(2))
    early, later = stop_of(StoppingRule(), late), stop_of(current, late)
    assert early < 600 < current.left_guess_level_at < later < GUESS_LIMIT


def test_the_warm_up_and_training_on_labels_each_get_their_own_stopping_rule(monkeypatch):
    import timeworth.training as training
    made = []
    original = training.StoppingRule

    class Watched(original):
        def __init__(self, *args, **kwargs):
            made.append((args, kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(training, "StoppingRule", Watched)
    data = hand_made()
    set_seed(0)
    encoder = make_encoder(data, "TGAT", num_layers=1)
    training.warm_up(encoder, 0, max_passes=1)
    assert made == [((), {})]      # the warm-up gets no loss of a guess
    labeled = data.split.pool[:2]
    result = training.train_on_labels(encoder, labeled, 0, max_passes=1)
    assert made[1] == ((guess_level(data.split.labels[labeled]),), {})
    assert result["label stopping rule"] == LABEL_RULE["label stopping rule"]
    assert result["loss of a guess"] == pytest.approx(guess_level(data.split.labels[labeled]))


def test_a_saved_stopping_rule_restores_exactly():
    from timeworth.training import _restore_rule, _rule_state
    # a state saved without a loss of a guess restores as the warm-up rule
    old = {"losses": [0.7] * 30, "best average": 0.7, "passes without improvement": 10}
    rule = _restore_rule(old)
    assert rule.guess_loss is None and not rule.at_guess_level()
    saved = StoppingRule(math.log(2))
    stop_of(saved, [0.7] * 50)
    again = _restore_rule(_rule_state(saved))
    assert (again.guess_loss, again.left_guess_level_at, again.best_average) == \
        (saved.guess_loss, saved.left_guess_level_at, saved.best_average)