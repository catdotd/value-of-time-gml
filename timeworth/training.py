"""Trains every model in the same way and records each finished training in the run log.

Every model is trained in the same way, so differences between models come
from the models and not from how they were trained. The optimizer is Adam, a
common choice for neural networks. Its learning rate, the size of each
correction to the weights, is 0.0001. Examples are read in batches of 200,
and the weights are corrected after every batch. The models
use dropout of 0.1. During training, dropout sets a random 10% of the values
inside the network to 0 at each step, which keeps the model from relying too
much on any single value.

A run has up to three steps.

1. Warm-up, for the temporal models (TGAT, TGN and GraphMixer). The model
   learns to tell real events from made-up ones, using the events and no
   label. Each real event is paired with a made-up event that has the same
   first node and a second node drawn at random, and the model should score
   the real event higher. PyTorch Geometric's TGN example trains on this
   link prediction. The padding events of the synthetic
   graphs stay in the event stream but are never used as examples, and
   padding nodes are never drawn.
2. Frozen comparison, for the temporal models. The warmed-up model is kept
   fixed ("frozen"), and only a small classifier on top of it learns from the
   labels.
3. End-to-end training. Starting again from the warmed-up weights, the labels
   train the model and the classifier together. The baselines skip steps 1
   and 2 and start here.

The model's error on the training examples is called its loss. Training stops
when the average loss over the last 20 passes has not improved by at least
0.0001 for 100 passes in a row. Training on labels (steps 2 and 3) adds one
condition. It does not stop while its loss is still at the level of a guess,
which is the loss of giving every labeled target the same prediction. That
wait has a limit of 5,000 passes (see `StoppingRule`). The warm-up uses the
rule without this condition. The model is scored at the pass where training
stops.

For TGN, a pass first replays the whole event stream, because its memory has
to read the events again, and then reads the labeled targets. TGAT,
GraphMixer and the baselines keep nothing between events. They read each
target's history directly when it is needed. For them, a pass reads only the
labeled targets, because replaying the stream would change nothing.
"""

from __future__ import annotations

import copy
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor

from . import graphmixer as gm, runs, tgat, tgn
from .baselines import FeatureMLP, GRUBaseline, StaticGraphSAGE, baseline_inputs, own_event_sequences, static_edge_index
from .dyglib.modules import MLPClassifier
from .pipeline import MODEL_SIZE, GraphData
from .reproducibility import environment, set_seed

LEARNING_RATE = 0.0001
BATCH_SIZE = 200
STOP_WINDOW = 20           # the loss is averaged over this many passes ...
STOP_IMPROVEMENT = 0.0001  # ... and must improve by at least this much ...
STOP_PATIENCE = 100        # ... at least once in this many passes, or training stops.
GUESS_MARGIN = 0.01        # in training on labels, the average must fall 1% below the loss of a guess ...
GUESS_LIMIT = 5000         # ... or training stops at this pass.

# Every logged training on labels records the stopping rule it used (runs.LABEL_RULE), and the results count
# only the lines that carry this record.
LABEL_RULE = runs.LABEL_RULE


class StoppingRule:
    """Decides after each pass if training can stop there.

    After every pass, `update` receives that pass's loss. Once there are 20
    losses, it averages the last 20. The first average becomes the best so
    far. A later average that beats the best by at least 0.0001 becomes the
    new best and resets the count of passes without improvement. Any other
    average adds one to that count. When the count reaches 100, training
    stops, so the earliest possible stop is pass 120. A code test checks this
    rule against a separate version of it written in a different way. The
    warm-up uses the rule as it is.

    Training on labels also passes `guess_loss`, the loss of the best guess
    that ignores the input. That guess gives every labeled target the share of
    class 1 among the labeled targets as its prediction (see `guess_level`).
    With `guess_loss`, training does not stop while the 20-pass average is
    above 99% of that loss, because a model at that level has not learned
    anything yet. If the average never falls below it, training stops at pass
    5,000. Once the average falls below it, the rule above applies, with the
    count it has kept from the start. A training that leaves the level of a
    guess before the rule above would have stopped it therefore ends at
    exactly the same pass (a code test checks this).
    """

    def __init__(self, guess_loss: float | None = None):
        self.losses: list[float] = []
        self.best_average = math.inf
        self.passes_without_improvement = 0
        self.guess_loss = guess_loss
        self.left_guess_level_at: int | None = None
        self.stopped_at_limit = False

    def at_guess_level(self) -> bool:
        return self.guess_loss is not None and self.left_guess_level_at is None

    def update(self, loss: float) -> bool:
        """Records one pass's loss, and returns True when training should stop at this pass."""
        self.losses.append(float(loss))
        if len(self.losses) < STOP_WINDOW:
            return False
        average = float(np.mean(self.losses[-STOP_WINDOW:]))
        if self.at_guess_level() and average < (1 - GUESS_MARGIN) * self.guess_loss:
            self.left_guess_level_at = self.passes
        if average < self.best_average - STOP_IMPROVEMENT:
            self.best_average = average
            self.passes_without_improvement = 0
        else:
            self.passes_without_improvement += 1
        if self.at_guess_level():
            self.stopped_at_limit = self.passes >= GUESS_LIMIT
            return self.stopped_at_limit
        return self.passes_without_improvement >= STOP_PATIENCE

    @property
    def passes(self) -> int:
        return len(self.losses)


# Wrappers that give every model the same calls
# The models read their inputs in different ways, so each model gets a small
# wrapper, called an encoder. Every encoder has represent(targets), which gives
# one vector per target at the query time. TGAT and GraphMixer also have
# embed_nodes(nodes, times), which gives one vector per node at the given times
# and which their warm-up uses. TGN's warm-up calls TGN's own model directly

class Encoder(torch.nn.Module):
    """The base class of every wrapper."""

    name = "model"
    temporal = True         # temporal models are warmed up; the baselines are not
    replays_stream = False   # true for TGN, whose memory must read the event stream on every pass

    def __init__(self, data: GraphData, device):
        super().__init__()
        self.data = data
        self.device_ = torch.device(device)

    def start_pass(self):
        """Prepares to read the labeled targets. Only TGN does anything here, by replaying the events."""

    def represent(self, targets: np.ndarray) -> Tensor:
        raise NotImplementedError

    def embed_nodes(self, nodes: np.ndarray, times: np.ndarray) -> Tensor:
        raise NotImplementedError


class TGATEncoder(Encoder):
    def __init__(self, data, num_layers, time_condition="full", removed_group=None, device="cpu", num_neighbors=10):
        super().__init__(data, device)
        self.name = f"TGAT, {num_layers} layer{'s' if num_layers > 1 else ''}"
        self.model = tgat.make_tgat(data, num_layers, time_condition, removed_group, device=device,
                                    num_neighbors=num_neighbors)
        self.out_channels = MODEL_SIZE

    def represent(self, targets):
        return tgat.embed(self.model, self.data.target_node[np.asarray(targets)], self.data.query_time)

    def embed_nodes(self, nodes, times):
        return tgat.embed(self.model, nodes, times)


class GraphMixerEncoder(Encoder):
    name = "GraphMixer"

    def __init__(self, data, time_condition="full", device="cpu", num_neighbors=10):
        super().__init__(data, device)
        self.model = gm.make_graphmixer(data, time_condition, device=device, num_neighbors=num_neighbors)
        self.out_channels = self.model.out_channels

    def represent(self, targets):
        return self.model(self.data.target_node[np.asarray(targets)], self.data.query_time)

    def embed_nodes(self, nodes, times):
        return self.model(nodes, times)


class TGNEncoder(Encoder):
    name = "TGN"
    replays_stream = True

    def __init__(self, data, time_condition="full", device="cpu", num_neighbors=10):
        super().__init__(data, device)
        self.model = tgn.make_tgn(data, time_condition, device, num_neighbors=num_neighbors)
        self.out_channels = MODEL_SIZE

    def start_pass(self):
        # Empty the memory and let it read the whole event stream again. No weight is corrected during this
        # replay, so torch.no_grad tells PyTorch not to record what a correction would need, which saves time
        # and memory. In training mode, TGN holds each node's last event until the node is read next. When the
        # labeled targets are read, that held event goes through the memory's update, so the label loss still
        # reaches the weights that update the memory (a code test checks this)
        self.model.reset_state()
        with torch.no_grad():
            self.model.process_all()

    def represent(self, targets):
        nodes = torch.as_tensor(self.data.target_node[np.asarray(targets)], dtype=torch.long)
        return self.model.embed(nodes, torch.full((len(nodes),), self.data.query_time))


class BaselineEncoder(Encoder):
    temporal = False

    def __init__(self, data, kind, time_condition="full", device="cpu"):
        super().__init__(data, device)
        self.name = kind
        self.out_channels = MODEL_SIZE
        if kind == "GRU":
            self.model = GRUBaseline(data, time_condition, device)
        elif kind in ("features-only MLP", "GraphSAGE"):
            self.x = torch.as_tensor(baseline_inputs(data), dtype=torch.float32, device=self.device_)
            self.edges = static_edge_index(data).to(self.device_)
            network = FeatureMLP if kind == "features-only MLP" else StaticGraphSAGE
            self.model = network(self.x.shape[1]).to(self.device_)
        else:
            raise ValueError(f"unknown baseline {kind!r}")

    def represent(self, targets):
        nodes = self.data.target_node[np.asarray(targets)]
        if self.name == "GRU":
            return self.model(own_event_sequences(self.data, nodes))

        # MLP and GraphSAGE compute every node at once, because GraphSAGE needs the neighbors' inputs too
        # They then keep the rows of the requested targets
        everyone = self.model(self.x) if self.name == "features-only MLP" else self.model(self.x, self.edges)
        return everyone[torch.as_tensor(nodes, device=self.device_)]


def make_encoder(data: GraphData, model: str, time_condition: str = "full", num_layers: int | None = None,
                 removed_group: str | None = None, device="cpu", num_neighbors: int = 10) -> Encoder:
    """Builds a model from its name: 'TGAT', 'TGN', 'GraphMixer', 'GRU', 'features-only MLP' or 'GraphSAGE'"""
    if model == "TGAT":
        return TGATEncoder(data, num_layers, time_condition, removed_group, device, num_neighbors)
    if model == "TGN":
        return TGNEncoder(data, time_condition, device, num_neighbors)
    if model == "GraphMixer":
        return GraphMixerEncoder(data, time_condition, device, num_neighbors)
    return BaselineEncoder(data, model, time_condition, device)


class LinkScorer(torch.nn.Module):
    """Scores how likely an event between two nodes is, from the two nodes' vectors. Only the warm-up uses it.
    It copies the link scorer of PyTorch Geometric's TGN example. Each vector
    goes through its own linear layer, the two results are added, and a last
    layer turns the sum into one number.
    """

    def __init__(self, size: int):
        super().__init__()
        self.first_node = torch.nn.Linear(size, size)
        self.second_node = torch.nn.Linear(size, size)
        self.final = torch.nn.Linear(size, 1)

    def forward(self, z_first, z_second):
        return self.final((self.first_node(z_first) + self.second_node(z_second)).relu())


def make_classifier(encoder: Encoder) -> torch.nn.Module:
    """Builds the classifier that turns a target's vector into a score, DyGLib's two-layer MLPClassifier.

    The classifier uses dropout of 0.1. The score can be any number, and a
    larger score means "more likely class 1". AUROC and average precision use
    only the order of the scores.
    """
    return MLPClassifier(encoder.out_channels, dropout=0.1).to(encoder.device_)


# The loss measures how far a score is from the right answer to a yes-or-no question. It is the usual binary
# cross-entropy loss, computed from raw scores by PyTorch's BCEWithLogitsLoss. The loss is small when class-1
# examples get high scores and class-0 examples get low ones
LOSS = torch.nn.BCEWithLogitsLoss()


# Step 1: warm-up
def replacement_nodes(data: GraphData) -> np.ndarray:
    """Returns the nodes that a made-up event's second node is drawn from, the second nodes of all real events.
    PyTorch Geometric's TGN example draws them from the range of second-node
    ids. On MOOC, those ids are the course items. Taking the second nodes of
    real (not padding) events does the same on MOOC, and it leaves out the
    padding nodes of the synthetic graphs.
    """
    return np.unique(data.events.dst.numpy()[~data.padding])


def _tgn_vectors(encoder: TGNEncoder, first, second, made_up, times):
    """Computes TGN's vectors for one batch of warm-up examples
    TGN represents each node once per batch, so the three lists of nodes are
    joined, every distinct node is represented once, and the vectors are
    handed back in the order of each list. A node that appears in several
    events of the batch is represented at its latest time in the batch.
    """
    every = torch.cat([first, second, made_up])
    distinct, place = torch.unique(every, return_inverse=True)    # place[i] is where every[i] sits in distinct
    latest = torch.full((len(distinct),), -math.inf).scatter_reduce(0, place, torch.cat([times] * 3), "amax")
    z = encoder.model.embed(distinct, latest)[place.to(encoder.device_)]
    n = len(first)
    return z[:n], z[n:2 * n], z[2 * n:]


def warm_up_pass(encoder: Encoder, scorer: LinkScorer, optimizer, random_numbers: torch.Generator,
                 learn: bool = True, record: list | None = None) -> float:
    """Runs one warm-up pass over the whole event stream, and returns the average loss per real event.

    The events are read in batches of 200, in time order, and `warm_up_batch`
    handles each batch. With `learn=False`, no weight is corrected. The
    warm-up check uses that setting, and passes `record` to collect every
    score.
    """
    data = encoder.data
    pool = torch.as_tensor(replacement_nodes(data))
    padding = torch.as_tensor(data.padding)
    encoder.train(learn)   # training mode switches dropout on; evaluation mode switches it off
    scorer.train(learn)
    if encoder.replays_stream:
        encoder.model.reset_state()  # TGN starts every pass with an empty memory

    total_loss, real_events = 0.0, 0
    for start in range(0, data.num_events, BATCH_SIZE):
        loss, examples = warm_up_batch(encoder, scorer, optimizer, random_numbers, start, pool, padding,
                                       learn, record)
        total_loss += loss * examples
        real_events += examples
    return total_loss / max(real_events, 1)


def warm_up_batch(encoder: Encoder, scorer: LinkScorer, optimizer, random_numbers: torch.Generator, start: int,
                  pool: torch.Tensor, padding: torch.Tensor, learn: bool = True,
                  record: list | None = None) -> tuple[float, int]:
    """Runs one warm-up batch, the 200 events from position `start`, and returns its loss and number of examples.
    Every real event is paired with a made-up event that has the same first
    node and time and a random second node. The model represents the nodes,
    and the scorer scores both events. The loss is low when the real events
    score high and the made-up events score low.
    """
    data, events = encoder.data, encoder.data.events
    stop = min(start + BATCH_SIZE, data.num_events)
    real = ~padding[start:stop]     # which events of this batch are examples
    loss_value, examples = 0.0, 0
    with torch.set_grad_enabled(learn):
        loss = None
        if real.any():
            first, second = events.src[start:stop][real], events.dst[start:stop][real]
            times = events.t[start:stop][real].float()
            made_up = pool[torch.randint(len(pool), (len(first),), generator=random_numbers)]
            if encoder.replays_stream:
                z_first, z_second, z_made_up = _tgn_vectors(encoder, first, second, made_up, times)
            else:
                t = times.numpy()
                z_first = encoder.embed_nodes(first.numpy(), t)
                z_second = encoder.embed_nodes(second.numpy(), t)
                z_made_up = encoder.embed_nodes(made_up.numpy(), t)
            real_scores = scorer(z_first, z_second)
            made_up_scores = scorer(z_first, z_made_up)
            # real events should look like class 1 and made-up events like class 0.
            loss = LOSS(real_scores, torch.ones_like(real_scores)) + LOSS(made_up_scores,
                                                                          torch.zeros_like(made_up_scores))
            if record is not None:
                record.append({"real scores": real_scores.detach().cpu().view(-1),
                               "made-up scores": made_up_scores.detach().cpu().view(-1),
                               "event positions": torch.arange(start, stop)[real],
                               "made-up second nodes": made_up})
        if encoder.replays_stream:
            # TGN's memory reads this batch only after predicting it, so it never sees an event before being
            # asked about it. PyTorch Geometric's example uses the same order.
            encoder.model.process(start, stop)
        if loss is not None:
            if learn:
                optimizer.zero_grad()   # forget the corrections of the previous batch
                loss.backward()         # work out how each weight should change to lower the loss
                optimizer.step()         # change the weights a little in that direction
            loss_value, examples = float(loss.detach()), int(real.sum())
    if encoder.replays_stream:
        # detach the memory, so the corrections of the next batch stop there and do not reach back into this one.
        encoder.model.memory.detach()
    return loss_value, examples


class RestartForMemory(Exception):
    """Raised after a checkpoint is saved when this process's memory has grown too much. The run restarts from it."""


class Checkpointer:
    """Saves a training's exact state every few passes, and decides when the
    process should restart to free memory.

    On the Apple GPU, a training process's memory grows slowly as it runs. In
    pilot Stage 2, it grew by about 3 MB per warm-up pass of 1-layer TGAT. A
    new process starts small again. So every `every` passes, and at most once
    every `min_seconds`, the training saves everything it needs to continue
    exactly where it is. The saved state holds the weights, the optimizer's
    state, the stopping rule's history and the state of every random number
    generator.

    After a save, the training stops with RestartForMemory in two cases. In
    the first case, the process has grown by more than `growth_limit_gb` since
    its first check, in any of its trainings, counting what it holds on the
    Apple GPU. In the second case, the computer uses more than
    `swap_limit_gb` of swap while this process has grown by at least half a
    GB. The run then starts again in a new process, which continues from the
    saved state.

    `store(state)` must write the state to disk. `phase` names what is being
    trained, either the warm-up or one labeled training. `resume` is the
    state an earlier process saved for that phase, if there is one.
    """

    def __init__(self, store, phase, resume=None, every=10, min_seconds=30.0, growth_limit_gb=2.0, swap_limit_gb=4.0):
        self.store, self.phase, self.resume = store, phase, resume
        self.every, self.min_seconds = every, min_seconds
        self.growth_limit_gb, self.swap_limit_gb = growth_limit_gb, swap_limit_gb
        self.last_save = time.time()

    def due(self, passes: int) -> bool:
        # save every `every` passes, but not more often than every `min_seconds`. Some labeled trainings make
        # hundreds of passes a minute, and saving at every tenth pass would slow them down for no benefit
        return passes % self.every == 0 and time.time() - self.last_save >= self.min_seconds

    def save(self, state: dict) -> None:
        state["random numbers"] = _random_states()
        self.store({"phase": self.phase, **state})
        self.last_save = time.time()

    def should_restart(self) -> bool:
        # Add what the process holds on the Apple GPU, which the process memory does not count, and compare the
        # total with the first check in this process, in whichever training that check happened
        global _MEMORY_AT_FIRST_CHECK
        memory = runs.current_memory_gb()
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            memory += torch.mps.driver_allocated_memory() / 2**30
        if _MEMORY_AT_FIRST_CHECK is None:
            _MEMORY_AT_FIRST_CHECK = memory
        growth = memory - _MEMORY_AT_FIRST_CHECK
        return growth > self.growth_limit_gb or (
                runs.swap_gb() > self.swap_limit_gb and growth >= 0.5)


_MEMORY_AT_FIRST_CHECK = None   # this process's memory at its first check, each new process records its own


def _random_states() -> dict:
    # Collect the state of every random number generator a training can draw from. These are Python's, NumPy's,
    # PyTorch's (which dropout uses) and the GPU's, when there is a GPU
    import random
    out = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out["mps"] = torch.mps.get_rng_state()
    return out


def _restore_random_states(saved: dict) -> None:
    import random
    random.setstate(saved["python"])
    np.random.set_state(saved["numpy"])
    torch.set_rng_state(saved["torch"])
    if "cuda" in saved:
        torch.cuda.set_rng_state_all(saved["cuda"])
    if "mps" in saved:
        torch.mps.set_rng_state(saved["mps"])


def _rule_state(rule: StoppingRule) -> dict:
    return {"losses": list(rule.losses), "best average": rule.best_average,
            "passes without improvement": rule.passes_without_improvement, "guess loss": rule.guess_loss,
            "left the guess level at": rule.left_guess_level_at}


def _restore_rule(saved: dict) -> StoppingRule:
    rule = StoppingRule(saved.get("guess loss"))
    rule.losses = list(saved["losses"])
    rule.best_average = saved["best average"]
    rule.passes_without_improvement = saved["passes without improvement"]
    rule.left_guess_level_at = saved.get("left the guess level at")
    return rule


def guess_level(labels: np.ndarray) -> float:
    """Returns the loss of the best guess that ignores the input, which gives every target the share of class 1.
    With the same number of labels in each class, that loss is log 2 = 0.693.
    """
    p = float(np.mean(labels))
    return float(-(p * math.log(p) + (1 - p) * math.log(1 - p))) if 0 < p < 1 else 0.0


def _cpu(state_dict: dict) -> dict:
    return {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in state_dict.items()}


def _optimizer_cpu(state: dict) -> dict:
    # copy an optimizer's state with every tensor moved to the CPU, so the copy can be saved and loaded anywhere
    return copy.deepcopy({"state": {k: _cpu(v) for k, v in state["state"].items()},
                          "param_groups": state["param_groups"]})


def warm_up(encoder: Encoder, seed: int, max_passes: int | None = None,
            checkpoint: Checkpointer | None = None) -> dict:
    """Warms the model up until the stopping rule ends the warm-up. The warm-up reads no label.
    `max_passes` stops the warm-up earlier, and only the code tests use it.
    With `checkpoint`, the warm-up's exact state is saved every few passes,
    and a warm-up stopped to free memory continues where it was (see
    `Checkpointer`)
    """
    random_numbers = torch.Generator().manual_seed(seed)
    scorer = LinkScorer(encoder.out_channels).to(encoder.device_)
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(scorer.parameters()), lr=LEARNING_RATE)
    rule, started, seconds_before = StoppingRule(), time.time(), 0.0
    if checkpoint is not None and checkpoint.resume is not None:
        # continue a warm-up that an earlier process saved, by putting back exactly the state it had
        saved = checkpoint.resume
        encoder.load_state_dict({k: v.to(encoder.device_) for k, v in saved["encoder"].items()})
        scorer.load_state_dict({k: v.to(encoder.device_) for k, v in saved["scorer"].items()})
        optimizer.load_state_dict(saved["optimizer"])
        rule, seconds_before = _restore_rule(saved["rule"]), saved["seconds so far"]
        random_numbers.set_state(saved["warm-up random numbers"])
        _restore_random_states(saved["random numbers"])
        print(f"  warm-up: continuing from the state saved at pass {rule.passes}", flush=True)
    stop = False
    while not (max_passes is not None and rule.passes >= max_passes):
        stop = rule.update(warm_up_pass(encoder, scorer, optimizer, random_numbers))
        if rule.passes % 10 == 0:
            # Print a progress line every 10 passes, so a long warm-up can be followed while it runs.
            memory = peak_memory()
            gpu = memory.get("Apple GPU memory held (MB)", memory.get("GPU peak memory (MB)"))
            swap = runs.swap_in_use()                 # disk used as swap memory (macOS only); it should stay near 0
            print(f"  warm-up pass {rule.passes}: loss {rule.losses[-1]:.4f}, "
                  f"{(seconds_before + time.time() - started) / 60:.1f} minutes so far, "
                  f"memory now {runs.current_memory_gb():.1f} GB "
                  f"(peak {memory['process peak memory (MB)'] / 1024:.1f} GB)"
                  + (f", GPU {gpu / 1024:.1f} GB" if gpu is not None else "")
                  + (f", swap {swap}" if swap is not None else ""), flush=True)
        if stop:
            break
        if checkpoint is not None and checkpoint.due(rule.passes):
            checkpoint.save({"encoder": _cpu(encoder.state_dict()), "scorer": _cpu(scorer.state_dict()),
                             "optimizer": _optimizer_cpu(optimizer.state_dict()), "rule": _rule_state(rule),
                             "seconds so far": seconds_before + time.time() - started,
                             "warm-up random numbers": random_numbers.get_state()})
            if checkpoint.should_restart():
                raise RestartForMemory(f"warm-up pass {rule.passes}")
    return {"warm-up passes": rule.passes, "warm-up stopped by the rule": stop,
            "warm-up final loss": rule.losses[-1], "warm-up seconds": seconds_before + time.time() - started,
            "warm-up losses": rule.losses, "scorer": scorer}


def warm_up_check(encoder: Encoder, scorer: LinkScorer, seed: int) -> dict:
    """Runs the pilot's warm-up check, which measures how well the warmed-up
    model tells real events from made-up ones.

    The model is compared with a counting rule, which scores each event only
    by the number of earlier events of its second node. Poursafaei et al.
    (2022) showed that simple rules with no learning can match temporal graph
    networks at telling real events from made-up ones. If the model does no
    better than the counting rule, the warm-up gave it no advantage over
    counting events. Both are measured by average precision, on the same real
    and made-up events.
    """
    record: list = []
    warm_up_pass(encoder, scorer, None, torch.Generator().manual_seed(seed), learn=False, record=record)
    model_real = torch.cat([r["real scores"] for r in record]).numpy()
    model_made_up = torch.cat([r["made-up scores"] for r in record]).numpy()
    positions = torch.cat([r["event positions"] for r in record]).numpy()
    made_up_node = torch.cat([r["made-up second nodes"] for r in record]).numpy()

    # Walk through the event stream once, keeping count of how many events each node has had so far
    data = encoder.data
    src, dst = data.events.src.numpy(), data.events.dst.numpy()
    made_up_at = dict(zip(positions.tolist(), made_up_node.tolist()))
    events_so_far = np.zeros(data.num_nodes, dtype=np.int64)
    rule_real, rule_made_up = {}, {}
    for k in range(data.num_events):
        if k in made_up_at:      # a real event that was an example
            rule_real[k] = events_so_far[dst[k]]
            rule_made_up[k] = events_so_far[made_up_at[k]]
        events_so_far[src[k]] += 1
        events_so_far[dst[k]] += 1
    rule_real = np.array([rule_real[k] for k in positions])
    rule_made_up = np.array([rule_made_up[k] for k in positions])

    is_real = np.r_[np.ones(len(positions)), np.zeros(len(positions))]
    return {"warm-up AP": float(average_precision_score(is_real, np.r_[model_real, model_made_up])),
            "counting rule AP": float(average_precision_score(is_real, np.r_[rule_real, rule_made_up]))}


# Steps 2 and 3: training on labels
def _vectors(encoder: Encoder, targets: np.ndarray) -> Tensor:
    # The targets' vectors, computed 200 targets at a time so memory use stays small
    return torch.cat([encoder.represent(targets[i:i + BATCH_SIZE]) for i in range(0, len(targets), BATCH_SIZE)])


@torch.no_grad()
def score(encoder: Encoder, classifier, targets: np.ndarray) -> dict:
    """Scores `targets` with dropout switched off, and measures AUROC and average precision."""
    encoder.eval()
    classifier.eval()
    encoder.start_pass()
    targets = np.asarray(targets)
    scores = classifier(_vectors(encoder, targets)).view(-1).cpu().numpy()
    labels = encoder.data.split.labels[targets]
    result = {"AUROC": float(roc_auc_score(labels, scores)),
              "AP": float(average_precision_score(labels, scores)),
              "AP chance level": float(np.mean(labels)),
              # The pilot's first check asked if every target got the same score. It uses the number of different
              # scores and the distance between the highest and the lowest score, which is 0 when all are equal
              "different scores": int(len(np.unique(scores))),
              "score spread": float(scores.max() - scores.min())}
    if encoder.replays_stream:
        result["TGN memory read every event"] = tgn.check_memory_up_to_date(encoder.model, encoder.data).passed
    return result


def train_on_labels(encoder: Encoder, labeled: np.ndarray, seed: int, frozen: bool = False,
                    eval_targets: np.ndarray | None = None, continue_factor: float | None = None,
                    max_passes: int | None = None, checkpoint: Checkpointer | None = None) -> dict:
    """Trains on the labeled targets until the stopping rule ends training, then scores `eval_targets`.

    With frozen=True, the run is the frozen comparison. The model is fixed,
    each labeled target's vector is computed once, and only the classifier
    learns. With frozen=False, the run is end-to-end training. The model and
    the classifier learn together, and the vectors are computed again at
    every step.

    The scored targets, either the test set or the pilot check set, never take
    part in training. The function refuses a labeled set that contains one of
    them. With `continue_factor`, training goes on after the stop until that
    many times the stopping pass, and the function returns the scores at both
    points. The pilot's stopping-quality check uses this setting.
    `max_passes` stops training earlier, and only the code tests use it. With
    `checkpoint`, the training's exact state is saved every few passes, and a
    training stopped to free memory continues where it was (see
    `Checkpointer`).
    """
    data = encoder.data
    labeled = np.asarray(labeled)
    eval_targets = data.split.test if eval_targets is None else np.asarray(eval_targets)
    if np.intersect1d(labeled, data.split.test).size or np.intersect1d(labeled, eval_targets).size:
        raise ValueError("a labeled target is also a scored target: test labels must never be trained on")
    if not np.isin(labeled, data.split.pool).all():
        raise ValueError("labeled targets must come from the training pool")

    set_seed(seed)
    random_numbers = torch.Generator().manual_seed(seed)
    classifier = make_classifier(encoder)
    labels = torch.as_tensor(data.split.labels[labeled], dtype=torch.float32, device=encoder.device_)

    if frozen:
        encoder.eval()
        with torch.no_grad():
            encoder.start_pass()
            fixed_vectors = _vectors(encoder, labeled)
        learning = list(classifier.parameters())
    else:
        learning = list(encoder.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.Adam(learning, lr=LEARNING_RATE)

    rule, started, result = StoppingRule(guess_level(data.split.labels[labeled])), time.time(), {}
    longer_run_ends_at, seconds_before = None, 0.0
    if checkpoint is not None and checkpoint.resume is not None:
        # Continue a training that an earlier process saved, by putting back exactly the state it had
        saved = checkpoint.resume
        if not frozen:
            encoder.load_state_dict({k: v.to(encoder.device_) for k, v in saved["encoder"].items()})
        else:
            fixed_vectors = saved["fixed vectors"].to(encoder.device_)
        classifier.load_state_dict({k: v.to(encoder.device_) for k, v in saved["classifier"].items()})
        optimizer.load_state_dict(saved["optimizer"])
        rule, result = _restore_rule(saved["rule"]), dict(saved["result so far"])
        longer_run_ends_at, seconds_before = saved["longer run ends at"], saved["seconds so far"]
        random_numbers.set_state(saved["training random numbers"])
        _restore_random_states(saved["random numbers"])
        started = time.time() - seconds_before
    while True:
        # make one pass over the labeled targets, 200 at a time, in a new random order each pass
        classifier.train()
        if not frozen:
            encoder.train()
            encoder.start_pass()
        order = torch.randperm(len(labeled), generator=random_numbers)
        pass_loss = 0.0
        for i in range(0, len(labeled), BATCH_SIZE):
            batch = order[i:i + BATCH_SIZE]
            vectors = fixed_vectors[batch.to(encoder.device_)] if frozen else encoder.represent(labeled[batch.numpy()])
            loss = LOSS(classifier(vectors).view(-1), labels[batch.to(encoder.device_)])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pass_loss += float(loss.detach()) * len(batch)
        stop = rule.update(pass_loss / len(labeled))     # the average loss per labeled target in this pass

        first_stop = longer_run_ends_at is None and (stop or (max_passes is not None and rule.passes >= max_passes))
        if first_stop:
            result.update({"stopping pass": rule.passes, "stopped by the rule": stop,
                           "stopped at the limit (still at the level of a guess)": rule.stopped_at_limit,
                           "left the level of a guess at pass": rule.left_guess_level_at,
                           "loss of a guess": rule.guess_loss, "seconds to the stop": time.time() - started,
                           **LABEL_RULE})
            result.update({f"{name} at the stop": value
                           for name, value in score(encoder, classifier, eval_targets).items()})
            if continue_factor is None:
                break
            longer_run_ends_at = math.ceil(continue_factor * rule.passes)
        if longer_run_ends_at is not None and rule.passes >= longer_run_ends_at:
            result["passes in the longer run"] = rule.passes
            result.update({f"{name} at the end of the longer run": value
                           for name, value in score(encoder, classifier, eval_targets).items()})
            break
        if checkpoint is not None and checkpoint.due(rule.passes):
            checkpoint.save({"encoder": None if frozen else _cpu(encoder.state_dict()),
                             "fixed vectors": fixed_vectors.detach().cpu() if frozen else None,
                             "classifier": _cpu(classifier.state_dict()),
                             "optimizer": _optimizer_cpu(optimizer.state_dict()), "rule": _rule_state(rule),
                             "result so far": result, "longer run ends at": longer_run_ends_at,
                             "seconds so far": time.time() - started,
                             "training random numbers": random_numbers.get_state()})
            if checkpoint.should_restart():
                raise RestartForMemory(f"training pass {rule.passes}")
    result["training losses"] = rule.losses
    result["seconds"] = time.time() - started          # the whole training, including any earlier process
    return result


def warm_state(encoder: Encoder) -> dict:
    """Returns a copy of the model's weights after the warm-up, so every end-to-end run starts from exactly them."""
    return copy.deepcopy(encoder.state_dict())


def restore(encoder: Encoder, state: dict) -> None:
    """Puts back the weights saved by `warm_state`."""
    encoder.load_state_dict(state)


# Run logs
def peak_memory() -> dict:
    """Returns, in megabytes, the most memory this Python process has used so far, and the GPU's memory.

    The process's peak covers everything the process has run. On a CUDA GPU,
    the GPU's memory is its peak so far. On the Apple GPU, it is the memory
    the GPU holds now.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    on_mac = environment()["platform"].startswith("macOS")
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    out = {"process peak memory (MB)": round(peak / 2**20 if on_mac else peak / 2**10, 1)}
    if torch.cuda.is_available():
        out["GPU peak memory (MB)"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out["Apple GPU memory held (MB)"] = round(torch.mps.driver_allocated_memory() / 2**20, 1)
    return out


def log_run(path: str | Path, record: dict) -> None:
    """Adds one finished training to the run log, as one line of JSON (a plain text format).

    The line also records the memory used so far, the time, the library
    versions, the hardware and the fingerprint of the code that computed the
    result. The file is locked while the line is written (see
    `runs.append_line`), so runs that go at the same time never mix their
    lines.
    """
    record = {k: v for k, v in record.items() if k != "scorer"}
    record.update(peak_memory())
    record.update({"finished at": time.strftime("%Y-%m-%d %H:%M:%S"), "environment": environment(),
                   "code fingerprint": runs.code_fingerprint(record.get("model"))})
    runs.append_line(path, record)


def read_log(path: str | Path) -> list[dict]:
    """Returns every line of the run log as a dictionary, and skips an incomplete last line (see `runs.read_lines`)."""
    return runs.read_lines(path)
