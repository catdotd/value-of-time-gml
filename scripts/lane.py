"""Run the experiment's work in a fixed order, one lane per terminal window.

    python3 scripts/lane.py gpu       # TGAT on the GPU
    python3 scripts/lane.py cpu       # every other model on the CPU
    python3 scripts/lane.py status    # what is finished, running, waiting or stopped

Several lanes can run at once. Two lanes of the same kind share one list of
work: each takes the next piece the other is not running. On macOS, starting a
lane with `caffeinate -i` keeps the computer awake.

Each lane has a fixed list of work (see `gpu_work` and `cpu_work`). It starts
the first piece that is not finished, not running in another lane, and allowed
to start, runs it to the end, and moves on. When nothing can start yet, it
checks again every 5 minutes.

Some work may start only after a pilot check has passed:

- Stage 3 and Stage 5 wait for Stage 2 to pass for TGAT.
- The Stage 7 runs of TGN and GraphMixer wait for Stage 2 to pass for those
  two models.
- The synthetic main runs wait for Stage 1 to pass for the CPU models, Stage 2
  to pass for every model, Stage 3 to be decided, and Stage 7 to pass.
- On MOOC, each model's main runs wait for Stage 7 to pass on that model's
  own runs, and no MOOC run starts if all MOOC Stage 7 runs together fail.

The MOOC work in the lists is TGAT with full timestamps and with time removed
on seeds 10000 and 10001; TGN's Stage 7 on pilot seed 20000, then TGN with
full timestamps on seed 10000, the baselines on seed 10000 (the GRU under all
three time conditions, the features-only classifier and GraphSAGE), and TGN
with time removed on seed 10000; and GraphMixer's Stage 7.

If a check fails, the work that depends on it does not start. The lane records
this in its status file, continues with any work that does not depend on the
failed check, and stops when there is nothing it can run left.

Stopping a lane loses at most 10 passes: every run saves its exact state every
10 passes and continues from there when the lane starts again. A run whose
memory grows too much restarts itself in a new process from its saved state. A
run that fails with an error is tried twice more, and then the lane stops.

To stop every lane cleanly, create the file results/pause (`touch
results/pause`): each lane finishes its current run and stops. Delete the file
before starting the lanes again. Each lane writes what it does, with the time,
to results/lanes/<lane>-<process number>.txt.
"""

import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import pilot_stage1
import pilot_stage2
import pilot_stage3
import pilot_stage5
import pilot_stage7

from timeworth.reproducibility import MAIN_SEEDS, PILOT_SEEDS
from timeworth.runs import (device_for, finished_records, label_rule_needed, lock_setting, paused,
                            read_lines, run_setting, setting_key)

MAIN_LOG = Path("results/main.jsonl")
MOOC_LOG = Path("results/main_mooc.jsonl")

MOOC_TGAT_SEEDS = MAIN_SEEDS[:2]
MOOC_CPU_SEED = MAIN_SEEDS[0]
WAIT_SECONDS = 300
CPU_MODELS = ["features-only MLP", "GraphSAGE", "GRU", "GraphMixer", "TGN"]

# The CPU models' main runs on the synthetic graphs, longest first: TGN at every distance, GraphMixer and the GRU
# at d = 0 only. The other CPU settings give every target the same score by construction, because every target has
# the same structure: the features-only classifier and GraphSAGE never see time, and the GRU and GraphMixer cannot
# see a signal beyond the target's own events. Pilot Stage 1 trained each of them and confirmed this.
MAIN_CPU_RUNS = [("TGN", 2), ("TGN", 1), ("TGN", 0), ("GraphMixer", 0), ("GRU", 0)]


# Gates: a few check that later work depends on

def both(*statuses: str) -> str:
    # 'closed' if any check failed, else 'wait' if any is not decided yet, else 'open'.
    return "closed" if "closed" in statuses else ("wait" if "wait" in statuses else "open")


GATES: dict[str, Callable[[], str]] = {
    "always": lambda: "open",
    "Stage 2 passed for TGAT": lambda: pilot_stage2.status(["TGAT"]),
    "Stage 2 passed for TGN and GraphMixer": lambda: pilot_stage2.status(["TGN", "GraphMixer"]),
    "Stage 3 graph 20000 finished": lambda: "open" if pilot_stage3.finished(20000, pilot_stage3.counted()) else "wait",
    "all Stage 5 graphs finished": lambda: "open" if (
            len(pilot_stage5.average_drops(pilot_stage5.LOG, 0, 1)) == len(PILOT_SEEDS)
            and len(
        pilot_stage5.average_drops(pilot_stage5.STAGE3_LOG, 2, 3)) == len(
        pilot_stage3.STAGE3_GRAPHS))
    else "wait",
    "the main runs may start": lambda: both(pilot_stage1.status(CPU_MODELS),
                                            pilot_stage2.status(["TGAT", "TGN", "GraphMixer"]),
                                            pilot_stage3.decided(), pilot_stage7.status()),

    # MOOC does not depend on Stage 3, which concerns the synthetic task. Stage 7 is judged on MOOC for each model
    # own runs: TGN's 3 and GraphMixer's 6 open the CPU models' MOOC runs, and TGAT's 6 open TGAT's. If all 15
    # together fail, no other MOOC run of any model starts.
    "the CPU models' MOOC runs may start": lambda: both(
        pilot_stage1.status(CPU_MODELS),
        pilot_stage2.status(["TGN", "GraphMixer"]),
        pilot_stage7.status("mooc", ["TGN", "GraphMixer"]),
        mooc_stage7_not_failed(), synthetic_cpu_started()),
    "TGAT's MOOC runs may start": lambda: both(pilot_stage2.status(["TGAT"]), pilot_stage7.status("mooc", ["TGAT"]),
                                               mooc_stage7_not_failed(), synthetic_tgat_started()),
    "Stage 2 passed for TGAT, and all synthetic TGAT work has started": lambda: both(
        pilot_stage2.status(["TGAT"]), synthetic_tgat_started()),
}


def mooc_stage7_not_failed() -> str:
    """'closed' once all MOOC Stage 7 runs are in and fail the check, 'open' otherwise (passed, or not all in)."""
    return "closed" if pilot_stage7.status("mooc") == "closed" else "open"


def synthetic_cpu_started() -> str:
    """'open' once every piece of synthetic CPU work is finished or running:
    the CPU's MOOC main runs come after it.

    MOOC's Stage 7 may still use the time while the synthetic main runs wait
    for Stage 3, because it comes after them in the list: a lane takes it only
    when no synthetic run may start. The MOOC main runs wait until all
    synthetic CPU work has started.
    """
    for w in cpu_work():
        if not w.name.startswith("MOOC") and not is_done(w) and not running_elsewhere(w):
            return "wait"
    return "open"


def synthetic_tgat_started() -> str:
    """'open' once every piece of synthetic TGAT work is finished or running in another GPU lane.
    A lane starts the first piece of work it may start, so without this gate a
    GPU lane could start a long MOOC run while the synthetic main runs were
    still waiting for Stage 3, and then hold the GPU once they could start.
    """
    for w in gpu_work():
        if not w.name.startswith("MOOC") and not is_done(w) and not running_elsewhere(w):
            return "wait"
    return "open"


@dataclass
class Work:
    name: str
    gate: str
    log: Path | None = None
    argv: list[str] = field(default_factory=list)       # options for run_one.py
    command: list[str] | None = None                    # or a script to run (input check, Stage 5 number)
    done_when: Callable[[], bool] | None = None          # for a command: how to tell it is done


def run(name, log, gate, **options) -> Work:
    """A piece of work that runs one setting with run_one.py; `options` become its command-line options."""
    argv = []
    for key, value in options.items():
        if value is True:
            argv.append(f"--{key.replace('_', '-')}")
        elif value is not None:
            argv += [f"--{key.replace('_', '-')}", str(value)]
    return Work(name, gate, Path(log), argv + ["--log", str(log)])


def tgat_main(distance: int, seed: int) -> Work:
    return run(f"main: TGAT, {distance + 1} layer(s), d = {distance}, graph {seed}", MAIN_LOG,
               "the main runs may start", dataset="synthetic", distance=distance, seed=seed, model="TGAT",
               layers=distance + 1, condition="full")


def stage3(seed: int) -> Work:
    extra = {"continue_factor": 3, "continue_budgets": pilot_stage3.STOPPING_QUALITY_BUDGETS} \
        if seed in pilot_stage3.EARLY_GRAPHS else {}
    return run(f"Stage 3: TGAT, 3 layers, d = 2, pilot graph {seed}", pilot_stage3.LOG, "Stage 2 passed for TGAT",
               dataset="synthetic", distance=2, seed=seed, model="TGAT", layers=3, condition="full", **extra)


def gpu_work() -> list[Work]:
    work = [run(f"Stage 2: TGAT, 1 layer, d = 0, pilot graph {s}", pilot_stage2.LOG, "always", dataset="synthetic",
                distance=0, seed=s, model="TGAT", layers=1, condition="full", budgets="full") for s in PILOT_SEEDS]
    work += [stage3(s) for s in pilot_stage3.EARLY_GRAPHS]
    work.append(Work("Stage 1: input check with the trained 3-layer weights of pilot graph 20000",
                     "Stage 3 graph 20000 finished",
                     command=[sys.executable, os.path.join(os.path.dirname(__file__), "pilot_stage3.py"),
                              "--trained-input-check"],
                     done_when=lambda: any(r.get("weights") == "trained"
                                           for r in finished_records(read_lines(
                         pilot_stage1.LOG),
                                                                     needs_label_rule=False))))
    # The other three Stage 3 graphs alternate with the main 3-layer runs: whichever may start goes first.
    others = [s for s in pilot_stage3.STAGE3_GRAPHS if s not in pilot_stage3.EARLY_GRAPHS]
    main_d2 = [tgat_main(2, s) for s in MAIN_SEEDS]
    for i, w in enumerate(main_d2):
        if i < len(others):
            work.append(stage3(others[i]))
        work.append(w)
    work += [run(f"Stage 5: TGAT, 1 layer, d = 0, every budget, pilot graph {s}", pilot_stage5.LOG,
                 "Stage 2 passed for TGAT", dataset="synthetic", distance=0, seed=s, model="TGAT", layers=1,
                 condition="full") for s in PILOT_SEEDS]
    work.append(Work("Stage 5: the smallest detectable difference", "all Stage 5 graphs finished",
                     command=[sys.executable, os.path.join(os.path.dirname(__file__), "pilot_stage5.py"), "--summary"],
                     done_when=lambda: pilot_stage5.RESULT.exists()))
    work += [tgat_main(1, s) for s in MAIN_SEEDS] + [tgat_main(0, s) for s in MAIN_SEEDS]
    work += gpu_mooc_work()
    return work


def mooc(name, log, gate, **options) -> Work:
    return run(name, log, gate, dataset="mooc", **options)


def gpu_mooc_work() -> list[Work]:
    """TGAT on MOOC with 2 layers: Stage 7 on both pilot seeds, then full
    timestamps and time removed on the first two main seeds
    """
    work = [mooc(f"MOOC Stage 7: TGAT, 2 layers, pilot seed {s}", pilot_stage7.MOOC_LOG,
                 "Stage 2 passed for TGAT, and all synthetic TGAT work has started",
                 seed=s, model="TGAT", layers=2, condition="full", pilot=True, budgets=pilot_stage7.BUDGETS, sets=1,
                 no_frozen=True, continue_factor=3, continue_budgets=pilot_stage7.BUDGETS)
            for s in pilot_stage7.graphs_for("mooc", "TGAT")]
    gate = "TGAT's MOOC runs may start"
    for s in MOOC_TGAT_SEEDS:     # timestamps and removed time, one seed after another
        work += [mooc(f"MOOC: TGAT, 2 layers, {c}, seed {s}", MOOC_LOG, gate, seed=s, model="TGAT", layers=2,
                      condition=c) for c in ("full", "removed")]
    return work


def cpu_mooc_work() -> list[Work]:
    """MOOC's Stage 7 for GraphMixer (pilot seeds 20000 and 20001) and TGN (pilot seed 20000)."""
    work = [mooc(f"MOOC Stage 7: {m}, pilot seed {s}", pilot_stage7.MOOC_LOG, "Stage 2 passed for TGN and GraphMixer",
                 seed=s, model=m, condition="full", pilot=True, budgets=pilot_stage7.BUDGETS, sets=1, no_frozen=True,
                 continue_factor=3, continue_budgets=pilot_stage7.BUDGETS)
            for m in pilot_stage7.MODELS for s in pilot_stage7.graphs_for("mooc", m)]
    return work


def cpu_mooc_main() -> list[Work]:
    """The CPU models' MOOC main runs, on the first main seed.
    TGN with full timestamps runs first, then the baselines (the GRU under all
    three time conditions, the features-only classifier and GraphSAGE), which
    are fast, and last TGN with time removed.
    """
    gate = "the CPU models' MOOC runs may start"
    s = MOOC_CPU_SEED
    work = [mooc(f"MOOC: TGN, full, seed {s}", MOOC_LOG, gate, seed=s, model="TGN", condition="full")]
    work += [mooc(f"MOOC: GRU, {c}, seed {s}", MOOC_LOG, gate, seed=s, model="GRU", condition=c)
             for c in ("full", "removed", "order")]
    work += [mooc(f"MOOC: {m}, seed {s}", MOOC_LOG, gate, seed=s, model=m, condition="full")
             for m in ("features-only MLP", "GraphSAGE")]
    work += [mooc(f"MOOC: TGN, removed, seed {s}", MOOC_LOG, gate, seed=s, model="TGN", condition="removed")]
    return work


def cpu_work() -> list[Work]:
    work = []
    for s in pilot_stage1.settings():
        if s["model"] in CPU_MODELS:
            work.append(run(f"Stage 1: {pilot_stage1.describe(s)}", pilot_stage1.LOG, "always", dataset="synthetic",
                            distance=s["distance"], seed=pilot_stage1.GRAPH_SEED, model=s["model"],
                            condition=s["condition"], budgets="full"))
    for m in ("GraphMixer", "TGN"):
        work += [run(f"Stage 2: {m}, d = 0, pilot graph {s}", pilot_stage2.LOG, "always", dataset="synthetic",
                     distance=0, seed=s, model=m, condition="full", budgets="full") for s in PILOT_SEEDS]
    for m in pilot_stage7.MODELS:
        work += [run(f"Stage 7: {m}, d = 2, pilot graph {s}", pilot_stage7.LOG, "Stage 2 passed for TGN and GraphMixer",
                     dataset="synthetic", distance=2, seed=s, model=m, condition="full", budgets=pilot_stage7.BUDGETS,
                     sets=1, no_frozen=True, continue_factor=3, continue_budgets=pilot_stage7.BUDGETS)
                 for s in pilot_stage7.GRAPHS]
    for m, d in MAIN_CPU_RUNS:
        work += [run(f"main: {m}, d = {d}, graph {s}", MAIN_LOG, "the main runs may start", dataset="synthetic",
                     distance=d, seed=s, model=m, condition="full") for s in MAIN_SEEDS]
    # MOOC's Stage 7 comes after the synthetic main runs in the list, so a lane takes it only while those are not
    # allowed to start yet (they wait for Stage 3); once they are, they come first.
    work += cpu_mooc_work()
    work += cpu_mooc_main()
    return work


# Finished work, and work running in another lane
def option(work: Work, name: str, default=None):
    flag = f"--{name}"
    return work.argv[work.argv.index(flag) + 1] if flag in work.argv else default


def setting_of(work: Work) -> dict:
    """The setting a piece of work runs, in the form of a log line (exactly as run_one.py writes it)."""
    model, layers, dataset = option(work, "model"), option(work, "layers"), option(work, "dataset")
    real = dataset != "synthetic"
    return {"dataset": dataset, "distance": None if real else int(option(work, "distance", 0)),
            "seed": int(option(work, "seed")), "model": model, "layers": int(layers) if layers else None,
            "time condition": option(work, "condition", "full"), "removed group": option(work, "removed-group"),
            "node features": option(work, "node-features", "zeros"), "neighbors": int(option(work, "neighbors", 10)),
            "users": int(option(work, "users", 150000)) if dataset == "dgraphfin" else None,
            "scored on": "pilot check set" if real and "--pilot" in work.argv else "test set",
            "device": device_for(model)}


_finished_cache: dict[Path, set] = {}


def refresh() -> None:
    """Forget what was read from the logs, so the next look reads them again
    (once per log, not once per piece)."""
    _finished_cache.clear()


def is_done(work: Work) -> bool:
    if work.command is not None:
        return work.done_when()
    if work.log not in _finished_cache:
        _finished_cache[work.log] = {setting_key(r) for r in finished_records(read_lines(work.log),
                                                                              label_rule_needed(work.log))
                                     if r["step"] == "end to end"}
    return setting_key(setting_of(work)) in _finished_cache[work.log]


def claim_command(work: Work):
    """Claim a command for this lane (GPU lanes share one list), or None if another lane has it."""
    import fcntl
    path = Path("results/locks") / ("command-" + "".join(c if c.isalnum() else "-" for c in work.name)[:80] + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def running_elsewhere(work: Work) -> bool:
    if work.command is not None:
        claimed = claim_command(work)
        if claimed is None:
            return True
        claimed.close()
        return False
    lock = lock_setting(Path("results"), setting_of(work))
    if lock is None:
        return True
    lock.close()
    return False


# Lane

class Notes:
    """The lane's status file, and the same lines on the screen."""

    def __init__(self, lane: str):
        folder = Path("results/lanes")
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / f"{lane}-{os.getpid()}.txt"
        self.last_wait = None

    def write(self, text: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


MAX_PASSES = None


def lane(name: str, work: list[Work] | None = None) -> None:
    work = work if work is not None else (gpu_work() if name == "gpu" else cpu_work())
    notes = Notes(name)
    refresh()
    notes.write(f"{name} lane started: {len(work)} pieces of work, {sum(is_done(w) for w in work)} already finished")
    while True:
        refresh()
        if paused():
            notes.write("paused: the file results/pause exists, so this lane stops here (delete it to go on)")
            return
        remaining = [w for w in work if not is_done(w)]
        if not remaining:
            notes.write(f"{name} lane finished: all its work is done")
            return
        gates = {g: GATES[g]() for g in {w.gate for w in remaining}}
        startable = [w for w in remaining if gates[w.gate] == "open" and not running_elsewhere(w)]
        if startable:
            w = startable[0]
            notes.write(f"starting {w.name}")
            started = time.time()
            try:
                if w.command is not None:
                    claimed = claim_command(w)
                    if claimed is None:
                        continue                         # another  lane started it a moment ago
                    with claimed:
                        if not w.done_when():            # the other lane may have just finished it
                            subprocess.run(w.command, check=True)
                    if not w.done_when():
                        notes.write(f"stopped: {w.name} ran but did not produce its result; see its output above")
                        return
                    outcome = "finished"
                else:
                    outcome = run_setting(w.argv + (["--max-passes", str(MAX_PASSES)] if MAX_PASSES else []))
            except (RuntimeError, subprocess.CalledProcessError) as error:
                notes.write(f"stopped: {w.name} failed and was tried again without success ({error}). "
                            "Nothing finished is lost; start the lane again once the cause is found.")
                return
            notes.write(f"{outcome}: {w.name} ({(time.time() - started) / 3600:.1f} hours)")
            continue
        closed = sorted(g for g, s in gates.items() if s == "closed")
        waiting = sorted(g for g, s in gates.items() if s == "wait")
        busy = [w.name for w in remaining if gates[w.gate] == "open"]
        if not waiting and not busy:
            notes.write("stopped: the remaining work depends on a check that failed: " + "; ".join(closed)
                        + ". Find and fix the cause before starting the lane again.")
            return
        message = ("waiting: " + "; ".join([f"for '{g}'" for g in waiting] +
                                           ([f"{len(busy)} piece (s) running in another lane"] if busy else []))
                   + (f". Failed check(s), whose work will not start: {'; '.join(closed)}" if closed else ""))
        if message != notes.last_wait:
            notes.write(message)
            notes.last_wait = message
        time.sleep(WAIT_SECONDS)


def show_status() -> None:
    refresh()
    for name, work in (("gpu", gpu_work()), ("cpu", cpu_work())):
        done = [w for w in work if is_done(w)]
        print(f"\n{name} lane: {len(done)} of {len(work)} pieces of work finished")
        for g in sorted({w.gate for w in work}):
            mine = [w for w in work if w.gate == g]
            print(f"  allowed to start when '{g}' ({GATES[g]()}): {sum(is_done(w) for w in mine)} of {len(mine)} finished")
        nxt = [w.name for w in work if not is_done(w)][:3]
        if nxt:
            print("  next: " + "; ".join(nxt))


def main() -> None:
    global MAX_PASSES
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("lane", choices=("gpu", "cpu", "status"))
    p.add_argument("--max-passes", type=int, default=None, help=argparse.SUPPRESS)      # code tests only
    args = p.parse_args()
    MAX_PASSES = args.max_passes
    if args.lane == "status":
        show_status()
    else:
        lane(args.lane)


if __name__ == "__main__":
    main()
