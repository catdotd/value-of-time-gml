"""Pilot Stage 3, the difficulty check: 3-layer TGAT at d = 2 on the pilot graphs, with every budget.

    python3 scripts/pilot_stage3.py --seeds 20000,20002     # on the GPU
    python3 scripts/pilot_stage3.py --seeds 20001,20003     # a second copy on the GPU, in another terminal
    python3 scripts/pilot_stage3.py --summary               # only show the results so far

Without --seeds, the script runs all four graphs one after the other.

The check asks if TGAT at its minimum depth (3 layers) can learn the d = 2
task with full labels. It passes when the mean test AUROC with full
supervision over pilot graphs 20000 to 20003 is at least 0.66.

Graphs 20000 and 20001 run first. If both fall on the same side of 0.66 and
their mean is at least 0.05 away from 0.66, those two graphs decide early.
The other graphs run in any case, because Stage 5 needs them, and once all
four are in, their mean decides. If Stage 3 fails, the graphs are not
rebuilt: the main runs go ahead and TGAT's results are reported as they are.
The main runs therefore wait only until Stage 3 is decided, either way.

The same runs also serve two other stages and one check, so nothing is run
twice:

- Stage 5, the spread of the main-test summary: every run trains at every
  budget (1, 5, 20 and 50 labels per class with three labeled sets each, and
  full supervision), so each graph gives its average drop at d = 2.
- Stage 7, the stopping-quality check: on graphs 20000 and 20001, the
  trainings with 1 and 5 labels per class and with full supervision, on the
  first labeled set, keep training to three times their stopping pass. Their
  score at the stop is recorded before they continue, so they count as
  ordinary runs for Stages 3 and 5 too.
- The Stage 1 input check with trained weights: when graph 20000 finishes,
  its trained weights are checked under removed time and order only, at every
  distance (scripts/pilot_stage1.py --trained-weights).

Every training is written to results/pilot_stage3.jsonl; the log is locked
while a line is written, so two copies can write to it. Running the script
again skips every graph already finished, and a graph stopped partway
continues from its saved state. The summary tables are saved next to the log
(pilot_stage3_summary.csv, pilot_stage3_average_drops.csv and
pilot_stage3_stopping_quality.csv).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from timeworth.runs import run_setting, device_for, finished_records, read_lines, weights_path

PASS_AUROC = 0.66
CLEAR_MARGIN = 0.05                         # how far from 0.66 two graphs must be to decide early
EARLY_GRAPHS = (20000, 20001)               # also the two graphs of the stopping-quality check
STAGE3_GRAPHS = (20000, 20001, 20002, 20003)  # the four pilot graphs of Stage 3
STOPPING_QUALITY_BUDGETS = "1,5,full"
LOG = Path("results/pilot_stage3.jsonl")
STAGE1_LOG = Path("results/pilot_stage1.jsonl")
SMALL_BUDGETS = (1, 5, 20, 50)
GRAPH_FOR_CHECK = 20000                     # the Stage 1 graph, whose trained weights get the input check


def counted() -> list[dict]:
    """The lines of the log that count: the latest finished attempt of each graph (see timeworth/runs.py)."""
    return [r for r in finished_records(read_lines(LOG)) if r["model"] == "TGAT" and r.get("layers") == 3
            and r["distance"] == 2 and r["device"] == device_for("TGAT")]


def finished(seed: int, records: list[dict]) -> bool:
    return any(r["seed"] == seed and r["step"] == "end to end" for r in records)


def run_graph(seed: int, args) -> str:
    argv = ["--dataset", "synthetic", "--distance", "2", "--seed", str(seed), "--model", "TGAT", "--layers", "3",
            "--condition", "full", "--log", str(LOG)]          # default budgets: 1, 5, 20, 50 and full, 3 sets
    if seed in EARLY_GRAPHS:
        argv += ["--continue-factor", "3", "--continue-budgets", STOPPING_QUALITY_BUDGETS]
    if args.max_passes:
        argv += ["--max-passes", str(args.max_passes)]
    if args.device:
        argv += ["--device", args.device, "--any-device"]
    outcome = run_setting(argv)
    if outcome == "busy":
        print("  already running in another process; left to it")
    return outcome


def trained_input_check(args) -> None:
    """When graph 20000 has finished, run the Stage 1 input check with its trained weights (once)."""
    done = [r for r in finished_records(read_lines(STAGE1_LOG), needs_label_rule=False) if r.get("weights") == "trained"]
    full = [r for r in counted() if r["seed"] == GRAPH_FOR_CHECK and r["step"] == "end to end" and r["budget"] == "full"]
    if done or not full:
        return
    weights = weights_path(LOG.parent, full[0], "trained-full")
    if not weights.exists():
        print(f"note: the trained weights of graph {GRAPH_FOR_CHECK} were not found at {weights}")
        return
    command = [sys.executable, os.path.join(os.path.dirname(__file__), "pilot_stage1.py"), "--trained-weights",
               str(weights)]
    if args.device:
        command += ["--device", args.device]
    subprocess.run(command, check=True)


def summary() -> dict[str, pd.DataFrame]:
    records = counted()
    e2e = [r for r in records if r["step"] == "end to end"]
    out = {}

    # Stage 3: the AUROC with full supervision on each graph.
    full = pd.DataFrame([{"graph": r["seed"], "AUROC with full supervision": round(r["AUROC at the stop"], 4),
                          "stopping pass": r["stopping pass"]} for r in e2e if r["budget"] == "full"])
    out["stage 3"] = full.sort_values("graph") if not full.empty else full

    # Stage 5 (d = 2 part): each graph's average drop, full supervision minus the average over the small budgets,
    # where each small budget is first averaged over its three labeled sets.
    drops = []
    for seed in sorted({r["seed"] for r in e2e}):
        mine = [r for r in e2e if r["seed"] == seed]
        at = {b: [r["AUROC at the stop"] for r in mine if r["budget"] == b] for b in ("full",) + SMALL_BUDGETS}
        if at["full"] and all(len(at[b]) == 3 for b in SMALL_BUDGETS):
            small = np.mean([np.mean(at[b]) for b in SMALL_BUDGETS])
            drops.append({"graph": seed, **{f"{b} per class": round(float(np.mean(at[b])), 4) for b in SMALL_BUDGETS},
                          "full": round(at["full"][0], 4), "average drop": round(float(at["full"][0] - small), 4)})
    out["stage 5"] = pd.DataFrame(drops)

    # Stage 7 (TGAT part): the score at the stop and at the end of the longer run.
    longer = pd.DataFrame([{"graph": r["seed"], "budget": r["budget"], "AUROC at the stop": round(r["AUROC at the stop"], 4),
                            "AUROC at the end of the longer run": round(r["AUROC at the end of the longer run"], 4),
                            "stopping pass": r["stopping pass"], "passes in the longer run": r["passes in the longer run"]}
                           for r in e2e if "passes in the longer run" in r])
    out["stage 7"] = longer
    return out


FILES = {"stage 3": "pilot_stage3_summary.csv", "stage 5": "pilot_stage3_average_drops.csv",
         "stage 7": "pilot_stage3_stopping_quality.csv"}


IF_IT_FAILS = "The graphs are not rebuilt: the main runs go ahead and TGAT's results are reported as they are."


def decided() -> str:
    """For the lanes: 'open' once Stage 3 is decided, passed or failed, 'wait' otherwise."""
    return "open" if status() in ("open", "closed") else "wait"


def status() -> str:
    """'open' when Stage 3 passed, 'closed' when it failed, 'wait' while it is not decided yet."""
    full = summary()["stage 3"]
    scores = dict(zip(full["graph"], full["AUROC with full supervision"])) if not full.empty else {}
    if len(scores) == len(STAGE3_GRAPHS):                # all four graphs: their mean decides
        return "open" if np.mean(list(scores.values())) >= PASS_AUROC else "closed"
    if all(g in scores for g in EARLY_GRAPHS):
        two = [scores[g] for g in EARLY_GRAPHS]
        mean = float(np.mean(two))
        same_side = (min(two) >= PASS_AUROC) or (max(two) < PASS_AUROC)
        if same_side and abs(mean - PASS_AUROC) >= CLEAR_MARGIN:
            return "open" if mean >= PASS_AUROC else "closed"
    return "wait"


def decision(full: pd.DataFrame) -> str:
    if full.empty:
        return "No graph has finished yet."
    scores = dict(zip(full["graph"], full["AUROC with full supervision"]))
    lines = []
    if all(g in scores for g in EARLY_GRAPHS):
        two = [scores[g] for g in EARLY_GRAPHS]
        mean = float(np.mean(two))
        same_side = (min(two) >= PASS_AUROC) or (max(two) < PASS_AUROC)
        if same_side and abs(mean - PASS_AUROC) >= CLEAR_MARGIN:
            if mean >= PASS_AUROC:
                lines.append(f"Graphs 20000 and 20001: mean {mean:.4f}, clearly above {PASS_AUROC}. "
                             "Early decision: Stage 3 passes, and the main runs can start.")
            else:
                lines.append(f"Graphs 20000 and 20001: mean {mean:.4f}, clearly below {PASS_AUROC}. "
                             "Early decision: Stage 3 fails. " + IF_IT_FAILS)
        else:
            lines.append(f"Graphs 20000 and 20001: mean {mean:.4f}, not clear of {PASS_AUROC} by {CLEAR_MARGIN} "
                         "(or the two graphs fall on different sides). The decision waits for all four graphs.")
    if len(scores) == len(STAGE3_GRAPHS):
        mean4 = float(np.mean(list(scores.values())))
        lines.append(f"All four graphs: mean {mean4:.4f}. Final decision: Stage 3 "
                     + ("passes." if mean4 >= PASS_AUROC else "fails. " + IF_IT_FAILS))
    else:
        lines.append(f"{len(scores)} of {len(STAGE3_GRAPHS)} graphs finished; the final decision uses all four.")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", action="store_true", help="only show the results logged so far")
    p.add_argument("--seeds", default=None, help="run only these pilot graphs, separated by commas")
    p.add_argument("--trained-input-check", action="store_true",
                   help="only run the Stage 1 input check with graph 20000's trained weights (the lanes use this)")
    p.add_argument("--max-passes", type=int, default=None, help="cap every training (code tests only)")
    p.add_argument("--device", default=None, help="a device other than TGAT's own (code tests only)")
    args = p.parse_args()

    if args.trained_input_check:
        trained_input_check(args)
        return
    if not args.summary:
        seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else list(STAGE3_GRAPHS)
        unknown = set(seeds) - set(STAGE3_GRAPHS)
        if unknown:
            raise SystemExit(f"not graphs of Stage 3: {sorted(unknown)}")
        for i, seed in enumerate(seeds, 1):
            if finished(seed, counted()):
                print(f"[{i}/{len(seeds)}] TGAT, 3 layers, pilot graph {seed}, d = 2: already in the log, skipped")
            else:
                print(f"[{i}/{len(seeds)}] TGAT, 3 layers, pilot graph {seed}, d = 2, on {device_for('TGAT')}",
                      flush=True)
                if run_graph(seed, args) == "paused":
                    print("paused: the file results/pause exists, so no new graph is started")
                    break
            trained_input_check(args)

    tables = summary()
    pd.set_option("display.width", 200)
    for name, table in tables.items():
        if not table.empty:
            print(f"\n{name}:\n{table.to_string(index=False)}")
            table.to_csv(LOG.with_name(FILES[name]), index=False)
    print("\n" + decision(tables["stage 3"]))


if __name__ == "__main__":
    main()