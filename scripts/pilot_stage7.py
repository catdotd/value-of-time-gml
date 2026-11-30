"""Pilot Stage 7, the stopping-quality check, on the synthetic graphs and on MOOC.

    python3 scripts/pilot_stage7.py                            # synthetic graphs: TGN and GraphMixer on the CPU
    python3 scripts/pilot_stage7.py --summary                  # only show the results so far
    python3 scripts/pilot_stage7.py --dataset mooc --summary   # the same for MOOC

The lanes (scripts/lane.py) run every Stage 7 run, so this script is mainly
used to show a summary.

The check asks if the stopping rule ends label training at a good point. A
sample of runs keeps training after the rule stops it, to three times the
stopping pass, and the score where the rule stopped is compared with the
score at the end of that longer run. Only end-to-end training is checked, so
these runs skip the frozen fits.

The sample is every temporal model (TGAT, TGN and GraphMixer) at 1 and 5
labels per class and with full supervision, on the first labeled set:

- Synthetic graphs: d = 2, pilot graphs 20000 and 20001, 18 runs. TGAT's six
  come from the Stage 3 runs on those graphs (scripts/pilot_stage3.py), which
  continue exactly these trainings; TGN's and GraphMixer's twelve are written
  to results/pilot_stage7.jsonl.
- MOOC: TGAT with 2 layers, as on all real data. TGAT and GraphMixer use pilot
  seeds 20000 and 20001, and TGN uses pilot seed 20000 only, 15 runs in all.
  Every score is measured on the pilot check set, so the MOOC test set stays
  unused. The runs are written to results/pilot_stage7_mooc.jsonl. Each
  model's MOOC runs may start once its own runs pass the check, and if all of
  them together fail, no further MOOC run starts.

The check passes when the average gap, the AUROC at the end of the longer run
minus the AUROC at the stop, is 0.02 or less in size. The summary also shows
the average size of the gaps and counts every run whose score at the stop is
more than 0.10 below its score at the end, a stop that came too early. Both
limits were set before the pilot. The summary is saved next to the log.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from timeworth.runs import device_for, finished_records, read_lines, run_setting

TOLERANCE = 0.02
TOO_EARLY = 0.10
GRAPHS = (20000, 20001)
# On MOOC, TGN's check uses one pilot seed; every other model, and every model on the synthetic graphs, uses both.
MOOC_GRAPHS = {"TGN": (20000,)}
BUDGETS = "1,5,full"
LOG = Path("results/pilot_stage7.jsonl")
MOOC_LOG = Path("results/pilot_stage7_mooc.jsonl")
STAGE3_LOG = Path("results/pilot_stage3.jsonl")
MODELS = ("GraphMixer", "TGN")                  # the models this script runs on the synthetic graphs
ALL_MODELS = ("TGAT", "GraphMixer", "TGN")
BUDGETS_CHECKED = 3                             # 1 and 5 labels per class, and full supervision


def graphs_for(dataset: str, model: str) -> tuple:
    """The pilot seeds of `model`'s check on `dataset`."""
    return MOOC_GRAPHS.get(model, GRAPHS) if dataset == "mooc" else GRAPHS


def runs_needed(dataset: str, models) -> int:
    return BUDGETS_CHECKED * sum(len(graphs_for(dataset, m)) for m in models)


def counted(path: Path) -> list[dict]:
    return finished_records(read_lines(path))


def finished(model: str, seed: int, records: list[dict]) -> bool:
    return any(r["model"] == model and r["seed"] == seed and r["device"] == device_for(model)
               and r["step"] == "end to end" for r in records)


def sample(dataset: str = "synthetic", models=ALL_MODELS) -> pd.DataFrame:
    """The runs of the check on one dataset: every continued training on each model's pilot seeds, for `models`."""
    if dataset == "synthetic":
        records = [r for r in counted(LOG) + counted(STAGE3_LOG) if r["distance"] == 2]
    else:
        records = [r for r in counted(MOOC_LOG) if r["dataset"] == dataset and r["scored on"] == "pilot check set"]
    rows = []
    for r in records:
        if (r["step"] == "end to end" and r["model"] in models and r["seed"] in graphs_for(dataset, r["model"])
                and r["labeled set"] == 0
                and r["budget"] in (1, 5, "full") and "passes in the longer run" in r
                and r["device"] == device_for(r["model"])):
            rows.append({"model": r["model"] + (f", {r['layers']} layers" if r.get("layers") else ""),
                         "device": r["device"], "seed": r["seed"], "budget": r["budget"],
                         "stopping pass": r["stopping pass"], "passes in the longer run": r["passes in the longer run"],
                         "AUROC at the stop": round(r["AUROC at the stop"], 4),
                         "AUROC at the end": round(r["AUROC at the end of the longer run"], 4),
                         "gap": round(r["AUROC at the end of the longer run"] - r["AUROC at the stop"], 4)})
    return pd.DataFrame(rows)


def status(dataset: str = "synthetic", models=ALL_MODELS) -> str:
    """For the lanes: 'open' when the runs of `models` are all in and pass, 'closed' when they fail, 'wait' otherwise."""
    table = sample(dataset, models)
    if len(table) < runs_needed(dataset, models):
        return "wait"
    return "open" if abs(float(table["gap"].mean())) <= TOLERANCE else "closed"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("synthetic", "mooc"), default="synthetic")
    p.add_argument("--summary", action="store_true", help="only show the results logged so far")
    p.add_argument("--max-passes", type=int, default=None, help="cap every training (code tests only)")
    p.add_argument("--device", default=None, help="a device other than each model's own (code tests only)")
    args = p.parse_args()

    if not args.summary and args.dataset == "synthetic":
        todo = [(m, s) for m in MODELS for s in GRAPHS]
        for i, (model, seed) in enumerate(todo, 1):
            name = f"{model}, pilot graph {seed}, d = 2, on {device_for(model)}"
            if finished(model, seed, counted(LOG)):
                print(f"[{i}/{len(todo)}] {name}: already in the log, skipped")
                continue
            print(f"[{i}/{len(todo)}] {name}", flush=True)
            argv = ["--dataset", "synthetic", "--distance", "2", "--seed", str(seed), "--model", model,
                    "--condition", "full", "--budgets", BUDGETS, "--sets", "1", "--no-frozen",
                    "--continue-factor", "3", "--continue-budgets", BUDGETS, "--log", str(LOG)]
            if args.max_passes:
                argv += ["--max-passes", str(args.max_passes)]
            if args.device:
                argv += ["--device", args.device, "--any-device"]
            outcome = run_setting(argv)
            if outcome == "busy":
                print("  already running in another process; left to it")
            elif outcome == "paused":
                print("paused: the file results/pause exists, so no new setting is started")
                break
    elif not args.summary:
        print("The MOOC runs of this stage are run by the lanes (scripts/lane.py); showing the summary.")

    table = sample(args.dataset)
    if table.empty:
        print("Nothing in the logs yet.")
        return
    pd.set_option("display.width", 200)
    print(table.sort_values(["model", "seed"]).to_string(index=False))
    out = LOG if args.dataset == "synthetic" else MOOC_LOG
    table.to_csv(out.with_name(out.stem + "_summary.csv"), index=False)
    for models, label in ((("GraphMixer", "TGN"), "TGN and GraphMixer"), (ALL_MODELS, "all three models")):
        part = table[table["model"].str.split(",").str[0].isin(models)]
        if part.empty:
            continue
        average, size = float(part["gap"].mean()), float(part["gap"].abs().mean())
        needed = runs_needed(args.dataset, models)
        print(f"\n{label}: {len(part)} of {needed} runs. Average gap (end minus stop): {average:+.4f}; average size "
              f"of the gaps: {size:.4f}; too-early stops (more than {TOO_EARLY} below the end): "
              f"{int((part['gap'] > TOO_EARLY).sum())}.")
        if len(part) < needed:
            print("  Decided once all of these runs are in.")
        else:
            print(f"  {'Passes' if abs(average) <= TOLERANCE else 'Fails'} (tolerance {TOLERANCE}).")


if __name__ == "__main__":
    main()