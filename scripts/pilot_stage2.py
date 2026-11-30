"""Pilot Stage 2, the training check, on the five pilot graphs at d = 0.

    python3 scripts/pilot_stage2.py --models TGAT                 # on the GPU
    python3 scripts/pilot_stage2.py --models GraphMixer,TGN       # on the CPU, in a second terminal
    python3 scripts/pilot_stage2.py --summary                     # only show the results so far

Without --models, every model runs, one after the other.

At d = 0 the class signal is in the target's own events, the easiest place for
any model to find it. If a temporal model cannot learn it there with full
labels, its training has a problem (for example in the warm-up, or in how the
labels reach the model), and comparing distances would mean nothing until that
is fixed.

TGAT with 1 layer, TGN and GraphMixer each run on the five pilot graphs (seeds
20000 to 20004) at d = 0, with full timestamps and full supervision: a
warm-up, a frozen-classifier fit and an end-to-end training each. Each setting
runs in its own Python process, on the model's own device (TGAT on the GPU,
TGN and GraphMixer on the CPU; see timeworth/runs.py), so two terminals can
run at the same time. Both write to results/pilot_stage2.jsonl; the log is
locked while a line is written, so their lines never mix. Running the script
again skips every setting already finished on its model's device, and a
setting that was stopped partway continues from its saved warm-up.

The check passes when each model's mean test AUROC over the five graphs, after
end-to-end training, is at least 0.66. The frozen fits are reported next to
it. The summary is printed at the end and saved to
results/pilot_stage2_summary.csv.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from timeworth.reproducibility import PILOT_SEEDS
from timeworth.runs import run_setting, device_for, finished_records, read_lines

PASS_AUROC = 0.66
LOG = Path("results/pilot_stage2.jsonl")
MODELS = [{"model": "TGAT", "layers": 1}, {"model": "GraphMixer"}, {"model": "TGN"}]   # quickest first


def settings(models: list[str] | None = None) -> list[dict]:
    """Every setting of Stage 2: each model on each pilot graph at d = 0 (only `models`, when given)."""
    chosen = [m for m in MODELS if models is None or m["model"] in models]
    return [{**m, "seed": seed} for m in chosen for seed in PILOT_SEEDS]


def describe(s: dict) -> str:
    layers = f", {s['layers']} layer" if s.get("layers") else ""
    return f"{s['model']}{layers}, pilot graph {s['seed']}, d = 0, on {device_for(s['model'])}"


def counted() -> list[dict]:
    """The lines of the log that count: the latest finished attempt of each setting (see timeworth/runs.py)."""
    return finished_records(read_lines(LOG))


def finished(s: dict, records: list[dict]) -> bool:
    return any(r["model"] == s["model"] and r["seed"] == s["seed"] and r.get("layers") == s.get("layers")
               and r["device"] == device_for(s["model"]) and r["step"] == "end to end" for r in records)


def summary() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per training, and one row per model with its mean test AUROC and the check's result."""
    rows = [{"model": r["model"] + (f", {r['layers']} layer" if r.get("layers") else ""), "device": r["device"],
             "own device": r["device"] == device_for(r["model"]),
             "seed": r["seed"], "step": r["step"], "AUROC": round(r["AUROC at the stop"], 4),
             "stopping pass": r["stopping pass"]}
            for r in counted() if r["step"] in ("frozen", "end to end")]
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs, runs
    means = runs.groupby(["model", "device", "own device", "step"])["AUROC"].agg(["mean", "std", "count"]).reset_index()
    means = means.rename(columns={"mean": "mean AUROC", "std": "spread between graphs", "count": "graphs"})
    means[["mean AUROC", "spread between graphs"]] = means[["mean AUROC", "spread between graphs"]].round(4)
    means["passes"] = ["" if step != "end to end" else ("pass" if m >= PASS_AUROC else "FAIL")
                       for step, m in zip(means["step"], means["mean AUROC"])]
    return runs, means


def status(models: list[str]) -> str:
    """For the lanes: 'open' when every model in `models` passed, 'closed' when one failed, 'wait' otherwise."""
    _, means = summary()
    if means.empty:
        return "wait"
    names = {"TGAT": "TGAT, 1 layer", "GraphMixer": "GraphMixer", "TGN": "TGN"}
    result = "open"
    for m in models:
        row = means[(means["model"] == names[m]) & (means["step"] == "end to end") & means["own device"]]
        if row.empty or int(row["graphs"].iloc[0]) < len(PILOT_SEEDS):
            result = "wait" if result != "closed" else result
        elif row["passes"].iloc[0] != "pass":
            result = "closed"
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", action="store_true", help="only show the results logged so far")
    p.add_argument("--models", default=None, help="run only these models, separated by commas")
    p.add_argument("--max-passes", type=int, default=None, help="cap every training (code tests only)")
    p.add_argument("--device", default=None, help="a device other than each model's own (code tests only)")
    args = p.parse_args()

    if not args.summary:
        todo = settings(args.models.split(",") if args.models else None)
        for i, s in enumerate(todo, 1):
            if finished(s, counted()):
                print(f"[{i}/{len(todo)}] {describe(s)}: already in the log, skipped")
                continue
            print(f"[{i}/{len(todo)}] {describe(s)}", flush=True)
            # No --device: run_one puts every model on its own device.
            argv = ["--dataset", "synthetic", "--distance", "0", "--seed", str(s["seed"]), "--model", s["model"],
                    "--condition", "full", "--budgets", "full", "--log", str(LOG)]
            if s.get("layers"):
                argv += ["--layers", str(s["layers"])]
            if args.max_passes:
                argv += ["--max-passes", str(args.max_passes)]
            if args.device:
                argv += ["--device", args.device, "--any-device"]
            # A fresh Python process for every setting, so memory is handed back between settings.
            outcome = run_setting(argv)
            if outcome == "busy":
                print("  already running in another process; left to it")
            elif outcome == "paused":
                print("paused: the file results/pause exists, so no new setting is started")
                break

    runs, means = summary()
    if runs.empty:
        print("Nothing in the log yet.")
        return
    pd.set_option("display.width", 200)
    print(runs.to_string(index=False))
    print()
    print(means.to_string(index=False))
    means.to_csv(LOG.with_name("pilot_stage2_summary.csv"), index=False)
    # The check is decided on each model's own device; runs on another device are shown as a record only.
    checked = means[(means["step"] == "end to end") & means["own device"]]
    complete = (checked["graphs"] == len(PILOT_SEEDS)).all() and len(checked) == len(MODELS)
    if not complete:
        print("\nNot every model has run on all five graphs yet.")
    elif (checked["passes"] == "pass").all():
        print(f"\nEvery model reaches a mean test AUROC of at least {PASS_AUROC}: Stage 2 passes.")
    else:
        print(f"\nA model stays below a mean test AUROC of {PASS_AUROC}: Stage 2 fails for that model.")


if __name__ == "__main__":
    main()
