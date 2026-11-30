"""Pilot Stage 1, the constant-prediction check, on pilot graph 20000.

    python3 scripts/pilot_stage1.py              # run every check
    python3 scripts/pilot_stage1.py --summary    # only show the results logged so far

On the synthetic graphs every target has the same structure. Under removed
time and under order only, every target therefore receives exactly the same
input, so a model, trained or not, must give every target the same score. The
same holds for GraphMixer and the GRU under full timestamps at d = 1 and d = 2,
because they read only the target's own events, whose times are the same for
every target at those distances, and for the features-only classifier and
GraphSAGE, which read no time. If any of these settings gives targets
different scores, information is leaking in or the code has a bug.

Part 1: trained checks, all with full supervision on pilot graph 20000.

- TGAT with 1 layer at d = 0 and 2 layers at d = 1, and TGN and GraphMixer at
  each distance, under removed time and under order only: a warm-up, a
  frozen-classifier fit and an end-to-end training each;
- GraphMixer and the GRU under full timestamps at d = 1 and d = 2;
- the GRU under removed time and order only at each distance;
- the features-only classifier and GraphSAGE once per distance.

These run the whole pipeline of the experiments: the data, the warm-up, the
label training and the scoring. Each setting runs in its own Python process.

Part 2: the input check for 3-layer TGAT. A model given identical inputs gives
identical outputs whatever its weights, and training changes only the weights,
so a leak can only show up as targets with different inputs. For 3-layer TGAT
at each distance, under removed time and under order only, the check builds
the model with three different sets of random weights and confirms that all
1,000 test targets get exactly the same representation. It is repeated with
the trained 3-layer weights from Stage 3 (--trained-weights). Training the six
3-layer settings instead is possible with --include-3-layer-training.

The check passes when, in every training, the highest and lowest test scores
differ by less than 0.00001 (equal up to rounding), and when, in every input
check, the representations of all test targets differ by less than 0.00001.
Every result is written to results/pilot_stage1.jsonl as soon as it is ready,
and running the script again skips everything already in the log. The summary
is printed at the end and saved to results/pilot_stage1_summary.csv.

Every model runs on its own device (TGAT on the GPU, the other models on the
CPU; see timeworth/runs.py), and a setting counts as done only on that
device. --models runs only some models, so the CPU models can run in a second
terminal while TGAT uses the GPU:

    python3 scripts/pilot_stage1.py --models "features-only MLP,GraphSAGE,GRU,GraphMixer,TGN"
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd

from timeworth.reproducibility import PILOT_SEEDS
from timeworth.runs import run_setting, device_for, finished_records, read_lines

GRAPH_SEED = PILOT_SEEDS[0]                 # pilot graph 20000
EQUAL_UP_TO_ROUNDING = 0.00001              # largest allowed gap between the highest and lowest output
WEIGHT_SETS = (0, 1, 2)                     # the random weight sets of the 3-layer input check
LOG = Path("results/pilot_stage1.jsonl")


def settings(include_three_layer_training: bool = False) -> list[dict]:
    """The trained settings of Stage 1, from the quickest to the slowest to run."""
    out = []
    for d in (0, 1, 2):
        for model in ("features-only MLP", "GraphSAGE"):
            out.append({"model": model, "distance": d, "condition": "full"})       # these read no time
    for d in (0, 1, 2):
        for condition in ("removed", "order") + (("full",) if d > 0 else ()):
            out.append({"model": "GRU", "distance": d, "condition": condition})
    for d in (0, 1, 2):
        for condition in ("removed", "order") + (("full",) if d > 0 else ()):
            out.append({"model": "GraphMixer", "distance": d, "condition": condition})
    for d in (0, 1, 2):
        for condition in ("removed", "order"):
            out.append({"model": "TGN", "distance": d, "condition": condition})
    # TGAT is trained with 1 layer (d = 0) and 2 layers (d = 1); 3 layers used only when asked for (see Part 2 above).
    tgat = [(1, 0), (2, 1)] + ([(3, 0), (3, 1), (3, 2)] if include_three_layer_training else [])
    for layers, d in tgat:
        for condition in ("removed", "order"):
            out.append({"model": "TGAT", "layers": layers, "distance": d, "condition": condition})
    return out


def input_checks() -> list[dict]:
    """The input checks of 3-layer TGAT: every distance, both conditions, three random weight sets."""
    return [{"model": "TGAT", "layers": 3, "distance": d, "condition": condition, "weight set": w}
            for d in (0, 1, 2) for condition in ("removed", "order") for w in WEIGHT_SETS]


def describe(s: dict) -> str:
    layers = f", {s['layers']} layers" if s.get("layers") else ""
    if s.get("weights") == "trained":
        weights = ", trained weights"
    else:
        weights = f", random weight set {s['weight set']}" if "weight set" in s else ""
    return f"{s['model']}{layers}, d = {s['distance']}, {s['condition']}{weights}, on {device_for(s['model'])}"


def matches(record: dict, s: dict) -> bool:
    return (record["model"] == s["model"] and record["distance"] == s["distance"]
            and record["time condition"] == s["condition"] and record.get("layers") == s.get("layers")
            and record.get("weight set") == s.get("weight set")
            and record.get("weights", "random") == s.get("weights", "random")
            and record["device"] == device_for(s["model"]))


def read_log() -> list[dict]:
    """The lines of the log that count: the latest finished attempt of each
    setting (see timeworth/runs.py)."""
    return finished_records(read_lines(LOG), needs_label_rule=False)


def finished(s: dict, records: list[dict]) -> bool:
    # A trained setting is finished once a finished attempt of it on the model's own device is in the log;
    # an input check, once its line is in the log.
    last_step = "input check" if "weight set" in s else "end to end"
    return any(matches(r, s) and r["step"] == last_step for r in records)


def run_input_check(s: dict, device) -> dict:
    """Build 3-layer TGAT with one set of random weights and compare the representations of all test targets."""
    import numpy as np
    import torch

    from timeworth.pipeline import synthetic_graph_data
    from timeworth.reproducibility import set_seed
    from timeworth.synthetic import generate_graph
    from timeworth.tgat import embed_targets, make_tgat

    data = synthetic_graph_data(generate_graph(s["distance"], GRAPH_SEED))
    set_seed(s["weight set"])                   # a different set of random weights for each weight set
    model = make_tgat(data, s["layers"], s["condition"], device=device)
    model.eval()
    started = time.time()
    with torch.no_grad():
        out = embed_targets(model, data, data.split.test).cpu().numpy()
    return {"model": "TGAT", "layers": s["layers"], "distance": s["distance"], "seed": GRAPH_SEED,
            "time condition": s["condition"], "weight set": s["weight set"], "step": "input check",
            "different outputs": int(len(np.unique(out, axis=0))),
            "output spread": float(np.abs(out - out[0]).max()),
            "seconds": time.time() - started, "device": str(device)}


def run_trained_input_check(distance: int, condition: str, weights_file: Path, device) -> dict:
    """The input check with trained weights: 3-layer TGAT trained in Stage 3, under removed time or order only.

    The weights were trained with full timestamps at d = 2. The time condition
    changes only the gaps the model reads, not its weights, so the same
    weights fit the model under every condition and at every distance.
    """
    import numpy as np
    import torch

    from timeworth.pipeline import synthetic_graph_data
    from timeworth.synthetic import generate_graph
    from timeworth.tgat import embed_targets
    from timeworth.training import make_encoder

    saved = torch.load(weights_file, map_location="cpu", weights_only=False)
    data = synthetic_graph_data(generate_graph(distance, GRAPH_SEED))
    encoder = make_encoder(data, "TGAT", condition, 3, device=device)
    encoder.load_state_dict({k: v.to(device) for k, v in saved["weights"].items()})
    encoder.eval()
    started = time.time()
    with torch.no_grad():
        out = embed_targets(encoder.model, data, data.split.test).cpu().numpy()
    return {"model": "TGAT", "layers": 3, "distance": distance, "seed": GRAPH_SEED, "time condition": condition,
            "weight set": None, "weights": "trained", "weights file": weights_file.name,
            "weights trained in attempt": saved["attempt"], "step": "input check",
            "different outputs": int(len(np.unique(out, axis=0))), "output spread": float(np.abs(out - out[0]).max()),
            "seconds": time.time() - started, "device": str(device)}


def summary() -> pd.DataFrame:
    """One row per training or input check in the log, with the spread of its outputs and the check's result."""
    rows = []
    for r in read_log():
        if r["step"] == "warm-up":
            continue
        if r["step"] == "input check":
            different, spread, auroc, stop = r["different outputs"], r["output spread"], "", ""
            compared = (f"representations, weight set {r['weight set']}" if r.get("weights", "random") == "random"
                        else "representations, trained weights")
        else:
            different, spread = r["different scores at the stop"], r["score spread at the stop"]
            auroc, stop, compared = round(r["AUROC at the stop"], 4), r["stopping pass"], "scores"
        rows.append({"model": r["model"], "device": r["device"], "layers": r.get("layers") or "",
                     "distance": r["distance"],
                     "time condition": r["time condition"], "step": r["step"], "compared": compared,
                     "different outputs": different, "spread": spread, "AUROC": auroc, "stopping pass": stop,
                     "passes": "pass" if spread < EQUAL_UP_TO_ROUNDING else "FAIL"})
    return pd.DataFrame(rows)


def status(models: list[str]) -> str:
    """For the lanes: 'open' when every trained check of `models` passed on its own device, 'closed' when one
    failed, 'wait' while some are not finished."""
    records = read_log()
    result = "open"
    for s in settings():
        if s["model"] not in models:
            continue
        mine = [r for r in records if matches(r, s) and r["step"] in ("frozen", "end to end")]
        if not any(r["step"] == "end to end" for r in mine):
            result = "wait" if result != "closed" else result
        elif any(r["score spread at the stop"] >= EQUAL_UP_TO_ROUNDING for r in mine):
            return "closed"
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", action="store_true", help="only show the results logged so far")
    p.add_argument("--include-3-layer-training", action="store_true",
                   help="also train the six 3-layer TGAT settings (slow)")
    p.add_argument("--models", "--only", dest="only", default=None,
                   help="run only these models, separated by commas")
    p.add_argument("--trained-weights", default=None,
                   help="only run the input check with these trained 3-layer weights (Stage 3 starts this itself)")
    p.add_argument("--max-passes", type=int, default=None, help="cap every training (code tests only)")
    p.add_argument("--device", default=None, help="a device other than each model's own (code tests only)")
    args = p.parse_args()

    if args.trained_weights:
        # The input check with the trained 3-layer weights from Stage 3, at every distance, under both conditions.
        from timeworth.pipeline import pick_device
        from timeworth.training import log_run
        device = pick_device(args.device or device_for("TGAT"))
        for d in (0, 1, 2):
            for condition in ("removed", "order"):
                s = {"model": "TGAT", "layers": 3, "distance": d, "condition": condition, "weight set": None,
                     "weights": "trained"}
                record = run_trained_input_check(d, condition, Path(args.trained_weights), device)
                log_run(LOG, record)
                print(f"[input check, trained weights] {describe(s)}: {record['different outputs']} different "
                      f"representation(s) among 1,000 test targets", flush=True)
    elif not args.summary:
        # Part 1: trained checks, each in a fresh Python process.
        todo = settings(args.include_3_layer_training)
        if args.only:
            todo = [s for s in todo if s["model"] in args.only.split(",")]
        for i, s in enumerate(todo, 1):
            if finished(s, read_log()):
                print(f"[{i}/{len(todo)}] {describe(s)}: already in the log, skipped")
                continue
            print(f"[{i}/{len(todo)}] {describe(s)}", flush=True)
            # No --device: run_one puts every model on its own device.
            argv = ["--dataset", "synthetic", "--distance", str(s["distance"]), "--seed", str(GRAPH_SEED),
                    "--model", s["model"], "--condition", s["condition"], "--budgets", "full", "--log", str(LOG)]
            if s.get("layers"):
                argv += ["--layers", str(s["layers"])]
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

        # Part 2: the input check of 3-layer TGAT (seconds each, no training).
        if not args.only or "TGAT" in args.only.split(","):
            from timeworth.pipeline import pick_device
            from timeworth.training import log_run
            device = pick_device(args.device or device_for("TGAT"))
            checks = input_checks()
            for i, s in enumerate(checks, 1):
                if finished(s, read_log()):
                    print(f"[input check {i}/{len(checks)}] {describe(s)}: already in the log, skipped")
                    continue
                record = run_input_check(s, device)
                log_run(LOG, record)
                print(f"[input check {i}/{len(checks)}] {describe(s)}: {record['different outputs']} different "
                      f"representation(s) among 1,000 test targets", flush=True)

    table = summary()
    if table.empty:
        print("Nothing in the log yet.")
        return
    pd.set_option("display.width", 220)
    print(table.to_string(index=False))
    table.to_csv(LOG.with_name("pilot_stage1_summary.csv"), index=False)
    failed = table[table["passes"] == "FAIL"]
    print("\nEvery target got the same output in every check: Stage 1 passes." if failed.empty
          else f"\n{len(failed)} check(s) gave targets different outputs: Stage 1 fails for these settings.")


if __name__ == "__main__":
    main()
