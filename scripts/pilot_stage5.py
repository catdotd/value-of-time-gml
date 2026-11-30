"""Pilot Stage 5, the spread of the main-test summary, and the smallest
difference the main test can detect.

    python3 scripts/pilot_stage5.py              # runs 1-layer TGAT at d = 0 on the GPU
    python3 scripts/pilot_stage5.py --summary    # only show the results so far

The main test compares the average drop of TGAT at minimum depth between d = 0
and d = 2. The average drop of one graph is its AUROC with full supervision
minus its average AUROC over 1, 5, 20 and 50 labels per class, each budget
first averaged over its three labeled sets. This stage measures how much the
average drop varies from one pilot graph to another at each distance (five
graphs at d = 0, and the four graphs of Stage 3 at d = 2), and converts that
spread into the smallest true difference between the two distances that the
main test detects with a power of 0.8, with five graphs per distance.

This script runs 1-layer TGAT at d = 0 on the five pilot graphs at every
budget, on the GPU. A saved Stage 2 warm-up of the same graph is reused when
the code is unchanged, because the warm-up does not depend on the budget. The
d = 2 runs are the Stage 3 runs (scripts/pilot_stage3.py), which train 3-layer
TGAT at every budget.

The spread is the standard deviation of the average drop between graphs,
pooled over the two distances: each distance's variance is weighted by its
degrees of freedom, since d = 2 has four graphs, and the spread is assumed to
be the same at both distances. The larger of this spread and 0.031, the
spread of a simple stand-in learner with three labeled sets estimated before
the pilot, is used. The smallest detectable difference is the smallest true
difference, in steps of 0.005, at which the 95% Welch interval lies wholly
above zero in at least 80% of 20,000 simulated main tests.

The number is fixed here, from pilot graphs only, before any main result is
looked at. It is saved to results/stage5_sensitivity.json, and
scripts/analyze_results.py does not compute the main test until that file
exists. Every training is written to results/pilot_stage5.jsonl.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy import stats

from timeworth.reproducibility import PILOT_SEEDS
from timeworth.runs import run_setting, code_fingerprint, device_for, finished_records, read_lines

LOG = Path("results/pilot_stage5.jsonl")
STAGE3_LOG = Path("results/pilot_stage3.jsonl")
STAGE3_GRAPHS = (20000, 20001, 20002, 20003)   # as in scripts/pilot_stage3.py
RESULT = Path("results/stage5_sensitivity.json")
SMALL_BUDGETS = (1, 5, 20, 50)
STAND_IN_SPREAD = 0.031          # the stand-in learner's spread of the average drop, three labeled sets
SEEDS_PER_DISTANCE = 5
REPEATS = 20000                  # simulated main tests per difference
TARGET_POWER = 0.8


def average_drops(path: Path, distance: int, layers: int) -> dict[int, float]:
    """Each finished graph's average drop for TGAT with `layers` layers at `distance`."""
    e2e = [r for r in finished_records(read_lines(path)) if r["step"] == "end to end" and r["model"] == "TGAT"
           and r.get("layers") == layers and r["distance"] == distance and r["device"] == device_for("TGAT")
           and r["time condition"] == "full"]
    drops = {}
    for seed in sorted({r["seed"] for r in e2e}):
        at = {b: [r["AUROC at the stop"] for r in e2e if r["seed"] == seed and r["budget"] == b]
              for b in ("full",) + SMALL_BUDGETS}
        if len(at["full"]) == 1 and all(len(at[b]) == 3 for b in SMALL_BUDGETS):
            drops[seed] = at["full"][0] - float(np.mean([np.mean(at[b]) for b in SMALL_BUDGETS]))
    return drops


def welch_lower_bound(a, b):
    # Lower end of the 95% Welch interval for mean(a) - mean(b); each row is one simulated main test.
    n_a, n_b = a.shape[1], b.shape[1]
    var_a, var_b = a.var(axis=1, ddof=1) / n_a, b.var(axis=1, ddof=1) / n_b
    df = (var_a + var_b) ** 2 / (var_a ** 2 / (n_a - 1) + var_b ** 2 / (n_b - 1))
    return a.mean(axis=1) - b.mean(axis=1) - stats.t.ppf(0.975, df) * np.sqrt(var_a + var_b)


def detectable_difference(spread, n=SEEDS_PER_DISTANCE, target_power=TARGET_POWER, repeats=REPEATS, seed=0):
    # Smallest true difference (in steps of 0.005) that the Welch interval detects with the target power.
    rng = np.random.default_rng(seed)
    noise_a = rng.normal(0, spread, (repeats, n))
    noise_b = rng.normal(0, spread, (repeats, n))
    for difference in np.arange(0, 1.0, 0.005):
        if np.mean(welch_lower_bound(noise_a + difference, noise_b) > 0) >= target_power:
            return round(float(difference), 3)
    return float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", action="store_true", help="only show the results logged so far")
    p.add_argument("--max-passes", type=int, default=None, help="cap every training (code tests only)")
    p.add_argument("--device", default=None, help="a device other than TGAT's own (code tests only)")
    args = p.parse_args()

    if not args.summary:
        for i, seed in enumerate(PILOT_SEEDS, 1):
            name = f"TGAT, 1 layer, pilot graph {seed}, d = 0, every budget, on {device_for('TGAT')}"
            if seed in average_drops(LOG, 0, 1):
                print(f"[{i}/{len(PILOT_SEEDS)}] {name}: already in the log, skipped")
                continue
            print(f"[{i}/{len(PILOT_SEEDS)}] {name}", flush=True)
            argv = ["--dataset", "synthetic", "--distance", "0", "--seed", str(seed), "--model", "TGAT",
                    "--layers", "1", "--condition", "full", "--log", str(LOG)]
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

    d0, d2 = average_drops(LOG, 0, 1), average_drops(STAGE3_LOG, 2, 3)
    table = pd.DataFrame([{"distance": d, "graph": s, "average drop": round(v, 4)}
                          for d, drops in ((0, d0), (2, d2)) for s, v in drops.items()])
    if not table.empty:
        print(table.to_string(index=False))
    if len(d0) < len(PILOT_SEEDS) or len(d2) < len(STAGE3_GRAPHS):
        print(f"\n{len(d0)} of {len(PILOT_SEEDS)} graphs at d = 0 and {len(d2)} of {len(STAGE3_GRAPHS)} at d = 2 are "
              "finished; the number is computed once all are in.")
        return

    sd0, sd2 = float(np.std(list(d0.values()), ddof=1)), float(np.std(list(d2.values()), ddof=1))
    # The pooled spread: each distance's variance weighted by its degrees of freedom (5 graphs at d = 0, 4 at d = 2).
    n0, n2 = len(d0), len(d2)
    pooled = float(np.sqrt(((n0 - 1) * sd0 ** 2 + (n2 - 1) * sd2 ** 2) / (n0 + n2 - 2)))
    used = max(pooled, STAND_IN_SPREAD)
    result = {"spread at d = 0": round(sd0, 4), "spread at d = 2": round(sd2, 4), "pooled spread": round(pooled, 4),
              "stand-in learner's spread": STAND_IN_SPREAD, "spread used": round(used, 4),
              "smallest detectable difference (power 0.8, 5 graphs per distance)": detectable_difference(used),
              "graphs at d = 0": sorted(d0), "graphs at d = 2": sorted(d2),
              "computed at": time.strftime("%Y-%m-%d %H:%M:%S"), "code fingerprint": code_fingerprint("TGAT")}
    print("\n" + "\n".join(f"{k}: {v}" for k, v in result.items()))
    if RESULT.exists():
        print(f"\n{RESULT} already exists and is left unchanged: the number is fixed once.")
    else:
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(result, indent=2))
        print(f"\nSaved to {RESULT}.")


if __name__ == "__main__":
    main()