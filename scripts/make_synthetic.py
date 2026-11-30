"""Generate, check and save the synthetic graphs

    python scripts/make_synthetic.py --block main     # seeds 10000-10004
    python scripts/make_synthetic.py --block pilot    # seeds 20000-20004

Each graph is saved as data/synthetic/<block>/d<distance>_s<seed>.npz, and the
result of every check is written to check_report.csv in the same folder. The
script stops with an error if any check fails, so no faulty graph is saved
silently.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from timeworth.reproducibility import MAIN_SEEDS, PILOT_SEEDS
from timeworth.synthetic import generate_graph, save_graph
from timeworth.synthetic_checks import check_graph


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("main", "pilot"), required=True)
    parser.add_argument("--out", default="data/synthetic")
    args = parser.parse_args()

    seeds = MAIN_SEEDS if args.block == "main" else PILOT_SEEDS
    folder = os.path.join(args.out, args.block)
    os.makedirs(folder, exist_ok=True)

    rows, failures = [], []
    for distance in (0, 1, 2):
        for seed in seeds:
            g = generate_graph(distance, seed)
            results = check_graph(g)
            for r in results:
                rows.append({"distance": distance, "seed": seed, "check": r.name,
                             "result": {True: "pass", False: "fail", None: "reported"}[r.passed],
                             "detail": r.detail})
            failed = [r for r in results if r.passed is False]
            if failed:
                failures.append((distance, seed, failed))
            else:
                save_graph(g, os.path.join(folder, f"d{distance}_s{seed}.npz"))
            print(f"distance {distance}, seed {seed}: "
                  + ("all checks pass" if not failed else f"{len(failed)} check(s) FAILED"))

    with open(os.path.join(folder, "check_report.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["distance", "seed", "check", "result", "detail"])
        writer.writeheader()
        writer.writerows(rows)

    if failures:
        for distance, seed, failed in failures:
            print(f"\nFAILED at distance {distance}, seed {seed}:")
            for r in failed:
                print("  ", r)
        sys.exit("The generator must be fixed and the graphs regenerated before any training.")


if __name__ == "__main__":
    main()
