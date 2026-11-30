"""Analysis of the main results: the value of time as labels become scarce and
as the timing signal moves away from the target.

    python3 scripts/analyze_results.py

The script only reads the run logs, so it can be run at any time. It writes to
results/analysis/:

- report.md: every result from the runs.
- CSV tables with the numbers behind the report.
- PNG charts.

How the results are computed:

1. Only finished runs count: a run counts once its last log line, "setting
   finished", is written. Each model runs on its fixed device with the final
   stopping rule, and only test-set scores are used. Pilot graphs and the MOOC
   pilot check set are not used as results.

2. With 1, 5, 20 or 50 labels per class, each graph is trained on three random
   labeled sets, and their scores are averaged into one score per graph and
   budget. With full supervision, each graph has one training.

3. Value of time. On the synthetic graphs, removing time gives every target the
   same input, so the AUROC without time is exactly 0.5 (confirmed by
   scripts/pilot_stage1.py), and the value of time is the AUROC minus 0.5. On
   MOOC, it is the score with full timestamps minus the score with time
   removed, for the same seed and budget, so the two runs share their labeled
   targets and starting weights.

4. Means over graphs or seeds have 95% confidence intervals from the
   t-distribution, which suits a small number of values.

5. Main test, which was fixed before any result was seen. For TGAT at minimum
   depth (1 layer at d = 0, 3 layers at d = 2), each graph's average drop is its
   AUROC with full supervision minus its mean AUROC over 1, 5, 20 and 50 labels
   per class. The test compares the mean average drop at d = 2 with the mean at
   d = 0, using a 95% Welch interval, because the two distances use different
   graphs that may vary differently. The hypothesis is supported if the whole
   interval lies above zero. A result that is not supported does not show that
   the effect is absent: the smallest detectable difference, saved by
   scripts/pilot_stage5.py before any main result existed, shows how large an
   effect could have been missed. The main test does not run without that
   saved number.

6. Secondary results: the same comparison at d = 1, TGN, the frozen fits,
   GraphMixer, the GRU, training length, and MOOC.

Runs are not dropped because of their score, and each graph's own numbers are
listed next to the averages.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy import stats

from timeworth.reproducibility import MAIN_SEEDS
from timeworth.runs import device_for, finished_records, read_lines

SYNTHETIC_LOG = Path("results/main.jsonl")
MOOC_LOG = Path("results/main_mooc.jsonl")
STAGE1_LOG = Path("results/pilot_stage1.jsonl")
STAGE5_FILE = Path("results/stage5_sensitivity.json")
# The name under which pilot Stage 5 (scripts/pilot_stage5.py) saves its number in that file.
STAGE5_KEY = "smallest detectable difference (power 0.8, 5 graphs per distance)"
OUT = Path("results/analysis")

SMALL_BUDGETS = ("1", "5", "20", "50")   # labels per class (kept as text, like "full")
BUDGETS = SMALL_BUDGETS + ("full",)
LABELED_SETS = 3                         # random choices of labeled targets for each small budget
DISTANCES = (0, 1, 2)
MINIMUM_DEPTH = {0: 1, 1: 2, 2: 3}      # TGAT's layers: the fewest that reach the signal at each distance
CHANCE_AUROC = 0.5                      # AUROC of a model that gives every target the same score
GUESS_LIMIT = 5000                      # a training still at the level of a guess stops at this pass

# The synthetic settings that were not run on the main graphs, because every target gets the same input there and
# so the same score: their value of time is 0 by construction, confirmed by pilot Stage 1
ZERO_BY_CONSTRUCTION = [("GraphMixer", 1), ("GraphMixer", 2), ("GRU", 1), ("GRU", 2),
                        ("features-only MLP", 0), ("features-only MLP", 1), ("features-only MLP", 2),
                        ("GraphSAGE", 0), ("GraphSAGE", 1), ("GraphSAGE", 2)]


# 1. Results that count

def counted_trainings(path: Path, dataset: str) -> list[dict]:
    """Every finished training on labels of one dataset, scored on the test set, on the model's own device."""
    if not path.exists():
        return []
    return [r for r in finished_records(read_lines(path))
            if r.get("step") in ("end to end", "frozen") and r.get("dataset") == dataset
            and r.get("scored on") == "test set" and r.get("device") == device_for(r["model"])
            and r.get("removed group") is None]          # selective time removal is analyzed separately


def model_name(model: str, layers) -> str:
    return f"TGAT, {layers} layer{'s' if layers != 1 else ''}" if model == "TGAT" else model


# 2. One score per graph (or seed) and budget

def scores_per_graph(trainings: list[dict], metric: str = "AUROC") -> pd.DataFrame:
    """One row per model, distance, time condition, training type, graph and budget.
    For the small budgets, the score is the average over the three labeled sets;
    a graph and budget with fewer than three finished sets is left out (and
    listed in the report as incomplete). Full supervision has one training.
    """
    rows = [{"model": model_name(r["model"], r.get("layers")), "distance": r.get("distance"),
             "condition": r["time condition"], "training": r["step"], "graph": r["seed"], "budget": str(r["budget"]),
             "labeled set": r["labeled set"], "score": r[f"{metric} at the stop"]} for r in trainings]
    if not rows:
        return pd.DataFrame(columns=["model", "distance", "condition", "training", "graph", "budget", "score",
                                     "labeled sets"])
    table = pd.DataFrame(rows)
    keys = ["model", "distance", "condition", "training", "graph", "budget"]
    grouped = table.groupby(keys, dropna=False).agg(score=("score", "mean"), **{"labeled sets": ("score", "size")})
    grouped = grouped.reset_index()
    needed = grouped["budget"].map(lambda b: 1 if b == "full" else LABELED_SETS)
    return grouped[grouped["labeled sets"] == needed].reset_index(drop=True)


# 3 and 4. Averages with 95% confidence intervals

def mean_with_interval(values) -> tuple[float, float, float, int]:
    """The mean of a few values and its 95% confidence interval from the
    t-distribution: (mean, low, high, count).
    With a single value there is no interval (low and high are not a number).
    """
    values = np.asarray(list(values), dtype=float)
    n = len(values)
    if n == 0:
        return math.nan, math.nan, math.nan, 0
    mean = float(values.mean())
    if n == 1:
        return mean, math.nan, math.nan, 1
    half_width = float(stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / math.sqrt(n))
    return mean, mean - half_width, mean + half_width, n


def welch_interval(a, b) -> tuple[float, float, float]:
    """The difference mean(a) - mean(b) and its 95% Welch interval: (difference, low, high).

    Pilot Stage 5 (scripts/pilot_stage5.py) uses the same formula, so the main
    test is computed exactly as its sensitivity was estimated.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    difference = float(a.mean() - b.mean())
    var_a, var_b = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if var_a + var_b == 0:
        return difference, difference, difference
    df = (var_a + var_b) ** 2 / (var_a ** 2 / (len(a) - 1) + var_b ** 2 / (len(b) - 1))
    half_width = float(stats.t.ppf(0.975, df) * math.sqrt(var_a + var_b))
    return difference, difference - half_width, difference + half_width


# Synthetic graphs

def synthetic_value_of_time(per_graph: pd.DataFrame) -> pd.DataFrame:
    """The value of time (AUROC minus 0.5) for every model, distance, training type and budget, averaged over graphs."""
    rows = []
    for (model, distance, training, budget), part in per_graph.groupby(["model", "distance", "training", "budget"]):
        mean, low, high, n = mean_with_interval(part["score"] - CHANCE_AUROC)
        rows.append({"model": model, "distance": distance, "training": training, "budget": budget,
                     "mean AUROC": round(float(part["score"].mean()), 4), "value of time": round(mean, 4),
                     "95% interval, low": round(low, 4), "95% interval, high": round(high, 4), "graphs": n})
    return pd.DataFrame(rows)


SAME_SCORE = {}   # (model, distance, graph) -> how many different scores the test targets got with full supervision
LEARNED = {}      # (model, distance, graph) -> False if full supervision never left the level of a guess


def remember_same_scores(trainings: list[dict]) -> None:
    """Note, for each graph, how many different scores its full-supervision
    training gave the test targets.
    One different score means every target got the same score: the model
    learned nothing even with full supervision (as observed on pilot graph 20001).
    """
    SAME_SCORE.clear()
    LEARNED.clear()
    for r in trainings:
        if r["step"] == "end to end" and str(r["budget"]) == "full" and r["time condition"] == "full":
            key = (model_name(r["model"], r.get("layers")), r.get("distance"), r["seed"])
            SAME_SCORE[key] = r.get("different scores at the stop")
            # The stopping rule test: a training that ran to the 5,000-pass limit never brought its loss
            # clearly below the loss of a guess, so it learned nothing from its labels.
            LEARNED[key] = not r.get("stopped at the limit (still at the level of a guess)", False)


def average_drops(per_graph: pd.DataFrame, model: str, distance: int, training: str = "end to end") -> pd.DataFrame:
    """Each graph's average drop: AUROC with full supervision minus the average
    AUROC over the four small budgets.
    On the synthetic graphs this equals the value of time with full supervision
    minus its average over the small budgets, because the 0.5 cancels. Only
    graphs with every budget complete are included.
    """
    part = per_graph[(per_graph["model"] == model) & (per_graph["distance"] == distance)
                     & (per_graph["training"] == training)]
    rows = []
    for graph, g in part.groupby("graph"):
        by_budget = dict(zip(g["budget"], g["score"]))
        if all(b in by_budget for b in BUDGETS):
            small = float(np.mean([by_budget[b] for b in SMALL_BUDGETS]))
            rows.append({"model": model, "distance": distance, "graph": graph,
                         **{f"AUROC, {b} per class": round(by_budget[b], 4) for b in SMALL_BUDGETS},
                         "AUROC, full supervision": round(by_budget["full"], 4),
                         "average over the small budgets": round(small, 4),
                         "average drop": round(by_budget["full"] - small, 4),
                         "different scores with full supervision": SAME_SCORE.get((model, distance, graph), ""),
                         "learned with full supervision": "yes" if LEARNED.get((model, distance, graph), True)
                         else "no"})
    return pd.DataFrame(rows)


def compare(label: str, far: pd.DataFrame, near: pd.DataFrame) -> dict:
    """The difference in mean average drop between two groups of graphs (far minus near), with 95% Welch
    interval; used for the secondary comparisons."""
    result = {"comparison": label, "graphs, far": len(far), "graphs, near": len(near)}
    if len(far) >= 2 and len(near) >= 2:
        difference, low, high = welch_interval(far["average drop"], near["average drop"])
        result.update({"mean average drop, far": round(float(far["average drop"].mean()), 4),
                       "mean average drop, near": round(float(near["average drop"].mean()), 4),
                       "difference (far minus near)": round(difference, 4),
                       "95% interval, low": round(low, 4), "95% interval, high": round(high, 4)})
    return result


def main_test(per_graph: pd.DataFrame, stage5: dict | None) -> dict:
    """The main test of the study, which was fixed before any result was seen."""
    tgat_near, tgat_far = model_name("TGAT", MINIMUM_DEPTH[0]), model_name("TGAT", MINIMUM_DEPTH[2])
    near = average_drops(per_graph, tgat_near, 0)
    far = average_drops(per_graph, tgat_far, 2)
    result = {"graphs at d = 0": len(near), "graphs at d = 2": len(far)}
    if stage5 is None:
        result["decision"] = ("not computed: the smallest detectable difference of pilot Stage 5 "
                              f"({STAGE5_FILE}) is missing, and the design requires it before the main test")
        return result
    result["smallest detectable difference"] = stage5[STAGE5_KEY]
    if len(near) < len(MAIN_SEEDS) or len(far) < len(MAIN_SEEDS):
        result["decision"] = (f"not decided yet: the test needs all {len(MAIN_SEEDS)} main graphs at both "
                              "distances")
        return result
    difference, low, high = welch_interval(far["average drop"], near["average drop"])
    result.update({"mean average drop at d = 0": round(float(near["average drop"].mean()), 4),
                   "mean average drop at d = 2": round(float(far["average drop"].mean()), 4),
                   "difference (d = 2 minus d = 0)": round(difference, 4),
                   "95% interval, low": round(low, 4), "95% interval, high": round(high, 4)})
    if low > 0:
        result["decision"] = "supported: the whole interval lies above zero"
    elif high < 0:
        result["decision"] = ("not supported: the whole interval lies below zero, so the average drop was "
                              "smaller at d = 2 than at d = 0, the opposite of the prediction")
    else:
        result["decision"] = "not supported: the interval includes zero"
    return result


def training_length(trainings: list[dict]) -> pd.DataFrame:
    """How long the trainings ran, and how many never left the level of a guess
    (stopped at the 5,000-pass limit as defined by the stopping rule)."""
    rows = [{"model": model_name(r["model"], r.get("layers")), "distance": r.get("distance"),
             "condition": r["time condition"], "training": r["step"], "budget": str(r["budget"]),
             "pass": r["stopping pass"],
             "at the limit": bool(r.get("stopped at the limit (still at the level of a guess)"))} for r in trainings]
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    out = table.groupby(["model", "distance", "condition", "training", "budget"]).agg(
        trainings=("pass", "size"), **{"shortest": ("pass", "min"), "median": ("pass", "median"),
                                       "longest": ("pass", "max"),
                                       "stopped at the limit (never left the level of a guess)": ("at the limit",
                                                                                                    "sum")})
    out = out.reset_index()
    out["budget"] = pd.Categorical(out["budget"], categories=list(BUDGETS), ordered=True)
    return out.sort_values(["model", "distance", "condition", "training", "budget"]).reset_index(drop=True)


def stage1_evidence(path: Path = STAGE1_LOG) -> pd.DataFrame:
    """For each setting left out of the main runs, what pilot Stage 1 measured: how many different scores the
    targets got, and the AUROC, over every training of that setting with full timestamps."""
    if not path.exists():
        return pd.DataFrame()
    lines = [r for r in finished_records(read_lines(path), needs_label_rule=False)
             if r.get("step") in ("end to end", "frozen") and r.get("time condition") == "full"
             and r.get("device") == device_for(r["model"])]
    rows = []
    for model, distance in ZERO_BY_CONSTRUCTION:
        mine = [r for r in lines if r["model"] == model and r["distance"] == distance]
        if mine:
            rows.append({"model": model, "distance": distance, "trainings in Stage 1": len(mine),
                         "most different scores in one training": max(r["different scores at the stop"]
                                                                      for r in mine),
                         "largest score spread": max(r["score spread at the stop"] for r in mine),
                         "AUROC, lowest": round(min(r["AUROC at the stop"] for r in mine), 4),
                         "AUROC, highest": round(max(r["AUROC at the stop"] for r in mine), 4)})
    return pd.DataFrame(rows)


# Real dataset: MOOC
def mooc_value_of_time(per_seed: pd.DataFrame, minus: str = "removed", plus: str = "full") -> pd.DataFrame:
    """For each model, training type and budget: the mean over seeds of score(plus) minus score(minus).

    The difference is taken within each seed, between runs with the same
    labeled targets and starting weights, and only for seeds where both
    conditions have finished every budget, so every seed counted is a complete
    comparison.
    """
    rows = []
    for (model, training), part in per_seed.groupby(["model", "training"]):
        seeds = [s for s in sorted(part["graph"].unique())
                 if all(((part["graph"] == s) & (part["condition"] == c) & (part["budget"] == b)).any()
                        for c in (plus, minus) for b in BUDGETS)]
        for budget in BUDGETS:
            differences = []
            for s in seeds:
                here = part[(part["graph"] == s) & (part["budget"] == budget)].set_index("condition")["score"]
                differences.append(here[plus] - here[minus])
            mean, low, high, n = mean_with_interval(differences)
            if n:
                rows.append({"model": model, "training": training, "budget": budget,
                             f"{plus} minus {minus}": round(mean, 4), "95% interval, low": round(low, 4),
                             "95% interval, high": round(high, 4), "seeds": n,
                             "seeds used": ", ".join(str(s) for s in seeds)})
    return pd.DataFrame(rows)


def mooc_scores(per_seed: pd.DataFrame) -> pd.DataFrame:
    """The plain scores on MOOC, averaged over the finished seeds, for every model, condition and budget."""
    rows = []
    for (model, condition, training, budget), part in per_seed.groupby(["model", "condition", "training", "budget"]):
        mean, low, high, n = mean_with_interval(part["score"])
        rows.append({"model": model, "condition": condition, "training": training, "budget": budget,
                     "mean": round(mean, 4), "95% interval, low": round(low, 4),
                     "95% interval, high": round(high, 4), "seeds": n})
    return pd.DataFrame(rows)


def ap_chance_level(trainings: list[dict]) -> float | None:
    """The average precision of guessing on the MOOC test set what is the share of students who drop out."""
    levels = {round(r["AP chance level at the stop"], 6) for r in trainings if "AP chance level at the stop" in r}
    return levels.pop() if len(levels) == 1 else None


# Charts

DISTANCE_STYLE = {0: ("#2a78d6", "o"), 1: ("#eb6834", "s"), 2: ("#1baf7a", "^")}
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


def _axes(title: str, ylabel: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_ylabel(ylabel, color=MUTED)
    return plt, fig, ax


def chart_value_of_time(table: pd.DataFrame, model_at_distance: dict, title: str, path: Path) -> None:
    """Value of time against the label budget, one line per distance, with 95% intervals as thin bars."""
    plt, fig, ax = _axes(title, "Value of time (AUROC above 0.5)")
    x = np.arange(len(BUDGETS))
    for distance, model in model_at_distance.items():
        rows = table[(table["model"] == model) & (table["distance"] == distance)
                     & (table["training"] == "end to end")].set_index("budget")
        if rows.empty:
            continue
        color, marker = DISTANCE_STYLE[distance]
        y = [rows.loc[b, "value of time"] if b in rows.index else np.nan for b in BUDGETS]
        low = [rows.loc[b, "95% interval, low"] if b in rows.index else np.nan for b in BUDGETS]
        high = [rows.loc[b, "95% interval, high"] if b in rows.index else np.nan for b in BUDGETS]
        shift = (distance - 1) * 0.08                      # keeps the interval bars of the three lines apart
        ax.vlines(x + shift, low, high, color=color, linewidth=1.2, alpha=0.7)
        ax.plot(x + shift, y, color=color, linewidth=2, marker=marker, markersize=6,
                label=f"d = {distance} ({model})")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, [f"{b} per class" if b != "full" else "full" for b in BUDGETS])
    ax.set_xlabel("Labels", color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_average_drops(drops: dict, title: str, path: Path) -> None:
    """Every graph's average drop at each distance (one dot per graph), with the mean and its 95% interval.

    `drops` maps each distance to its table from `average_drops`. A graph whose
    full-supervision training never left the level of a guess is drawn hollow:
    its drop is near zero because there was no value of time to lose.
    """
    from matplotlib.lines import Line2D
    plt, fig, ax = _axes(title, "Average drop (AUROC)")
    any_hollow = False
    for i, (distance, table) in enumerate(drops.items()):
        if table.empty:
            continue
        values = table["average drop"].tolist()
        learned = (table["learned with full supervision"] == "yes").tolist()
        color, marker = DISTANCE_STYLE[distance]
        x = np.full(len(values), i) + np.linspace(-0.08, 0.08, len(values))
        for xi, yi, ok in zip(x, values, learned):
            ax.scatter([xi], [yi], marker=marker, s=34, zorder=3, linewidths=1.4,
                       facecolors=color if ok else SURFACE, edgecolors=color)
            any_hollow = any_hollow or not ok
        mean, low, high, n = mean_with_interval(values)
        if n > 1:
            ax.vlines(i + 0.25, low, high, color=INK, linewidth=1.2)
        ax.plot([i + 0.18, i + 0.32], [mean, mean], color=INK, linewidth=2)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    # Each color and marker shape is one distance, as in the value-of-time charts; the labels under the axis
    # name the distance and the model, so the colors need no separate legend.
    names = {d: (table["model"].iloc[0] if not table.empty else "") for d, table in drops.items()}
    ax.set_xticks(range(len(drops)), [f"d = {d}\n({names[d]})" if names[d] else f"d = {d}" for d in drops])
    for tick, d in zip(ax.get_xticklabels(), drops):
        tick.set_color(DISTANCE_STYLE[d][0])
    ax.set_xlabel("Distance of the signal (one marker per graph; black: mean and 95% interval)", color=MUTED)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=6, color=MUTED,
                      label="learned with full supervision")]
    if any_hollow:
        handles.append(Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor=SURFACE,
                              markeredgecolor=MUTED, markeredgewidth=1.4,
                              label="learned nothing, even with full supervision"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25),
              ncol=len(handles))
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def chart_mooc(table: pd.DataFrame, title: str, ylabel: str, path: Path) -> None:
    """MOOC: value of time against the label budget, one line per model."""
    plt, fig, ax = _axes(title, ylabel)
    x = np.arange(len(BUDGETS))
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    markers = ["o", "s", "^"]
    part = table[table["training"] == "end to end"]
    for i, model in enumerate(sorted(part["model"].unique())[:3]):
        rows = part[part["model"] == model].set_index("budget")
        y = [rows.loc[b, "full minus removed"] if b in rows.index else np.nan for b in BUDGETS]
        seeds = int(rows["seeds"].min())
        ax.plot(x + (i - 1) * 0.08, y, color=colors[i], marker=markers[i], linewidth=2, markersize=6,
                label=f"{model} ({seeds} seed{'s' if seeds != 1 else ''})")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, [f"{b} per class" if b != "full" else "full" for b in BUDGETS])
    ax.set_xlabel("Labels", color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


# Build the report
def fmt(x, digits: int = 3) -> str:
    return "not available" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def cell(value) -> str:
    """One table cell: numbers with three decimals, whole numbers as they are, a blank for a missing value."""
    if isinstance(value, float):
        return "" if math.isnan(value) else (f"{value:.0f}" if value.is_integer() and abs(value) >= 2
                                             else f"{value:.3f}")
    return str(value)


def markdown_table(table: pd.DataFrame) -> str:
    if table.empty:
        return "(nothing finished yet)\n"
    columns = list(table.columns)
    lines = ["| " + " | ".join(str(c) for c in columns) + " |", "|" + "---|" * len(columns)]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(cell(v) for v in row.values) + " |")
    return "\n".join(lines) + "\n"


def with_interval(mean, low, high) -> str:
    """A mean and its 95% interval in one cell, for example 0.250 (0.230 to 0.270)."""
    if isinstance(low, float) and math.isnan(low):
        return f"{mean:.3f}"
    return f"{mean:.3f} ({low:.3f} to {high:.3f})"


def wide_table(table: pd.DataFrame, rows: list[str], value: str) -> pd.DataFrame:
    """One row per model (and distance), one column per budget, each cell a mean with its interval."""
    out = []
    for key, part in table.groupby(rows, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        line = dict(zip(rows, key))
        by_budget = part.set_index("budget")
        for b in BUDGETS:
            name = f"{b} per class" if b != "full" else "full"
            line[name] = (with_interval(by_budget.loc[b, value], by_budget.loc[b, "95% interval, low"],
                                        by_budget.loc[b, "95% interval, high"]) if b in by_budget.index else "")
        if "seeds" in part:
            line["seeds"] = int(part["seeds"].min())
        out.append(line)
    return pd.DataFrame(out)


def write_report(path: Path, parts: dict) -> None:
    test, stage5 = parts["main test"], parts["stage 5"]
    lines = []                                   # the report, one paragraph or table at a time
    lines.append("# Results: How Much Is Time Worth When Labels Are Scarce?\n")
    lines.append(f"Written by `scripts/analyze_results.py` on {parts['written at']}. Run the script again to update it; "
             "it only reads the logs. The tables and charts named below are in the same folder.\n")

    lines.append("## How to read this report\n")
    lines.append("- A model's score is its AUROC on the 1,000 test targets: the chance that it ranks a random target "
             "of class 1 above a random target of class 0. 0.5 is guessing, 1.0 is perfect.")
    lines.append("- The value of time is how much a model's score depends on knowing when events happened: its score "
             "with full timestamps minus its score with time removed. On the synthetic graphs a model without time "
             "gives every target the same score, an AUROC of exactly 0.5 (pilot Stage 1), so the value of time "
             "is the AUROC minus 0.5.")
    lines.append("- A budget is how many targets per class come with their label: 1, 5, 20 or 50 per class, or full "
             "supervision (all 1,000 targets of the training pool). Each small budget is trained three times on "
             "every graph, with three different random choices of labeled targets, and their scores are averaged.")
    lines.append("- d is the distance of the signal: in the target's own events (d = 0), its neighbor's (d = 1), or "
             "its neighbor's neighbor's (d = 2). TGAT at minimum depth uses the fewest layers that reach the "
             "signal: 1 at d = 0, 2 at d = 1, 3 at d = 2.")
    lines.append("- Averages are over the five main graphs (or the finished MOOC seeds), with a 95% confidence "
             "interval: the range that, with this few graphs, is compatible with the data.\n")

    lines.append("## The main test\n")
    lines.append("The question: does the value of time fall more when labels become scarce if the signal is farther "
             "away? For TGAT at minimum depth, each graph's average drop is its AUROC with full supervision minus "
             "its average AUROC over 1, 5, 20 and 50 labels per class. The test compares the mean average drop at "
             "d = 2 with the mean at d = 0, with a 95% Welch interval. This test, and when it counts as support, "
             "were fixed before any result was seen.\n")
    lines.append(f"- Graphs: {test['graphs at d = 0']} at d = 0, {test['graphs at d = 2']} at d = 2.")
    if "difference (d = 2 minus d = 0)" in test:
        lines.append(f"- Mean average drop at d = 0: {fmt(test['mean average drop at d = 0'])}; "
                 f"at d = 2: {fmt(test['mean average drop at d = 2'])}.")
        lines.append(f"- Difference (d = 2 minus d = 0): {fmt(test['difference (d = 2 minus d = 0)'])}, 95% interval "
                 f"{fmt(test['95% interval, low'])} to {fmt(test['95% interval, high'])}.")
    lines.append(f"- Decision: {test['decision']}.")
    if stage5 is not None:
        saved, first = stage5.get("computed at"), parts["first main result"]
        if saved and first:
            when = (f"saved at {saved}, before the first main result was written ({first})" if saved < first
                    else f"saved at {saved}; the first main result was written at {first}")
        else:
            when = f"saved at {saved}"
        lines.append(f"- What the test could detect: pilot Stage 5 estimated, from pilot graphs only ({when}), that "
                 f"with five graphs per distance this test detects a true difference of "
                 f"{stage5[STAGE5_KEY]} or more with 80% probability. A result that is not "
                 f"supported therefore cannot rule out a smaller difference (Lakens, 2022).")
    lines.append("- Each graph's own numbers are in the table below and in `synthetic_average_drops.csv`. A graph "
             "where TGAT learned nothing even with full supervision has a small average drop because there was "
             "no value of time to lose, not because time kept its value. Its full-supervision AUROC shows which "
             "case it is, and so do the last two columns: how many different scores the 1,000 test targets got with "
             "full supervision (1 means every target got the same score), and if the full-supervision training "
             "ever left the level of a guess (\"no\": it ran to the 5,000-pass limit and learned nothing from its "
             "labels). In the chart, these graphs are drawn as hollow markers.\n")
    lines.append(markdown_table(parts["main drops"]))
    lines.append("Chart: `chart_tgat_average_drops.png`.\n")

    lines.append("## The value of time on the synthetic graphs\n")
    lines.append("Mean value of time (AUROC minus 0.5) over the main graphs, end-to-end training. Full table, with "
             "the frozen fits: `synthetic_value_of_time.csv`. Charts: `chart_tgat_value_of_time.png`, "
             "`chart_tgn_value_of_time.png`.\n")
    vot = parts["synthetic value of time"]
    e2e = vot[vot["training"] == "end to end"] if not vot.empty else vot
    if not e2e.empty:
        lines.append("Each cell: the mean over the graphs, and in brackets its 95% interval.\n")
        lines.append(markdown_table(wide_table(e2e.sort_values(["model", "distance"]), ["model", "distance"],
                                           "value of time")))
    lines.append("Settings with a value of time of 0 by construction: GraphMixer and the GRU at d = 1 and d = 2, and "
             "the features-only classifier and GraphSAGE at every distance. Every target gets the same input "
             "there, so every target gets the same score whatever the model learns; they were not run again on "
             "the main graphs. What pilot Stage 1 measured for them:\n")
    lines.append(markdown_table(parts["stage 1 evidence"]))

    lines.append("## Secondary comparisons\n")
    lines.append("These are reported with their intervals and are not part of the main test.\n")
    for c in parts["secondary"]:
        if "difference (far minus near)" in c:
            lines.append(f"- {c['comparison']}: mean average drop {fmt(c['mean average drop, far'])} against "
                     f"{fmt(c['mean average drop, near'])}, difference {fmt(c['difference (far minus near)'])}, "
                     f"95% interval {fmt(c['95% interval, low'])} to {fmt(c['95% interval, high'])} "
                     f"({c['graphs, far']} and {c['graphs, near']} graphs).")
        else:
            lines.append(f"- {c['comparison']}: not enough finished graphs yet.")
    lines.append("\nThe frozen fits (the warmed-up model kept fixed, only a small classifier learns from the "
             "labels) are in `synthetic_value_of_time.csv`. For 3-layer TGAT at d = 2 the warm-up gives "
             "every target the same representation, so its frozen fits do not represent the value of time "
             "there.\n")

    lines.append("## How long training ran\n")
    lines.append("The number of passes at which each training stopped, and how many stopped at the 5,000-pass limit, "
             "which means the training loss never fell clearly below the loss of a guess (1% below it): the model "
             "learned nothing from its labels. Full table: `training_length.csv`.\n")
    length = parts["training length"]
    if not length.empty:
        short = length[length["training"] == "end to end"][
            ["model", "distance", "budget", "trainings", "median",
             "stopped at the limit (never left the level of a guess)"]]
        lines.append(markdown_table(short))

    lines.append("## MOOC (real data)\n")
    seeds = parts["mooc seeds"]
    finished_runs = parts["mooc scores, AP"]
    if not seeds and finished_runs.empty:
        lines.append("No MOOC main run has finished yet.\n")
    elif not seeds:
        lines.append("No seed has finished both with full timestamps and with time removed yet, so there is no MOOC "
                     "value of time yet: it is computed within a seed, from the pair. These are the plain scores of "
                     "the runs that have finished, end-to-end training. They show how well each model predicts "
                     "dropout; on their own they do not show what time is worth.\n")
        chance = parts["mooc AP chance"]
        lines.append(f"Guessing gives an AP equal to the share of students who drop out: {fmt(chance)} on this test "
                     "set, and an AUROC of 0.5.\n")
        for metric in ("AP", "AUROC"):
            table = parts[f"mooc scores, {metric}"]
            lines.append(f"### Plain scores on MOOC, {metric}\n")
            lines.append("Each cell: the mean over the finished seeds, and in brackets its 95% interval (none with "
                         "one seed).\n")
            lines.append(markdown_table(wide_table(table[table["training"] == "end to end"], ["model", "condition"],
                                                   "mean")))
    else:
        lines.append(f"Finished so far: {seeds}. These are the seeds where both full timestamps and removed time have "
                 "finished every budget; each value of time is computed within a seed (same labeled targets, same "
                 "starting weights) and then averaged. With fewer than five seeds this is a first look, and the "
                 "report says how many seeds each number rests on.\n")
        chance = parts["mooc AP chance"]
        lines.append(f"The main real-data score is average precision (AP), because only about a fifth of the students "
                 f"drop out, and AP shows how precise a model's top-ranked students are. Guessing gives an AP equal "
                 f"to the share of students who drop out: {fmt(chance)} on this test set. AUROC is given too.\n")
        for metric in ("AP", "AUROC"):
            table = parts[f"mooc value of time, {metric}"]
            lines.append(f"### Value of time on MOOC, {metric} (full timestamps minus time removed)\n")
            lines.append("Each cell: the mean over the seeds, and in brackets its 95% interval (none with one seed).\n")
            lines.append(markdown_table(wide_table(table[table["training"] == "end to end"], ["model"],
                                               "full minus removed") if not table.empty else table))
        order = parts["mooc order, AP"]
        if not order.empty:
            lines.append("### What the gaps add beyond the order of events, AP (full timestamps minus order only)\n")
            lines.append(markdown_table(wide_table(order[order["training"] == "end to end"], ["model"],
                                               "full minus order")))
        seq = parts["mooc sequence, AP"]
        if not seq.empty:
            lines.append("### What seeing the order of events adds, AP (order only minus time removed)\n")
            lines.append(
                "For TGAT this includes how many recent events a student has: with time removed, TGAT "
                "averages over the events it reads and cannot count them.\n")
            lines.append(markdown_table(wide_table(seq[seq["training"] == "end to end"], ["model"],
                                               "order minus removed")))
        lines.append("Plain scores for every model and condition, including the features-only classifier and "
                 "GraphSAGE, which read no time: `mooc_scores_AP.csv` and `mooc_scores_AUROC.csv`. "
                 "Chart: `chart_mooc_value_of_time_AP.png`.\n")

    lines.append("## Not in this analysis yet\n")
    lines.append("- TGAT at a fixed depth of 3 layers at d = 0 and d = 1, the random-feature rerun, selective time "
             "removal and the sampling check on MOOC, and DGraphFin.")
    if parts["incomplete"]:
        lines.append("- Graphs or budgets left out because not all their trainings have finished: "
                 + "; ".join(parts["incomplete"]) + ".")
    path.write_text("\n".join(lines) + "\n")


def incomplete_settings(trainings: list[dict]) -> list[str]:
    """Graphs and budgets with fewer than all their labeled sets finished, which the averages leave out."""
    counts = {}
    for r in trainings:
        key = (model_name(r["model"], r.get("layers")), r.get("distance"), r["time condition"], r["step"],
               r["seed"], str(r["budget"]))
        counts[key] = counts.get(key, 0) + 1
    return [f"{m}, d = {d}, {c}, {t}, graph {g}, {b} per class ({n} of {LABELED_SETS} labeled sets)"
            for (m, d, c, t, g, b), n in sorted(counts.items(), key=str)
            if b != "full" and n < LABELED_SETS]


def analyze(synthetic_log: Path = SYNTHETIC_LOG, mooc_log: Path = MOOC_LOG, stage1_log: Path = STAGE1_LOG,
            stage5_file: Path = STAGE5_FILE, out: Path = OUT, charts: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    stage5 = json.loads(stage5_file.read_text()) if stage5_file.exists() else None

    # The synthetic graphs.
    synthetic = counted_trainings(synthetic_log, "synthetic")
    per_graph = scores_per_graph(synthetic, "AUROC")
    remember_same_scores(synthetic)
    vot = synthetic_value_of_time(per_graph)
    test = main_test(per_graph, stage5)
    tgat = {d: model_name("TGAT", MINIMUM_DEPTH[d]) for d in DISTANCES}
    main_drops = pd.concat([average_drops(per_graph, tgat[d], d) for d in (0, 2)], ignore_index=True)
    drops = {(m, d): average_drops(per_graph, m, d) for m in sorted(per_graph["model"].unique()) for d in DISTANCES}
    secondary = [
        compare("TGAT at minimum depth, d = 1 (2 layers) against d = 0 (1 layer)",
                drops.get((tgat[1], 1), pd.DataFrame()), drops.get((tgat[0], 0), pd.DataFrame())),
        compare("TGN, d = 2 against d = 0", drops.get(("TGN", 2), pd.DataFrame()), drops.get(("TGN", 0), pd.DataFrame())),
        compare("TGN, d = 1 against d = 0", drops.get(("TGN", 1), pd.DataFrame()), drops.get(("TGN", 0), pd.DataFrame())),
    ]
    length = training_length(synthetic)
    evidence = stage1_evidence(stage1_log)

    # MOOC.
    mooc = counted_trainings(mooc_log, "mooc")
    parts_mooc = {}
    seeds_text = ""
    for metric in ("AP", "AUROC"):
        per_seed = scores_per_graph(mooc, metric)
        parts_mooc[f"mooc value of time, {metric}"] = mooc_value_of_time(per_seed)
        parts_mooc[f"mooc order, {metric}"] = mooc_value_of_time(per_seed, minus="order")
        parts_mooc[f"mooc sequence, {metric}"] = mooc_value_of_time(per_seed, minus="removed", plus="order")
        parts_mooc[f"mooc scores, {metric}"] = mooc_scores(per_seed)
    finished = parts_mooc["mooc value of time, AP"]
    if not finished.empty:
        by_model = finished[finished["training"] == "end to end"].groupby("model")["seeds used"].first()
        seeds_text = "; ".join(f"{m}: seed{'s' if ',' in s else ''} {s}" for m, s in by_model.items())

    written = [r["finished at"] for r in (read_lines(synthetic_log) if synthetic_log.exists() else [])
               if "finished at" in r]
    parts = {"written at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "stage 5": stage5, "main test": test,
             "first main result": min(written) if written else None,
             "main drops": main_drops, "synthetic value of time": vot, "secondary": secondary,
             "training length": length, "stage 1 evidence": evidence, "mooc seeds": seeds_text,
             "mooc AP chance": ap_chance_level(mooc), "incomplete": incomplete_settings(synthetic + mooc),
             **parts_mooc}

    # Tables
    all_drops = pd.concat([t for t in drops.values() if not t.empty] or [pd.DataFrame()], ignore_index=True)
    vot.to_csv(out / "synthetic_value_of_time.csv", index=False)
    all_drops.to_csv(out / "synthetic_average_drops.csv", index=False)
    per_graph.to_csv(out / "synthetic_scores_per_graph.csv", index=False)
    length.to_csv(out / "training_length.csv", index=False)
    evidence.to_csv(out / "stage1_evidence.csv", index=False)
    pd.DataFrame([test] + secondary).to_csv(out / "tests.csv", index=False)
    for metric in ("AP", "AUROC"):
        parts_mooc[f"mooc value of time, {metric}"].to_csv(out / f"mooc_value_of_time_{metric}.csv", index=False)
        parts_mooc[f"mooc order, {metric}"].to_csv(out / f"mooc_gaps_beyond_order_{metric}.csv", index=False)
        parts_mooc[f"mooc sequence, {metric}"].to_csv(out / f"mooc_order_beyond_removed_{metric}.csv", index=False)
        parts_mooc[f"mooc scores, {metric}"].to_csv(out / f"mooc_scores_{metric}.csv", index=False)

    # Charts
    if charts and not vot.empty:
        chart_value_of_time(vot, tgat, "TGAT at minimum depth: value of time as labels become scarce",
                            out / "chart_tgat_value_of_time.png")
        chart_value_of_time(vot, {d: "TGN" for d in DISTANCES}, "TGN: value of time as labels become scarce",
                            out / "chart_tgn_value_of_time.png")
        chart_average_drops({d: average_drops(per_graph, tgat[d], d) for d in DISTANCES},
                            "TGAT at minimum depth: average drop on each graph", out / "chart_tgat_average_drops.png")
    if charts and not finished.empty:
        chart_mooc(finished, "MOOC: value of time (average precision)", "Value of time (AP)",
                   out / "chart_mooc_value_of_time_AP.png")

    write_report(out / "report.md", parts)
    return parts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-charts", action="store_true", help="skip the charts (code tests only)")
    args = p.parse_args()
    parts = analyze(charts=not args.no_charts)
    test = parts["main test"]
    print(f"Main test: {test['decision']}.")
    if "difference (d = 2 minus d = 0)" in test:
        print(f"  difference in mean average drop (d = 2 minus d = 0): {test['difference (d = 2 minus d = 0)']}, "
              f"95% interval {test['95% interval, low']} to {test['95% interval, high']}")
    print(f"MOOC: {parts['mooc seeds'] or 'no finished seeds yet'}")
    print(f"The full report and the tables and charts are in {OUT}/ (start with report.md).")


if __name__ == "__main__":
    main()
