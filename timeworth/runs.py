"""Bookkeeping for runs: the run log, which settings are finished,
saved weights, and which device each model uses.

Several runs can go at the same time, each in its own Python process, and a
long run can be stopped and started again. This module makes sure that no
result is lost or counted twice:
- Every line of the run log is written while the log file is locked, so two
  runs adding lines at the same moment never mix their lines.
- Every run gets its own attempt number. A run writes a last line, "setting
  finished", only after all of its trainings are logged, and only the lines
  of an attempt that reached that line count as results. A run that was
  stopped partway is run again, and its unfinished lines stay in the log as a
  record but are never counted.
- Every line records a fingerprint of the code that computed it (see
  `code_fingerprint`), so a change to a model's code during the study shows up.
- Every model always runs on the same device (see `MODEL_DEVICE`), so no
  comparison within one model mixes devices.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]

# Exit codes of scripts/run_one.py besides 0 (finished) and 1 (an error):
RESTART = 75   # stopped on purpose to free memory; its exact state is saved, so start it again at once
BUSY = 76      # another process is already running this setting; leave it to that process

# Which device each model uses

# Measured before the pilot: TGAT runs fastest on the GPU, TGN runs 3.7 times faster on the CPU than on an Apple
# GPU, and GraphMixer runs almost as fast on the CPU (0.83 times its GPU speed). TGAT therefore runs on the GPU and
# every other model on the CPU, so the two kinds of runs can go at the same time.
MODEL_DEVICE = {"TGAT": "gpu", "TGN": "cpu", "GraphMixer": "cpu", "GRU": "cpu", "features-only MLP": "cpu",
                "GraphSAGE": "cpu"}


def device_for(model: str) -> str:
    """The device a model always runs on: 'mps' (the Apple GPU) or 'cuda' for TGAT when there is one, else 'cpu'."""
    if MODEL_DEVICE[model] == "cpu":
        return "cpu"
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# The code fingerprint, which identifies the exact code that computed each result

# The files that compute one model's results, besides the files every model uses (see `code_fingerprint`).
MODEL_FILES = {"TGAT": ["tgat.py", "dyglib/tgat.py", "dyglib/sampler.py"],
               "GraphMixer": ["graphmixer.py", "tgat.py", "dyglib/tgat.py", "dyglib/sampler.py"],
               "TGN": ["tgn.py"],
               "GRU": ["baselines.py"], "features-only MLP": ["baselines.py"], "GraphSAGE": ["baselines.py"]}
ALL_MODEL_FILES = {f for files in MODEL_FILES.values() for f in files}
NOT_RESULTS = {"runs.py"}           # bookkeeping only: the log, locks, saved files; it computes no result


def code_fingerprint(model: str | None = None) -> str:
    """A short fingerprint of the code that computes a model's results.

    It covers the files every model uses (the data, the time conditions, the
    training, the classifier and scripts/run_one.py) and the model's own files
    (`MODEL_FILES`); without `model`, every model's files. Two runs with the
    same fingerprint ran exactly the same code. It changes whenever one of
    these files changes, even by one character, but not when another model's
    files change: a fix to TGN does not make a saved 3-layer TGAT run
    unusable. runs.py is left out, because it only keeps the records.
    """
    package = CODE_DIR / "timeworth"
    files = []
    for f in sorted(package.rglob("*.py")):
        name = str(f.relative_to(package))
        if name in NOT_RESULTS or "__pycache__" in name:
            continue
        if name in ALL_MODEL_FILES and model is not None and name not in MODEL_FILES[model]:
            continue                                     # another model's file
        files.append(f)
    files.append(CODE_DIR / "scripts" / "run_one.py")
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(CODE_DIR)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def new_attempt() -> str:
    """A number that identifies one attempt at one setting."""
    return uuid.uuid4().hex[:12]


# Writing and reading the logs
def append_line(path: str | Path, record: dict) -> None:
    """Add one line to a log file while holding a lock on it, so lines from different runs never mix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, default=float) + "\n"
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)          # wait until no other run is writing to this file
        try:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())               # make sure the line is on disk before the lock is released
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_lines(path: str | Path) -> list[dict]:
    """Every line of a log file.

    A run stopped while it was writing can leave an incomplete last line; that
    line is skipped with a message. An unreadable line anywhere else means
    the file is damaged, and reading stops with an error.
    """
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        fcntl.flock(f, fcntl.LOCK_SH)          # wait until no run is in the middle of writing
        try:
            lines = f.read().splitlines()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    records = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                print(f"note: the last line of {path} is incomplete (a run stopped while writing it); skipped",
                      file=sys.stderr)
            else:
                raise ValueError(f"line {i + 1} of {path} cannot be read; the file is damaged")
    return records


# Which lines count as results
SETTING_FIELDS = ("dataset", "distance", "seed", "model", "layers", "time condition", "removed group",
                  "node features", "neighbors", "users", "scored on", "device")


def setting_key(record: dict) -> tuple:
    """The fields that say which setting a line belongs to (dataset, graph, model, condition, device and so on)."""
    return tuple(record.get(k) for k in SETTING_FIELDS)


# TGN's memory was corrected during the pilot so that each message updates the memory once (see tgn.py). Every TGN
# line written since then says so. TGN lines without it were computed with the earlier memory; they stay in the log
# as a record but never count as results.
TGN_MEMORY = {"TGN memory": "each message used once"}


# During the pilot, the stopping rule for training on labels was changed so that it never stops a model whose loss
# is still at the level of a guess (see training.py). Every line of a training on labels written since then names
# the rule that ended it. Lines without it stay in the logs as a record but do not count, except in Stage 1: Stage 1
# checks that targets with identical inputs get identical scores, which no training length can change, so its lines
# keep counting.
LABEL_RULE = {"label stopping rule": "not at the level of a guess, up to 5,000 passes"}
LOGS_OF_THE_EARLIER_RULE = {"pilot_stage1.jsonl"}


def label_rule_needed(log: str | Path) -> bool:
    """True when a log's trainings on labels count only with the current rule (every log but Stage 1's)."""
    return Path(log).name not in LOGS_OF_THE_EARLIER_RULE


def counts_as_result(record: dict, needs_label_rule: bool = True) -> bool:
    if record.get("model") == "TGN" and record.get("TGN memory") != TGN_MEMORY["TGN memory"]:
        return False
    if needs_label_rule and record.get("step") in ("frozen", "end to end"):
        return record.get("label stopping rule") == LABEL_RULE["label stopping rule"]
    return True


# The warm-up did not change when the rule for training on labels did, but the code fingerprint covers the whole
# training file, so the fingerprint changed. These are each model's fingerprints from just before that change: a
# warm-up saved by that code is the same warm-up the current code computes, so it is reused instead of redone. The
# warm-up still uses the original stopping rule (StoppingRule() without a guess level, in training.py), and the same
# warm-ups run with the code before and after the change gave identical results.
PRACTICE_STEPS_STILL_VALID = {"TGAT": {"4b39500ebc6f"}, "TGN": {"6131612304ad"}, "GraphMixer": {"d4080a1aa046"}}


def practice_step_still_valid(model: str, fingerprint: str) -> bool:
    """True when a warm-up saved by code with this fingerprint is the one the current code computes."""
    return fingerprint == code_fingerprint(model) or fingerprint in PRACTICE_STEPS_STILL_VALID.get(model, set())


def finished_records(records: list[dict], needs_label_rule: bool = True) -> list[dict]:
    """The lines that count as results: for each setting, the lines of its latest finished attempt.
    A new-style attempt (one with an attempt number) is finished when it wrote
    its "setting finished" line. Lines written before attempt numbers existed
    (Stage 1 and the start of Stage 2) have none; for those, each warm-up line
    starts a new attempt, and an attempt counts as finished when it has an
    end-to-end line, which in those stages was always its last line. Input
    checks are single lines; the latest one per check counts. With
    `needs_label_rule` (every log but Stage 1's, see `label_rule_needed`), a
    training on labels counts only if the current rule ended it.
    """
    by_setting: dict[tuple, list[list[dict]]] = {}
    attempts: dict[str, list[dict]] = {}
    checks: dict[tuple, dict] = {}
    for r in records:
        if not counts_as_result(r, needs_label_rule):
            continue
        if r.get("step") == "input check":
            checks[setting_key(r) + (r.get("weight set"), r.get("weights"))] = r
        elif r.get("attempt"):
            attempts.setdefault(r["attempt"], []).append(r)
        else:
            groups = by_setting.setdefault(setting_key(r), [])
            same_training = lambda g: any((x.get("step"), x.get("budget"), x.get("labeled set"))  # noqa: E731
                                          == (r.get("step"), r.get("budget"), r.get("labeled set")) for x in g)
            # A warm-up line, or a second line for the same training, means the setting was started again.
            if r.get("step") == "warm-up" or not groups or same_training(groups[-1]):
                groups.append([])
            groups[-1].append(r)

    finished: dict[tuple, list[dict]] = {}       # setting -> lines of its latest finished attempt
    for key, groups in by_setting.items():       # attempts from before attempt numbers, in log order
        complete = [g for g in groups if any(r.get("step") == "end to end" for r in g)]
        if complete:
            finished[key] = complete[-1]
    for lines in attempts.values():               # attempts with numbers, in the order they started
        if any(r.get("step") == "setting finished" for r in lines):
            finished[setting_key(lines[0])] = [r for r in lines if r.get("step") != "setting finished"]
    return [r for lines in finished.values() for r in lines] + list(checks.values())


def is_finished(records: list[dict], match) -> bool:
    """True when a finished attempt exists for a setting; `match(line)` is True for the lines of that setting."""
    return any(match(r) for r in finished_records(records) if r.get("step") != "input check")


# Runs going at the same time

def register_running(folder: str | Path) -> Path:
    """Mark this process as a running training, so every run can record how many others shared the computer."""
    folder = Path(folder) / "running"
    folder.mkdir(parents=True, exist_ok=True)
    mark = folder / f"{os.getpid()}"
    mark.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    import atexit
    atexit.register(lambda: mark.unlink(missing_ok=True))
    return folder


def others_running(folder: Path) -> int:
    """How many other trainings are running now (marks of processes that no longer exist are removed)."""
    count = 0
    for mark in folder.iterdir():
        try:
            pid = int(mark.name)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, 0)                     # signal 0 only checks that the process exists
            count += 1
        except ProcessLookupError:
            mark.unlink(missing_ok=True)
        except PermissionError:
            count += 1
    return count


def current_memory_gb() -> float:
    """The memory this Python process uses right now (not its peak), in GB."""
    if sys.platform == "darwin":
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout
        return int(out.strip()) / 2**20                      # ps reports kilobytes
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30


def swap_gb() -> float:
    """How much disk macOS is using as swap, in GB (0 on other systems)."""
    text = swap_in_use()
    if not text:
        return 0.0
    units = {"K": 2**-20, "M": 2**-10, "G": 1.0}
    try:
        return float(text[:-1]) * units.get(text[-1], 2**-10)
    except ValueError:
        return 0.0


def swap_in_use() -> str | None:
    """How much disk macOS is using as swap, as text for the progress lines (None on other systems)."""
    if sys.platform != "darwin":
        return None
    try:
        line = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
        return line.split("used =")[1].split("free")[0].strip()
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


# Saved weights, run states and locks
def setting_name(record: dict) -> str:
    """A short file name made from the setting, the same for every run of that setting."""
    return hashlib.sha256(json.dumps(setting_key(record), default=str).encode()).hexdigest()[:16]


def weights_path(folder: str | Path, record: dict, what: str) -> Path:
    """Where the weights of a setting are saved: results/weights/<setting name>-<what>.pt."""
    return Path(folder) / "weights" / f"{setting_name(record)}-{what}.pt"


def state_path(folder: str | Path, record: dict, log: str | Path) -> Path:
    """Where an unfinished run keeps its state: results/state/<setting name>-<log name>.pt.

    The log's name is part of it because the same setting can belong to two
    stages with different budgets (Stage 2 and Stage 5 both train 1-layer
    TGAT on the same pilot graphs), and each must keep its own state.
    """
    return Path(folder) / "state" / f"{setting_name(record)}-{Path(log).stem}.pt"


def lock_setting(folder: str | Path, record: dict):
    """Claim a setting for this process, so no two runs ever work on the same setting at the same time.

    Returns the open lock file (kept open for as long as the run lasts), or
    None when another running process already holds the setting. The lock is
    released automatically when the process ends, however it ends.
    """
    path = Path(folder) / "locks" / f"{setting_name(record)}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def save_atomically(obj, path: Path) -> None:
    """Save with torch.save to a temporary file first, then rename it, so a stop mid-save never leaves a broken file."""
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# Starting runs from the stage scripts and the lanes
RUN_ONE = CODE_DIR / "scripts" / "run_one.py"


def run_setting(argv: list[str], retries: int = 2, wait_seconds: int = 60) -> str:
    """Run one setting with scripts/run_one.py in a fresh process, and see it through.
    Returns "finished", "busy" when another process is already running the
    setting, or "paused" when the file results/pause exists (then the setting
    is not started). A run that stops to free memory (exit code RESTART) is
    started again at once and continues from its saved state; this can
    happen any number of times. A run that fails with an error is tried
    again up to `retries` more times, after `wait_seconds`, also from its
    saved state; if it still fails, the error is raised.
    """
    if paused():
        return "paused"
    failures = 0
    while True:
        code = subprocess.run([sys.executable, str(RUN_ONE), *argv]).returncode
        if code == 0:
            return "finished"
        if code == BUSY:
            return "busy"
        if code == RESTART:
            print("(restarting the run in a new process to free memory; it continues from its saved state)",
                  flush=True)
            continue
        failures += 1
        if failures > retries:
            raise RuntimeError(f"run_one.py failed {failures} times with exit code {code}: {' '.join(argv)}")
        print(f"(the run failed with exit code {code}; trying again in {wait_seconds} seconds from its saved "
              f"state, attempt {failures + 1} of {retries + 1})", flush=True)
        time.sleep(wait_seconds)


def paused(folder: str | Path = "results") -> bool:
    """True when the file results/pause exists. No new setting is then started,
    and running ones finish."""
    return (Path(folder) / "pause").exists()