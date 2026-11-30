"""Run one model setting on one graph, step by step, and log every result.

Examples:

    python scripts/run_one.py --dataset synthetic --distance 0 --seed 20000 --model TGAT --layers 1
    python scripts/run_one.py --dataset mooc --seed 20000 --model TGN --condition removed --pilot

Script steps:

1. Load the data: generate the synthetic graph for this distance and seed,
   or load MOOC or the DGraphFin subsample. Draw this seed's labeled sets:
   three nested sets at every small budget (1, 5, 20 and 50 labels per
   class), and the whole training pool for full supervision. With --pilot on
   the real data, 20% of the training pool is set aside as the pilot check
   set, and every score is measured on it, so the real test set stays unused.
2. Warm up the temporal models (TGAT, TGN, GraphMixer) on the events alone,
   and compare the warm-up with a rule that counts each node's earlier events.
3. The frozen comparison: for every budget and labeled set, only a
   classifier learns, on top of the fixed warmed-up model.
4. End-to-end training: for every budget and labeled set, training starts
   again from the warmed-up weights (for a baseline, from the same seeded
   starting weights), so the budgets differ only in their labels.
5. Every training is scored where it stopped and written as one line of the
   run log (results/runs.jsonl unless --log says otherwise).

Options to change what to run:

- --budgets: the label budgets to train, for example 1,5,full (default: all five).
- --sets: how many labeled sets to draw for each small budget (default: 3).
- --no-frozen: skip the frozen comparison (step 3).
- --continue-factor: after the stopping rule ends a training, keep training
  until this many times the stopping pass, and record the score at both
  points. Stage 7 uses 3 to check that the rule does not stop too early.
- --continue-budgets: with --continue-factor, continue only these budgets,
  on the first labeled set.
- --neighbors: how many recent events every model reads for each node
  (default: 10).
- --max-passes: stop every training after this many passes, for quick tests.

Safeguards, so that no result is lost or counted twice:

- A setting already finished in the log is not run again, and a setting
  another process is running is left to it (exit code 76).
- Every model runs on its own device (TGAT on the GPU, every other model on
  the CPU; see timeworth/runs.py). A different --device is refused, except
  with --any-device, which only the code tests use.
- Every line of the log carries this run's attempt number. The last line,
  "setting finished", is written only after every training is logged; only
  attempts with that line count as results.
- The warmed-up weights are saved (in results/weights/). If the run stops and
  is started again, it continues from the saved warm-up when the code
  fingerprint is unchanged, or is one of the fingerprints listed in
  timeworth/runs.py whose warm-ups match the current code. The weights after
  full-supervision training are saved too, for the Stage 1 input check.
- Every line records how many other trainings were running at the same time,
  because a run that shares the computer takes longer.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from timeworth.pipeline import (dgraphfin_graph_data, load_mooc_pyg, mooc_graph_data, pick_device,
                                synthetic_graph_data)
from timeworth.realdata import (load_dgraphfin, load_subsample_ids, make_subsample, save_subsample,
                                subsample_from_ids)
from timeworth.reproducibility import random_stream, set_seed
from timeworth.runs import (BUSY, PRACTICE_STEPS_STILL_VALID, RESTART, TGN_MEMORY, code_fingerprint,
                            device_for, finished_records, label_rule_needed, practice_step_still_valid,
                            lock_setting, new_attempt, others_running, read_lines, register_running,
                            save_atomically, setting_key, state_path, weights_path)
from timeworth.splits import labeled_sets, split_off_pilot_check_set, streams_for_labeled_sets
from timeworth.synthetic import generate_graph
from timeworth.training import (Checkpointer, RestartForMemory, log_run, make_encoder, restore,
                                train_on_labels, warm_state, warm_up, warm_up_check)

CODE_DIR = Path(__file__).resolve().parents[1]


def find_data_dir() -> Path:
    """The dataset folder, which may sit next to the code or in any folder above it."""
    for folder in [CODE_DIR, *CODE_DIR.parents]:
        if (folder / "dataset").is_dir():
            return folder / "dataset"
    raise FileNotFoundError("could not find the dataset folder")


def load(args):
    """The dataset of this run, in the form every model reads."""
    if args.dataset == "synthetic":
        return synthetic_graph_data(generate_graph(args.distance, args.seed), node_features=args.node_features)
    data_dir = find_data_dir()
    if args.dataset == "mooc":
        return mooc_graph_data(load_mooc_pyg(data_dir / "jodie"))
    dgraphfin = load_dgraphfin(data_dir / "gahoiambuj" / "dgraphfin" / "versions" / "1" / "dgraphfin.npz.zip")
    saved = CODE_DIR / "data" / "dgraphfin" / f"subsample_{args.users}.npz"
    if saved.exists():
        sub = subsample_from_ids(dgraphfin, load_subsample_ids(saved))
    else:
        # subsample of this size has not been built yet: build it once and save its users
        sub = make_subsample(dgraphfin, args.users)
        saved.parent.mkdir(parents=True, exist_ok=True)
        save_subsample(sub, saved)
    return dgraphfin_graph_data(sub)


def parse_arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("synthetic", "mooc", "dgraphfin"), required=True)
    p.add_argument("--distance", type=int, default=0, help="synthetic graphs only: 0, 1 or 2")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", required=True,
                   choices=("TGAT", "TGN", "GraphMixer", "GRU", "features-only MLP", "GraphSAGE"))
    p.add_argument("--layers", type=int, default=None, help="TGAT only: number of layers")
    p.add_argument("--condition", choices=("full", "order", "removed"), default="full", help="time condition")
    p.add_argument("--removed-group", choices=("own", "beyond"), default=None,
                   help="TGAT only: selective time removal on the target's own events or on the events beyond it")
    p.add_argument("--node-features", choices=("zeros", "random"), default="zeros",
                   help="synthetic graphs only: 'random' is the random-feature rerun")
    p.add_argument("--users", type=int, default=150000, help="DGraphFin only: subsample size")
    p.add_argument("--neighbors", type=int, default=10, help="recent events every model reads per node")
    p.add_argument("--budgets", default="1,5,20,50,full", help="labels per class, separated by commas")
    p.add_argument("--sets", type=int, default=3, help="labeled sets per small budget")
    p.add_argument("--no-frozen", action="store_true", help="skip the frozen comparison")
    p.add_argument("--pilot", action="store_true", help="real data only: score on the pilot check set")
    p.add_argument("--continue-factor", type=float, default=None,
                   help="keep training after the stop to this many times the stopping pass")
    p.add_argument("--continue-budgets", default=None,
                   help="with --continue-factor: only these budgets, on the first labeled set (for example 1,5,full)")
    p.add_argument("--max-passes", type=int, default=None, help="stop every training after this many passes (the code tests use 1)")
    p.add_argument("--device", default=None,
                   help="cpu, mps or cuda; left out, each model uses its own device (see timeworth/runs.py)")
    p.add_argument("--any-device", action="store_true", help="allow a device other than the model's own (code tests)")
    p.add_argument("--checkpoint-every", type=int, default=10, help="save the training's exact state every this many passes")
    p.add_argument("--checkpoint-min-seconds", type=float, default=30,
                   help="but at most once every this many seconds (very fast passes would otherwise save constantly)")
    p.add_argument("--memory-growth-limit-gb", type=float, default=2.0,
                   help="restart in a new process when this process has grown by more than this")
    p.add_argument("--swap-limit-gb", type=float, default=4.0,
                   help="also restart when the computer uses more swap than this and this process has grown")
    p.add_argument("--log", default="results/runs.jsonl")
    return p.parse_args(argv)


def only_the_label_rule_changed(state: dict, identity: dict, args) -> bool:
    """True when a saved run state differs from this run only by its code fingerprint, and that fingerprint
    is listed in runs.PRACTICE_STEPS_STILL_VALID.

    The options must also be the same, and the attempt must have logged no
    training on labels yet, so lines made under the earlier rule for training
    on labels are never mixed with new ones in one attempt.
    """
    if state["identity"].get("options") != identity["options"]:
        return False
    if state["identity"].get("code fingerprint") not in PRACTICE_STEPS_STILL_VALID.get(args.model, set()):
        return False
    return not any(r.get("attempt") == state["attempt"] and r.get("step") in ("frozen", "end to end")
                   for r in read_lines(args.log))


def main(argv=None) -> None:
    """Run one setting. `argv` is a list of options, as typed on the command line; other scripts pass it."""
    args = parse_arguments(argv)
    own_device = device_for(args.model)
    if args.device and args.device != own_device and not args.any_device:
        raise SystemExit(f"{args.model} always runs on {own_device}, so that no comparison within one model mixes "
                         f"devices; --device {args.device} is refused")
    device = pick_device(args.device or own_device)
    results_folder = Path(args.log).parent
    running = register_running(results_folder)     # so every run can tell how many others share the computer
    others_at_start = others_running(running)

    # Step 1: the data, the targets to score and the labeled sets.
    data = load(args)
    scored = data.split.test
    if args.pilot and args.dataset != "synthetic":
        data.split = split_off_pilot_check_set(data.split, random_stream("pilot check set", args.dataset))
        scored = data.split.check
    budgets = [b if b == "full" else int(b) for b in args.budgets.split(",")]
    small_budgets = tuple(b for b in budgets if b != "full")
    sets = labeled_sets(data.split, streams_for_labeled_sets(args.dataset, args.seed, args.distance, args.sets),
                        small_budgets or (1,))
    jobs = [("full", 0, sets["full"])] if "full" in budgets else []
    jobs += [(b, draw, sets[(draw, b)]) for b in small_budgets for draw in range(args.sets)]
    if args.continue_budgets:
        continued = {b if b == "full" else int(b) for b in args.continue_budgets.split(",")}
    else:
        continued = set(budgets)      # with --continue-factor alone, every training continues

    def continue_factor(budget, draw):
        # The stopping-quality check continues only its own trainings: the chosen budgets, first labeled set
        return args.continue_factor if (budget in continued and draw == 0) else None

    # What every line of the log for this run says about the setting
    setting = {"dataset": args.dataset, "distance": args.distance if args.dataset == "synthetic" else None,
               "seed": args.seed, "model": args.model, "layers": args.layers, "time condition": args.condition,
               "removed group": args.removed_group, "node features": args.node_features,
               "neighbors": args.neighbors, "users": args.users if args.dataset == "dgraphfin" else None,
               "scored on": "pilot check set" if scored is not data.split.test else "test set",
               "device": str(device), **(TGN_MEMORY if args.model == "TGN" else {})}

    # Claim the setting, so no other run works on it at the same time
    lock = lock_setting(results_folder, setting)
    if lock is None:
        print("this setting is already running in another process; leaving it to that process")
        sys.exit(BUSY)
    # Another process may have finished this setting between the moment this run was started and the moment
    # it claimed the setting; then there is nothing left to do.
    if any(setting_key(r) == setting_key(setting) and r["step"] == "end to end"
           for r in finished_records(read_lines(args.log), label_rule_needed(args.log))):
        print("this setting is already finished in the log; nothing to do")
        return

    # Check the run state: which attempt this is, and how far it got if an earlier process of it was stopped.
    state_file = state_path(results_folder, setting, args.log)
    identity = {"code fingerprint": code_fingerprint(args.model),
                "options": {k: v for k, v in sorted(vars(args).items()) if k != "device"}}
    state = torch.load(state_file, map_location="cpu", weights_only=False) if state_file.exists() else None
    if state is not None and state["identity"] != identity and only_the_label_rule_changed(state, identity, args):
        # The saved state was made by an earlier version of the code that differs only in the rule for training on
        # labels, so its warm-up is the same as the current code's. No training on labels of this attempt is logged
        # yet, so the attempt continues: a warm-up in progress resumes where it stopped, and a training on labels in
        # progress starts again under the current rule.
        if state["in progress"] and state["in progress"].get("phase") != "warm-up":
            state["in progress"] = None
        state["identity"] = identity
        save_atomically(state, state_file)
        print(f"continuing attempt {state['attempt']} of this setting (its warm-up matches the current code)")
    elif state is not None and state["identity"] == identity:
        print(f"continuing attempt {state['attempt']} of this setting")
    else:
        if state is not None:
            print("an unfinished attempt of this setting was made by different code or options; starting a new one")
        state = {"identity": identity, "attempt": new_attempt(), "in progress": None, "memory restarts": 0}
        save_atomically(state, state_file)
    setting["attempt"] = state["attempt"]
    setting["other trainings running at the start"] = others_at_start
    logged = {(r["step"], r.get("budget"), r.get("labeled set")) for r in read_lines(args.log)
              if r.get("attempt") == state["attempt"]}

    def log(record):
        log_run(args.log, {**record, "other trainings running when logged": others_running(running),
                           "memory restarts so far": state["memory restarts"]})

    def store(progress):
        state["in progress"] = progress
        save_atomically(state, state_file)

    def checkpointer(phase):
        resume = state["in progress"] if state["in progress"] and state["in progress"]["phase"] == phase else None
        return Checkpointer(store, phase, resume, every=args.checkpoint_every,
                            min_seconds=args.checkpoint_min_seconds,
                            growth_limit_gb=args.memory_growth_limit_gb, swap_limit_gb=args.swap_limit_gb)

    def new_model():
        set_seed(args.seed)
        return make_encoder(data, args.model, args.condition, args.layers, args.removed_group, device,
                            args.neighbors)

    try:
        encoder = new_model()

        # Steps 2 and 3: warm-up and frozen comparison, for the temporal models.
        if encoder.temporal:
            saved_warm_up = weights_path(results_folder, setting, "warm-up")
            warm_identity = {"code fingerprint": code_fingerprint(args.model), "max passes": args.max_passes}
            earlier = (torch.load(saved_warm_up, map_location="cpu", weights_only=False)
                       if saved_warm_up.exists() else None)
            if earlier is not None and earlier["identity"]["max passes"] == warm_identity["max passes"] and \
                    practice_step_still_valid(args.model, earlier["identity"]["code fingerprint"]):
                # This setting was warmed up before by the same code: continue from that warm-up.
                restore(encoder, {k: v.to(device) for k, v in earlier["weights"].items()})
                warm = {**earlier["warm-up record"], "warm-up loaded from attempt": earlier["attempt"]}
                print(f"warm-up: loaded the warm-up saved by attempt {earlier['attempt']} "
                      f"({warm['warm-up passes']} passes)")
            else:
                if earlier is not None:
                    print("warm-up: a saved warm-up exists but was made by different code or settings; "
                          "warming up again")
                warm = warm_up(encoder, args.seed, args.max_passes, checkpoint=checkpointer("warm-up"))
                warm.update(warm_up_check(encoder, warm["scorer"], args.seed))
                warm = {k: v for k, v in warm.items() if k != "scorer"}
                save_atomically({"identity": warm_identity, "attempt": setting["attempt"], "warm-up record": warm,
                                 "weights": {k: v.detach().cpu() for k, v in warm_state(encoder).items()}},
                                saved_warm_up)
                store(None)
                print(f"warm-up: {warm['warm-up passes']} passes; telling real from made-up events, average "
                      f"precision {warm['warm-up AP']:.3f} (counting rule {warm['counting rule AP']:.3f})")
            if ("warm-up", None, None) not in logged:
                log({**setting, "step": "warm-up", **warm})
            warmed = warm_state(encoder)
            if not args.no_frozen:
                for budget, draw, labeled in jobs:
                    if ("frozen", budget, draw) in logged:
                        continue                                  # done by an earlier process of this attempt
                    restore(encoder, warmed)
                    result = train_on_labels(encoder, labeled, args.seed, frozen=True, eval_targets=scored,
                                             max_passes=args.max_passes,
                                             checkpoint=checkpointer(["frozen", budget, draw]))
                    log({**setting, "step": "frozen", "budget": budget, "labeled set": draw, **result})
                    store(None)
                    print(f"frozen, budget {budget}, labeled set {draw}: stopped at pass {result['stopping pass']}")

        # Step 4: end-to-end training, every budget from the same starting weights.
        for budget, draw, labeled in jobs:
            if ("end to end", budget, draw) in logged:
                continue           # can skip, done by an earlier process of this attempt
            if encoder.temporal:
                restore(encoder, warmed)
            else:
                encoder = new_model()
            result = train_on_labels(encoder, labeled, args.seed, eval_targets=scored,
                                     continue_factor=continue_factor(budget, draw), max_passes=args.max_passes,
                                     checkpoint=checkpointer(["end to end", budget, draw]))
            if budget == "full":
                # The weights after full-supervision training, for the input check with trained weights.
                save_atomically({"code fingerprint": code_fingerprint(args.model), "attempt": setting["attempt"],
                                 "weights from": ("end of the longer run" if continue_factor(budget, draw)
                                                  else "the stop"),
                                 "weights": {k: v.detach().cpu() for k, v in encoder.state_dict().items()}},
                                weights_path(results_folder, setting, "trained-full"))
            log({**setting, "step": "end to end", "budget": budget, "labeled set": draw, **result})
            store(None)
            print(f"end to end, budget {budget}, labeled set {draw}: stopped at pass {result['stopping pass']}")
    except RestartForMemory as stopped_at:
        # The training saved its exact state and stops here; the next process continues from it.
        state["memory restarts"] += 1
        save_atomically(state, state_file)
        print(f"memory: this process grew too much by {stopped_at}; its state is saved, and the run continues "
              "in a new process")
        sys.exit(RESTART)

    # Every training of this attempt is in the log
    count = sum(1 for r in read_lines(args.log) if r.get("attempt") == state["attempt"]
                and r["step"] in ("frozen", "end to end"))
    log({**setting, "step": "setting finished", "trainings logged": count})
    state_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()