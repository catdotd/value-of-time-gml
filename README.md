# How Much Is Time Worth When Labels Are Scarce in Temporal Graphs?

GSU - CSC 8741 Graph Machine Learning, Fall 2026.

This project measures how much temporal graph models gain from event timestamps when only a few labels are available, and how that gain changes as the timing signal moves away from the node being predicted. On synthetic graphs, the class of each target depends only on the timing of one node's events, at distance 0, 1 or 2 from the target. On MOOC, the models predict which students drop out. The models are TGAT, TGN and GraphMixer, compared with three baselines: a GRU over the target's own events, a classifier on node features only, and GraphSAGE on the graph without timestamps. Each model is trained with 1, 5, 20 or 50 labels per class and with full supervision, under three time conditions: full timestamps, event order only, and time removed.

The repository holds the code, the pilot and experiment scripts, and the tests. The datasets and the results are not included.

## Install

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The synthetic generator needs only NumPy. The models need PyTorch and PyTorch Geometric.

## Datasets

The synthetic graphs are generated from their seeds, so they need no download. For the real data, create a folder named `dataset` in the repository (the scripts also find it in any folder above the repository):

- MOOC (Kumar et al., 2019) goes in `dataset/jodie`. PyTorch Geometric's `JODIEDataset` reads it from `dataset/jodie/mooc/raw/mooc.csv` and downloads it there if it is missing.
- DGraphFin (Huang et al., 2022), from Kaggle, goes in `dataset/gahoiambuj/dgraphfin/versions/1/dgraphfin.npz.zip`. The code supports DGraphFin, and `run_one.py` builds and saves its subsample in `data/dgraphfin/` on the first run. DGraphFin was planned for the study but produced no results.

## Generate the synthetic graphs

```
python scripts/make_synthetic.py --block pilot   # seeds 20000-20004, for the pilot
python scripts/make_synthetic.py --block main    # seeds 10000-10004, for the main experiments
```

Each graph is saved to `data/synthetic/<block>/d<distance>_s<seed>.npz`, and every check result is written to `check_report.csv` in the same folder. The script stops with an error if any check fails. The training scripts generate the graphs they need from the seeds, so this step only checks and saves them.

## Run one model setting

```
python scripts/run_one.py --dataset synthetic --distance 0 --seed 20000 --model TGAT --layers 1
python scripts/run_one.py --dataset mooc --seed 20000 --model TGN --pilot
```

A run trains one model on one graph. The temporal models first go through a warm-up without labels and a frozen comparison. Every model is then trained end to end at every label budget and labeled set. Every training is written as one line of `results/runs.jsonl`. `python scripts/run_one.py --help` lists the options.

## Run the pilot and the experiments

```
python scripts/lane.py gpu       # TGAT on the GPU
python scripts/lane.py cpu       # every other model on the CPU
python scripts/lane.py status    # what is finished, running, waiting or stopped
```

Each command runs in its own terminal, and two lanes of the same kind share one list of work. The lanes work through the pilot stages and the main runs in order, start each piece of work only once the checks it depends on have passed, and continue from saved states after any stop. Creating the file `results/pause` stops them cleanly. Each stage script can also be run on its own, and `--summary` shows a stage's results. TGAT runs on an NVIDIA GPU if there is one, otherwise on the Apple GPU, otherwise on the CPU. The other models always run on the CPU (`device_for` in `timeworth/runs.py`).

## Analyze the results

```
python scripts/analyze_results.py
```

The script reads the run logs in `results/` and writes a report, the tables behind it and charts to `results/analysis/`.

## Run the tests

```
pytest
```

## Folder structure

```
timeworth/
  synthetic.py          the generator, structural counts, reference reader, PyG conversion
  synthetic_checks.py   the checks every synthetic graph must pass
  splits.py             test sets, training pools, pilot check sets and nested labeled sets
  time_conditions.py    the three time conditions, shared by every model, and selective removal for TGAT
  realdata.py           MOOC at the cutoff; the DGraphFin subsample, its contact types and
                        standardized features; reach counts
  pipeline.py           one PyG data pipeline: every dataset as TemporalData with features, targets and query time
  tgat.py               the adapter that runs DyGLib's TGAT and sampler on that data, and the sampler check
  tgn.py                TGN from PyG's modules, with fractional times and the time conditions
  graphmixer.py         GraphMixer from PyG's link and node encoders, with the time conditions
  baselines.py          the GRU, the features-only MLP and GraphSAGE, and their inputs
  training.py           warm-up, frozen and end-to-end training, the stopping rule, saved states and the run log
  runs.py               run bookkeeping: each model's device, attempts, the locked run log, saved weights,
                        locks, the code fingerprint and memory readings
  dyglib/               TGAT, its building blocks and its sampler, copied from DyGLib (MIT License, see
                        dyglib/LICENSE); every change is marked "Change for this project"
  checks.py             the result of one check, shared by every module
  reproducibility.py    seed blocks, seeding, named random streams, environment record
scripts/
  make_synthetic.py     generate, check and save the graphs
  run_one.py            run one model setting on one graph, every step of a run, and log the results
  pilot_stage1.py       pilot Stage 1: the constant-prediction check on pilot graph 20000
  pilot_stage2.py       pilot Stage 2: the training check at d = 0
  pilot_stage3.py       pilot Stage 3: the difficulty check at d = 2 (also gives Stage 5's and Stage 7's TGAT runs)
  pilot_stage5.py       pilot Stage 5: the spread of the main-test summary and the smallest detectable difference
  pilot_stage7.py       pilot Stage 7: the stopping-quality check on the synthetic graphs and on MOOC
  lane.py               runs the pilot and the main runs in order, one lane per terminal
  analyze_results.py    the analysis of the main results: report, tables and charts
tests/
  test_synthetic.py, test_splits.py, test_time_conditions.py, test_realdata.py, test_tgat.py, test_models.py,
  test_training.py
```

## Reproducibility note

Identical seeds give the same graphs on any machine, since the generator uses only NumPy's random number generator. Model training uses PyTorch, whose documentation states that results are not guaranteed to be bit-identical across versions, platforms, or CPU and GPU, even with the same seeds. On a CPU with several threads, the last digits can also change with how busy the computer is. Every log line records the device, the library versions and a fingerprint of the code that computed it.

The files in this repository differ from the code that produced the study's results only in comments, docstrings and printed messages. The fingerprint is computed from the full text of the files, so a run from this repository records a different fingerprint than the study's logged runs.