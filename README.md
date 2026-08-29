# Lightweight uplift benchmark

## Purpose

A minimal, paper-style reproduction of the experimental methodology in
Diemert et al., *"A Large Scale Benchmark for Individual Treatment Effect
Prediction and Uplift Modeling"* -- a response-model baseline compared
against three CATE estimators (T-Learner, X-Learner, Causal Forest) on
incremental-outcome ranking.

"Lightweight" here refers to **code and repository simplicity** -- simple
functions, no configuration system, no experiment registry -- not to a
reduced experimental population. The repository is standalone: a reader who
wants the experiment in a handful of files, not a research-grade staged
pipeline with an audit trail. It reads a single input file:
`data/raw/criteo-uplift-v2.1.csv`.

## Dataset

CRITEO-UPLIFTv2.1, **~13,979,592 rows**. The benchmark's default population
is the **full** dataset -- `src/data.py: SAMPLE_ROWS = None`.

`SAMPLE_ROWS` exists only as an **optional debug override** for fast local
iteration on the code itself (e.g. `SAMPLE_ROWS = 50_000` while developing).
It is never lowered as the shipped default. Every saved result row carries
an `is_full_population` flag so `report.ipynb` states which population an
experiment actually used instead of assuming.

### Runtime note (measured, full 13,979,592-row load)

`load_raw()` narrows dtypes immediately after reading the CSV (float32 for
continuous features, int8 for treatment/visit/conversion, pandas `category`
for the 8 categorical features -- exact, lossless: category identity is
relabeled from already-parsed float64 values, never re-parsed as strings)
and prints its own before/after footprint:

| Stage | Memory |
|---|---|
| after `read_csv` (narrowed dtypes) | ~1.16 GB |
| after categorical-dtype cast | **~0.48 GB** |

That's the full 12-feature + treatment + visit + conversion frame for all
13,979,592 rows, comfortably inside Kaggle Free's CPU-notebook RAM budget.

**Causal Forest is the expensive step**: its one-hot encoded matrix (68
columns at the shipped `CAUSAL_FOREST_MAX_CATEGORIES=8`) is dense --
`econml.grf.CausalForest.fit()` has no sparse-input support (verified
empirically, not assumed: it raises `TypeError` on a scipy sparse matrix).
At the ~9.8M-row train partition that's `68 * 9.8M * 4 bytes` ≈ **2.5 GB**
for the training matrix alone, on top of the `CausalForest.fit()` call's own
honest-splitting/bootstrap overhead (`n_jobs=1` for determinism, so this
runs single-threaded and is also the slowest step wall-clock-wise). Each
experiment notebook frees `X_train_cf`/`X_test_cf` immediately after
scoring (`del` + `gc.collect()`), and the unused `val` split and raw
`frame` are freed right after the train/test split -- see Phase 5's
Kaggle execution note below for the other lever (separate kernels).

Use the `SAMPLE_ROWS` debug override to validate the notebooks end-to-end
quickly on a memory-constrained local machine; **the subsample is a debug
convenience only, never a substitute for the full-scale benchmark result.**

### Kaggle execution strategy

Run each notebook as a **separate Kaggle session** (fresh kernel), not one
combined run:

1. `visit_experiment.ipynb` -> `results/visit/`
2. `conversion_experiment.ipynb` -> `results/conversion/`
3. `report.ipynb` -> reads both, produces nothing new

Full-scale experiments are executed separately because Causal Forest
fitting requires substantial memory, and a fresh kernel per notebook starts
from a clean memory budget instead of accumulating the previous outcome's
arrays. Each notebook is self-contained (re-reads the raw CSV, writes only
its own `results/<outcome>/`), so none of them depend on another notebook's
in-memory state.

## Experiments

Two outcomes, evaluated in separate notebooks -- different signal-density
regimes on the same population, not two views of the same target:

### Visit (main experiment)

`notebooks/visit_experiment.ipynb`. A dense behavioral outcome. Reason:
stronger statistical signal makes it the more reliable primary
uplift-ranking benchmark.

### Conversion (sensitivity analysis)

`notebooks/conversion_experiment.ipynb`. A rare downstream outcome: sparse
and highly imbalanced, which makes heterogeneous treatment-effect
estimation intrinsically harder regardless of which estimator is used.

## Models

Two different questions, not four directly comparable ones (see each
result's `model_type` column):

| Model | Estimates | Type |
|---|---|---|
| Response (LightGBM) | `P(Y\|X)` | **non-causal comparator** |
| T-Learner | `tau(X) = mu1(X) - mu0(X)` | CATE |
| X-Learner | `tau(X)` via cross-fitted pseudo-outcomes | CATE |
| Causal Forest | `tau(X)` | CATE |

## Evaluation

Qini curve, uplift curve (area = AUUC), and uplift@10%, each against the
theoretical random-targeting reference. See `src/metrics.py`.

## Structure

```text
criteo-uplift-benchmark/
├── src/
│   ├── data.py       loading (memory-narrowed dtypes), full/debug-sample control, split, preprocessing
│   ├── models.py     response baseline, T-Learner, X-Learner, Causal Forest
│   ├── metrics.py    Qini curve, uplift curve, AUUC, uplift@K, metrics.csv I/O
│   └── plotting.py   Qini/uplift curves, model-comparison bar chart
├── notebooks/
│   ├── visit_experiment.ipynb        main experiment      -> results/visit/
│   ├── conversion_experiment.ipynb   sensitivity analysis  -> results/conversion/
│   └── report.ipynb                  paper-style synthesis, reads results/ only
├── data/raw/criteo-uplift-v2.1.csv   input dataset (not tracked, see Running below)
└── results/
    ├── visit/{metrics.csv, figures/}
    └── conversion/{metrics.csv, figures/}       (all local-only, gitignored)
```

## Running

Each notebook's first code cell locates the project root automatically (by
walking up from the working directory, and searching recursively under
`/kaggle/input/` on Kaggle, for a directory containing `src/data.py`) and
puts it on `sys.path` -- no manual path edits, regardless of where the
notebook is launched from. The second cell installs `requirements.txt` into
the running kernel (`pip install -q -r requirements.txt` via the kernel's
own interpreter), so a fresh kernel with none of this repo's dependencies
preinstalled -- Kaggle's default image does not ship `econml` -- still runs
end to end.

Place the dataset at `data/raw/criteo-uplift-v2.1.csv`, then:

```powershell
jupyter notebook notebooks/visit_experiment.ipynb
jupyter notebook notebooks/conversion_experiment.ipynb
jupyter notebook notebooks/report.ipynb
```

Run the two experiment notebooks first -- each writes only its own
`results/<outcome>/metrics.csv` and `results/<outcome>/figures/`, which
`report.ipynb` reads from both. `results/` is local-only (gitignored). The
dataset path itself is resolved with the same priority `src/data.py:
raw_csv_path()` uses everywhere (see Running on Kaggle below): the
`CRITEO_CSV_PATH` environment variable, if set, overrides the default
`data/raw/` location.

## Running on Kaggle

Full-population experiments are executed on Kaggle because Causal Forest
fitting is computationally intensive (dense one-hot matrix at full CRITEO
scale, see the memory notes above) -- see the Kaggle execution strategy
above for why each notebook should also be its own session.

1. **Attach the Criteo dataset** as a Kaggle input (any slug) -- the code
   searches `/kaggle/input/**/criteo-uplift-v2.1.csv` recursively, so it does
   not need to sit at a predictable path.
2. **Attach this repository's code** as a second Kaggle input (or clone it
   into `/kaggle/working/` at the start of the session) -- also found by
   recursive search, whether it lands directly under `/kaggle/input/<slug>/`
   or nested one level deeper as `/kaggle/input/<slug>/<repo-name>/`.
3. Nothing to install manually -- the notebook's own dependency-install cell
   checks whether every required package already imports and only runs
   `pip install -q -r requirements.txt` if one is missing.
4. **Run All** on one experiment notebook per session.

Concretely, three separate Kaggle sessions (fresh kernel each), in order:

- **Session 1:** `Run All` on `visit_experiment.ipynb` -> `results/visit/`.
- **Session 2:** `Run All` on `conversion_experiment.ipynb` -> `results/conversion/`.
- **Session 3:** `Run All` on `report.ipynb` to generate the comparative report -- reads both prior sessions' saved `results/`, trains nothing itself, and has no Kaggle-runtime dependency of its own.

`/kaggle/input/` (where the code and data datasets are attached) is
read-only, so on Kaggle every result -- `metrics.csv`, `figures/` -- is
written under `/kaggle/working/results/<outcome>/` instead (`src/data.py:
results_root()`), never back into the attached code dataset. Each notebook
prints its detected execution environment, project root, results root, and
a writability check in its second code cell so a Kaggle log confirms this
before any training starts. `/kaggle/working/` does not carry over between
sessions on its own: before running session 3, save session 1 and 2's
`/kaggle/working/results/` as Kaggle outputs, attach both as inputs to
session 3, and copy their `visit/` and `conversion/` subfolders into
session 3's `/kaggle/working/results/` before running `report.ipynb`.

## Reproducibility

A single seed (`src/data.py: SEED = 42`) threads through the train/val/test
split and every model's `random_state`. No experiment tracker, run
registry, or metadata system -- rerunning the notebooks in order regenerates
identical results (Causal Forest excepted: `econml`'s honest-splitting
bootstrap has minor run-to-run variation even at `n_jobs=1`).
