"""Loading and preprocessing for the lightweight CRITEO-UPLIFTv2.1 benchmark.

Physical storage (float64 for every f0..f11 column) does not imply
continuous/ordinal semantics: per the CRITEO-UPLIFTv2.1 publisher
documentation, f0, f2, f7, f10 are continuous and f1, f3, f4, f5, f6, f8, f9,
f11 are categorical numeric tokens with no ordinal meaning. Two
representations of the categorical group are used below, both fit on TRAIN
ONLY and reused unchanged afterwards (no leakage):

- LightGBM (response model, T-Learner, X-Learner): pandas categorical dtype,
  using LightGBM's native categorical split handling.
- Causal Forest: no native categorical support, so categorical features are
  one-hot encoded via sklearn's OneHotEncoder with max_categories capped --
  a plain sklearn parameter, not a hand-rolled encoder -- so the encoded
  matrix stays a bounded, fixed width at full CRITEO scale (~9.8M train
  rows) instead of growing with each feature's raw cardinality.

Memory, at full scale (~13.98M rows): loading every f0..f11 column plus
treatment/visit/conversion at pandas' default dtypes (float64/int64) costs
~1.7GB just to hold the raw frame. `load_raw` immediately narrows every
column to the smallest dtype that loses no information the benchmark
depends on:

- continuous features -> float32 (LightGBM and the Causal Forest encoder
  already operate at float32; sub-float64 precision on a continuous
  feature does not change what either model can learn).
- treatment/visit/conversion -> int8 (values are exactly 0/1).
- categorical features -> pandas `category` dtype, applied AFTER loading
  (not via `read_csv(dtype=...)`, which would parse category labels as
  strings and reintroduce ULP-level float round-tripping noise). This is
  the single biggest win (~70% of the raw frame's memory) because each
  categorical column becomes a small integer code array plus one shared
  array of its (few dozen to few thousand) distinct float64 values, instead
  of repeating a float64 value on every one of 13.98M rows. Category
  identity is exact and lossless: `Series.astype("category")` relabels
  already-parsed float64 values, and both `fit_categorical_vocab` and
  `OneHotEncoder.fit` read only the values actually OBSERVED in whatever
  frame they're given (never a column's full `.cat.categories` list) --
  fitting these on a train split sliced from a globally-categorical-dtyped
  frame is provably still train-only, not leaked from validation/test rows
  that merely share the dtype's category list.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

DATASET_FILENAME = "criteo-uplift-v2.1.csv"
DATASET_PATH_ENV_VAR = "CRITEO_CSV_PATH"

FEATURE_COLUMNS = [f"f{i}" for i in range(12)]
CONTINUOUS_FEATURES = ["f0", "f2", "f7", "f10"]
CATEGORICAL_FEATURES = ["f1", "f3", "f4", "f5", "f6", "f8", "f9", "f11"]
TREATMENT_COLUMN = "treatment"
OUTCOMES = ("visit", "conversion")

SEED = 42

# Lightweight refers to code and repository simplicity, not experimental
# population size: the benchmark target is the FULL CRITEO-UPLIFTv2.1
# population (~13,979,592 rows). SAMPLE_ROWS exists only as an optional
# debug knob for fast local iteration on the code itself -- the shipped
# default is None (full dataset). Never lower this default to make a run
# faster; override it explicitly per-call instead.
SAMPLE_ROWS: int | None = None

# Causal Forest has no native categorical support. Capped so the one-hot
# matrix stays a bounded, fixed width: at full CRITEO scale (~9.8M train
# rows), an uncapped one-hot matrix is infeasible, and a higher cap risks
# OOM on commodity hardware.
CAUSAL_FOREST_MAX_CATEGORIES = 8


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def raw_csv_path() -> Path:
    """Locate the raw CRITEO-UPLIFTv2.1 CSV. Priority order:

    1. `CRITEO_CSV_PATH` environment variable, if set -- an explicit override,
       checked first so a caller can always pin the exact file.
    2. `data/raw/criteo-uplift-v2.1.csv` under the repository root -- the
       local layout, and also correct on Kaggle when the dataset is attached
       inside the same input mount as the code.
    3. A recursive search under `/kaggle/input/` -- covers the dataset being
       attached as its own, separate Kaggle input at an unpredictable slug
       (never a hardcoded Kaggle username/dataset path).
    4. Otherwise, raise with every location checked so the failure is
       immediately actionable.
    """

    env_override = os.environ.get(DATASET_PATH_ENV_VAR)
    if env_override:
        path = Path(env_override)
        if path.is_file():
            return path
        raise FileNotFoundError(f"{DATASET_PATH_ENV_VAR}={env_override!r} does not point to an existing file")

    local = repo_root() / "data" / "raw" / DATASET_FILENAME
    if local.is_file():
        return local

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        print("Searching dataset...")
        for candidate in sorted(kaggle_input.rglob(DATASET_FILENAME)):
            print(f"Found:\n {candidate}")
            return candidate

    raise FileNotFoundError(
        f"Could not locate {DATASET_FILENAME}. Checked: ${DATASET_PATH_ENV_VAR} "
        f"env var (unset), {local}, and /kaggle/input/**/{DATASET_FILENAME}. "
        f"Set {DATASET_PATH_ENV_VAR} explicitly, place the file at {local}, or "
        f"attach the Criteo dataset on Kaggle."
    )


def results_root() -> Path:
    """Writable root for all benchmark output. `/kaggle/input/` (where the
    code and data datasets are attached) is read-only, so on Kaggle results
    must go under `/kaggle/working/` instead -- never under `repo_root()`,
    which on Kaggle resolves inside the read-only input mount. Locally,
    `/kaggle/working` does not exist, so this stays `repo_root()/results`
    exactly as before."""

    kaggle_working = Path("/kaggle/working")
    if kaggle_working.is_dir():
        return kaggle_working / "results"

    return repo_root() / "results"


def results_dir(outcome: str) -> Path:
    """results_root()/<outcome>/ -- each outcome experiment reads and writes
    only its own subdirectory, so visit_experiment.ipynb and
    conversion_experiment.ipynb can each run in a separate, fresh Kaggle
    session without touching the other's saved output."""

    path = results_root() / outcome
    (path / "figures").mkdir(parents=True, exist_ok=True)
    return path


def _memory_mb(frame: pd.DataFrame) -> float:
    return float(frame.memory_usage(deep=True).sum()) / 1e6


def load_raw(sample_rows: int | None = SAMPLE_ROWS, seed: int = SEED, *, verbose: bool = True) -> pd.DataFrame:
    """Load CRITEO-UPLIFTv2.1, keeping only the columns this benchmark needs,
    at the smallest dtypes that lose no information the benchmark depends on.

    `sample_rows=None` (the default) loads the full ~13.98M-row population.
    A positive integer draws a single random subsample (no stratification,
    so arm/outcome proportions stay unbiased) -- a debug convenience only,
    never the benchmark's default population.
    """

    columns = FEATURE_COLUMNS + [TREATMENT_COLUMN, *OUTCOMES]
    # Safe to narrow at parse time: these are exact-value groups (0/1 flags,
    # genuinely continuous measurements) with no category-identity risk.
    dtype = {**{c: "float32" for c in CONTINUOUS_FEATURES}, **{c: "int8" for c in (TREATMENT_COLUMN, *OUTCOMES)}}
    frame = pd.read_csv(raw_csv_path(), usecols=columns, dtype=dtype)
    if verbose:
        print(f"[load_raw] after read_csv:        {_memory_mb(frame):,.1f} MB ({len(frame):,} rows)")

    # Converted AFTER loading (not via read_csv(dtype="category")) so pandas
    # relabels already-parsed float64 values instead of re-parsing category
    # labels as strings, which would introduce ULP-level float round-tripping
    # noise into category identity.
    for feature in CATEGORICAL_FEATURES:
        frame[feature] = frame[feature].astype("category")
    if verbose:
        print(f"[load_raw] after categorical cast: {_memory_mb(frame):,.1f} MB")

    if sample_rows is not None and sample_rows < len(frame):
        frame = frame.sample(n=sample_rows, random_state=seed)
    return frame.reset_index(drop=True)


def summarize(frame: pd.DataFrame, outcome: str) -> dict:
    return {
        "n_rows": len(frame),
        "treatment_ratio": float(frame[TREATMENT_COLUMN].mean()),
        "outcome": outcome,
        "outcome_prevalence": float(frame[outcome].mean()),
        "n_continuous_features": len(CONTINUOUS_FEATURES),
        "n_categorical_features": len(CATEGORICAL_FEATURES),
    }


def train_val_test_split(
    frame: pd.DataFrame,
    *,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Simple seeded 70/15/15 train/validation/test split."""

    assert abs(train_fraction + val_fraction + test_fraction - 1.0) < 1e-9
    train_val, test = train_test_split(frame, test_size=test_fraction, random_state=seed)
    val_share = val_fraction / (train_fraction + val_fraction)
    train, val = train_test_split(train_val, test_size=val_share, random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def fit_categorical_vocab(frame: pd.DataFrame) -> dict[str, list]:
    """Category values seen in `frame`, per categorical feature -- values
    actually OBSERVED in these rows, never a column's full `.cat.categories`
    list, so this stays train-only even when `frame` was sliced from a
    frame whose categorical dtype was fit globally (see module docstring).
    Fit on TRAIN rows only; the resulting vocabulary is then reused
    unchanged."""

    return {feature: sorted(frame[feature].dropna().unique().tolist()) for feature in CATEGORICAL_FEATURES}


def to_lightgbm_frame(frame: pd.DataFrame, vocab: dict[str, list]) -> pd.DataFrame:
    """Continuous features stay float32; categorical features become a
    train-fitted pandas categorical dtype so LightGBM uses native
    categorical splits instead of treating the token as an ordered number."""

    output = frame.loc[:, FEATURE_COLUMNS].copy()
    for feature in CONTINUOUS_FEATURES:
        output[feature] = output[feature].astype("float32")
    for feature in CATEGORICAL_FEATURES:
        output[feature] = pd.Categorical(output[feature], categories=vocab[feature])
    return output


def fit_causal_forest_encoder(frame: pd.DataFrame) -> OneHotEncoder:
    encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        max_categories=CAUSAL_FOREST_MAX_CATEGORIES,
        sparse_output=False,  # econml.grf.CausalForest.fit() requires dense input -- verified, not assumed
        dtype=np.float32,
    )
    encoder.fit(frame[CATEGORICAL_FEATURES])
    return encoder


def to_causal_forest_matrix(frame: pd.DataFrame, encoder: OneHotEncoder) -> np.ndarray:
    continuous = frame[CONTINUOUS_FEATURES].to_numpy(dtype=np.float32)
    categorical = encoder.transform(frame[CATEGORICAL_FEATURES])
    matrix = np.hstack([continuous, categorical])
    print(f"[causal forest] dense matrix: {matrix.shape}, {matrix.nbytes / 1e9:.2f} GB")
    return matrix
