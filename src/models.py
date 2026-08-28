"""Response baseline, T-Learner, X-Learner, and Causal Forest.

X is exactly f0..f11, T is binary treatment assignment, Y is the binary
outcome under evaluation (visit or conversion). All four models answer a
different question:

- response baseline estimates P(Y|X) -- a non-causal ranking comparator.
- T-Learner, X-Learner, and Causal Forest estimate the CATE,
  tau(X) = E[Y(1) - Y(0) | X].
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.grf import CausalForest
from sklearn.model_selection import train_test_split

from .data import CATEGORICAL_FEATURES, fit_categorical_vocab, to_lightgbm_frame

LGBM_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_child_samples": 20,
    "verbosity": -1,
}

# Every model here answers one of two different questions -- kept as an
# explicit mapping so notebooks/reports can label results by question
# answered instead of implying all four models are directly comparable on
# the same objective.
MODEL_TYPES = {
    "response_baseline": "response P(Y|X)",
    "t_learner": "causal tau(X)",
    "x_learner": "causal tau(X)",
    "causal_forest": "causal tau(X)",
}

CAUSAL_FOREST_PARAMS = {
    "n_estimators": 100,
    "max_depth": 15,
    "min_samples_leaf": 10,
    "max_samples": 0.45,
    "subforest_size": 4,
    "honest": True,       # required for valid CATE inference
    "inference": False,    # this benchmark reports point estimates only; skips CI bookkeeping
    "n_jobs": 1,           # required for run-to-run determinism
    "max_features": "sqrt",
}


def fit_classifier(X: pd.DataFrame, y: np.ndarray, *, seed: int = 42) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**LGBM_PARAMS, random_state=seed)
    model.fit(X, y, categorical_feature=list(CATEGORICAL_FEATURES))
    return model


def fit_regressor(X: pd.DataFrame, y: np.ndarray, *, seed: int = 42) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**LGBM_PARAMS, random_state=seed)
    model.fit(X, y, categorical_feature=list(CATEGORICAL_FEATURES))
    return model


# ---------------------------------------------------------------------------
# Response model baseline: plain P(Y|X), ignoring treatment entirely.
# ---------------------------------------------------------------------------


def fit_response_model(raw_train: pd.DataFrame, y_train: np.ndarray, *, seed: int = 42) -> dict:
    vocab = fit_categorical_vocab(raw_train)
    X = to_lightgbm_frame(raw_train, vocab)
    model = fit_classifier(X, y_train, seed=seed)
    return {"model": model, "vocab": vocab}


def predict_response_model(fitted: dict, raw_frame: pd.DataFrame) -> np.ndarray:
    X = to_lightgbm_frame(raw_frame, fitted["vocab"])
    return fitted["model"].predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# T-Learner: two independent outcome models, one per arm.
# tau_hat(x) = mu1_hat(x) - mu0_hat(x)
# ---------------------------------------------------------------------------


def fit_t_learner(raw_train: pd.DataFrame, T_train: np.ndarray, Y_train: np.ndarray, *, seed: int = 42) -> dict:
    vocab = fit_categorical_vocab(raw_train)
    X = to_lightgbm_frame(raw_train, vocab)
    treated, control = T_train == 1, T_train == 0
    mu1 = fit_classifier(X[treated], Y_train[treated], seed=seed)
    mu0 = fit_classifier(X[control], Y_train[control], seed=seed)
    return {"mu1": mu1, "mu0": mu0, "vocab": vocab}


def predict_t_learner(fitted: dict, raw_frame: pd.DataFrame) -> np.ndarray:
    X = to_lightgbm_frame(raw_frame, fitted["vocab"])
    return fitted["mu1"].predict_proba(X)[:, 1] - fitted["mu0"].predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# X-Learner. Two-fold cross-fitting for the nuisance stage. Both the nuisance
# models AND the categorical vocabulary they are trained under must be
# fold-local: fitting one vocabulary on the whole train partition and reusing
# it for both folds would leak each fold's categorical values into the
# opposite fold's out-of-fold prediction. The effect stage (tau1/tau0) has no
# cross-fitting boundary and is fit once on the whole train partition.
# ---------------------------------------------------------------------------


def fit_x_learner(raw_train: pd.DataFrame, T_train: np.ndarray, Y_train: np.ndarray, *, seed: int = 42) -> dict:
    idx = np.arange(len(raw_train))
    fold_a, fold_b = train_test_split(idx, test_size=0.5, random_state=seed, stratify=T_train)

    def fit_fold(fold_idx):
        raw_fold = raw_train.iloc[fold_idx]
        vocab = fit_categorical_vocab(raw_fold)
        X_fold = to_lightgbm_frame(raw_fold, vocab)
        t, y = T_train[fold_idx], Y_train[fold_idx]
        treated, control = t == 1, t == 0
        mu1 = fit_classifier(X_fold[treated], y[treated], seed=seed)
        mu0 = fit_classifier(X_fold[control], y[control], seed=seed)
        return mu1, mu0, vocab

    mu1_a, mu0_a, vocab_a = fit_fold(fold_a)
    mu1_b, mu0_b, vocab_b = fit_fold(fold_b)

    # Opposite-fold scoring: fold A is transformed by fold B's own fold-local
    # vocabulary and scored by fold B's models, and vice versa.
    X_a_by_b = to_lightgbm_frame(raw_train.iloc[fold_a], vocab_b)
    X_b_by_a = to_lightgbm_frame(raw_train.iloc[fold_b], vocab_a)
    mu0_oof, mu1_oof = np.empty(len(raw_train)), np.empty(len(raw_train))
    mu0_oof[fold_a] = mu0_b.predict_proba(X_a_by_b)[:, 1]
    mu1_oof[fold_a] = mu1_b.predict_proba(X_a_by_b)[:, 1]
    mu0_oof[fold_b] = mu0_a.predict_proba(X_b_by_a)[:, 1]
    mu1_oof[fold_b] = mu1_a.predict_proba(X_b_by_a)[:, 1]

    treated_mask, control_mask = T_train == 1, T_train == 0
    d1 = Y_train[treated_mask] - mu0_oof[treated_mask]     # imputed effect on treated rows
    d0 = mu1_oof[control_mask] - Y_train[control_mask]     # imputed effect on control rows

    effect_vocab = fit_categorical_vocab(raw_train)
    X_effect = to_lightgbm_frame(raw_train, effect_vocab)
    tau1 = fit_regressor(X_effect[treated_mask], d1, seed=seed)
    tau0 = fit_regressor(X_effect[control_mask], d0, seed=seed)
    g = float(T_train.mean())  # no covariate-varying propensity model in this benchmark
    return {"tau1": tau1, "tau0": tau0, "g": g, "vocab": effect_vocab}


def predict_x_learner(fitted: dict, raw_frame: pd.DataFrame) -> np.ndarray:
    X = to_lightgbm_frame(raw_frame, fitted["vocab"])
    tau1_hat = fitted["tau1"].predict(X)
    tau0_hat = fitted["tau0"].predict(X)
    return fitted["g"] * tau0_hat + (1.0 - fitted["g"]) * tau1_hat


# ---------------------------------------------------------------------------
# Causal Forest (econml.grf.CausalForest). Consumes the one-hot encoded
# matrix from src.data -- raw categorical tokens are never passed in as
# plain floats, which would fabricate a false ordering the forest's splits
# could exploit.
# ---------------------------------------------------------------------------


def fit_causal_forest(X: np.ndarray, T: np.ndarray, Y: np.ndarray, *, seed: int = 42) -> CausalForest:
    model = CausalForest(**CAUSAL_FOREST_PARAMS, random_state=seed)
    model.fit(X, T.reshape(-1, 1), Y)
    return model


def predict_causal_forest(model: CausalForest, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(X)).reshape(-1)
