"""Figures: Qini curve, uplift curve, and a model-comparison bar chart.

Every figure answers a specific question and is saved under results/figures/
-- see the notebooks for which question each one is meant to answer.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .data import results_dir


def plot_curves(curves: dict[str, pd.DataFrame], gain_col: str, title: str, outcome: str, filename: str) -> Path:
    """One line per model, plus the theoretical random-targeting reference.
    Saved under results/<outcome>/figures/."""

    fig, ax = plt.subplots(figsize=(7, 5))
    for label, curve in curves.items():
        ax.plot(curve["coverage"], curve[gain_col], label=label)
    any_curve = next(iter(curves.values()))
    full_gain = any_curve[gain_col].iloc[-1]
    ax.plot([0, 1], [0, full_gain], linestyle="--", color="gray", label="random targeting")
    ax.set_xlabel("fraction targeted")
    ax.set_ylabel(gain_col.replace("_", " "))
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    path = results_dir(outcome) / "figures" / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_model_comparison(
    scores: dict[str, float], model_types: dict[str, str], ylabel: str, title: str, outcome: str, filename: str
) -> Path:
    """Bar chart colored by model_type (response P(Y|X) vs. causal tau(X)) --
    these answer different questions, so the comparison must not visually
    imply they share one objective. Saved under results/<outcome>/figures/."""

    fig, ax = plt.subplots(figsize=(7, 5))
    names = list(scores.keys())
    categories = list(dict.fromkeys(model_types[name] for name in names))
    palette = dict(zip(categories, plt.cm.tab10.colors))
    ax.bar(names, [scores[name] for name in names], color=[palette[model_types[name]] for name in names])
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[category]) for category in categories]
    ax.legend(handles, categories, title="model answers")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    path = results_dir(outcome) / "figures" / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
