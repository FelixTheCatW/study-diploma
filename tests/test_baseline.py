from __future__ import annotations

import numpy as np
import pandas as pd

from src.baseline import (
    compare_labels,
    rule_baseline_labels,
    summarize_users,
    user_group_stability,
)


def _features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "energy_density": [60.0, 90.0, 120.0, 200.0, 260.0, 300.0],
            "fiber_g_density": [4.0, 3.0, 1.0, 0.4, 0.2, 0.1],
        }
    )


def test_rule_baseline_is_deterministic_and_uses_three_labels():
    features = _features()
    labels, thresholds = rule_baseline_labels(features)
    repeat, _ = rule_baseline_labels(features, thresholds)
    assert labels.tolist() == repeat.tolist()
    assert set(labels.unique()) <= {0, 1, 2}
    assert set(thresholds) == {"energy_high", "energy_median", "fiber_high"}


def test_rule_baseline_marks_high_energy_meals():
    features = _features()
    labels, thresholds = rule_baseline_labels(features)
    top = features["energy_density"] >= thresholds["energy_high"]
    assert (labels[top] == 0).all()
    plant = features["fiber_g_density"].iloc[0]
    assert plant > thresholds["fiber_high"]


def test_compare_labels_identity_is_one():
    labels = pd.Series([0, 0, 1, 2, 2])
    result = compare_labels(labels, labels)
    assert result["ari"] == 1.0
    assert result["nmi"] == 1.0
    assert result["n"] == 5
    assert "high_energy" in result["contingency"].index


def test_user_group_stability_keeps_labels_across_users():
    rng = np.random.default_rng(0)
    users = pd.Series([f"u{i % 12}" for i in range(120)])
    groups = np.repeat([0, 1, 2], 40)
    x = pd.DataFrame(
        {
            "c1": groups + rng.normal(0, 0.05, 120),
            "c2": groups * 2 + rng.normal(0, 0.05, 120),
            "i1": (groups == 2).astype(float),
        }
    )
    stability = user_group_stability(
        x,
        users,
        ["c1", "c2"],
        ["i1"],
        k=3,
        n_bootstrap=5,
        random_state=0,
    )
    summary = summarize_users(stability)
    assert len(stability) == 5
    assert summary["median_ari_users_holdout"] > 0.9
    assert stability["n_holdout_meals"].min() > 0
