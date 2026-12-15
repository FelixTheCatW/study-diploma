from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.clustering import fit_final_pipeline
from src.features import build_feature_table, feature_matrix
from src.flags import compute_thresholds
from src.queue import (
    GROUP_PRIORITY,
    build_queue,
    build_reports,
)

COMPLETENESS_FIELDS = (
    "fiber_g",
    "sugars_g",
    "saturated_fat_g",
    "sodium_mg",
    "potassium_mg",
    "water_g",
)


def _meals(n_per_group: int = 15) -> pd.DataFrame:
    rows = []
    index = 0
    for group in range(3):
        for _ in range(n_per_group):
            energy = [60.0, 150.0, 300.0][group]
            protein = 10.0 + group
            fat = 2.0 + group
            carbohydrates = 20.0 - group
            row = {
                "id": f"u{index}",
                "date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index),
                "meal": "lunch",
                "n_products": 2,
                "core_complete": True,
                "energy_kcal_mean_per_100g": energy,
                "protein_g_mean_per_100g": protein,
                "fat_g_mean_per_100g": fat,
                "carbohydrates_g_mean_per_100g": carbohydrates,
                "protein_g_mean_per_100kcal": 100.0 * protein / energy,
                "fat_g_mean_per_100kcal": 100.0 * fat / energy,
                "carbohydrates_g_mean_per_100kcal": 100.0 * carbohydrates / energy,
                "fiber_g_mean_per_100kcal": [5.0, 2.0, 0.5][group],
                "sugars_g_mean_per_100kcal": [2.0, 5.0, 12.0][group],
                "saturated_fat_g_mean_per_100kcal": [0.5, 1.5, 3.0][group],
                "sodium_mg_mean_per_100kcal": [30.0, 100.0, 300.0][group],
                "potassium_mg_mean_per_100kcal": [200.0, 150.0, 100.0][group],
                "water_g_mean_per_100kcal": [80.0, 50.0, 20.0][group],
            }
            for field in COMPLETENESS_FIELDS:
                row[f"{field}_coverage"] = 1.0
            rows.append(row)
            index += 1
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(7)
    jitter = 1.0 + rng.normal(0.0, 0.02, len(frame))
    for column in (
        "energy_kcal_mean_per_100g",
        "protein_g_mean_per_100g",
        "fat_g_mean_per_100g",
        "carbohydrates_g_mean_per_100g",
        "fiber_g_mean_per_100kcal",
        "sugars_g_mean_per_100kcal",
        "saturated_fat_g_mean_per_100kcal",
        "sodium_mg_mean_per_100kcal",
        "potassium_mg_mean_per_100kcal",
        "water_g_mean_per_100kcal",
    ):
        frame[column] = frame[column].to_numpy() * jitter
    return frame


def _pipeline(meals: pd.DataFrame):
    features = build_feature_table(meals)
    pipeline, _ = fit_final_pipeline(
        feature_matrix(features),
        features.continuous_columns,
        features.indicator_columns,
        algorithm="kmeans",
        k=3,
        random_state=42,
    )
    return pipeline


def test_queue_orders_incomplete_first_and_is_reproducible():
    meals = _meals()
    meals.loc[0, "sugars_g_coverage"] = 0.0
    meals.loc[1, "fiber_g_coverage"] = 0.5
    pipeline = _pipeline(meals)
    thresholds = compute_thresholds(meals)

    queue = build_queue(meals, pipeline, thresholds=thresholds, random_state=42)
    again = build_queue(meals, pipeline, thresholds=thresholds, random_state=42)

    assert len(queue) == len(meals)
    assert queue["queue_rank"].tolist() == list(range(1, len(meals) + 1))
    assert queue["meal_id"].is_unique
    assert set(queue["queue_group"]).issubset(set(GROUP_PRIORITY))
    assert queue["queue_rank"].equals(again["queue_rank"])
    assert queue["rank_random"].equals(again["rank_random"])

    first = queue.sort_values("queue_rank").iloc[0]
    assert first["queue_group"] == "incomplete"
    assert first["min_coverage"] == pytest.approx(0.0)
    incomplete = queue[queue["queue_group"] == "incomplete"]
    assert len(incomplete) == 2
    assert incomplete["min_coverage"].max() == pytest.approx(0.5)

    assert queue["distance_percentile"].between(0, 1).all()
    assert queue["distance_percentile"].notna().all()
    # пограничные и нетипичные — взаимоисключающие, если приём не неполный
    atypical = queue[queue["is_atypical"] & ~queue["is_incomplete"]]
    typical = queue[queue["is_typical"] & ~queue["is_incomplete"]]
    assert not atypical.empty
    assert not typical.empty
    assert atypical["distance_percentile"].ge(0.90).all()
    assert typical["distance_percentile"].le(0.10).all()
    assert atypical["is_atypical"].all()
    assert queue["is_borderline"].sum() == int((queue["centroid_ratio"] >= 0.90).sum())


def test_queue_requires_centroid_algorithm():
    meals = _meals()
    features = build_feature_table(meals)
    pipeline, _ = fit_final_pipeline(
        feature_matrix(features),
        features.continuous_columns,
        features.indicator_columns,
        algorithm="gmm",
        k=3,
        random_state=42,
    )
    with pytest.raises(ValueError):
        build_queue(meals, pipeline)


def _product_table(meals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, meal in meals.iterrows():
        rows.append(
            {
                "id": meal["id"],
                "date": meal["date"],
                "meal": meal["meal"],
                "product": "egg",
            }
        )
        rows.append(
            {
                "id": meal["id"],
                "date": meal["date"],
                "meal": meal["meal"],
                "product": "milk",
            }
        )
    return pd.DataFrame(rows)


def test_build_reports_writes_artifacts(tmp_path):
    meals = _meals()
    meals.loc[3, "sugars_g_coverage"] = 0.0
    pipeline = _pipeline(meals)
    meal_path = tmp_path / "meal_table.csv"
    product_path = tmp_path / "product_table.csv"
    model_path = tmp_path / "model.joblib"
    meals.to_csv(meal_path, index=False)
    _product_table(meals).to_csv(product_path, index=False)

    joblib.dump(pipeline, model_path)

    reports_dir = tmp_path / "queue"
    paths = build_reports(
        meal_table_path=meal_path,
        product_table_path=product_path,
        model_path=model_path,
        scope_path=tmp_path / "missing_scope.csv",
        reports_dir=reports_dir,
        random_state=42,
    )
    for path in paths.values():
        assert path.exists()
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert metadata["n_meals"] == len(meals)
    assert sum(metadata["group_counts"].values()) == len(meals)
    assert metadata["model"]["sha256"]

    comparison = pd.read_csv(paths["baseline_comparison"])
    assert len(comparison) == 12
    assert set(comparison["method"]) == {"queue", "rules", "random", "sequential"}
    assert comparison["overlap_with_queue"].le(comparison["k"]).all()

    cards = pd.read_csv(paths["cards"])
    assert "products" in cards.columns
    assert cards["card_group"].isin(GROUP_PRIORITY).all()

    report = paths["report"].read_text(encoding="utf-8")
    assert "# Очередь на экспертный разбор" in report
    assert "Baseline-правила" in report


def test_build_reports_requires_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_reports(
            meal_table_path=tmp_path / "meal_table.csv",
            product_table_path=tmp_path / "product_table.csv",
            model_path=tmp_path / "missing.joblib",
            reports_dir=tmp_path / "queue",
        )
