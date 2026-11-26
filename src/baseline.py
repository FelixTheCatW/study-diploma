"""Базовый вариант без машинного обучения и устойчивость по пользователям.

Модуль закрывает два требования методической проверки:

1. Сравнение кластеризации с прозрачным пороговым правилом: если группы
   воспроизводятся тремя порогами по энергоплотности и клетчатке, ML не нужен.
2. Устойчивость решения при разделении на уровне пользователя: bootstrap по
   приёмам не ловит зависимость наблюдений внутри одного дневника, поэтому
   модель обучается на части пользователей и проверяется на оставшихся.

Правило базового варианта детерминировано и не подбирается по метрике:

- ``high_energy``: энергоплотность >= 75-го перцентиля reference-выборки;
- ``plant``: плотность клетчатки >= 75-го перцентиля и энергоплотность ниже
  медианы reference-выборки;
- иначе ``mixed``.

Порядок проверки фиксирован: сначала ``high_energy``, затем ``plant``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.pipeline import Pipeline

from src.clustering import make_model
from src.config import MEAL_TABLE_PATH, REPORTS_DIR
from src.features import build_feature_table, feature_matrix
from src.preprocessing import make_preprocessing_pipeline

RULE_LABELS = {0: "high_energy", 1: "mixed", 2: "plant"}
PLANT_CUTOFFS = {
    "energy_density": 0.75,
    "fiber_g_density": 0.75,
    "energy_median": 0.50,
}


def rule_baseline_labels(
    features: pd.DataFrame,
    thresholds: dict[str, float] | None = None,
) -> tuple[pd.Series, dict[str, float]]:
    """Разметить приёмы тремя порогами без обучения.

    ``thresholds`` передаётся, если пороги нужно зафиксировать на другой
    выборке; по умолчанию считаются по переданным признакам.
    """
    energy = pd.to_numeric(features["energy_density"], errors="coerce")
    fiber = pd.to_numeric(features["fiber_g_density"], errors="coerce")
    if thresholds is None:
        thresholds = {
            "energy_high": float(energy.quantile(PLANT_CUTOFFS["energy_density"])),
            "energy_median": float(energy.quantile(PLANT_CUTOFFS["energy_median"])),
            "fiber_high": float(fiber.quantile(PLANT_CUTOFFS["fiber_g_density"])),
        }

    labels = pd.Series(1, index=features.index, dtype=int)
    plant = (fiber >= thresholds["fiber_high"]) & (
        energy < thresholds["energy_median"]
    )
    labels[plant] = 2
    labels[energy >= thresholds["energy_high"]] = 0
    return labels, thresholds


def compare_labels(
    reference: np.ndarray | pd.Series,
    candidate: np.ndarray | pd.Series,
) -> dict[str, object]:
    """Сходство двух разбиений: ARI, NMI и таблица сопряжённости."""
    reference = np.asarray(reference, dtype=int)
    candidate = np.asarray(candidate, dtype=int)
    contingency = pd.crosstab(
        pd.Series(candidate, name="rule"),
        pd.Series(reference, name="cluster"),
    )
    contingency.index = [
        RULE_LABELS.get(int(index), str(index)) for index in contingency.index
    ]
    return {
        "ari": float(adjusted_rand_score(reference, candidate)),
        "nmi": float(normalized_mutual_info_score(reference, candidate)),
        "n": int(len(reference)),
        "contingency": contingency,
    }


def _fit_on_subset(
    x: pd.DataFrame,
    continuous: list[str],
    indicators: list[str],
    *,
    k: int,
    random_state: int,
) -> Pipeline:
    preprocessing = make_preprocessing_pipeline(continuous, indicators)
    model = make_model("kmeans", k, random_state=random_state)
    pipeline = Pipeline(
        steps=[("preprocessing", preprocessing), ("clustering", model)]
    )
    pipeline.fit(x[[*continuous, *indicators]])
    return pipeline


def user_group_stability(
    x: pd.DataFrame,
    users: pd.Series,
    continuous: list[str],
    indicators: list[str],
    *,
    k: int = 3,
    n_bootstrap: int = 30,
    subsample: float = 0.8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Устойчивость при разделении по пользователям.

    Для каждой итерации случайно берётся ``subsample`` доля пользователей.
    Модель обучается только на их приёмах, затем проверяется:

    - ``users_bootstrap`` — ARI со ссылочным решением на всей выборке;
    - ``users_holdout`` — ARI на приёмах исключённых пользователей.
    """
    columns = [*continuous, *indicators]
    users = users.reset_index(drop=True)
    x = x.reset_index(drop=True)[columns].astype(float)

    reference_pipeline = _fit_on_subset(
        x, continuous, indicators, k=k, random_state=random_state
    )
    reference = np.asarray(reference_pipeline.predict(x), dtype=int)

    unique_users = np.array(sorted(users.unique()))
    rng = np.random.default_rng(random_state)
    size = max(2, int(len(unique_users) * subsample))
    rows: list[dict[str, object]] = []
    for iteration in range(n_bootstrap):
        train_users = rng.choice(unique_users, size=size, replace=False)
        train_mask = users.isin(train_users).to_numpy()
        holdout_mask = ~train_mask
        if holdout_mask.sum() == 0 or train_mask.sum() < k:
            continue
        pipeline = _fit_on_subset(
            x[train_mask],
            continuous,
            indicators,
            k=k,
            random_state=random_state + iteration,
        )
        labels_all = np.asarray(pipeline.predict(x), dtype=int)
        labels_holdout = labels_all[holdout_mask]
        rows.append(
            {
                "iteration": iteration,
                "ari_users_bootstrap": float(
                    adjusted_rand_score(reference, labels_all)
                ),
                "ari_users_holdout": float(
                    adjusted_rand_score(reference[holdout_mask], labels_holdout)
                ),
                "n_train_meals": int(train_mask.sum()),
                "n_holdout_meals": int(holdout_mask.sum()),
                "n_holdout_users": int(len(unique_users) - size),
            }
        )
    return pd.DataFrame(rows)


def summarize_users(stability: pd.DataFrame) -> dict[str, float]:
    return {
        "n_iterations": float(len(stability)),
        "median_ari_users_bootstrap": float(
            stability["ari_users_bootstrap"].median()
        ),
        "median_ari_users_holdout": float(stability["ari_users_holdout"].median()),
        "q1_ari_users_holdout": float(
            stability["ari_users_holdout"].quantile(0.25)
        ),
        "min_ari_users_holdout": float(stability["ari_users_holdout"].min()),
    }


def _md_table(table: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(column) for column in table.columns) + " |"
    divider = "| " + " | ".join("---" for _ in table.columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in table.itertuples(index=False)
    ]
    return "\n".join([header, divider, *rows])


def run_baseline(
    meal_table: pd.DataFrame,
    *,
    k: int = 3,
    n_bootstrap: int = 30,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame]:
    """Посчитать базовое правило и устойчивость по пользователям."""
    core = meal_table[meal_table["core_complete"]].reset_index(drop=True)
    features = build_feature_table(core)
    matrix = feature_matrix(features)

    pipeline = _fit_on_subset(
        matrix,
        list(features.continuous_columns),
        list(features.indicator_columns),
        k=k,
        random_state=random_state,
    )
    clusters = np.asarray(pipeline.predict(matrix), dtype=int)

    rule_labels, rule_thresholds = rule_baseline_labels(features.frame)
    comparison = compare_labels(clusters, rule_labels)

    stability = user_group_stability(
        matrix,
        core["id"],
        list(features.continuous_columns),
        list(features.indicator_columns),
        k=k,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    metadata: dict[str, object] = {
        "k": k,
        "n_meals": int(len(core)),
        "n_users": int(core["id"].nunique()),
        "rule_thresholds": {key: float(value) for key, value in rule_thresholds.items()},
        "ari_rule_vs_clusters": comparison["ari"],
        "nmi_rule_vs_clusters": comparison["nmi"],
        **summarize_users(stability),
    }
    return stability, metadata, comparison["contingency"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Базовое правило и устойчивость по пользователям"
    )
    parser.add_argument("--meal-table", type=Path, default=MEAL_TABLE_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR / "baseline")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=30)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)

    meal_table = pd.read_csv(args.meal_table)
    stability, metadata, contingency = run_baseline(
        meal_table,
        k=args.k,
        n_bootstrap=args.bootstrap,
        random_state=args.random_state,
    )
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    stability.to_csv(
        reports_dir / "user_group_stability.csv", index=False, encoding="utf-8"
    )
    contingency.to_csv(reports_dir / "rule_vs_clusters.csv", encoding="utf-8")
    (reports_dir / "baseline_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = [
        "# Базовый вариант без обучения и устойчивость по пользователям",
        "",
        f"Выборка: {metadata['n_meals']} приёмов core_complete, "
        f"{metadata['n_users']} пользователей, K={metadata['k']}.",
        "",
        "## Пороговое правило",
        "",
        "Правило детерминировано: `high_energy` — энергоплотность >= 75-го "
        "перцентиля; `plant` — клетчатка >= 75-го перцентиля и энергоплотность "
        "ниже медианы; иначе `mixed`.",
        "",
        "Пороги: "
        + ", ".join(
            f"{key} = {value:.3f}"
            for key, value in metadata["rule_thresholds"].items()
        ),
        "",
        f"ARI правила и кластеров: {metadata['ari_rule_vs_clusters']:.3f}; "
        f"NMI: {metadata['nmi_rule_vs_clusters']:.3f}.",
        "",
        _md_table(contingency.reset_index()),
        "",
        "## Устойчивость по пользователям",
        "",
        f"Итераций: {int(metadata['n_iterations'])}; доля пользователей "
        "в обучении 80 %.",
        "",
        f"- ARI на всей выборке: медиана "
        f"{metadata['median_ari_users_bootstrap']:.3f};",
        f"- ARI на исключённых пользователях: медиана "
        f"{metadata['median_ari_users_holdout']:.3f}, "
        f"Q1 {metadata['q1_ari_users_holdout']:.3f}, "
        f"минимум {metadata['min_ari_users_holdout']:.3f}.",
        "",
        "## Как читать",
        "",
        "- Низкое ARI с правилом означает, что пороги не воспроизводят "
        "кластеры и структура не сводится к двум-трём признакам.",
        "- Если ARI по пользователям заметно ниже ARI по приёмам, решение "
        "частично опирается на индивидуальные особенности дневников, а не "
        "на состав приёма.",
    
    ]
    (reports_dir / "baseline_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
