"""Очередь на экспертный разбор: полнота, нетипичность, пограничность.

Очередь не оценивает вред или пользу приёма: она задаёт порядок экспертного
просмотра. Кластер не получает статуса «опасный» или «здоровый». Расстояние
до центроида — статистическая нетипичность в пространстве признаков модели,
а не медицинский риск. Экспертная разметка не проведена.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import BASE_DIR, MEAL_TABLE_PATH, PRODUCT_TABLE_PATH, REPORTS_DIR
from src.features import build_feature_table, feature_matrix
from src.flags import FLAG_RULES, compute_thresholds, meal_flags
from src.keys import meal_id_series

COMPLETENESS_FIELDS = (
    "fiber_g",
    "sugars_g",
    "saturated_fat_g",
    "sodium_mg",
    "potassium_mg",
    "water_g",
)
ATYPICAL_PERCENTILE = 0.90
TYPICAL_PERCENTILE = 0.10
BORDERLINE_RATIO = 0.90
GROUP_PRIORITY = ("incomplete", "atypical", "borderline", "typical", "other")
GROUP_TITLES = {
    "incomplete": "неполные",
    "atypical": "нетипичные внутри группы",
    "borderline": "пограничные",
    "typical": "типичные представители",
    "other": "прочие",
}
BASELINE_KS = (20, 50, 100)
TOP_CARDS_PER_GROUP = 10
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "clustering_pipeline.joblib"
DEFAULT_SCOPE_PATH = REPORTS_DIR / "interpretation" / "cluster_scope.csv"
DEFAULT_REPORTS_DIR = REPORTS_DIR / "queue"


def _scope_map(path: Path) -> dict[int, dict[str, str]]:
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return {
        int(row["cluster"]): {
            "name": str(row.get("cluster_name", f"cluster {row['cluster']}")),
            "scope": str(row.get("scope", "")),
        }
        for row in table.to_dict(orient="records")
    }


def _products_by_meal(product_table_path: Path) -> pd.DataFrame:
    if not product_table_path.exists():
        return pd.DataFrame(columns=["meal_id", "products"])
    products = pd.read_csv(product_table_path)
    products["meal_id"] = meal_id_series(products)
    grouped = (
        products.groupby("meal_id")["product"]
        .agg(lambda values: ", ".join(sorted({str(value) for value in values})))
        .reset_index()
        .rename(columns={"product": "products"})
    )
    return grouped


def _distances(pipeline, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Кластер, расстояние до своего центроида и отношение d1 / d2.

    Расстояния считаются в масштабированном пространстве признаков модели
    (шаги preprocessing сохранённого Pipeline), а не в сырых нутриентах.
    """
    preprocessing = pipeline.named_steps["preprocessing"]
    model = pipeline.named_steps["clustering"]
    centers = getattr(model, "cluster_centers_", None)
    if centers is None:
        raise ValueError("Очередь строится только для центроидного алгоритма")
    transformed = np.asarray(preprocessing.transform(x), dtype=float)
    distances = np.sqrt(
        ((transformed[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(axis=2)
    )
    if distances.shape[1] < 2:
        raise ValueError("Для пограничного случая нужно не менее двух кластеров")
    labels = distances.argmin(axis=1)
    own = distances[np.arange(len(distances)), labels]
    nearest = np.sort(np.partition(distances, 1, axis=1)[:, :2], axis=1)
    second = nearest[:, 1]
    ratio = np.where(second > 0, nearest[:, 0] / second, 1.0)
    return labels, own, ratio


def _reasons(row: pd.Series) -> str:
    parts: list[str] = []
    if bool(row["is_incomplete"]):
        parts.append("неполные данные")
    if bool(row["is_atypical"]):
        parts.append("нетипично для группы")
    if bool(row["is_borderline"]):
        parts.append("между двумя группами")
    if bool(row["is_typical"]):
        parts.append("типичный представитель")
    return "; ".join(parts) if parts else "нет"


def _rank_by(
    frame: pd.DataFrame, columns: list[str], ascending: list[bool]
) -> np.ndarray:
    order = frame.sort_values(
        by=[*columns, "meal_id"], ascending=[*ascending, True]
    ).index
    ranks = pd.Series(np.arange(1, len(frame) + 1), index=order)
    return ranks.sort_index().to_numpy()


def build_queue(
    meal_table: pd.DataFrame,
    pipeline,
    *,
    thresholds: dict[str, float] | None = None,
    scope: dict[int, dict[str, str]] | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Рассчитать признаки очереди и ранги для приёмов ядра."""
    core = meal_table[meal_table["core_complete"].astype(bool)].reset_index(drop=True)
    features = build_feature_table(core)
    x = feature_matrix(features)
    frame = features.frame.copy()
    frame["meal_id"] = meal_id_series(frame)

    labels, distance, ratio = _distances(pipeline, x)
    queue = frame[["id", "date", "meal", "n_products", "meal_id"]].copy()
    queue["cluster"] = labels
    names = {
        cluster: info.get("name", f"cluster {cluster}")
        for cluster, info in (scope or {}).items()
    }
    queue["cluster_name"] = queue["cluster"].map(
        lambda value: names.get(int(value), f"cluster {int(value)}")
    )
    queue["distance"] = distance
    queue["distance_percentile"] = queue.groupby("cluster")["distance"].rank(pct=True)
    queue["centroid_ratio"] = ratio
    queue["rank_sequential"] = np.arange(1, len(queue) + 1)

    coverage_columns = [f"{field}_coverage" for field in COMPLETENESS_FIELDS]
    extra = core.assign(meal_id=meal_id_series(core))[["meal_id", *coverage_columns]]
    queue = queue.merge(extra, on="meal_id", how="left")
    coverage = queue[coverage_columns].to_numpy(dtype=float)
    queue["min_coverage"] = coverage.min(axis=1)
    queue["n_partial_nutrients"] = (coverage < 1.0).sum(axis=1).astype(int)
    queue["data_completeness"] = coverage.mean(axis=1)

    if thresholds is None:
        thresholds = compute_thresholds(core)
    flag_columns = list(FLAG_RULES)
    flags = meal_flags(core, thresholds)[
        ["meal_id", *flag_columns, "n_flags", "missing_input"]
    ].copy()
    flags["flag_list"] = [
        "; ".join(flag for flag in flag_columns if bool(row[flag]))
        for _, row in flags.iterrows()
    ]
    queue = queue.merge(flags, on="meal_id", how="left")

    queue["is_incomplete"] = queue["n_partial_nutrients"] > 0
    queue["is_atypical"] = queue["distance_percentile"] >= ATYPICAL_PERCENTILE
    queue["is_borderline"] = queue["centroid_ratio"] >= BORDERLINE_RATIO
    queue["is_typical"] = queue["distance_percentile"] <= TYPICAL_PERCENTILE
    queue["queue_group"] = np.select(
        [
            queue["is_incomplete"],
            queue["is_atypical"],
            queue["is_borderline"],
            queue["is_typical"],
        ],
        ["incomplete", "atypical", "borderline", "typical"],
        default="other",
    )
    queue["reasons"] = [_reasons(row) for _, row in queue.iterrows()]
    queue["rank_rules"] = _rank_by(
        queue, ["is_incomplete", "min_coverage", "n_flags"], [False, True, False]
    )
    rng = np.random.default_rng(random_state)
    queue["rank_random"] = rng.permutation(len(queue)) + 1

    group_order = queue["queue_group"].map(
        {group: index for index, group in enumerate(GROUP_PRIORITY)}
    )
    sort_a = np.select(
        [
            queue["is_incomplete"],
            queue["is_borderline"],
            queue["is_typical"],
        ],
        [
            queue["min_coverage"].to_numpy(),
            -queue["centroid_ratio"].to_numpy(),
            queue["distance_percentile"].to_numpy(),
        ],
        default=-queue["distance_percentile"].to_numpy(),
    )
    sort_b = np.where(
        queue["is_incomplete"],
        -queue["n_partial_nutrients"].to_numpy(),
        0.0,
    )
    queue["_group_order"] = group_order.to_numpy()
    queue["_sort_a"] = sort_a
    queue["_sort_b"] = sort_b
    queue = queue.sort_values(
        ["_group_order", "_sort_a", "_sort_b", "meal_id"]
    ).reset_index(drop=True)
    queue["queue_rank"] = np.arange(1, len(queue) + 1)
    queue["group_rank"] = queue.groupby("queue_group", sort=False).cumcount() + 1
    queue = queue.drop(columns=["_group_order", "_sort_a", "_sort_b"])
    columns = [
        "queue_rank",
        "group_rank",
        "queue_group",
        "reasons",
        "meal_id",
        "id",
        "date",
        "meal",
        "n_products",
        "cluster",
        "cluster_name",
        "distance",
        "distance_percentile",
        "centroid_ratio",
        "min_coverage",
        "n_partial_nutrients",
        "data_completeness",
        *flag_columns,
        "n_flags",
        "missing_input",
        "flag_list",
        "is_incomplete",
        "is_atypical",
        "is_borderline",
        "is_typical",
        "rank_rules",
        "rank_sequential",
        "rank_random",
    ]
    return queue[columns]


def group_summary(queue: pd.DataFrame) -> pd.DataFrame:
    total = len(queue)
    clusters = sorted(int(value) for value in queue["cluster"].unique())
    rows: list[dict[str, object]] = []
    for group in GROUP_PRIORITY:
        subset = queue[queue["queue_group"] == group]
        if subset.empty:
            continue
        row: dict[str, object] = {
            "queue_group": group,
            "title": GROUP_TITLES[group],
            "n": int(len(subset)),
            "share": float(len(subset) / total),
        }
        for cluster in clusters:
            row[f"cluster_{cluster}"] = int((subset["cluster"] == cluster).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def baseline_comparison(
    queue: pd.DataFrame, ks: tuple[int, ...] = BASELINE_KS
) -> pd.DataFrame:
    rank_columns = {
        "queue": "queue_rank",
        "rules": "rank_rules",
        "random": "rank_random",
        "sequential": "rank_sequential",
    }
    methods = tuple(rank_columns)
    rows: list[dict[str, object]] = []
    for k in ks:
        tops = {
            method: queue.nsmallest(k, rank_columns[method]).set_index("meal_id")
            for method in methods
        }
        queue_top = set(tops["queue"].index)
        rules_top = set(tops["rules"].index)
        random_top = set(tops["random"].index)
        for method in methods:
            groups = tops[method]["queue_group"].value_counts()
            rows.append(
                {
                    "k": int(k),
                    "method": method,
                    "n_incomplete": int(groups.get("incomplete", 0)),
                    "n_atypical": int(groups.get("atypical", 0)),
                    "n_borderline": int(groups.get("borderline", 0)),
                    "n_typical": int(groups.get("typical", 0)),
                    "n_other": int(groups.get("other", 0)),
                    "overlap_with_queue": int(len(set(tops[method].index) & queue_top)),
                    "overlap_queue_rules": int(len(queue_top & rules_top)),
                    "overlap_queue_random": int(len(queue_top & random_top)),
                }
            )
    return pd.DataFrame(rows)


def queue_cards(
    queue: pd.DataFrame,
    products: pd.DataFrame,
    top_per_group: int = TOP_CARDS_PER_GROUP,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for group in GROUP_PRIORITY:
        subset = queue[queue["queue_group"] == group].nsmallest(
            top_per_group, "group_rank"
        )
        if subset.empty:
            continue
        frames.append(subset.assign(card_group=group))
    if not frames:
        return pd.DataFrame()
    cards = pd.concat(frames, ignore_index=True)
    cards = cards.merge(products, on="meal_id", how="left")
    cards["products"] = cards["products"].fillna("")
    columns = [
        "card_group",
        "group_rank",
        "meal_id",
        "id",
        "date",
        "meal",
        "products",
        "cluster",
        "cluster_name",
        "distance",
        "distance_percentile",
        "centroid_ratio",
        "min_coverage",
        "n_partial_nutrients",
        "n_flags",
        "flag_list",
        "reasons",
    ]
    return cards[columns]


def _md_table(table: pd.DataFrame, float_format: str = ".3f") -> str:
    columns = list(table.columns)
    lines = [
        "| " + " | ".join(str(column) for column in columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for _, row in table.iterrows():
        values: list[str] = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{value:{float_format}}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return path.as_posix()


def build_reports(
    *,
    meal_table_path: Path = MEAL_TABLE_PATH,
    product_table_path: Path = PRODUCT_TABLE_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    scope_path: Path = DEFAULT_SCOPE_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    random_state: int = 42,
) -> dict[str, Path]:
    """Построить очередь, baseline-правила и отчёты в reports/queue."""
    meal_table_path = Path(meal_table_path)
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Сохранённая модель не найдена: {model_path}. "
            "Сначала выполните: uv run python -m src.cluster"
        )
    meal_table = pd.read_csv(meal_table_path)
    core = meal_table[meal_table["core_complete"].astype(bool)].reset_index(drop=True)
    thresholds = compute_thresholds(core)
    pipeline = joblib.load(model_path)
    queue = build_queue(
        meal_table,
        pipeline,
        thresholds=thresholds,
        scope=_scope_map(Path(scope_path)),
        random_state=random_state,
    )
    products = _products_by_meal(Path(product_table_path))
    summary = group_summary(queue)
    comparison = baseline_comparison(queue)
    cards = queue_cards(queue, products)

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    queue_path = reports_dir / "queue_meals.csv.gz"
    summary_path = reports_dir / "queue_summary.csv"
    comparison_path = reports_dir / "baseline_comparison.csv"
    cards_path = reports_dir / "queue_cards.csv"
    metadata_path = reports_dir / "queue_metadata.json"
    report_path = reports_dir / "queue_report.md"

    queue.to_csv(
        queue_path,
        index=False,
        encoding="utf-8",
        float_format="%.4f",
        compression={"method": "gzip", "mtime": 0},
    )
    summary.to_csv(summary_path, index=False, encoding="utf-8", float_format="%.4f")
    comparison.to_csv(
        comparison_path, index=False, encoding="utf-8", float_format="%.4f"
    )
    cards.to_csv(cards_path, index=False, encoding="utf-8", float_format="%.4f")
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_meals": int(len(queue)),
        "n_users": int(queue["id"].nunique()),
        "n_clusters": int(queue["cluster"].nunique()),
        "random_state": random_state,
        "model": {"file": _display_path(model_path), "sha256": _sha256(model_path)},
        "meal_table": {
            "file": _display_path(meal_table_path),
            "sha256": _sha256(meal_table_path),
        },
        "constants": {
            "completeness_fields": list(COMPLETENESS_FIELDS),
            "atypical_percentile": ATYPICAL_PERCENTILE,
            "typical_percentile": TYPICAL_PERCENTILE,
            "borderline_ratio": BORDERLINE_RATIO,
            "group_priority": list(GROUP_PRIORITY),
            "baseline_ks": list(BASELINE_KS),
        },
        "thresholds": thresholds,
        "group_counts": {
            str(row["queue_group"]): int(row["n"]) for row in summary.to_dict("records")
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_lines = _report_lines(
        queue=queue,
        summary=summary,
        comparison=comparison,
        cards=cards,
        metadata=metadata,
    )
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "report": report_path,
        "queue": queue_path,
        "summary": summary_path,
        "baseline_comparison": comparison_path,
        "cards": cards_path,
        "metadata": metadata_path,
    }


def _report_lines(
    *,
    queue: pd.DataFrame,
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    cards: pd.DataFrame,
    metadata: dict[str, object],
) -> list[str]:
    n_meals = len(queue)
    lines = [
        "# Очередь на экспертный разбор",
        "",
        "Слой приоритизации поверх сохранённой модели K-Means. Очередь не является",
        "оценкой вреда или пользы приёма: кластер не получает статуса «опасный» или",
        "«здоровый». Экспертная разметка не проведена.",
        "",
        "## Выборка и модель",
        "",
        f"- приёмов в ядре: {n_meals}",
        f"- пользователей: {metadata['n_users']}",
        f"- кластеров: {metadata['n_clusters']}",
        f"- модель: `{Path(str(metadata['model']['file'])).as_posix()}`",
        "",
        "Расстояние до центроида — евклидово в масштабированном 16-мерном",
        "пространстве Pipeline (медианная импутация, RobustScaler, клип ±5).",
        "Перцентиль расстояния считается внутри своего кластера.",
        "",
        "## Правила отбора",
        "",
        "- неполные: хотя бы один из шести плотностных признаков посчитан не по всем",
        "  продуктам приёма (доля покрытия < 1); сортировка — по минимальному покрытию;",
        f"- нетипичные: перцентиль расстояния до своего центроида ≥ {ATYPICAL_PERCENTILE:.2f};",
        "- пограничные: отношение расстояния до ближайшего центроида к расстоянию до",
        f"  второго ≥ {BORDERLINE_RATIO:.2f};",
        f"- типичные представители: перцентиль расстояния ≤ {TYPICAL_PERCENTILE:.2f}.",
        "",
        "Приоритет групп: неполные → нетипичные → пограничные → типичные → прочие.",
        "",
        "## Состав очереди",
        "",
        _md_table(summary),
        "",
        "## Карточки: первые 10 записей каждой группы (полностью — в `queue_cards.csv`)",
        "",
    ]
    for group in GROUP_PRIORITY:
        subset = cards[cards["card_group"] == group]
        if subset.empty:
            continue
        lines.extend(
            [
                f"### {GROUP_TITLES[group]} ({group})",
                "",
                _md_table(
                    subset[
                        [
                            "group_rank",
                            "date",
                            "meal",
                            "products",
                            "cluster",
                            "distance",
                            "distance_percentile",
                            "centroid_ratio",
                            "min_coverage",
                            "n_flags",
                            "reasons",
                        ]
                    ].head(5)
                ),
                "",
            ]
        )
    lines.extend(
        [
            "## Baseline-правила без кластеризации",
            "",
            "Правила: сортировка по неполноте (приоритет), минимальному покрытию и",
            "числу пороговых индикаторов. Дополнительно — последовательный просмотр",
            f"(порядок таблицы) и случайный порядок (random_state = {metadata['random_state']}).",
            "Без экспертных меток сравнение показывает пересечение и состав top-K, а не",
            "качество отбора.",
            "",
            _md_table(comparison),
            "",
            "## Ограничения",
            "",
            "- Экспертных меток нет: Precision@k, полнота и время разбора не измерены.",
            "- Неполных записей 28,5 % ядра: при строгом приоритете первые 20 мест",
            "  определяются правилом покрытия, а не кластеризацией. Сравнение нужно",
            "  стратифицировать по причине включения (см. разбор письма от 15.12.2026).",
            "- Большое расстояние — статистическая нетипичность в признаках модели, а не",
            "  риск для здоровья.",
            "- Названия групп — рабочие метки до экспертной проверки.",
            "- Пороги (`ATYPICAL_PERCENTILE`, `TYPICAL_PERCENTILE`, `BORDERLINE_RATIO`) —",
            "  проектные константы, не калиброваны на экспертных решениях.",
            "",
            "## Артефакты",
            "",
            "- `queue_meals.csv.gz`, `queue_summary.csv`, `queue_cards.csv`;",
            "- `baseline_comparison.csv`;",
            "- `queue_metadata.json`, `queue_report.md`.",
            "",
        ]
    )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Очередь на экспертный разбор")
    parser.add_argument("--meal-table", type=Path, default=MEAL_TABLE_PATH)
    parser.add_argument("--product-table", type=Path, default=PRODUCT_TABLE_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--scope", type=Path, default=DEFAULT_SCOPE_PATH)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)
    paths = build_reports(
        meal_table_path=args.meal_table,
        product_table_path=args.product_table,
        model_path=args.model,
        scope_path=args.scope,
        reports_dir=args.reports_dir,
        random_state=args.random_state,
    )
    print(
        json.dumps(
            {key: str(value) for key, value in paths.items()},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
