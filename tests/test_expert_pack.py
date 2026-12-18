from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.expert_pack import (
    N_PILOT,
    PILOT_STRATA,
    RESPONSE_COLUMNS,
    STRATUM_TITLES,
    allocate_clusters,
    assign_stratum,
    build_pilot_pack,
    expert_table,
    load_translations,
    products_by_meal,
    select_pilot,
)

NUTRIENTS = (
    "energy_kcal",
    "protein_g",
    "fat_g",
    "carbohydrates_g",
    "fiber_g",
    "sugars_g",
    "saturated_fat_g",
    "cholesterol_mg",
    "sodium_mg",
    "potassium_mg",
    "water_g",
)
DENSITY_NUTRIENTS = (
    "protein_g",
    "fat_g",
    "carbohydrates_g",
    "fiber_g",
    "sugars_g",
    "saturated_fat_g",
    "cholesterol_mg",
    "sodium_mg",
    "potassium_mg",
    "water_g",
)
FORBIDDEN_COLUMN_FRAGMENTS = (
    "cluster",
    "кластер",
    "distance",
    "расстояни",
    "queue",
    "очеред",
    "stratum",
    "страт",
    "reason",
    "flag",
    "coverage",
)


def _group_for(stratum: str) -> str:
    return "incomplete" if stratum.startswith("incomplete") else stratum


def _synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    queue_rows: list[dict[str, object]] = []
    meal_rows: list[dict[str, object]] = []
    product_rows: list[dict[str, object]] = []
    for stratum, need in PILOT_STRATA:
        for index in range(need + 6):
            cluster = index % 3
            day = index % 28 + 1
            date = f"2024-01-{day:02d}"
            meal = ("breakfast", "lunch", "supper")[index % 3]
            user = f"{stratum}{index}"
            meal_id = f"{user}|{date}|{meal}"
            coverage = (
                0.0
                if stratum == "incomplete_zero"
                else (0.5 if stratum == "incomplete_partial" else 1.0)
            )
            queue_rows.append(
                {
                    "meal_id": meal_id,
                    "id": user,
                    "date": date,
                    "meal": meal,
                    "n_products": 2,
                    "cluster": cluster,
                    "cluster_name": "высокоэнергетический белково-жировой",
                    "distance": 1.0 + 0.1 * index,
                    "distance_percentile": 0.5,
                    "centroid_ratio": 0.5,
                    "min_coverage": coverage,
                    "n_partial_nutrients": 0,
                    "queue_group": _group_for(stratum),
                    "reasons": "типичный представитель",
                    "queue_rank": index + 1,
                    "group_rank": index + 1,
                }
            )
            meal_row: dict[str, object] = {
                "id": user,
                "date": date,
                "meal": meal,
                "n_products": 2,
                "core_complete": True,
            }
            for offset, field in enumerate(NUTRIENTS, start=1):
                meal_row[f"{field}_mean_per_100g"] = 10.0 * offset + 0.123
            for offset, field in enumerate(DENSITY_NUTRIENTS, start=1):
                meal_row[f"{field}_mean_per_100kcal"] = 1.0 * offset
            meal_row["energy_kcal_mean_per_100g"] = 100.0
            meal_row["sugars_g_mean_per_100g"] = np.nan if coverage == 0.0 else 5.0
            meal_row["sugars_g_mean_per_100kcal"] = np.nan if coverage == 0.0 else 5.0
            meal_rows.append(meal_row)
            product_rows.append(
                {"id": user, "date": date, "meal": meal, "product": "egg"}
            )
            product_rows.append(
                {"id": user, "date": date, "meal": meal, "product": "unknown_food"}
            )
    return (
        pd.DataFrame(queue_rows),
        pd.DataFrame(meal_rows),
        pd.DataFrame(product_rows),
    )


def _write_translations(path) -> None:
    path.write_text(
        "product,product_ru\negg,яйцо\nlettuce,салат айсберг\n",
        encoding="utf-8",
    )


def test_default_design_is_90_records() -> None:
    assert sum(need for _, need in PILOT_STRATA) == N_PILOT == 90
    assert set(STRATUM_TITLES) == {name for name, _ in PILOT_STRATA}


def test_allocate_clusters_matches_total_and_pool() -> None:
    allocation = allocate_clusters({0: 10, 1: 20, 2: 30}, 12)
    assert sum(allocation.values()) == 12
    assert set(allocation) <= {0, 1, 2}
    assert allocate_clusters({0: 2, 1: 0}, 5) == {0: 2}
    assert allocate_clusters({}, 5) == {}


def test_assign_stratum_splits_incomplete_by_coverage() -> None:
    queue, _, _ = _synthetic_frames()
    frame = assign_stratum(queue)
    zero = frame[frame["stratum"] == "incomplete_zero"]
    partial = frame[frame["stratum"] == "incomplete_partial"]
    assert zero["queue_group"].eq("incomplete").all()
    assert zero["min_coverage"].eq(0.0).all()
    assert partial["queue_group"].eq("incomplete").all()
    assert partial["min_coverage"].gt(0.0).all()
    assert set(zero["stratum"]) == {"incomplete_zero"}
    others = frame[frame["queue_group"] != "incomplete"]
    assert set(others["stratum"]) == {"atypical", "borderline", "typical", "other"}


def test_select_pilot_is_stratified_and_deterministic() -> None:
    queue, _, _ = _synthetic_frames()
    sample = select_pilot(queue, seed=42)
    again = select_pilot(queue, seed=42)
    other = select_pilot(queue, seed=7)

    assert len(sample) == N_PILOT
    assert sample["case_id"].tolist() == [f"M-{i:03d}" for i in range(1, 91)]
    assert sample["meal_id"].is_unique
    assert sample["stratum"].value_counts().to_dict() == dict(PILOT_STRATA)
    assert sample["meal_id"].equals(again["meal_id"])
    assert sample["stratum"].equals(again["stratum"])
    # коды не идут блоками по стратам: порядок перемешан
    assert sample["stratum"].head(10).nunique() > 1
    assert sample["case_id"].equals(other["case_id"])
    assert not sample["meal_id"].equals(other["meal_id"])


def test_expert_table_hides_queue_fields_and_formats_values() -> None:
    queue, meal_table, product_table = _synthetic_frames()
    sample = select_pilot(queue, seed=42)
    translations = {"egg": "яйцо", "lettuce": "салат айсберг"}
    table = expert_table(
        sample, meal_table, products_by_meal(product_table), translations
    )

    assert len(table) == N_PILOT
    header = " ".join(table.columns).lower()
    for fragment in FORBIDDEN_COLUMN_FRAGMENTS:
        assert fragment not in header
    assert list(table.columns[-5:]) == list(RESPONSE_COLUMNS)
    assert (table[list(RESPONSE_COLUMNS)] == "").all().all()
    values = " ".join(table.astype(str).to_numpy().ravel())
    assert "высокоэнергетический" not in values
    assert "unknown_food" in values

    row = table.iloc[0]
    assert row["Дата"].count(".") == 2
    assert row["Приём"] in {"завтрак", "обед", "ужин"}
    assert "яйцо" in row["Продукты"]
    assert "(egg)" not in row["Продукты"]
    assert row["Продукты"] == "яйцо, unknown_food"
    assert "," in row["Энергия, ккал на 100 г"]
    assert row["Энергия, ккал на 100 г"] == "100,0"
    assert row["Белки, г на 100 г"] == "20,12"
    assert bool(table["Сахара, г на 100 г"].eq("").any())
    assert not bool(table["Сахара, г на 100 г"].eq("").all())
    assert not bool(table.isin(["nan", "NaN"]).any().any())


def test_build_pilot_pack_writes_separate_expert_and_key_files(tmp_path) -> None:
    queue, meal_table, product_table = _synthetic_frames()
    translations = tmp_path / "product_ru.csv"
    _write_translations(translations)
    queue_path = tmp_path / "queue.csv.gz"
    meal_path = tmp_path / "meal_table.csv"
    product_path = tmp_path / "product_table.csv"
    queue.to_csv(queue_path, index=False)
    meal_table.to_csv(meal_path, index=False)
    product_table.to_csv(product_path, index=False)
    output = tmp_path / "pack"

    paths = build_pilot_pack(
        meal_table_path=meal_path,
        product_table_path=product_path,
        queue_path=queue_path,
        translations_path=translations,
        output_dir=output,
    )

    expert_path = output / "for_expert" / "expert_90.csv"
    key_path = output / "expert_90_key.csv"
    metadata_path = output / "pilot_metadata.json"
    report_path = output / "pilot_report.md"
    assert paths["for_expert/expert_90.csv"] == expert_path
    assert expert_path.exists()
    assert key_path.exists()
    assert metadata_path.exists()
    assert report_path.exists()

    expert = pd.read_csv(expert_path, sep=";", encoding="utf-8-sig", dtype=str)
    assert len(expert) == 90
    assert list(expert.columns[-5:]) == list(RESPONSE_COLUMNS)
    assert expert[list(RESPONSE_COLUMNS)].isna().all().all()
    expert_header = " ".join(expert.columns).lower()
    for fragment in FORBIDDEN_COLUMN_FRAGMENTS:
        assert fragment not in expert_header

    key = pd.read_csv(key_path)
    assert len(key) == 90
    assert key["case_id"].is_unique
    assert {"case_id", "meal_id", "stratum", "cluster", "reasons"} <= set(key.columns)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["n_pilot"] == 90
    assert metadata["seed"] == 42
    assert metadata["stratum_counts"] == dict(PILOT_STRATA)
    assert metadata["missing_translations"] == ["unknown_food"]
    assert len(metadata["expert_table"]["sha256"]) == 64
    report = report_path.read_text(encoding="utf-8")
    assert "expert_90_key.csv" in report
    assert "Precision@k" in report


def test_load_translations_returns_empty_for_missing_file(tmp_path) -> None:
    assert load_translations(tmp_path / "absent.csv") == {}


@pytest.mark.parametrize("seed", [0, 42])
def test_unknown_translation_falls_back_to_source_name(seed: int) -> None:
    queue, meal_table, product_table = _synthetic_frames()
    sample = select_pilot(queue, seed=seed)
    table = expert_table(sample, meal_table, products_by_meal(product_table), {})
    assert table["Продукты"].str.contains("egg").any()
    assert table["Продукты"].str.contains("(", regex=False).sum() == 0
