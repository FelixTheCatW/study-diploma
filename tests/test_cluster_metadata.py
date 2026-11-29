"""Фиксация версий справочника и таблицы сопоставления в метаданных."""

from __future__ import annotations

import hashlib

from src.cluster import data_sources
from src.config import USDA_DIR_NAME


def test_data_sources_records_release_rows_and_hash(tmp_path):
    meal_table = tmp_path / "meal_table.csv"
    meal_table.write_text("meal_id,energy_kcal\nm1,100\n", encoding="utf-8")
    product_map = tmp_path / "product_fdc_map.csv"
    product_map.write_text("product,fdc_id\nbun,1\negg,2\n", encoding="utf-8")

    result = data_sources(meal_table, product_map)

    assert result["usda_release"] == USDA_DIR_NAME
    assert result["usda_release"].startswith("FoodData_Central_csv_")
    assert result["product_map"]["rows"] == 2
    assert (
        result["product_map"]["sha256"]
        == hashlib.sha256(product_map.read_bytes()).hexdigest()
    )
    assert (
        result["meal_table"]["sha256"]
        == hashlib.sha256(meal_table.read_bytes()).hexdigest()
    )


def test_data_sources_marks_missing_map(tmp_path):
    meal_table = tmp_path / "meal_table.csv"
    meal_table.write_text("meal_id\nm1\n", encoding="utf-8")

    result = data_sources(meal_table, tmp_path / "absent.csv")

    assert result["product_map"]["rows"] == "missing"
    assert result["product_map"]["sha256"] == "missing"
