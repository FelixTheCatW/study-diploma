"""Пакет экспертной оценки 90 приёмов (пилот от 18.12.2026).

Эксперт получает таблицу из 90 записей без номера кластера, расстояния до
центроида, признаков очереди и страты: он оценивает сами записи, а не
подтверждает разбиение. Ключ соответствия «код → страта, кластер» хранится
отдельным файлом и эксперту не передаётся.

Выборка стратифицирована по причине включения в очередь (по зафиксированному
протоколу): 10 записей с нулевым покрытием нутриентов, 15 частично неполных,
20 нетипичных для своего кластера, 15 пограничных, 20 типичных
представителей и 10 прочих. Внутри страты доли кластеров пропорциональны их
доле в страте (метод наибольших остатков), выбор — случайный с фиксированным
seed. Порядок записей в таблице перемешан, чтобы коды не выдавали страту.

Стратифицированная выборка не даёт оценки распространённости в потоке и
Precision@k: для этого нужна отдельная случайная выборка из потока.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import BASE_DIR, MEAL_TABLE_PATH, PRODUCT_TABLE_PATH, REPORTS_DIR

DEFAULT_QUEUE_PATH = REPORTS_DIR / "queue" / "queue_meals.csv.gz"
DEFAULT_OUTPUT_DIR = REPORTS_DIR / "expert_pack"
PRODUCT_RU_PATH = BASE_DIR / "src" / "resources" / "product_ru.csv"

PILOT_SEED = 42
N_PILOT = 90
PILOT_STRATA: tuple[tuple[str, int], ...] = (
    ("incomplete_zero", 10),
    ("incomplete_partial", 15),
    ("atypical", 20),
    ("borderline", 15),
    ("typical", 20),
    ("other", 10),
)
STRATUM_TITLES = {
    "incomplete_zero": "неполные: значение отсутствует у всех продуктов",
    "incomplete_partial": "неполные: часть показателей не по всем продуктам",
    "atypical": "нетипичные внутри своего кластера",
    "borderline": "пограничные между двумя кластерами",
    "typical": "типичные представители кластера",
    "other": "прочие (полные, без признаков очереди)",
}
MEAL_LABELS = {"breakfast": "завтрак", "lunch": "обед", "supper": "ужин"}

NUTRIENT_SPECS: tuple[tuple[str, str, str, int], ...] = (
    ("energy_kcal", "Энергия", "ккал", 1),
    ("protein_g", "Белки", "г", 2),
    ("fat_g", "Жиры", "г", 2),
    ("carbohydrates_g", "Углеводы", "г", 2),
    ("fiber_g", "Клетчатка", "г", 2),
    ("sugars_g", "Сахара", "г", 2),
    ("saturated_fat_g", "Насыщенные жиры", "г", 2),
    ("cholesterol_mg", "Холестерин", "мг", 1),
    ("sodium_mg", "Натрий", "мг", 1),
    ("potassium_mg", "Калий", "мг", 1),
    ("water_g", "Вода", "г", 1),
)
DENSITY_SPECS = tuple(spec for spec in NUTRIENT_SPECS if spec[0] != "energy_kcal")

ID_COLUMN = "Код"
EXPERT_META_COLUMNS = (ID_COLUMN, "Дата", "Приём", "Продукты", "Число продуктов")
RESPONSE_COLUMNS = (
    "1. Нужны уточнения (да/нет)",
    "2. Интересен случай для разбора (да/нет)",
    "3. Достаточно информации (да/нет/частично)",
    "4. Какие выводы допустимы (одной фразой)",
    "5. Комментарий (необязательно)",
)
KEY_COLUMNS = (
    "case_id",
    "meal_id",
    "stratum",
    "queue_group",
    "cluster",
    "cluster_name",
    "distance",
    "distance_percentile",
    "centroid_ratio",
    "min_coverage",
    "n_partial_nutrients",
    "reasons",
    "queue_rank",
    "group_rank",
)

EXAMPLE_RECORDS: tuple[tuple[str, str], ...] = (
    (
        "01a145f7330442d8d8e2925c83cc846f|2018-07-20|supper",
        "В справочнике USDA у салата айсберг нет клетчатки, сахаров, насыщенных "
        "жиров и холестерина, поэтому четыре показателя остались пустыми, а не "
        "равны нулю. Остальные семь значений есть.",
    ),
    (
        "b9036a2fee95e190aea963363ca5b41b|2018-11-07|lunch",
        "Запись полная: все 11 показателей рассчитаны. Много сахаров (34,35 г "
        "на 100 г) при малом белке (1,32 г на 100 г) и почти без жиров "
        "(0,13 г на 100 г).",
    ),
    (
        "daf7137a4227453fa9029976efd8f5e5|2018-10-19|lunch",
        "Запись полная. Белка 8,5 г на 100 г, жиров 1,21 г, углеводов 8,17 г, "
        "энергетическая ценность 73,3 ккал на 100 г.",
    ),
    (
        "1152f0a3aaf26983fe281e6f65a3075f|2018-08-14|breakfast",
        "Запись полная. Энергетическая ценность 100 ккал на 100 г, поэтому "
        "показатели на 100 г и на 100 ккал совпадают.",
    ),
)


def _meal_id(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["id"].astype(str)
        + "|"
        + frame["date"].astype(str)
        + "|"
        + frame["meal"].astype(str)
    )


def assign_stratum(queue: pd.DataFrame) -> pd.DataFrame:
    """Добавить колонку ``stratum``: причина включения в очередь."""
    frame = queue.copy()
    incomplete = frame["queue_group"] == "incomplete"
    frame["stratum"] = np.where(
        incomplete,
        np.where(frame["min_coverage"] <= 0, "incomplete_zero", "incomplete_partial"),
        frame["queue_group"],
    )
    return frame


def allocate_clusters(counts: dict[int, int], total: int) -> dict[int, int]:
    """Разложить ``total`` по кластерам пропорционально пулу (наиб. остатки)."""
    pool = {int(k): int(v) for k, v in counts.items() if int(v) > 0}
    total = min(int(total), sum(pool.values()))
    if total <= 0 or not pool:
        return {}
    size = sum(pool.values())
    exact = {key: value * total / size for key, value in pool.items()}
    alloc = {key: int(np.floor(value)) for key, value in exact.items()}
    left = total - sum(alloc.values())
    order = sorted(pool, key=lambda key: (-(exact[key] - alloc[key]), key))
    index = 0
    while left > 0:
        key = order[index % len(order)]
        if alloc[key] < pool[key]:
            alloc[key] += 1
            left -= 1
        index += 1
    return {key: value for key, value in alloc.items() if value > 0}


def select_pilot(
    queue: pd.DataFrame,
    *,
    seed: int = PILOT_SEED,
    strata: tuple[tuple[str, int], ...] = PILOT_STRATA,
) -> pd.DataFrame:
    """Собрать стратифицированную выборку, перемешать и присвоить коды."""
    frame = assign_stratum(queue)
    rng = np.random.default_rng(seed)
    parts: list[pd.DataFrame] = []
    for stratum, need in strata:
        pool = frame[frame["stratum"] == stratum]
        if pool.empty:
            continue
        counts = pool["cluster"].value_counts().to_dict()
        allocations = allocate_clusters(counts, min(need, len(pool)))
        for cluster, take in sorted(allocations.items()):
            cell = pool[pool["cluster"] == cluster].sort_values("meal_id")
            picked = rng.choice(len(cell), size=take, replace=False)
            parts.append(cell.iloc[np.sort(picked)])
    if not parts:
        raise ValueError("Нет записей для выборки: проверьте колонки очереди")
    sample = pd.concat(parts, ignore_index=True)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample["case_id"] = [f"M-{index:03d}" for index in range(1, len(sample) + 1)]
    return sample


def load_translations(path: Path = PRODUCT_RU_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    table = pd.read_csv(path, keep_default_na=False)
    return {
        str(row["product"]): str(row["product_ru"])
        for row in table.to_dict(orient="records")
    }


def products_by_meal(product_table: pd.DataFrame) -> dict[str, list[str]]:
    table = product_table.copy()
    table["meal_id"] = _meal_id(table)
    grouped = table.groupby("meal_id")["product"]
    return {
        str(meal_id): sorted({str(value) for value in values})
        for meal_id, values in grouped
    }


def _format_number(value: object, decimals: int) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{float(value):.{decimals}f}".replace(".", ",")


def _products_text(items: list[str], translations: dict[str, str]) -> str:
    """Русские названия продуктов; для непереведённых — исходное название."""
    return ", ".join(translations.get(product) or product for product in items)


def _nutrient_columns() -> list[str]:
    per_100g = [f"{label}, {unit} на 100 г" for _, label, unit, _ in NUTRIENT_SPECS]
    per_100kcal = [
        f"{label}, {unit} на 100 ккал" for _, label, unit, _ in DENSITY_SPECS
    ]
    return [*per_100g, *per_100kcal]


def _record_values(meal_row: pd.Series) -> tuple[list[str], list[str]]:
    per_100g = [
        _format_number(meal_row.get(f"{field}_mean_per_100g"), decimals)
        for field, _, _, decimals in NUTRIENT_SPECS
    ]
    per_100kcal = [
        _format_number(meal_row.get(f"{field}_mean_per_100kcal"), decimals)
        for field, _, _, decimals in DENSITY_SPECS
    ]
    return per_100g, per_100kcal


def _nutrient_line(
    specs: tuple[tuple[str, str, str, int], ...], values: list[str]
) -> str:
    parts: list[str] = []
    for (_, label, unit, _), value in zip(specs, values, strict=True):
        parts.append(f"{label} {value} {unit}" if value else f"{label} —")
    return "; ".join(parts)


def expert_table(
    sample: pd.DataFrame,
    meal_table: pd.DataFrame,
    products: dict[str, list[str]],
    translations: dict[str, str],
) -> pd.DataFrame:
    """Таблица для эксперта: только состав, показатели и поля для ответов."""
    meals = meal_table.copy()
    meals["meal_id"] = _meal_id(meals)
    meals = meals.set_index("meal_id")
    rows: list[dict[str, str]] = []
    for _, row in sample.iterrows():
        meal_id = str(row["meal_id"])
        meal_row = meals.loc[meal_id]
        per_100g, per_100kcal = _record_values(meal_row)
        items = products.get(meal_id, [])
        date = pd.to_datetime(meal_row["date"]).strftime("%d.%m.%Y")
        record: dict[str, str] = {
            ID_COLUMN: str(row["case_id"]),
            "Дата": date,
            "Приём": MEAL_LABELS.get(str(meal_row["meal"]), str(meal_row["meal"])),
            "Продукты": _products_text(items, translations),
            "Число продуктов": str(int(meal_row["n_products"])),
        }
        columns = _nutrient_columns()
        values = [*per_100g, *per_100kcal]
        for column, value in zip(columns, values, strict=True):
            record[column] = value
        for column in RESPONSE_COLUMNS:
            record[column] = ""
        rows.append(record)
    return pd.DataFrame(rows)


def key_table(sample: pd.DataFrame) -> pd.DataFrame:
    columns = [column for column in KEY_COLUMNS if column in sample.columns]
    return sample[columns].copy()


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


def _write_expert_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, sep=";", encoding="utf-8-sig")


def _examples_markdown(
    meal_table: pd.DataFrame,
    products: dict[str, list[str]],
    translations: dict[str, str],
) -> str:
    meals = meal_table.copy()
    meals["meal_id"] = _meal_id(meals)
    meals = meals.set_index("meal_id")
    lines = [
        "# Четыре примера записей",
        "",
        "Так выглядят записи в таблице. Здесь приведены только состав и "
        "показатели — без номера группы, расстояния и признаков очереди: "
        "в рабочей таблице их тоже нет. Строки перемешаны, коды к виду записи "
        "не привязаны.",
        "",
        "Числа — на 100 г продукта (средневзвешенное по продуктам приёма, "
        "без учёта массы порции; массы в дневнике нет) и на 100 ккал "
        "(плотность нутриентов). «—» значит, что в справочнике USDA значения "
        "нет ни у одного продукта приёма.",
        "",
    ]
    for index, (meal_id, note) in enumerate(EXAMPLE_RECORDS, start=1):
        if meal_id not in meals.index:
            continue
        meal_row = meals.loc[meal_id]
        per_100g, per_100kcal = _record_values(meal_row)
        items = products.get(meal_id, [])
        date = pd.to_datetime(meal_row["date"]).strftime("%d.%m.%Y")
        label = MEAL_LABELS.get(str(meal_row["meal"]), str(meal_row["meal"]))
        grams_line = _nutrient_line(NUTRIENT_SPECS, per_100g)
        kcal_line = _nutrient_line(DENSITY_SPECS, per_100kcal)
        lines.extend(
            [
                f"## Пример {index}",
                "",
                f"- Дата: {date}, {label}",
                f"- Продукты ({len(items)}): {_products_text(items, translations)}",
                f"- На 100 г: {grams_line}.",
                f"- На 100 ккал: {kcal_line}.",
                "",
                note,
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _report_lines(
    *,
    sample: pd.DataFrame,
    metadata: dict[str, object],
    missing_translations: list[str],
    files: dict[str, Path],
) -> list[str]:
    n_total = len(sample)
    lines = [
        "# Пакет экспертной оценки: 90 записей (пилот)",
        "",
        "Материалы для внешней оценки записей специалистом-нутрициологом. "
        "Эксперт отвечает на четыре вопроса по каждой записи; номер кластера, "
        "расстояние до центроидов, страта и признаки очереди ему не "
        "показываются.",
        "",
        "## Выборка",
        "",
        f"- записей: {n_total} (план — {N_PILOT});",
        f"- seed: {metadata['seed']};",
        "- источник: `reports/queue/queue_meals.csv.gz` (10 817 приёмов ядра);",
        "- стратификация по причине включения в очередь; внутри страты доли "
        "кластеров пропорциональны их доле в страте (метод наибольших "
        "остатков), выбор случайный;",
        "- порядок записей в таблице перемешан, коды `M-001`…`M-090` "
        "присвоены после перемешивания.",
        "",
        "| Страта | Что означает | В плане | В выборке | Кластер 0 | Кластер 1 | "
        "Кластер 2 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    counts = sample["stratum"].value_counts().to_dict()
    cross = pd.crosstab(sample["stratum"], sample["cluster"])
    for stratum, need in PILOT_STRATA:
        row = cross.loc[stratum] if stratum in cross.index else {}
        lines.append(
            "| `{}` | {} | {} | {} | {} | {} | {} |".format(
                stratum,
                STRATUM_TITLES[stratum],
                need,
                int(counts.get(stratum, 0)),
                int(row.get(0, 0)) if hasattr(row, "get") else 0,
                int(row.get(1, 0)) if hasattr(row, "get") else 0,
                int(row.get(2, 0)) if hasattr(row, "get") else 0,
            )
        )
    lines.extend(
        [
            "",
            "Итого по кластерам: "
            + ", ".join(
                f"{int(key)} — {int(value)}"
                for key, value in sorted(sample["cluster"].value_counts().items())
            )
            + ".",
            "",
            "## Что получает эксперт",
            "",
            "Папка `reports/expert_pack/for_expert/` — всё, что уходит "
            "эксперту; `expert_90_key.csv` в неё не входит.",
            "",
            "- `expert_90.csv` — таблица: код, дата, приём, продукты, число "
            "продуктов, 11 показателей на 100 г, 10 показателей на 100 ккал, "
            "пять пустых колонок для ответов;",
            "- `description.md` — описание проекта на одну страницу;",
            "- `instruction.md` — инструкция по заполнению;",
            "- `examples.md` — четыре примера записей в том же виде.",
            "",
            "В таблице нет: номера кластера и его названия, расстояния до "
            "центроида, перцентиля и отношения расстояний, страты, признаков "
            "очереди и её рангов, покрытия нутриентов. Пустая ячейка означает, "
            "что значения нет в справочнике USDA ни у одного продукта приёма; "
            "ноль не подставляется.",
            "",
            "## Ключ (эксперту не передаётся)",
            "",
            "`expert_90_key.csv` — соответствие `case_id → meal_id`, страта, "
            "кластер, расстояние, перцентиль, отношение расстояний, покрытие, "
            "причины включения, ранги очереди.",
            "",
            "## Что ответит эксперт",
            "",
            "По каждой записи:",
            "",
            "1. нужны ли уточнения (да/нет);",
            "2. интересен ли случай для разбора (да/нет);",
            "3. достаточно ли информации (да/нет/частично);",
            "4. какие выводы допустимы (одной фразой);",
            "5. комментарий (необязательно).",
            "",
            "## Как будут разбираться ответы",
            "",
            "- доли ответов «да» по вопросам 1–3 в каждой страте и по "
            "кластерам — согласуется ли причина включения в очередь с "
            "суждением специалиста (например, чаще ли «нужны уточнения» в "
            "неполных записях);",
            "- сопоставление ранга очереди с экспертными оценками внутри "
            "страт, а не по всей выборке;",
            "- формулировки вопроса 4 — ограничения допустимых утверждений по "
            "записи для текста диплома и продукта.",
            "",
            "Ограничение: выборка стратифицирована по дизайну, поэтому доля "
            "«нужных» записей в ней не равна их доле в потоке. Precision@k и "
            "распространённость по такой выборке не оцениваются — для этого "
            "нужна отдельная случайная выборка из потока (см. разбор письма "
            "от 15.12.2026, п. 4.2.1).",
            "",
            "## Артефакты и контрольные суммы",
            "",
        ]
    )
    for name, path in files.items():
        lines.append(f"- `{name}`: {_display_path(path)}")
    lines.append("")
    sources = metadata.get("sources", {})
    for name, info in sources.items():
        lines.append(f"- `{name}` sha256: `{info['sha256']}`")
    lines.append("")
    if missing_translations:
        lines.extend(
            [
                "Без перевода в `src/resources/product_ru.csv` (показаны "
                "исходные названия): " + ", ".join(missing_translations) + ".",
                "",
            ]
        )
    lines.extend(
        [
            "## Ограничения",
            "",
            "- экспертная оценка не проведена: таблица подготовлена к отправке;",
            "- ответы одного эксперта — внешнее суждение, а не второй "
            "независимый источник и не медицинская валидация;",
            "- переводы названий продуктов на русский — редакторское "
            "решение (`src/resources/product_ru.csv`), английские названия в "
            "таблицу не выводятся; исходные названия остаются в "
            "`expert_90_key.csv` через `meal_id` и `product_table`;",
            "- показатели на 100 г и на 100 ккал — состав зарегистрированного "
            "набора продуктов, а не съеденное количество: массы порций в "
            "дневнике нет;",
            "- часть значений получена по прокси-сопоставлению USDA "
            "(`product_fdc_map.csv`): например, `fish` — смесь белой рыбы, "
            "`beef` — фарш 80/20.",
            "",
        ]
    )
    return lines


def build_pilot_pack(
    *,
    meal_table_path: Path = MEAL_TABLE_PATH,
    product_table_path: Path = PRODUCT_TABLE_PATH,
    queue_path: Path = DEFAULT_QUEUE_PATH,
    translations_path: Path = PRODUCT_RU_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    seed: int = PILOT_SEED,
    strata: tuple[tuple[str, int], ...] = PILOT_STRATA,
    write_docs: bool = True,
) -> dict[str, Path]:
    """Построить таблицу 90 записей, ключ, метаданные, отчёт и примеры."""
    meal_table = pd.read_csv(meal_table_path)
    product_table = pd.read_csv(product_table_path)
    queue = pd.read_csv(queue_path)
    translations = load_translations(Path(translations_path))
    products = products_by_meal(product_table)

    sample = select_pilot(queue, seed=seed, strata=strata)

    unknown = sorted(
        {
            product
            for meal_id in sample["meal_id"].astype(str)
            for product in products.get(meal_id, [])
            if product not in translations
        }
    )

    output = Path(output_dir)
    expert_dir = output / "for_expert"
    expert_dir.mkdir(parents=True, exist_ok=True)

    expert = expert_table(sample, meal_table, products, translations)
    key = key_table(sample)

    expert_path = expert_dir / "expert_90.csv"
    key_path = output / "expert_90_key.csv"
    metadata_path = output / "pilot_metadata.json"
    report_path = output / "pilot_report.md"
    examples_path = expert_dir / "examples.md"

    _write_expert_csv(expert, expert_path)
    key.to_csv(key_path, index=False, encoding="utf-8", float_format="%.6f")

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "экспертная оценка 90 записей пилота (протокол 15.12.2026)",
        "seed": seed,
        "n_pilot": int(len(expert)),
        "strata": [{"stratum": name, "planned": int(need)} for name, need in strata],
        "stratum_counts": {
            key_: int(value) for key_, value in sample["stratum"].value_counts().items()
        },
        "cluster_counts": {
            str(key_): int(value)
            for key_, value in sample["cluster"].value_counts().items()
        },
        "example_meal_ids": [meal_id for meal_id, _ in EXAMPLE_RECORDS],
        "expert_columns": list(expert.columns),
        "response_columns": list(RESPONSE_COLUMNS),
        "hidden_from_expert": [
            "cluster",
            "cluster_name",
            "distance",
            "distance_percentile",
            "centroid_ratio",
            "stratum",
            "queue_group",
            "reasons",
            "min_coverage",
            "n_partial_nutrients",
            "queue_rank",
            "group_rank",
        ],
        "files_for_expert": [
            "for_expert/expert_90.csv",
            "for_expert/description.md",
            "for_expert/instruction.md",
            "for_expert/examples.md",
        ],
        "missing_translations": unknown,
        "sources": {
            "queue": {
                "file": _display_path(Path(queue_path)),
                "sha256": _sha256(Path(queue_path)),
            },
            "meal_table": {
                "file": _display_path(Path(meal_table_path)),
                "sha256": _sha256(Path(meal_table_path)),
            },
            "product_table": {
                "file": _display_path(Path(product_table_path)),
                "sha256": _sha256(Path(product_table_path)),
            },
            "translations": {
                "file": _display_path(Path(translations_path)),
                "sha256": _sha256(Path(translations_path))
                if Path(translations_path).exists()
                else None,
            },
        },
        "expert_table": {
            "file": _display_path(expert_path),
            "sha256": _sha256(expert_path),
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    files = {
        "for_expert/expert_90.csv": expert_path,
        "expert_90_key.csv": key_path,
        "pilot_metadata.json": metadata_path,
        "pilot_report.md": report_path,
    }
    if write_docs:
        examples_path.write_text(
            _examples_markdown(meal_table, products, translations),
            encoding="utf-8",
        )
    report_path.write_text(
        "\n".join(
            _report_lines(
                sample=sample,
                metadata=metadata,
                missing_translations=unknown,
                files=files,
            )
        ),
        encoding="utf-8",
    )
    return {**files, "for_expert/examples.md": examples_path}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Пакет экспертной оценки: 90 записей пилота"
    )
    parser.add_argument("--meal-table", type=Path, default=MEAL_TABLE_PATH)
    parser.add_argument("--product-table", type=Path, default=PRODUCT_TABLE_PATH)
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE_PATH)
    parser.add_argument("--translations", type=Path, default=PRODUCT_RU_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=PILOT_SEED)
    args = parser.parse_args(argv)
    paths = build_pilot_pack(
        meal_table_path=args.meal_table,
        product_table_path=args.product_table,
        queue_path=args.queue,
        translations_path=args.translations,
        output_dir=args.output_dir,
        seed=args.seed,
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
