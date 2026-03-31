from pathlib import Path
import pandas as pd

from load_tmc import load_all_tmc_files


BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


RENAME_MAP = {
    "Unnamed: 0": "Склад",
    "Unnamed: 3": "Дата",
    "Unnamed: 4": "Наименование",
    "Unnamed: 8": "Артикул",
    "Количество": "Нач_ост_колво",
    "Оценка": "Нач_ост_оценка",
    "Количество.1": "Приход_колво",
    "Оценка.1": "Приход_оценка",
    "Количество.2": "Списание_колво",
    "Оценка.2": "Списание_оценка",
    "Количество.3": "Кон_ост_колво",
    "Оценка.3": "Кон_ост_оценка",
}

DROP_COLS = [
    "Unnamed: 1",
    "Unnamed: 2",
    "Unnamed: 5",
    "Unnamed: 6",
    "Unnamed: 7",
    "Unnamed: 15",
]


def to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str)
        .str.replace("\xa0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False),
        errors="coerce"
    )


def main():
    print("1. Загружаем все Excel...")
    df = load_all_tmc_files()


    for i, col in enumerate(df.columns, 1):
        print(f"{i:02d}. {col}")

    # Переименовываем колонки по вашей схеме
    df = df.rename(columns=RENAME_MAP)

    # Удаляем лишние колонки
    df = df.drop(columns=DROP_COLS, errors="ignore")

    print("\nКолонки после rename/drop:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i:02d}. {col}")

    required_cols = [
        "Склад",
        "Дата",
        "Наименование",
        "Артикул",
        "Приход_колво",
        "Списание_колво",
        "Кон_ост_колво",
        "Приход_оценка",
        "Списание_оценка",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Не найдены обязательные колонки после rename: {missing}")

    # Оставляем только нужные столбцы
    keep_cols = [
        "Склад",
        "Дата",
        "Наименование",
        "Артикул",
        "Нач_ост_колво",
        "Нач_ост_оценка",
        "Приход_колво",
        "Приход_оценка",
        "Списание_колво",
        "Списание_оценка",
        "Кон_ост_колво",
        "Кон_ост_оценка",
    ]

    # Добавляем служебные колонки, если есть
    for extra_col in ["__source_file__", "__engine__"]:
        if extra_col in df.columns:
            keep_cols.append(extra_col)

    work = df[keep_cols].copy()

    # Приводим названия к ML-формату
    work = work.rename(columns={
        "Склад": "warehouse",
        "Дата": "date",
        "Наименование": "sku",
        "Артикул": "article",
        "Нач_ост_колво": "opening_stock_qty",
        "Нач_ост_оценка": "opening_stock_sum",
        "Приход_колво": "receipt_qty",
        "Приход_оценка": "receipt_sum",
        "Списание_колво": "expense_qty",
        "Списание_оценка": "expense_sum",
        "Кон_ост_колво": "end_stock_qty",
        "Кон_ост_оценка": "end_stock_sum",
    })

    # Типы
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["warehouse"] = work["warehouse"].astype(str).str.strip()
    work["sku"] = work["sku"].astype(str).str.strip()
    work["article"] = work["article"].astype(str).str.strip()

    num_cols = [
        "opening_stock_qty",
        "opening_stock_sum",
        "receipt_qty",
        "receipt_sum",
        "expense_qty",
        "expense_sum",
        "end_stock_qty",
        "end_stock_sum",
    ]

    for col in num_cols:
        work[col] = to_float(work[col]).fillna(0.0)

    # Очистка
    work = work.dropna(subset=["date"])
    work = work[work["warehouse"].notna() & (work["warehouse"] != "")]
    work = work[work["sku"].notna() & (work["sku"] != "")]
    work = work[~work["sku"].str.lower().str.contains("итого|всего", na=False)]

    print("\n2. После очистки:")
    print(work.shape)
    print(work.head())

    print("\n3. Базовая сводка:")
    print("Период:", work["date"].min(), "->", work["date"].max())
    print("Уникальных складов:", work["warehouse"].nunique())
    print("Уникальных SKU:", work["sku"].nunique())
    print("Уникальных артикулов:", work["article"].nunique())
    print("Суммарный приход:", round(work["receipt_qty"].sum(), 2))
    print("Суммарное списание:", round(work["expense_qty"].sum(), 2))

    # Детальная дневная витрина
    daily = (
        work.groupby(["date", "warehouse", "sku", "article"], as_index=False)
        .agg(
            opening_stock_qty=("opening_stock_qty", "last"),
            opening_stock_sum=("opening_stock_sum", "last"),
            receipt_qty=("receipt_qty", "sum"),
            receipt_sum=("receipt_sum", "sum"),
            expense_qty=("expense_qty", "sum"),
            expense_sum=("expense_sum", "sum"),
            end_stock_qty=("end_stock_qty", "last"),
            end_stock_sum=("end_stock_sum", "last"),
        )
        .sort_values(["date", "warehouse", "sku", "article"])
        .reset_index(drop=True)
    )

    print("\n4. Дневная витрина:")
    print(daily.shape)
    print(daily.head())

    # Сохраняем
    out_csv = PROCESSED_DIR / "tmc_daily.csv"
    out_parquet = PROCESSED_DIR / "tmc_daily.parquet"
    daily.to_csv(out_csv, index=False, encoding="utf-8-sig")
    #daily.to_parquet(out_parquet, index=False)

    print(f"\nГотово.")
    print(f"CSV: {out_csv}")
    print(f"Parquet: {out_parquet}")


if __name__ == "__main__":
    main()