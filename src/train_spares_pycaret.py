from pathlib import Path
import numpy as np
import pandas as pd

from pycaret.regression import (
    setup,
    compare_models,
    finalize_model,
    predict_model,
    save_model,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "tmc_daily.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_monthly_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].values.astype("datetime64[M]")

    monthly = (
        df.groupby(["month", "warehouse", "article", "sku"], as_index=False)
        .agg(
            expense_qty=("expense_qty", "sum"),
            receipt_qty=("receipt_qty", "sum"),
            end_stock_qty=("end_stock_qty", "last"),
        )
    )

    # Полный календарь по каждому артикулу и складу
    keys = monthly[["warehouse", "article", "sku"]].drop_duplicates()
    all_months = pd.date_range(
        monthly["month"].min(),
        monthly["month"].max(),
        freq="MS"
    )

    full_index = (
        keys.assign(tmp=1)
        .merge(pd.DataFrame({"month": all_months, "tmp": 1}), on="tmp")
        .drop(columns="tmp")
    )

    monthly = full_index.merge(
        monthly,
        on=["month", "warehouse", "article", "sku"],
        how="left"
    )

    monthly["expense_qty"] = monthly["expense_qty"].fillna(0.0)
    monthly["receipt_qty"] = monthly["receipt_qty"].fillna(0.0)
    monthly["end_stock_qty"] = monthly["end_stock_qty"].fillna(0.0)

    monthly = monthly.sort_values(["warehouse", "article", "month"]).reset_index(drop=True)

    grp = monthly.groupby(["warehouse", "article"], group_keys=False)

    # Лаги спроса
    for lag in [1, 2, 3, 6]:
        monthly[f"lag_{lag}"] = grp["expense_qty"].shift(lag)

    # Скользящие признаки
    monthly["roll_mean_3"] = grp["expense_qty"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    monthly["roll_mean_6"] = grp["expense_qty"].transform(
        lambda s: s.shift(1).rolling(6, min_periods=1).mean()
    )
    monthly["roll_std_3"] = grp["expense_qty"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).std()
    ).fillna(0.0)

    # Частота ненулевого спроса
    monthly["non_zero_rate_6"] = grp["expense_qty"].transform(
        lambda s: s.shift(1).rolling(6, min_periods=1).apply(lambda x: (x > 0).mean(), raw=False)
    )

    # Календарные признаки
    monthly["month_num"] = monthly["month"].dt.month
    monthly["quarter"] = monthly["month"].dt.quarter
    monthly["year"] = monthly["month"].dt.year

    # Цель: спрос следующего месяца
    monthly["target_next_month"] = grp["expense_qty"].shift(-1)

    return monthly


def train_model(train_df: pd.DataFrame):
    features = [
        "warehouse",
        "article",
        "sku",
        "end_stock_qty",
        "receipt_qty",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_6",
        "roll_mean_3",
        "roll_mean_6",
        "roll_std_3",
        "non_zero_rate_6",
        "month_num",
        "quarter",
        "year",
    ]

    dataset = train_df[features + ["target_next_month", "month"]].copy()

    # Убираем строки, где еще не хватает истории
    dataset = dataset.dropna(subset=["target_next_month", "lag_1", "lag_2", "lag_3"])

    # Временное разделение
    unique_months = sorted(dataset["month"].unique())
    if len(unique_months) < 6:
        raise ValueError("Слишком мало месяцев истории для нормального обучения.")

    split_month = unique_months[-2]  # последний месяц оставим под проверку
    train_data = dataset[dataset["month"] < split_month].drop(columns="month")
    test_data = dataset[dataset["month"] >= split_month].drop(columns="month")

    exp = setup(
        data=train_data,
        test_data=test_data,
        target="target_next_month",
        session_id=42,
        fold=3,
        preprocess=True,
        verbose=False,
        categorical_features=["warehouse", "article", "sku", "month_num", "quarter", "year"],
        numeric_features=[
            "end_stock_qty",
            "receipt_qty",
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_6",
            "roll_mean_3",
            "roll_mean_6",
            "roll_std_3",
            "non_zero_rate_6",
        ],
    )

    best_model = compare_models(sort="MAE")
    final_model = finalize_model(best_model)

    save_model(final_model, str(MODELS_DIR / "spares_need_model"))
    return final_model


def make_need_plan(model, monthly: pd.DataFrame, lead_time_months: float = 1.0, service_coef: float = 1.0):
    latest = (
        monthly.sort_values("month")
        .groupby(["warehouse", "article", "sku"], as_index=False)
        .tail(1)
        .copy()
    )

    latest_for_pred = latest[
        [
            "warehouse",
            "article",
            "sku",
            "end_stock_qty",
            "receipt_qty",
            "lag_1",
            "lag_2",
            "lag_3",
            "lag_6",
            "roll_mean_3",
            "roll_mean_6",
            "roll_std_3",
            "non_zero_rate_6",
            "month_num",
            "quarter",
            "year",
        ]
    ].copy()

    pred = predict_model(model, data=latest_for_pred)

    latest["forecast_next_month"] = pred["prediction_label"].clip(lower=0)

    # Простой страховой запас
    latest["safety_stock"] = (
        latest["roll_std_3"].fillna(0) * service_coef
    )

    latest["need_qty"] = (
        latest["forecast_next_month"] * lead_time_months
        + latest["safety_stock"]
        - latest["end_stock_qty"].fillna(0)
    ).clip(lower=0)

    return latest[
        [
            "warehouse",
            "article",
            "sku",
            "month",
            "end_stock_qty",
            "forecast_next_month",
            "safety_stock",
            "need_qty",
        ]
    ].sort_values(["need_qty"], ascending=False)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])

    monthly = build_monthly_dataset(df)

    model = train_model(monthly)

    need_plan = make_need_plan(
        model=model,
        monthly=monthly,
        lead_time_months=1.0,   # потом можно заменить на фактический срок поставки
        service_coef=1.0,       # потом можно настроить по уровню сервиса
    )

    out_path = BASE_DIR / "data" / "processed" / "spares_need_plan.csv"
    need_plan.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("Готово.")
    print(f"Файл плана: {out_path}")
    print(need_plan.head(20))


if __name__ == "__main__":
    main()