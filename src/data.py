"""Load the raw data, clean it and save one tidy weekly table.

Output: one row per (store, product, week) on a *complete* weekly grid.
Weeks with no record are kept as gaps (units = NaN, is_observed = 0) instead of
being filled with 0, because a missing row can mean "not stocked" as well as
"sold nothing". Treating gaps as zero sales would teach the model false demand
drops and leak "stock-outs" into the price-sensitivity estimates.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Raw dunnhumby column names -> our snake_case names.
TRANSACTION_COLS = {
    "WEEK_END_DATE": "week",
    "STORE_NUM": "store_id",
    "UPC": "product_id",
    "UNITS": "units",
    "VISITS": "visits",
    "HHS": "households",
    "SPEND": "spend",
    "PRICE": "price",
    "BASE_PRICE": "base_price",
    "FEATURE": "feature",
    "DISPLAY": "display",
    "TPR_ONLY": "tpr_only",
}
PRODUCT_COLS = {
    "UPC": "product_id",
    "DESCRIPTION": "description",
    "MANUFACTURER": "manufacturer",
    "CATEGORY": "category",
    "SUB_CATEGORY": "sub_category",
    "PRODUCT_SIZE": "product_size",
}
STORE_COLS = {
    "STORE_ID": "store_id",
    "STORE_NAME": "store_name",
    "ADDRESS_CITY_NAME": "city",
    "ADDRESS_STATE_PROV_CODE": "state",
    "MSA_CODE": "msa",
    "SEG_VALUE_NAME": "segment",
    "PARKING_SPACE_QTY": "parking_spaces",
    "SALES_AREA_SIZE_NUM": "sales_area",
    "AVG_WEEKLY_BASKETS": "avg_weekly_baskets",
}
FLAG_COLS = ["feature", "display", "tpr_only"]
SUM_COLS = ["units", "visits", "households", "spend"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _norm(name: object) -> str:
    return str(name).strip().upper().replace(" ", "_")


def _read_sheet_with_header(xls: pd.ExcelFile, sheet: str, key_col: str) -> pd.DataFrame:
    """Excel sheets sometimes have title rows above the header: find the header row."""
    preview = xls.parse(sheet, header=None, nrows=20)
    for i, row in preview.iterrows():
        if key_col in {_norm(v) for v in row.values}:
            return xls.parse(sheet, header=i)
    raise ValueError(f"Could not find a '{key_col}' header in sheet '{sheet}'")


def _rename(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    df = df.rename(columns={c: _norm(c) for c in df.columns})
    keep = [c for c in mapping if c in df.columns]
    return df[keep].rename(columns=mapping)


def load_raw_real(raw_dir: Path = config.DATA_RAW) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the dunnhumby 'Breakfast at the Frat' file (xlsx) or three CSVs."""
    xlsx = sorted(raw_dir.glob("*.xlsx"))
    if xlsx:
        xls = pd.ExcelFile(xlsx[0])
        sheets = {s.lower(): s for s in xls.sheet_names}
        pick = lambda word: next(v for k, v in sheets.items() if word in k)  # noqa: E731
        tx = _read_sheet_with_header(xls, pick("transaction"), "WEEK_END_DATE")
        products = _read_sheet_with_header(xls, pick("product"), "UPC")
        stores = _read_sheet_with_header(xls, pick("store"), "STORE_ID")
    else:
        csvs = {p.stem.lower(): p for p in raw_dir.glob("*.csv")}
        find = lambda word: next(p for k, p in csvs.items() if word in k)  # noqa: E731
        try:
            tx = pd.read_csv(find("transaction"))
            products = pd.read_csv(find("product"))
            stores = pd.read_csv(find("store"))
        except StopIteration:
            raise FileNotFoundError(
                f"No dataset found in {raw_dir}. Put the dunnhumby .xlsx there "
                "(or transactions/products/stores CSVs), or run with --source synthetic."
            ) from None
    return _rename(tx, TRANSACTION_COLS), _rename(products, PRODUCT_COLS), _rename(stores, STORE_COLS)


def _parse_weeks(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    parsed = pd.to_datetime(s, format="%d-%b-%y", errors="coerce")
    if parsed.isna().mean() > 0.5:  # not that format: let pandas infer
        parsed = pd.to_datetime(s, errors="coerce")
    return parsed


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean(tx: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log: dict[str, int | float | str] = {"raw_rows": len(tx)}
    df = tx.copy()

    df["week"] = _parse_weeks(df["week"])
    for col in ["units", "visits", "households", "spend", "price", "base_price"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in FLAG_COLS:
        values = df[col] if col in df else pd.Series(0, index=df.index)
        df[col] = pd.to_numeric(values, errors="coerce").fillna(0).clip(0, 1).astype(int)

    before = len(df)
    df = df.dropna(subset=["week", "store_id", "product_id", "units"])
    df = df[df["units"] >= 0]
    log["dropped_missing_keys_or_negative_units"] = before - len(df)

    before = len(df)
    df = df[df["price"].notna() & (df["price"] > 0)]
    log["dropped_missing_or_zero_price"] = before - len(df)

    # Base (regular) price: fill gaps with the shelf price.
    log["filled_missing_base_price"] = int(df["base_price"].isna().sum())
    df["base_price"] = df["base_price"].fillna(df["price"])

    # Same store/product/week appearing twice -> combine into one row.
    before = len(df)
    agg = {c: "sum" for c in SUM_COLS if c in df}
    agg.update({"price": "mean", "base_price": "mean"})
    agg.update({c: "max" for c in FLAG_COLS})
    df = df.groupby(["store_id", "product_id", "week"], as_index=False).agg(agg)
    log["merged_duplicate_rows"] = before - len(df)

    # Drop short series: too little history for lags and seasonality.
    counts = df.groupby(["store_id", "product_id"])["week"].transform("size")
    short = df.loc[counts < config.MIN_WEEKS_PER_SERIES, ["store_id", "product_id"]].drop_duplicates()
    df = df[counts >= config.MIN_WEEKS_PER_SERIES]
    log["dropped_short_series"] = len(short)

    df = _to_weekly_grid(df)
    log["gap_weeks_inserted"] = int((df["is_observed"] == 0).sum())

    df["discount_pct"] = (1 - df["price"] / df["base_price"]).clip(0, 0.9)

    df = df.merge(products.drop_duplicates("product_id"), on="product_id", how="left")
    df = df.merge(stores.drop_duplicates("store_id"), on="store_id", how="left")

    df = df.sort_values(["store_id", "product_id", "week"]).reset_index(drop=True)
    log.update(
        rows=len(df),
        series=int(df.groupby(["store_id", "product_id"]).ngroups),
        stores=int(df["store_id"].nunique()),
        products=int(df["product_id"].nunique()),
        weeks=int(df["week"].nunique()),
        first_week=str(df["week"].min().date()),
        last_week=str(df["week"].max().date()),
        gap_share=round(float((df["is_observed"] == 0).mean()), 4),
    )
    return df, log


def _to_weekly_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Give every series one row per week between its first and last sale."""
    seen = pd.DatetimeIndex(sorted(df["week"].unique()))
    step = pd.Series(seen).diff().mode().iloc[0]  # usually 7 days
    # Full calendar, so a week missing from *every* series still gets a slot
    # and "lag 1" always means "the previous calendar week".
    all_weeks = pd.date_range(seen.min(), seen.max(), freq=step)
    week_idx = pd.Series(np.arange(len(all_weeks)), index=all_weeks)

    mapped = df["week"].map(week_idx)
    if mapped.isna().any():
        raise ValueError(f"{int(mapped.isna().sum())} rows have dates off the {step} weekly calendar")
    df = df.assign(week_idx=mapped.astype(int), is_observed=1)
    bounds = df.groupby(["store_id", "product_id"])["week_idx"].agg(["min", "max"]).reset_index()
    grid = pd.DataFrame(
        [
            (r.store_id, r.product_id, w)
            for r in bounds.itertuples(index=False)
            for w in range(r.min, r.max + 1)
        ],
        columns=["store_id", "product_id", "week_idx"],
    )
    out = grid.merge(df.drop(columns="week"), on=["store_id", "product_id", "week_idx"], how="left")
    out["week"] = all_weeks[out["week_idx"].to_numpy()]
    out["is_observed"] = out["is_observed"].fillna(0).astype(int)
    for col in FLAG_COLS:
        out[col] = out[col].fillna(0).astype(int)
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def prepare(source: str) -> pd.DataFrame:
    if source == "synthetic":
        from .synthetic import generate

        tx, products, stores, truth = generate()
        config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        (config.DATA_PROCESSED / "synthetic_truth.json").write_text(json.dumps(truth, indent=2))
    else:
        tx, products, stores = load_raw_real()

    df, log = clean(tx, products, stores)
    log["source"] = source

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.processed_path(source), index=False)
    (config.report_dir(source) / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    return df


def load_processed(source: str) -> pd.DataFrame:
    path = config.processed_path(source)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.cli prepare --source {source}")
    return pd.read_parquet(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=config.SOURCES, default="real")
    args = ap.parse_args()
    prepare(args.source)
