"""Add a GRU sidecar to a complete V1 run without overwriting its files."""
import json
from pathlib import Path

import pandas as pd

from analytics.data_processing import load_and_clean_data
from analytics.forecast_panel import BASE, KEY, evaluate, merge_gru
from analytics.forecasting import features, select_products, weekly_sales
from analytics.gru_forecasting import train

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "forecast_results"


def split(sales, info):
    groups = select_products(sales, pd.Timestamp(info["validation"]["start"]))
    rows = features(sales[groups.index])
    rows["StockCode"] = rows.StockCode.astype(str)
    rows["Group"] = rows.StockCode.map(groups)
    parts = []
    for name in ("train", "validation", "test"):
        dates = pd.to_datetime(info[name]["targets"])
        part = rows[rows.Week.isin(dates)].sort_values(KEY).copy()
        expected = pd.MultiIndex.from_product([groups.index, dates])
        if len(part) != len(expected) or len(expected.difference(part.set_index(KEY).index)):
            raise ValueError(f"{name}: incomplete V1 calendar or missing four-week history")
        if parts and parts[-1].Week.max() >= part.Week.min():
            raise ValueError("Splits must be chronological and disjoint")
        parts.append(part)
    return parts


def main():
    info = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    base = pd.read_csv(OUT / "predictions.csv", dtype={"StockCode": str}, parse_dates=["Week"])
    path = ROOT / "data" / "Online Retail.xlsx"
    data, _ = load_and_clean_data(path, path.stat().st_mtime_ns)
    training, validation, test = split(weekly_sales(data), info)
    predict, run = train(training, validation)
    detail = test[KEY + ["Group", "Actual"]].copy()
    detail["GRU"] = predict(test).astype(float)
    panel = merge_gru(base, detail)
    detail = panel[KEY + ["Description", "Group", "Actual", "GRU"]]
    metrics = evaluate(panel, BASE + ["GRU"])
    detail.to_csv(OUT / "gru_predictions.csv", index=False)
    metrics[metrics.Method == "GRU"].to_csv(OUT / "gru_metrics.csv", index=False)
    run["splits"] = {name: info[name] for name in ("train", "validation", "test")}
    (OUT / "gru_run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print({k: v for k, v in run.items() if k != "splits"})
    print(metrics[metrics.Scope != "StockCode"].to_string(index=False))


if __name__ == "__main__":
    main()
