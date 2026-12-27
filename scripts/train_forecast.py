import argparse
import json
from pathlib import Path

from analytics.data_processing import load_and_clean_data
from analytics.forecasting import backtest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-selection", action="store_true",
                        help="Run earlier windows only, preserving V1 and GRU exports")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "Online Retail.xlsx"
    data, report = load_and_clean_data(path, path.stat().st_mtime_ns)
    print(report)
    if args.group_selection:
        from analytics.group_selection import run
        run(data, root / "forecast_results")
        return
    detail, metrics, info = backtest(data)
    out = root / "forecast_results"
    out.mkdir(exist_ok=True)
    detail.to_csv(out / "predictions.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    (out / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(metrics[metrics.Scope != "StockCode"].to_string(index=False))


if __name__ == "__main__":
    main()
