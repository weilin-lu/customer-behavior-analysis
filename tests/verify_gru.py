"""Run after both offline jobs. No network or model fitting required."""
import json
import numpy as np
import pandas as pd

from analytics.data_processing import load_and_clean_data
from analytics.forecast_panel import BASE, KEY, evaluate, merge_gru
from analytics.forecasting import weekly_sales
from analytics.gru_forecasting import LAGS
from scripts.train_gru import OUT, ROOT, split


def verify(data):
    sales = weekly_sales(data)
    run = json.loads((OUT / "run.json").read_text(encoding="utf-8"))
    gru_run = json.loads((OUT / "gru_run.json").read_text(encoding="utf-8"))
    training, _, test = split(sales, run)
    assert np.allclose([training.Actual.mean(), training.Actual.std(ddof=0)],
                       [gru_run["mean"], gru_run["scale"]])
    for week in test.Week.unique():
        changed = sales.copy()
        changed.loc[week:] += 777
        past, _, altered = split(changed, run)
        pd.testing.assert_frame_equal(training, past)
        cols = KEY + LAGS
        pd.testing.assert_frame_equal(test.loc[test.Week == week, cols],
                                      altered.loc[altered.Week == week, cols])

    def read(prefix):
        return pd.read_csv(OUT / (prefix + "predictions.csv"), dtype={"StockCode": str},
                           parse_dates=["Week"])

    base, gru = read(""), read("gru_")
    panel = merge_gru(base, gru)
    assert len(panel) == 192 and panel.StockCode.nunique() == 24
    pd.testing.assert_series_equal(panel.set_index(KEY).Actual, test.set_index(KEY).Actual)
    for bad in (gru.iloc[:-1], pd.concat([gru, gru.head(1)]), gru.assign(Actual=gru.Actual + 1),
                gru.assign(Group="Invalid"), gru.assign(GRU=np.nan)):
        try:
            merge_gru(base, bad)
        except ValueError:
            continue
        raise AssertionError("Corrupted GRU panel accepted")
    metrics = pd.concat([pd.read_csv(OUT / (prefix + "metrics.csv"), dtype={"Key": str})
                         for prefix in ("", "gru_")])
    indices = ["Scope", "Key", "Method"]
    pd.testing.assert_frame_equal(metrics.set_index(indices).sort_index(),
                                  evaluate(panel, BASE + ["GRU"]).set_index(indices).sort_index())
    print("Verified all 8 cutoffs, 192 product-weeks, 108 metrics rows and negative tests.")


if __name__ == "__main__":
    path = ROOT / "data" / "Online Retail.xlsx"
    verify(load_and_clean_data(path, path.stat().st_mtime_ns)[0])
