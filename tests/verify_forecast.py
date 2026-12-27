"""Regression checks for the bundled UCI workbook and exported test panel."""
from pathlib import Path
import pandas as pd

from analytics.data_processing import load_and_clean_data
from analytics.forecasting import FEATURES, METHODS, features, select_products, weekly_sales


def verify(data):
    sales = weekly_sales(data)
    assert sales.index[0] == pd.Timestamp("2010-12-06")
    assert sales.index[-1] == pd.Timestamp("2011-11-28")
    validation, test = sales.index[-16], sales.index[-8]
    groups = select_products(sales, validation)
    changed = sales.copy()
    changed.loc[test:] = 99999
    pd.testing.assert_series_equal(groups, select_products(changed, validation))
    original = features(sales[groups.index])
    modified = features(changed[groups.index])
    pd.testing.assert_frame_equal(original.loc[original.Week == test, FEATURES],
                                  modified.loc[modified.Week == test, FEATURES])
    gap = test - pd.Timedelta(weeks=1)
    dates = data.InvoiceDate
    missing = weekly_sales(data[(dates < gap) | (dates >= test)])
    assert missing.loc[gap].isna().all()
    assert test not in features(missing[groups.index]).Week.values

    root = Path(__file__).resolve().parents[1] / "forecast_results"
    panel = pd.read_csv(root / "predictions.csv", parse_dates=["Week"], dtype={"StockCode": "string"})
    panel = panel.set_index(["Week", "StockCode"]).sort_index()
    actual = sales.loc[test:, groups.index].stack().sort_index()
    assert len(actual) == 192 and panel.index.is_unique
    pd.testing.assert_series_equal(panel.Actual, actual, check_names=False)
    for method in METHODS:
        assert panel[method].dropna().index.equals(actual.index)
    print("Passed leakage, calendar, gap and shared panel checks.")


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "Online Retail.xlsx"
    verify(load_and_clean_data(path, path.stat().st_mtime_ns)[0])
