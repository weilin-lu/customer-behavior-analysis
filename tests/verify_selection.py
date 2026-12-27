"""Check saved panels against the workbook and repeat selection with changed test sales."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analytics.data_processing import load_and_clean_data
from analytics.forecast_panel import KEY
from analytics.forecasting import select_products, weekly_sales
from analytics.group_selection import METHODS, STRATEGIES, TEST_STARTS, WEEKS, choose, window

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "forecast_results"


def verify(data):
    sales = weekly_sales(data)
    reports = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))["windows"]
    assert [w["test"][0] for w in reports] == list(TEST_STARTS)
    for info in reports:
        start = info["test"][0]
        groups = select_products(sales, pd.Timestamp(info["validation"][0]))
        assert groups.to_dict() == info["groups"]
        for phase in ("validation", "test"):
            panel = pd.read_csv(OUT / f"selection_{start}_{phase}.csv", dtype={"StockCode": str},
                                parse_dates=["Week"], float_precision="round_trip")
            dates = pd.date_range(*info[phase], freq="W-MON")
            actual = sales.loc[dates, groups.index].stack().swaplevel().sort_index()
            assert len(dates) == WEEKS and len(panel) == len(groups) * WEEKS
            assert not panel.duplicated(KEY).any()
            assert (panel.Group == panel.StockCode.map(groups)).all()
            methods = METHODS if phase == "validation" else METHODS + STRATEGIES
            for method in methods:
                observed = panel.dropna(subset=[method]).set_index(KEY).Actual.sort_index()
                pd.testing.assert_series_equal(observed, actual, check_names=False, check_index_type=False)
                for key, scores in info[phase + "_mae"].items():
                    part = panel if key == "All" else panel[panel.Group == key]
                    np.testing.assert_allclose((part.Actual - part[method]).abs().mean(), scores[method])
            if phase == "validation":
                assert choose(panel)[0] == info["choices"]
                valid = panel
            else:
                picks = info["choices"]
                for group, part in panel.groupby("Group"):
                    for strategy, method in zip(STRATEGIES, [picks[group], METHODS[1], picks["All"]]):
                        np.testing.assert_array_equal(part[strategy], part[method])

        changed = sales.copy()
        changed.loc[dates] += 777
        other, altered, test = window(changed, start)
        for key in ("groups", "choices", "fallback", "num_leaves", "gru"):
            assert info[key] == other[key]
        pd.testing.assert_frame_equal(valid, altered, check_dtype=False)
        first = panel.Week == dates[0]
        np.testing.assert_allclose(panel.loc[first, methods], test.loc[first, methods])
        print(start, len(panel), "aligned test rows. Selection unchanged.")

    tied = valid.copy()
    tied[METHODS] = 0
    assert set(choose(tied)[0].values()) == {METHODS[0]}
    sparse = valid[(valid.Group == "Stable") | (valid.StockCode == valid[valid.Group == "Volatile"].StockCode.iloc[0])]
    picks, fallback, _ = choose(sparse)
    assert picks["Volatile"] == picks["All"] and "Volatile" in fallback


if __name__ == "__main__":
    path = ROOT / "data" / "Online Retail.xlsx"
    verify(load_and_clean_data(path, path.stat().st_mtime_ns)[0])
