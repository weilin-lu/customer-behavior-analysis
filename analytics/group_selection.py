"""Expanding-window evaluation using the original forecasting pipeline."""
import json

import numpy as np
import pandas as pd

from analytics.forecast_panel import GROUPS, KEY, METHODS, STRATEGIES, TEST_STARTS, WEEKS, evaluate
from analytics.forecasting import FEATURES, features, fit, select_products, tune_lightgbm, weekly_sales
from analytics.gru_forecasting import train


def summary(panel, methods):
    metrics = evaluate(panel, methods)
    return (metrics[metrics.Scope != "StockCode"]
            .pivot(index="Key", columns="Method", values="MAE")
            .reindex(columns=methods).to_dict("index"))


def choose(valid):
    scores = summary(valid, METHODS)
    choices, fallback = {}, {}
    for key in ("All", *GROUPS):
        if key != "All" and valid.loc[valid.Group == key, "StockCode"].nunique() < 2:
            choices[key] = choices["All"]
            fallback[key] = "Fewer than two validation products"
        else:
            choices[key] = min(METHODS, key=scores[key].get)
    return choices, fallback, scores


def predictions(rows, groups, tree, gru, weeks):
    panel = rows[KEY + ["Actual"]].copy()
    panel["StockCode"] = panel.StockCode.astype(str)
    panel["Group"] = panel.StockCode.map(groups)
    panel["Last Week"] = rows.lag1
    panel["4-Week Average"] = rows.average
    panel["LightGBM"] = tree
    panel["GRU"] = gru(rows).astype(float)
    expected = pd.MultiIndex.from_product([groups.index, weeks])
    if (len(panel) != len(expected) or len(expected.difference(panel.set_index(KEY).index))
            or panel.Group.isna().any() or not np.isfinite(panel[["Actual", *METHODS]]).all().all()):
        raise ValueError("Incomplete or invalid product-week panel")
    return panel.sort_values(KEY).reset_index(drop=True)


def dates(index):
    return [str(index.min().date()), str((index.max() + pd.Timedelta(days=6)).date())]


def window(sales, start):
    test = pd.date_range(start, periods=WEEKS, freq="W-MON")
    valid = test - pd.Timedelta(weeks=WEEKS)
    history = sales.loc[sales.index < valid[0]]
    groups = select_products(history, valid[0])
    cohort = sales.loc[:test[-1], groups.index]
    before = features(cohort.loc[cohort.index < test[0]])
    training = before[before.Week < valid[0]]
    validation = before[before.Week.isin(valid)]
    leaves, scores, tree = tune_lightgbm(training, validation)
    gru, checkpoint = train(training.sort_values(KEY), validation.sort_values(KEY))
    panel = predictions(validation, groups, tree, gru, valid)
    choices, fallback, validation_mae = choose(panel)

    # V1 refits LightGBM once on all pre-test targets. GRU keeps its checkpoint.
    model = fit(before, leaves)
    rows = features(cohort)
    held = rows[rows.Week.isin(test)]
    detail = predictions(held, groups, model.predict(held[FEATURES]), gru, test)
    for group, part in detail.groupby("Group"):
        detail.loc[part.index, STRATEGIES[0]] = part[choices[group]]
    detail[STRATEGIES[1]] = detail["4-Week Average"]
    detail[STRATEGIES[2]] = detail[choices["All"]]
    mae = summary(detail, STRATEGIES + METHODS)
    info = dict(history=dates(history.index), train=dates(training.Week),
                validation=dates(valid), test=dates(test), products=len(groups),
                choices=choices, fallback=fallback, validation_mae=validation_mae,
                test_mae=mae, num_leaves=leaves, validation_mae_by_leaves=scores,
                gru=checkpoint, groups=groups.to_dict())
    return info, panel, detail


def run(data, out):
    sales = weekly_sales(data)
    reports = []
    out.mkdir(exist_ok=True)
    for start in TEST_STARTS:
        info, valid, test = window(sales, start)
        reports.append(info)
        for name, panel in (("validation", valid), ("test", test)):
            panel.to_csv(out / f"selection_{start}_{name}.csv", index=False)
        print(start, info["choices"], info["test_mae"]["All"])
    (out / "selection.json").write_text(json.dumps(
        dict(strategies=STRATEGIES, windows=reports), indent=2, allow_nan=False), encoding="utf-8")
