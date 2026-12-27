"""One-week-ahead evaluation on a fixed product cohort."""
import pandas as pd
from lightgbm import LGBMRegressor

from analytics.forecast_panel import BASE as METHODS, evaluate
FEATURES = ["lag1", "lag2", "lag3", "lag4", "average", "spread", "StockCode", "month"]
SEED = 42


def weekly_sales(data):
    dates = data.InvoiceDate
    calendar = pd.date_range(dates.min().normalize(),
                             dates.max().normalize() - pd.Timedelta(days=6),
                             freq="W-MON", name="Week")
    week = dates.dt.to_period("W-SUN").dt.start_time.rename("Week")
    # Only fill within weeks containing purchases somewhere in the store.
    totals = data.groupby([week, "StockCode"]).Quantity.sum()
    return totals.unstack(fill_value=0).reindex(calendar)


def select_products(sales, validation_start):
    history = sales.loc[sales.index < validation_start].dropna(how="all")
    active = history.gt(0).mean() >= 0.8
    merchandise = history.columns.str.match(r"^\d{5}[A-Za-z]*$")
    pool = history.loc[:, active & merchandise]
    pool = pool[pool.sum().nlargest(60).index]
    if pool.shape[1] < 24:
        raise ValueError("Need at least 24 active products.")
    cv = (pool.std() / pool.mean()).sort_values(kind="stable")
    codes = cv.index[:12].append(cv.index[-12:])
    return pd.Series(["Stable"] * 12 + ["Volatile"] * 12, index=codes, name="Group")


def features(sales):
    rows = sales.melt(ignore_index=False, value_name="Actual").reset_index()
    rows["StockCode"] = rows.StockCode.astype("category")
    rows["month"] = rows.Week.dt.month
    series = rows.groupby("StockCode", observed=True).Actual
    lags = [f"lag{i}" for i in range(1, 5)]
    for i, column in enumerate(lags, 1):
        rows[column] = series.shift(i)
    rows["average"] = rows[lags].mean(axis=1)
    rows["spread"] = rows[lags].std(axis=1)
    return rows.dropna(subset=lags + ["Actual"]).sort_values("Week")


def fit(rows, leaves):
    model = LGBMRegressor(objective="regression_l1", n_estimators=100,
                          num_leaves=leaves, learning_rate=0.05, random_state=SEED,
                          n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
    return model.fit(rows[FEATURES], rows.Actual)


def tune_lightgbm(train, valid):
    scores, predictions = {}, {}
    for leaves in (5, 10, 20):
        prediction = fit(train, leaves).predict(valid[FEATURES])
        predictions[leaves] = prediction
        scores[leaves] = (prediction - valid.Actual).abs().mean()
    best = min(scores, key=scores.get)
    return best, scores, predictions[best]


def backtest(data):
    sales = weekly_sales(data)
    validation, test = sales.index[-16], sales.index[-8]
    groups = select_products(sales, validation)
    rows = features(sales[groups.index])
    train = rows[rows.Week < validation]
    valid = rows[(rows.Week >= validation) & (rows.Week < test)]
    held = rows[rows.Week >= test]
    if any(part.empty for part in (train, valid, held)):
        raise ValueError("Insufficient consecutive covered weeks for the time split.")
    best, scores, _ = tune_lightgbm(train, valid)
    model = fit(rows[rows.Week < test], best)
    # Each row contains observed lags, including earlier completed test weeks.
    detail = held[["StockCode", "Week", "Actual"]].copy()
    detail["StockCode"] = detail.StockCode.astype(str)
    names = data[data.InvoiceDate < validation].groupby("StockCode").Description.last()
    detail["Description"] = detail.StockCode.map(names)
    detail["Group"] = detail.StockCode.map(groups)
    detail["Last Week"] = held.lag1
    detail["4-Week Average"] = held.average
    detail["LightGBM"] = model.predict(held[FEATURES])
    if detail.duplicated(["StockCode", "Week"]).any() or detail.isna().any().any():
        raise ValueError("Incomplete or duplicated evaluation panel.")

    def period(part):
        weeks = sorted(part.Week.unique())
        return dict(start=str(weeks[0].date()), end=str((weeks[-1] + pd.Timedelta(days=6)).date()),
                    targets=[str(w.date()) for w in weeks])

    info = dict(train=period(train), validation=period(valid), test=period(held),
                selection_start=str(sales.index[0].date()), seed=SEED,
                validation_mae_by_leaves=scores, num_leaves=best)
    return detail, evaluate(detail), info
