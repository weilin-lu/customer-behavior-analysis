"""Shared validation for the offline job and the read-only dashboard."""
import numpy as np
import pandas as pd

KEY = ["StockCode", "Week"]
BASE = ["Last Week", "4-Week Average", "LightGBM"]


def merge_gru(base, gru):
    for name, frame, methods in (("V1", base, BASE), ("GRU", gru, ["GRU"])):
        if frame.empty or frame[KEY + ["Group"]].isna().any().any():
            raise ValueError(f"{name}: missing keys or groups")
        if frame.duplicated(KEY).any():
            raise ValueError(f"{name}: duplicate product-week")
        if not np.isfinite(frame[["Actual", *methods]].to_numpy(dtype=float)).all():
            raise ValueError(f"{name}: missing or invalid sales")
    extra = gru[KEY + ["Actual", "Group", "GRU"]]
    joined = base.merge(extra, on=KEY, how="outer", validate="one_to_one",
                        suffixes=("", "_gru"), indicator=True)
    bad = ((joined._merge != "both") | (joined.Actual != joined.Actual_gru)
           | (joined.Group != joined.Group_gru) | (joined.GRU < 0))
    if bad.any():
        raise ValueError(f"Unmatched or inconsistent samples: {joined.loc[bad].head()}")
    return joined.drop(columns=["_merge", "Actual_gru", "Group_gru"])


def evaluate(detail, methods=BASE):
    scopes = [("Overall", "All", detail)]
    for field in ("Group", "StockCode"):
        scopes.extend((field, key, part) for key, part in detail.groupby(field, observed=True))
    records = []
    for scope, key, part in scopes:
        for method in methods:
            error = part[method] - part.Actual
            records.append([scope, key, method, len(error), error.abs().mean(), error.mean()])
    return pd.DataFrame(records, columns=["Scope", "Key", "Method", "N", "MAE", "Mean error"])


TEST_STARTS = ("2011-05-23", "2011-06-20", "2011-07-18")
WEEKS = 4
METHODS = BASE + ["GRU"]  # Exact ties follow this order.
STRATEGIES = ["Group-based selection", "4-week average for all", "Validation-best single model"]
GROUPS = ("Stable", "Volatile")


def load_tests(root, report):
    """Require the scheduled test panels, never archive files or partial results."""
    windows = report["windows"]
    if report["strategies"] != STRATEGIES or tuple(w["test"][0] for w in windows) != TEST_STARTS:
        raise ValueError("Unexpected selection run")
    panels = []
    for start, w in zip(TEST_STARTS, windows):
        weeks = pd.date_range(start, periods=WEEKS, freq="W-MON")
        if (pd.Timestamp(w["test"][1]) != weeks[-1] + pd.Timedelta(days=6)
                or pd.Timestamp(w["validation"][0]) != weeks[0] - pd.Timedelta(weeks=WEEKS)
                or pd.Timestamp(w["validation"][1]) != weeks[0] - pd.Timedelta(days=1)):
            raise ValueError("Invalid split")
        groups = w["groups"]
        if w["products"] != 24 or sorted(groups.values()) != ["Stable"] * 12 + ["Volatile"] * 12:
            raise ValueError("Unexpected cohort")
        part = pd.read_csv(root / f"selection_{start}_test.csv", dtype={"StockCode": str},
                           parse_dates=["Week"], float_precision="round_trip")
        expected = pd.MultiIndex.from_product([list(groups), weeks])
        # One wide row shares its key and actual across all three strategies.
        if (part.duplicated(KEY).any() or len(part) != len(expected)
                or len(expected.difference(part.set_index(KEY).index))
                or not part.StockCode.map(groups).eq(part.Group).all()
                or not np.isfinite(part[["Actual", *METHODS, *STRATEGIES]]).all().all()
                or (part.Actual < 0).any()):
            raise ValueError("Inconsistent product-week panel")
        picks = w["choices"]
        for group, rows in part.groupby("Group"):
            for strategy, method in zip(STRATEGIES, [picks[group], METHODS[1], picks["All"]]):
                if method not in METHODS or not rows[strategy].eq(rows[method]).all():
                    raise ValueError("Inconsistent strategy predictions")
        for scope in ("All", *GROUPS):
            rows = part if scope == "All" else part[part.Group == scope]
            for name in STRATEGIES + METHODS:
                mae = (rows[name] - rows.Actual).abs().mean()
                if not np.isclose(mae, w["test_mae"][scope][name], rtol=1e-10, atol=1e-10):
                    raise ValueError("Stale test metrics")
        panels.append(part.assign(Window=start))
    return pd.concat(panels, ignore_index=True)


def test_scores(rows, methods=STRATEGIES):
    errors = rows[methods].sub(rows.Actual, axis=0).abs()
    total = rows.Actual.sum()
    return pd.DataFrame({"MAE": errors.mean(),
                         "WAPE": 100 * errors.sum() / total if total else np.nan})


def error_details(rows, strategy):
    residual = rows[strategy] - rows.Actual
    errors = residual.abs()
    ranked = rows[KEY + ["Actual"]].assign(
        Forecast=rows[strategy], Error=errors,
        Direction=np.select([residual > 0, residual < 0], ["Overestimate", "Underestimate"], "Exact"))
    top = ranked.sort_values(["Error", "Week", "StockCode"], ascending=[False, True, True]).head(10)
    share = 100 * top.Error.sum() / errors.sum() if errors.sum() else np.nan
    return top, errors.median(), share
