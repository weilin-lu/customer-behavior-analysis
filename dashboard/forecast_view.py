import json
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import numpy as np

from analytics.forecast_panel import (GROUPS, METHODS, STRATEGIES, error_details, evaluate,
                            load_tests, merge_gru, test_scores)
import streamlit as st

from dashboard.retail_ui import TEAL, chart, heading

ROOT = Path(__file__).resolve().parents[1] / "forecast_results"
LABELS = {"Last Week": "Last week", "4-Week Average": "4-week average", "LightGBM": "LightGBM", "GRU": "GRU"}


def weekly_plot(product, baseline, show_gru):
    series = ["Actual", "LightGBM", baseline]
    colors = ["#132340", TEAL, "#929EAA"]
    dashes = [[1, 0], [1, 0], [6, 5]]
    if show_gru:
        series.append("GRU")
        colors.append("#8972AC")
        dashes.append([1, 0])
    data = product.rename(columns=LABELS).melt("Week", series, "Series", "Units")
    # Keep a stable Vega dataset name across product and curve changes.
    data["Week"] = data.Week.dt.strftime("%Y-%m-%dT00:00:00")
    source = alt.Chart(alt.InlineData(name="weekly", values=data.to_dict("records")))
    plot = source.mark_line(strokeWidth=2.8, point={"size": 35}).encode(
        x=alt.X("Week:T", title=None, axis=alt.Axis(format="%d %b", values=product.Week.dt.strftime("%Y-%m-%dT00:00:00").tolist(), grid=False, labelOverlap=True)),
        y=alt.Y("Units:Q", title="Units sold", axis=alt.Axis(tickCount=5)),
        color=alt.Color("Series:N", scale=alt.Scale(domain=series, range=colors),
                        legend=alt.Legend(orient="bottom", title=None, labelFontSize=12,
                                          symbolSize=85, columns=2, offset=14, columnPadding=12)),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=series,
                                   range=dashes), legend=None),
        tooltip=[alt.Tooltip("Week:T", format="%d %b %Y"), "Series:N",
                 alt.Tooltip("Units:Q", title="Units sold", format=",.2f")])
    chart(plot, 268)


def comparison(scores):
    rows = "".join(f"<tr><td>{label}</td><td>{scores[key]:,.2f}</td></tr>"
                   for key, label in LABELS.items() if key in scores)
    st.html('<table class="comparison"><thead><tr><th>Model</th><th>MAE</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def performance_table(metrics):
    summary = metrics[metrics.Scope.isin(["Overall", "Group"])]
    values = summary.pivot(index="Method", columns="Key", values="MAE")
    mae_table(values, LABELS, "Model")


def mae_table(values, labels, title):
    columns = {"All": "Overall", "Stable": "Stable", "Volatile": "Volatile"}
    values = values.reindex(columns=columns)
    lowest = values.min()
    headers = "".join(f"<th scope='col'>{name} MAE</th>" for name in columns.values())
    rows = []
    for method, label in labels.items():
        if method not in values.index:
            continue
        cells = []
        for key, value in values.loc[method].items():
            style = ' class="best"' if value == lowest[key] else ""
            text = f"{value:,.2f}" if pd.notna(value) else "—"
            cells.append(f"<td{style}>{text}</td>")
        rows.append(f"<tr><td>{escape(label)}</td>{''.join(cells)}</tr>")
    st.html(f'<table class="comparison performance"><thead><tr><th>{title}</th>{headers}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def render_forecast():
    heading("Sales forecasting", "Compare next-week unit sales forecasts with historical purchases.")
    page = st.radio("Forecast view", ["Strategy Results", "Product Forecast", "Error Analysis"],
                    horizontal=True, label_visibility="collapsed", key="forecast_nav")
    if page == "Product Forecast":
        product_view()
        return

    try:
        report = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
        panel = load_tests(ROOT, report)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        st.caption("Group selection results are missing or inconsistent. Restore selection.json and "
                   "the three test CSVs or run `python -m scripts.train_forecast --group-selection` offline.")
        return
    if page == "Strategy Results":
        selection_view(report, panel)
    else:
        error_analysis(panel, report["windows"])


def product_view():
    try:
        test = json.loads((ROOT / "run.json").read_text(encoding="utf-8"))["test"]
        results = pd.read_csv(ROOT / "predictions.csv", dtype={"StockCode": str}, parse_dates=["Week"])
        metrics = pd.read_csv(ROOT / "metrics.csv", dtype={"Key": str})
        if results.empty or metrics.empty:
            raise ValueError
    except (OSError, ValueError, KeyError):
        st.info("Historical backtest unavailable. Generate the results from the project directory, then refresh.")
        st.code("python -m scripts.train_forecast", language="bash")
        return

    try:
        gru = pd.read_csv(ROOT / "gru_predictions.csv", dtype={"StockCode": str}, parse_dates=["Week"])
        extra = pd.read_csv(ROOT / "gru_metrics.csv", dtype={"Key": str})
        merged = merge_gru(results, gru)
        keys = ["Scope", "Key", "Method"]
        expected = evaluate(merged, ["GRU"]).set_index(keys).sort_index()
        actual = extra.set_index(keys).sort_index()
        if not actual.index.equals(expected.index) or not np.allclose(
                actual[expected.columns], expected, rtol=1e-10, atol=1e-10):
            raise ValueError("Inconsistent GRU metrics")
        metrics = pd.concat([metrics, extra], ignore_index=True)
        results = merged
    except (OSError, KeyError, ValueError, TypeError):
        st.caption("GRU results are missing or inconsistent. Showing the three original methods. "
                   "Run `python -m scripts.train_gru` offline to refresh GRU results.")

    st.html(f'<div class="backtest"><b>Exploratory Backtest · Oct–Dec 2011</b>　 {test["start"]} – {test["end"]}</div>')
    products = results.drop_duplicates("StockCode").set_index("StockCode").sort_index()
    left, right = st.columns([2, 1])
    code = left.selectbox("Product", products.index.tolist(),
                          format_func=lambda c: f"{c} · {products.at[c, 'Group']} · {products.at[c, 'Description']}")
    baseline = right.selectbox("Baseline", ["Last week", "4-week average"])
    show_gru = "GRU" in results and st.toggle("Show GRU curve", value=True)
    product = results.loc[results.StockCode == code].sort_values("Week")
    scores = metrics[metrics.Scope == "StockCode"].set_index(["Key", "Method"]).loc[code]
    left, right = st.columns([2, 1])
    with left.container(border=True):
        st.subheader("Weekly sales", anchor=False)
        weekly_plot(product, baseline, show_gru)
    with right.container(border=True):
        st.subheader("Model comparison", anchor=False)
        comparison(scores.MAE)
        st.caption(f"Mean absolute error in units across {len(product)} test weeks for this product.")
        best = scores.MAE.idxmin()
        st.markdown(f"**Lowest MAE**　{LABELS[best]}")
    with st.expander("Model performance · exploratory window"):
        counts = products.Group.value_counts()
        st.caption(f"All {len(products)} products · {counts.get('Stable', 0)} stable · "
                   f"{counts.get('Volatile', 0)} volatile · Lowest MAE in each column highlighted in teal.")
        performance_table(metrics)

        st.markdown("**Selected product · forecast bias**")
        st.write(f"{code} · Mean error in units")
        st.dataframe(scores["Mean error"].rename(index=LABELS).round(2))
        st.caption("Positive errors indicate overestimation. Purchases without customer IDs are excluded.")

def percent(value):
    return "N/A" if pd.isna(value) else f"{value:.2f}%"


def summary_table(rows, windows):
    headers = ["Test window", "N", "Mean units", "Group-based", "4-week average", "Single model"]
    body = []
    for i, w in enumerate([*windows, None], 1):
        part = rows if w is None else rows[rows.Window == w["test"][0]]
        label = "All windows" if w is None else f"W{i} · " + " – ".join(w["test"])
        scores = test_scores(part)
        cells = []
        for name, metrics in scores.iterrows():
            style = ' class="best"' if metrics.MAE == scores.MAE.min() else ""
            model = ""
            if w and name == STRATEGIES[2]:
                model = " · " + LABELS[w["choices"]["All"]]
            cells.append(f'<td{style}>{metrics.MAE:.2f}<br><small>{percent(metrics.WAPE)}{model}</small></td>')
        body.append(f"<tr><td>{label}</td><td>{len(part)}</td><td>{part.Actual.mean():,.2f}</td>"
                    f"{''.join(cells)}</tr>")
    st.html('<div style="overflow-x:auto"><table class="comparison performance" style="min-width:680px">'
            '<thead><tr>' + ''.join(f'<th>{h}</th>' for h in headers)
            + '</tr></thead><tbody>' + ''.join(body) + '</tbody></table></div>')


def metric_cards(items):
    with st.container(key="metrics"):
        for col, (icon, label, value) in zip(st.columns(len(items)), items):
            with col.container(border=True):
                st.markdown(f":material/{icon}: **{label}**")
                st.html(f'<div class="amount">{value}</div>')


def selection_view(report, panel):
    windows = report["windows"]
    strategies = report["strategies"]
    scope = st.radio("Product group", ["Overall", *GROUPS], horizontal=True,
                     key="strategy_group", label_visibility="collapsed")
    rows = panel if scope == "Overall" else panel[panel.Group == scope]
    scores = test_scores(rows)
    best = scores.MAE.idxmin()
    baseline = scores.at[strategies[1], "MAE"]
    reduction = 100 * (1 - scores.at[best, "MAE"] / baseline) if baseline else np.nan
    leaders = scores.index[scores.MAE == scores.MAE.min()]
    st.markdown(f"**{' & '.join(leaders)}** · Lowest pooled MAE · {len(windows)} test windows · {scope}")
    metric_cards([
        ("straighten", "Best MAE · units", f"{scores.at[best, 'MAE']:,.2f}"),
        ("percent", "WAPE", percent(scores.at[best, "WAPE"])),
        ("trending_down", "MAE reduction vs. 4-week average", percent(reduction)),
    ])
    with st.container(border=True, key="strategy_summary"):
        st.subheader("Strategy comparison", anchor=False)
        st.caption("MAE in units above WAPE · Teal marks the lowest MAE in each row. "
                   "N counts product-weeks. Mean units are actual sales per product-week.")
        summary_table(rows, windows)
        grouped, _, single = strategies
        gap = scores.at[grouped, "MAE"] - scores.at[single, "MAE"]
        outcome = ("matched the single model" if gap == 0 else
                   f"had a {abs(gap):.2f}-unit {'higher' if gap > 0 else 'lower'} MAE than the single model")
        st.write("The model with the lowest validation MAE serves all products and can change between "
                 f"windows. Across these tests, grouping {outcome}.")
    with st.expander("Window details"):
        selected = st.selectbox("Test window", range(len(windows)),
                                format_func=lambda i: f"W{i+1} · " + " – ".join(windows[i]["test"]),
                                key="detail_window")
        w = windows[selected]
        for name, label in (("history", "Training history"), ("train", "Training targets"),
                            ("validation", "Validation"), ("test", "Test")):
            st.caption(f"{label}　{' – '.join(w[name])}")
        picks = w["choices"]
        st.markdown(f"**{w['products']} products**　·　Stable **{LABELS[picks['Stable']]}**　·　"
                    f"Volatile **{LABELS[picks['Volatile']]}**　·　Single **{LABELS[picks['All']]}**")
        for group, reason in w["fallback"].items():
            st.caption(f"{group} uses the overall selection. {reason}.")
        rows = panel[panel.Window == w["test"][0]]
        values = pd.DataFrame({
            scope: test_scores(rows if scope == "All" else rows[rows.Group == scope],
                               strategies + METHODS).MAE
            for scope in ("All", *GROUPS)
        })
        mae_table(values.loc[strategies], dict(zip(strategies, strategies)), "Test strategy")
        grouped, average, single = values.loc[strategies, "All"]
        st.caption(f"Overall MAE difference · Group minus 4-week average {grouped-average:+.2f} "
                   f"· Group minus single {grouped-single:+.2f}. Negative means lower error.")
        if len(set(picks.values())) == 1 and rows[strategies[0]].equals(rows[strategies[2]]):
            st.caption("Both groups and the full cohort chose the same model. Their forecasts are identical.")
        st.markdown("**Four methods · test MAE**")
        mae_table(values.loc[list(LABELS)], LABELS, "Model")


def error_curve(rows, strategy, week):
    data = rows[["Week", "Actual", strategy]].sort_values("Week").rename(columns={strategy: "Forecast"})
    long = data.melt("Week", var_name="Series", value_name="Units")
    long["Week"] = long.Week.dt.strftime("%Y-%m-%dT00:00:00")
    target = week.strftime("%Y-%m-%dT00:00:00")
    axis = alt.X("Week:T", title=None, axis=alt.Axis(values=long.Week.unique().tolist(), format="%d %b"))
    line = alt.Chart(long).mark_line(point=True, strokeWidth=3).encode(
        x=axis, y=alt.Y("Units:Q", title="Units sold"),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual", "Forecast"], range=["#132340", TEAL]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("Week:T", format="%d %b %Y"), "Series:N", alt.Tooltip("Units:Q", format=",.2f")])
    marker = alt.Chart(pd.DataFrame({"Week": [target]})).mark_rule(
        color="#AD5A2A", strokeDash=[5, 4], strokeWidth=2).encode(x=axis)
    chart(marker + line, 245)


def error_analysis(panel, windows):
    left, middle, right = st.columns([1.3, 1.2, 1])
    default = test_scores(panel).MAE.idxmin()
    strategy = left.selectbox("Strategy", STRATEGIES, index=STRATEGIES.index(default), key="error_strategy")
    labels = {"All": "All windows", **{w["test"][0]: " – ".join(w["test"]) for w in windows}}
    start = middle.selectbox("Test window", list(labels), format_func=labels.get, key="error_window")
    group = right.selectbox("Product group", ["Overall", *GROUPS], key="error_group")
    rows = panel if start == "All" else panel[panel.Window == start]
    if group != "Overall":
        rows = rows[rows.Group == group]
    if rows.empty:
        st.info("No test records match these filters.")
        return
    top, median, share = error_details(rows, strategy)
    metric_cards([
        ("grid_view", "Product-weeks", f"{len(rows):,}"),
        ("straighten", "Median absolute error · units", f"{median:,.2f}"),
        ("percent", "Top 10 share of absolute error", percent(share)),
    ])
    if pd.isna(share):
        st.caption("All forecasts were exact. The error share is undefined.")
    table = top.rename(columns={"StockCode": "Product", "Week": "Target week", "Error": "Absolute error"})
    table["Target week"] = table["Target week"].dt.strftime("%Y-%m-%d")
    with st.container(border=True, key="error_table"):
        st.subheader("Largest absolute errors", anchor=False)
        st.dataframe(table, hide_index=True, width="stretch", height=390, column_config={
            name: st.column_config.NumberColumn(format="%.2f") for name in ("Forecast", "Absolute error")
        })
    with st.container(border=True, key="error_chart"):
        choices = {i: f"{rank} · {r.StockCode} · {r.Week:%Y-%m-%d} · {r.Error:,.2f} units"
                   for rank, (i, r) in enumerate(top.iterrows(), 1)}
        record = st.selectbox("Error record", list(choices), format_func=choices.get)
        point = rows.loc[record]
        product = rows[(rows.Window == point.Window) & (rows.StockCode == point.StockCode)]
        st.caption(f"Product {point.StockCode} · {labels[point.Window]} · "
                   f"Dashed line marks the week of {point.Week:%d %b}.")
        error_curve(product, strategy, point.Week)
