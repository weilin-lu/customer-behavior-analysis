"""Regression checks for the bundled three-window dashboard, without model fitting."""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from dashboard import forecast_view
from analytics.forecast_panel import STRATEGIES, TEST_STARTS, error_details, load_tests, test_scores

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "forecast_results"


def dashboard():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    app.session_state["page"] = "Sales Forecasting"
    app.run()
    assert not app.exception
    return app


def summary_html(app):
    return next(el.proto.body for el in app.get("html") if "<th>Test window" in el.proto.body)


def verify():
    report = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    panel = load_tests(OUT, report)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    app = dashboard()
    html = summary_html(app)
    assert not app.tabs and len(panel) == 288
    assert app.radio[0].value == "Strategy Results" and len(app.selectbox) == 1
    assert not app.dataframe and not app.get("arrow_vega_lite_chart")
    assert app.expander[0].label == "Window details"
    for n, start in enumerate((*TEST_STARTS, None), 1):
        part = panel if start is None else panel[panel.Window == start]
        row = html.split("<tbody>")[1].split("</tr>")[n-1]
        assert row.count('class="best"') == (2 if n == 3 else 1)
        errors = part[STRATEGIES].sub(part.Actual, axis=0).abs()
        mae = [f"{x:.2f}" for x in errors.sum() / len(part)]
        wape = [f"{x:.2f}%" for x in 100 * errors.sum() / part.Actual.sum()]
        assert "|" + "|".join(mae) + "|" in readme
        assert f"|{n if start else 'All'}|{len(part)}|{part.Actual.mean():.2f}|" + "|".join(wape) + "|" in readme
        assert all(x in row for x in mae + wape)
    for name in STRATEGIES:
        top, median, share = error_details(panel, name)
        assert f"|{name}|{median:.2f}|{share:.2f}%|" in readme
    assert top.Direction.eq("Underestimate").all()
    for i in (1, 2, 0):
        app.selectbox[0].select(i).run()
        assert any(TEST_STARTS[i] in c.value for c in app.caption)
    for group in ("Volatile", "Stable"):
        app.radio[1].set_value(group).run()
        assert "<td>144</td>" in summary_html(app)
    app.radio[0].set_value("Error Analysis").run()
    assert [x.value for x in app.selectbox[:3]] == [test_scores(panel).MAE.idxmin(), "All", "Overall"]
    assert app.dataframe[-1].value.Product.tolist() == top.StockCode.tolist()
    assert not app.expander and not app.exception
    for group, method, start in zip(["Stable", "Volatile", "Overall"], STRATEGIES, TEST_STARTS):
        app.selectbox[0].select(method)
        app.selectbox[1].select(start)
        app.selectbox[2].select(group)
        app.run()
        rows = panel[panel.Window == start]
        if group != "Overall":
            rows = rows[rows.Group == group]
        want = (rows[method] - rows.Actual).abs().nlargest(10)
        np.testing.assert_allclose(app.dataframe[-1].value["Absolute error"], want)
        chosen = int(want.index[2])
        app.selectbox[-1].select(chosen).run()
        assert not app.exception
        chart = app.get("arrow_vega_lite_chart")[0].proto
        dates = json.loads(chart.spec)["layer"][0]["encoding"]["x"]["axis"]["values"]
        assert dates == sorted(rows.Week.dt.strftime("%Y-%m-%dT00:00:00").unique())
        point = rows.loc[chosen]
        assert point.StockCode in app.caption[-1].value
        assert point.Week.strftime("%d %b") in app.caption[-1].value
    with patch.object(forecast_view, "load_tests", side_effect=AssertionError("Unexpected selection read")):
        app.radio[0].set_value("Product Forecast").run()
        assert not app.exception and len(app.selectbox) == 2 and len(app.toggle) == 1
        assert any("2011-10-10" in el.proto.body and "2011-12-04" in el.proto.body for el in app.get("html"))
        app.selectbox[0].select("17003")
        app.selectbox[1].select("4-week average")
        app.toggle[0].set_value(False).run()
        assert not app.exception and "GRU" not in app.get("arrow_vega_lite_chart")[0].proto.spec
    app.radio[0].set_value("Strategy Results").run()
    assert not app.exception and not app.dataframe and not app.toggle
    zero = panel.assign(Actual=0)
    assert test_scores(zero).WAPE.isna().all()
    with patch.object(forecast_view, "load_tests", return_value=zero):
        assert summary_html(dashboard()).count("N/A") == 12
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path in OUT.iterdir():
            if path.is_file() and path.name != f"selection_{TEST_STARTS[0]}_test.csv":
                copyfile(path, root / path.name)
        with patch.object(forecast_view, "ROOT", root):
            missing = dashboard()
            assert not missing.selectbox
            assert "missing or inconsistent" in missing.caption[-1].value
            missing.radio[0].set_value("Error Analysis").run()
            assert not missing.exception and not missing.dataframe
            missing.radio[0].set_value("Product Forecast").run()
            assert len(missing.selectbox) == 2
            (root / "predictions.csv").write_text("", encoding="utf-8")
            missing.run()
            assert not missing.exception and "unavailable" in missing.info[0].value
        bad = panel[panel.Window == TEST_STARTS[0]].copy()
        bad.loc[bad.index[0], STRATEGIES[0]] = np.nan
        bad.to_csv(root / f"selection_{TEST_STARTS[0]}_test.csv", index=False)
        try:
            load_tests(root, report)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing strategy forecast accepted")
    print("Verified panel, README, dashboard, tied leaders, filters, missing forecasts and zero volume.")


if __name__ == "__main__":
    verify()
