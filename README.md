# Retail Analytics

[中文说明](README.zh-CN.md) · [UCI Online Retail](https://doi.org/10.24432/C5BW33)

The Overview page summarizes sales, products and data quality. Use the sidebar to open one view at a time. The Streamlit app covers customer purchases, historical product rankings, monthly revenue, transaction records, K-means customer segments and a historical sales backtest.

## Local use

Run from this directory (the folder containing app.py and .streamlit/config.toml) with Python 3.12 in a virtual environment. Keep the UCI Online Retail workbook at `data/Online Retail.xlsx`.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

|Directory|Contents|
|---|---|
|`dashboard/`|Streamlit views, navigation and CSS|
|`analytics/`|Cleaning, forecasting, model selection and evaluation|
|`data/`|UCI Online Retail workbook|
|`forecast_results/`|Offline results and archived experiments|
|`scripts/`|Offline training commands|
|`tests/`|Data, forecasting and UI checks|

Run `python -m tests.verify_dashboard` to check the UI. To rebuild the original
baseline exports run `python -m scripts.train_forecast`, then `python -m tests.verify_forecast`.
Training and verification are optional when using the bundled results. The original standalone cluster comparison runs with `python app.py --plot-clusters` on a graphical desktop.

## Weekly product sales

data_processing.py shares the original purchase filters across both entry points. Rows missing required fields (including CustomerID), exact duplicates, cancelled invoices and non-positive quantities or prices are excluded. Weekly units measure observed purchases before return adjustments. Revenue and latent demand are outside this target.

forecasting.py sums Quantity by StockCode and Monday–Sunday week. The first complete week starts 2010-12-06 and the last ends 2011-12-04. A missing product in a covered week has zero sales. A week with no cleaned transactions anywhere (2010-12-27 through 2011-01-02) remains unknown. Targets require an observed week and four consecutive covered prior weeks.

Selection uses only covered training history from 2010-12-06 through 2011-08-14, including lag warm-up. Merchandise codes have five digits optionally followed by letters. Require sales in at least 80% of covered weeks and rank by total units. Among the top 60, take the 12 lowest and 12 highest coefficients of variation (sample standard deviation divided by mean weekly units). Stable and Volatile are relative labels. The latest training description is for display only. Results apply to this cohort.

Training targets run 2011-01-31 through 2011-08-14. The next eight weeks select the shared LightGBM model by validation MAE (5, 10 or 20 leaves, L1 loss, seed 42). Refit once through 2011-10-09. The last eight full weeks, 2011-10-10 through 2011-12-04, are held out. Each test row uses actual units from weeks 1–4 before its Monday, their mean and sample standard deviation, categorical StockCode and the Monday's month. Batch scoring is equivalent to rolling one week at a time with fixed parameters. Last Week uses lag 1 and 4-Week Average uses the four-lag mean.

Each product-week has equal weight. MAE averages absolute errors in units. Signed mean error averages forecast minus actual. Positive values indicate overestimation.

## Deployment files

Keep the repository layout intact, including data/, dashboard/, analytics/, .streamlit/ and forecast_results/. forecast_view.py reads predictions.csv (Monday target dates), metrics.csv (overall, group and product errors) and run.json (dates and validation scores). No forecast fitting runs in Streamlit. After changing the workbook, rerun training offline and replace all three files together. Missing files leave the original views available and show the training command. verify_forecast.py checks the supplied workbook dates, feature timing, gaps, selection and shared evaluation keys.

## V2 · optional shared GRU

For the bundled dashboard, install only requirements.txt and run
`python -m streamlit run app.py` from the folder containing app.py.
The dashboard reads offline files and never imports PyTorch. The GRU toggle
only changes the chart. Product, group and overall comparisons retain all available methods.

To retrain on CPU with Python 3.12, first install the regular dependencies.
Keep the bundled V1 files for an exact comparison. Only if V1 must be rebuilt,
run `python -m scripts.train_forecast` before these commands.

```sh
python -m pip install -r requirements-gru.txt --index-url https://download.pytorch.org/whl/cpu
python -m scripts.train_gru
python -m tests.verify_gru
```

The GRU uses the same training-only selection, groups and exact Monday targets
as V1. It consumes four consecutive observed weekly quantities, oldest first.
LightGBM additionally uses their mean and standard deviation, product code and
target month. The GRU has no product embedding or calendar inputs. One 16-unit
GRU layer and one linear output are shared across products. Both inputs and
training labels use the global mean and population standard deviation of
training targets only. Seed 42, Adam (0.005), batches of 32, L1 loss and a
200-epoch limit are fixed. The checkpoint with lowest validation MAE in units
is restored after 20 epochs without improvement. There is no GRU refit.
Each test prediction uses observed prior weeks, including completed test weeks.
After inverse scaling, predictions are clipped at zero and evaluated without rounding.

train_gru.py writes three additional files under forecast_results/ and leaves V1 intact.

- gru_predictions.csv contains product-week forecasts, actual units and group labels.
- gru_metrics.csv reports N, MAE and signed mean error (forecast minus actual) by product, group and overall.
- gru_run.json records dates, seed, scaling, PyTorch version and checkpoint selection.

The one-to-one outer join checks StockCode, Week, group and actual units.
Training fails on inconsistent samples. Missing GRU predictions or metrics, or a
failed comparison check, leave the three V1 methods visible with a notice.
Ship all six files together after regenerating results.

### Bundled test MAE in units

|Scope|Last week|4-week average|LightGBM|GRU|GRU minus average|GRU minus LightGBM|
|---|---:|---:|---:|---:|---:|---:|
|All (192)|233.21|186.18|210.00|193.75|+7.58|-16.25|
|Stable (96)|201.75|160.52|143.35|143.64|-16.88|+0.29|
|Volatile (96)|264.68|211.83|276.65|243.86|+32.03|-32.79|

Differences use unrounded MAE. Negative differences favor the GRU.

## Group-based model selection

**Exploratory estimate** — On the original 24 products and eight test weeks
(2011-10-10 through 2011-12-04), choosing LightGBM for Stable and the four-week
average for Volatile *after seeing the errors* gives approximately 177.59 units.
This retrospective estimate is excluded from strategy evaluation.

### Reproduce the earlier windows

From this directory with Python 3.12, run the following commands. The flagged
training command preserves all six original exports. The unflagged V1 and GRU
jobs above regenerate their own original files and are unnecessary here.

```sh
python -m pip install -r requirements.txt numpy==2.3.5
python -m pip install -r requirements-gru.txt --index-url https://download.pytorch.org/whl/cpu
python -m scripts.train_forecast --group-selection
python -m tests.verify_selection
python -m streamlit run app.py
```

The bundled run used pandas 2.2.3, LightGBM 4.7.0 and PyTorch 2.8.0+cpu.
Sales Forecasting reads the selection metadata in `forecast_results/selection.json`
and the three `selection_YYYY-MM-DD_test.csv` files named by test start date.
It recomputes all strategy metrics from unrounded product-week forecasts.
The shared panel checks dates, cohort, unique keys, actuals, complete predictions,
strategy assignments and agreement with recorded MAEs. Missing or inconsistent
files leave the original view available with a notice. The matching validation
CSVs support offline verification. Run `python -m tests.verify_dashboard` to check
the dashboard, filters, ties, README values and missing or zero-volume cases.

### Fixed protocol

Three consecutive four-week test windows end before the original V1
validation period. Each uses the preceding four weeks for validation.
Training history begins on 2010-12-06 and expands to the day before validation.
The coverage gap and four-week lag requirement delay the first training target
until 2011-01-31.

|Window|Training targets|Validation|Test|
|---|---|---|---|
|1|2011-01-31 – 2011-04-24|2011-04-25 – 2011-05-22|2011-05-23 – 2011-06-19|
|2|2011-01-31 – 2011-05-22|2011-05-23 – 2011-06-19|2011-06-20 – 2011-07-17|
|3|2011-01-31 – 2011-06-19|2011-06-20 – 2011-07-17|2011-07-18 – 2011-08-14|

Each window repeats the activity, volume and variation filters above using
only its own training history. Each selects 12 Stable and 12 Volatile products.
Across 37 distinct codes, 13 appear in all three cohorts. The four methods share the full validation
panel. Validation selects the LightGBM leaf count and GRU checkpoint as above,
then independently minimizes unrounded MAE for each group and for all products.
Exact ties favor Last week, 4-week average, LightGBM, then GRU, in that order.
A group with fewer than two validation products inherits the overall choice
with a logged reason. No window required fallback. Incomplete panels fail.

After selection, LightGBM is refitted once through validation. GRU keeps its
training-only scaling and selected checkpoint. All three strategies use frozen
choices and the same observed lags, including completed test weeks. Overall MAE
is the sum of absolute errors divided by 96 product-weeks per window. Each
group has 48 rows. Verification compares all methods against workbook sales,
checks strategy assignments and MAEs, then adds 777 units to every test sales
cell in memory and reruns each window. Validation predictions, choices,
groups, fit settings and first-week forecasts must remain unchanged.

### Test results in units

|Window|Stable pick|Volatile pick|Single pick|Grouped|4-week average for all|Validation-best single|Grouped − average|Grouped − single|
|---|---|---|---|---:|---:|---:|---:|---:|
|1|LightGBM|GRU|LightGBM|131.61|131.12|123.62|+0.49|+7.99|
|2|GRU|4-week average|GRU|164.48|166.26|156.03|−1.77|+8.45|
|3|GRU|GRU|GRU|208.55|214.24|208.55|−5.69|0.00|
|All 288 rows|—|—|—|168.22|170.54|162.73|−2.32|+5.48|

Each window's **Validation-best single model** is the method with the lowest
overall validation MAE. It forecasts every product throughout that test window.
The next window can choose a different method. Negative differences favor grouping.
Rounding happens after pooling. The grouped MAE of 168.215695 rounds to 168.22.

For these three historical windows, the single model won windows 1 and 2.
In window 3 both groups and the whole cohort chose GRU, so the forecasts were
identical and grouping added no benefit. Relative to the fixed four-week
average, pooled MAE fell 4.6% for the single model and 1.4% for grouping.
Grouping did not improve on the validation-best single model.

### WAPE and Error Analysis

|Window|Product-weeks|Mean actual units|Grouped WAPE|4-week average WAPE|Single WAPE|
|---|---:|---:|---:|---:|---:|
|1|96|225.64|58.33%|58.11%|54.79%|
|2|96|231.01|71.20%|71.97%|67.54%|
|3|96|348.15|59.90%|61.54%|59.90%|
|All|288|268.26|62.71%|63.57%|60.66%|

MAE divides total absolute error by the product-week count. WAPE divides the
same error sum by total actual units (77,260 across all tests), expressed as a
percentage. Zero total volume displays N/A. Zero-sales rows still contribute
their absolute errors. Pooled WAPE uses the totals across rows, so higher-volume
windows carry more weight.

Sales Forecasting opens on Strategy Results. Its product group filter updates
the pooled metrics and summary. Expand Window details to compare all groups
in one window. Product Forecast reads only the October–December exploratory
files. Error Analysis has independent strategy, window and group filters.
Select an error record to see that product’s four weeks in the selected record’s
test window. A dashed line marks the target week. Error Analysis defaults
to the strategy with the lowest pooled test MAE for inspection only. Changing
the strategy or window ranks errors within that selection. Exact ties in
absolute error are ordered by target Monday and product code.

|Strategy|Median absolute error (units)|Top 10 share of absolute error|
|---|---:|---:|
|Group-based selection|78.16|27.80%|
|4-week average for all|93.75|24.27%|
|Validation-best single model|76.24|29.11%|

For the validation-best single model, 10 of 288 rows (3.47%) account for
29.11% of the absolute error. Those ten forecasts all underestimated sales.
The largest miss was product 84879 in the week of 2011-08-01, with 3,736 units
observed and 460.16 forecast. A few large misses contributed disproportionately,
though most absolute error still came from the remaining rows. The records
do not establish why these misses occurred.

### Limitations

The previous two eight-week runs are archived in forecast_results/archive_2x8/
and excluded from the dashboard and pooled scores. This revised schedule
reuses the same workbook after reviewing the previous results. Windows 2 and 3
cover the previous first test block. Each of the first two test periods becomes
the next validation period. The three tests therefore provide limited evidence
across time. Each group has only 48 validation rows and training spans 12, 16
or 20 usable target weeks. Product mix changes and the later holiday period
is outside these tests.
