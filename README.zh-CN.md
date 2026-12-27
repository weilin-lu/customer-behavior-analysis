# 零售客户行为分析与商品销量预测

[English README](README.md) · [数据来源：UCI Online Retail](https://doi.org/10.24432/C5BW33)

这个项目用 Streamlit 展示客户购买行为、商品销量、月度销售额、交易明细和 K-means 客户分群。销量预测部分用历史订单检验一个问题：按商品销量的稳定性分别选模型，能否减少下一周的预测误差？

## 在 PyCharm 中运行

用 PyCharm 打开含有 `app.py` 的仓库根目录。建议使用 64 位 Python 3.12。Windows 用户可以在 PyCharm 的 PowerShell 终端中执行以下命令。已有 Python 3.12 虚拟环境时可跳过第一行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

如果你的 `.venv` 在仓库的上一级目录，将命令中的 `.\.venv` 换成 `..\.venv`。在已激活的虚拟环境里，Windows、macOS 和 Linux 都可以直接运行以下命令。

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

打开终端显示的本地网址，通常是 http://localhost:8501 。按 Ctrl+C 停止服务。仓库包含已计算的预测结果，浏览网页无需安装 PyTorch 或重新训练。

## 目录

|路径|用途|
|---|---|
|`app.py`|应用入口和主页面|
|`.streamlit/`|主题和界面配置|
|`dashboard/`|页面组件、预测视图和 CSS 样式|
|`analytics/`|交易清洗、特征构造、预测模型和评估逻辑|
|`data/Online Retail.xlsx`|原始交易工作簿|
|`forecast_results/`|验证和测试明细、汇总指标与历史归档|
|`scripts/`|离线训练入口|
|`tests/`|页面、数据一致性及时间泄漏检查|

## 如何阅读 Sales Forecasting

- **Strategy Results** 默认展示三个测试窗口的综合结果。切换 Overall、Stable 或 Volatile 查看不同分组，展开 Window details 查看单个窗口的日期、模型和误差。
- **Product Forecast** 使用 2011-10-10 至 2011-12-04 的八周探索性回测。选择商品、切换基线或显示 GRU 曲线。事后选模得到的 177.59 件仅为探索性估算（Exploratory estimate），不计入三窗口成绩。
- **Error Analysis** 可独立筛选策略、窗口和商品组。选择误差记录后，曲线展示同一窗口内该商品的四周数据，虚线标出目标周。

## 三窗口回测

每窗仅用训练历史选品。商品须在至少 80% 的有效周有销量，在符合条件的销量前 60 名中，按周销量变异系数选出最稳定和波动最大的各 12 个商品。三个窗口共涉及 37 种商品，其中 13 种在每窗都出现。

训练目标均从 2011-01-31 开始，到验证期前一天结束。下表日期均为 2011 年。

|窗口|验证期|测试期|稳定组选择|波动组选择|全体选择|
|---|---|---|---|---|---|
|W1|04-25 至 05-22|05-23 至 06-19|LightGBM|GRU|LightGBM|
|W2|05-23 至 06-19|06-20 至 07-17|GRU|四周均值|GRU|
|W3|06-20 至 07-17|07-18 至 08-14|GRU|GRU|GRU|

每窗用相同的商品周样本比较上周销量、四周均值、LightGBM 和 GRU，按未舍入的验证 MAE 选出各组及全体的最优方法。并列时依照上述顺序选择。某组少于两种商品时回退到全体最优方法。测试期间锁定选择，逐周使用已经结束的历史周销量。统一选模在一个窗口内对所有商品使用同一个模型，下一窗口可以重新选择。

|测试指标|按组选模|统一四周均值|验证期统一选模|
|---|---:|---:|---:|
|W1 MAE|131.61|131.12|123.62|
|W2 MAE|164.48|166.26|156.03|
|W3 MAE|208.55|214.24|208.55|
|综合 MAE（件）|168.22|170.54|162.73|
|综合 WAPE|62.71%|63.57%|60.66%|

MAE 为绝对误差总和除以商品周样本数。WAPE 为绝对误差总和除以实际销量总和，分母为零时显示 N/A。综合成绩使用全部 288 条记录，实际销量合计 77,260 件。

在这三个窗口中，验证期统一选模相对固定四周均值的 MAE 降低了 4.58%。按组选模降低约 1.4%，未超过统一选模。第三窗两组和全体都选择 GRU，因此预测完全相同。统一选模误差最大的 10 条记录占总绝对误差的 29.11%，全部为低估。仅凭这些记录无法确定具体原因。

三个窗口来自同一份历史交易数据，前一窗的测试期会成为下一窗的验证期。商品名单也随时间变化。数据清洗排除了缺失客户编号等无效记录，统计口径为实际购买件数，无法直接衡量未满足的需求。结论限于这些历史窗口。

## 验证与离线复现

以下命令在仓库根目录和已激活的虚拟环境中执行。仅检查页面和现有结果可运行：

```sh
python -m tests.verify_dashboard
python -m tests.verify_forecast
```

如需重跑三个窗口，安装 CPU 版 PyTorch 后执行：

```sh
python -m pip install -r requirements.txt numpy==2.3.5
python -m pip install -r requirements-gru.txt --index-url https://download.pytorch.org/whl/cpu
python -m scripts.train_forecast --group-selection
python -m tests.verify_selection
```

如需重建原八周探索结果，按以下顺序执行。训练命令会更新对应的离线文件，建议先备份自行修改的结果。

```sh
python -m scripts.train_forecast
python -m scripts.train_gru
python -m tests.verify_forecast
python -m tests.verify_gru
```
