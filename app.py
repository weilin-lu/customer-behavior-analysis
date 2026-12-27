import sys
from pathlib import Path

from analytics.data_processing import load_and_clean_data as read_purchases

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


PLOT_MODE = __name__ == "__main__" and "--plot-clusters" in sys.argv[1:]

if PLOT_MODE:
    # 本地画图模式直接调用函数，不启动 Streamlit。
    def cache_data(func):
        return func
else:
    import streamlit as st

    cache_data = st.cache_data


load_and_clean_data = cache_data(read_purchases)


@cache_data
def summarize_customers(data):
    """把交易明细汇总为每位顾客一行。"""
    summary = (
        data.groupby("CustomerID")
        .agg(
            TotalSpending=("TotalAmount", "sum"),
            PurchaseCount=("InvoiceNo", "nunique"),
            TotalQuantity=("Quantity", "sum"),
            ProductVariety=("StockCode", "nunique"),
        )
        .reset_index()
    )
    summary["TotalSpending"] = summary["TotalSpending"].round(2)
    return summary.sort_values("TotalSpending", ascending=False).reset_index(drop=True)


CLUSTER_FEATURES = ["PurchaseCount", "TotalSpending", "ProductVariety"]


@cache_data
def segment_customers(customer_summary, n_clusters):
    """用经过对数转换和标准化的历史购买指标做 K-means 分群。"""
    customers = customer_summary[["CustomerID", *CLUSTER_FEATURES]].copy()

    # 减少极端高值的影响，并统一三个特征的尺度。
    features = np.log1p(customers[CLUSTER_FEATURES].to_numpy(dtype=float))
    features = StandardScaler().fit_transform(features)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(features)
    customers["Segment"] = [f"Group {label + 1}" for label in labels]

    # 用原始单位汇总，方便阅读与比较。
    segment_summary = (
        customers.groupby("Segment")
        .agg(
            Customers=("CustomerID", "size"),
            AvgPurchaseCount=("PurchaseCount", "mean"),
            AvgTotalSpending=("TotalSpending", "mean"),
            AvgProductVariety=("ProductVariety", "mean"),
        )
        .reset_index()
        .round(2)
    )
    segment_summary["SharePct"] = (
        100 * segment_summary["Customers"] / len(customers)
    ).round(1)

    # 数据量较大时用固定随机种子的样本估算轮廓系数。
    score = None
    if 1 < len(set(labels)) < len(labels):
        try:
            score = silhouette_score(
                features, labels, sample_size=min(len(labels), 2000), random_state=42
            )
        except ValueError:
            # 极度不均衡时，样本可能只抽到一个群组。
            pass

    return customers, segment_summary, score


def compare_clusters(customer_summary):
    """使用相同的数据、预处理和抽样设置比较可用的分组数。"""
    max_clusters = min(4, len(customer_summary[CLUSTER_FEATURES].drop_duplicates()))
    return {
        k: segment_customers(customer_summary, k)
        for k in range(2, max_clusters + 1)
    }


def plot_cluster_comparison(file_path):
    import matplotlib.pyplot as plt

    if not file_path.is_file():
        raise SystemExit("Cannot find Online Retail.xlsx. Put it in data/.")

    data, _ = load_and_clean_data(str(file_path), file_path.stat().st_mtime_ns)
    results = compare_clusters(summarize_customers(data))
    if not results:
        raise SystemExit("At least two distinct customer purchase profiles are needed.")

    fig, axes = plt.subplots(
        1, len(results), figsize=(4.4 * len(results), 5.3),
        sharex=True, sharey=True, squeeze=False, layout="constrained"
    )
    fig.suptitle(
        "K-means Customer Segmentation\n"
        "Each point is a customer. Product variety is also used in clustering.",
        fontsize=13,
    )

    for ax, (k, (customers, _, score)) in zip(axes[0], results.items()):
        for segment, group in customers.groupby("Segment"):
            ax.scatter(
                group["PurchaseCount"], group["TotalSpending"],
                label=segment, s=12, alpha=0.45, edgecolors="none",
            )
        score_text = f"{score:.3f}" if score is not None else "unavailable"
        print(f"{k} groups: silhouette score = {score_text}", flush=True)
        ax.set_title(f"{k} groups | Silhouette: {score_text}")
        ax.set_xlabel("Orders (log scale)")
        ax.set_xscale("log")
        ax.set_yscale("symlog", linthresh=1)
        ax.grid(True, alpha=0.22)
        ax.set_axisbelow(True)
        ax.legend()

    axes[0, 0].set_ylabel("Total spending (£, log scale above £1)")
    plt.show()


file_path = Path(__file__).parent / "data" / "Online Retail.xlsx"
if PLOT_MODE:
    plot_cluster_comparison(file_path)
    raise SystemExit(0)

st.set_page_config(page_title="Retail Analytics", layout="wide")

from dashboard.retail_ui import overview, sidebar

page = sidebar()
if page == "Sales Forecasting":
    from dashboard.forecast_view import render_forecast

    render_forecast()
    st.stop()

if not file_path.exists():
    st.error("Cannot find Online Retail.xlsx. Put it in data/.")
    st.stop()

try:
    df, cleaning_report = load_and_clean_data(str(file_path), file_path.stat().st_mtime_ns)
except Exception as error:
    st.error(f"Failed to load the dataset: {error}")
    st.stop()

if df.empty:
    st.error("No valid purchase records remain after cleaning.")
    st.stop()

if page in ("Customers", "Segmentation"):
    customer_summary = summarize_customers(df)

if page in ("Overview", "Products"):
    product_summary = (
        df.groupby("StockCode")
        .agg(
            Description=("Description", "first"),
            QuantitySold=("Quantity", "sum"),
            PurchaseAmount=("TotalAmount", "sum"),
            OrderCount=("InvoiceNo", "nunique"),
        )
        .reset_index()
        .sort_values("QuantitySold", ascending=False)
    )
    product_summary["PurchaseAmount"] = product_summary["PurchaseAmount"].round(2)

    top_products = product_summary.head(10).copy()
if page in ("Overview", "Monthly Sales"):
    monthly_sales = df.set_index("InvoiceDate")["TotalAmount"].resample("MS").sum().round(2)
    monthly_sales.index.name = "Month"
    monthly_sales.name = "PurchaseAmount"

if page == "Overview":
    overview(df, cleaning_report, monthly_sales, top_products)
elif page == "Customers":
    st.title("Customer purchase summary")
    st.write("Top 10 customers by purchase amount (£)")
    top_customers = customer_summary.head(10).copy()
    top_customers["Customer"] = "Customer " + top_customers["CustomerID"]
    st.bar_chart(top_customers.set_index("Customer")["TotalSpending"])

    with st.expander("View customer purchase details"):
        st.dataframe(
            customer_summary[["CustomerID", "TotalSpending", "PurchaseCount", "TotalQuantity"]],
            hide_index=True,
        )
        st.caption(
            "TotalSpending: total purchase amount (£). "
            "PurchaseCount: number of distinct invoices. "
            "TotalQuantity: total units purchased."
        )

elif page == "Products":
    st.title("Top 10 products by quantity sold")
    st.dataframe(top_products, hide_index=True)

    top_products["Product"] = top_products["StockCode"] + " - " + top_products["Description"]
    st.bar_chart(top_products.set_index("Product")["QuantitySold"])
    st.caption(
        "Products are ranked by total units sold. "
        "PurchaseAmount is measured in British pounds (£)."
    )

elif page == "Monthly Sales":
    st.title("Monthly purchase sales (£)")
    st.line_chart(monthly_sales)

    monthly_table = monthly_sales.reset_index()
    monthly_table["Month"] = monthly_table["Month"].dt.strftime("%Y-%m")
    st.caption(
        "December 2011 contains data only through December 9. "
        "Its total should not be directly compared with full months."
    )

    with st.expander("View monthly sales details"):
        st.dataframe(monthly_table, hide_index=True)

elif page == "Transactions":
    st.title("Cleaned transaction records")
    st.write(f"Total records: {len(df):,}")
    st.dataframe(df, hide_index=True)
    st.caption(
        "Each row represents a product entry on an invoice. "
        "One order may contain multiple product entries."
    )

elif page == "Segmentation":
    st.title("Historical customer segmentation with K-means")
    st.write(
        "Group customers with similar purchase habits using the number of orders, "
        "total spending, and number of distinct products purchased."
    )

    comparison = compare_clusters(customer_summary)
    scored = {k: result[2] for k, result in comparison.items() if result[2] is not None}
    if comparison:
        import altair as alt
        from dashboard.retail_ui import chart

        st.subheader("Orders and spending by customer", anchor=False)
        st.caption("Each dot represents one customer. Hover for details. Both axes use logarithmic "
                   "spacing to show small and large purchases together. Group colors apply within each chart.")
        for column, (k, (points, _, silhouette)) in zip(st.columns(len(comparison)), comparison.items()):
            with column.container(border=True):
                st.subheader(f"{k} groups", anchor=False)
                label = f"{silhouette:.3f}" if silhouette is not None else "Unavailable"
                st.caption(f"Silhouette score · {label}" +
                           ("  ·  Highest score" if scored and k == max(scored, key=scored.get) else ""))
                scatter = alt.Chart(points).mark_circle(size=30, opacity=0.48).encode(
                    x=alt.X("PurchaseCount:Q", title="Orders (log scale)",
                            scale=alt.Scale(type="log"),
                            axis=alt.Axis(values=[1, 2, 5, 10, 20, 50, 100, 200], format="d")),
                    y=alt.Y("TotalSpending:Q", title="Total spending (£)",
                            scale=alt.Scale(type="symlog", constant=1),
                            axis=alt.Axis(values=[0, 1, 10, 100, 1000, 10000, 100000], format=",d")),
                    color=alt.Color("Segment:N", title=None,
                                    scale=alt.Scale(range=["#187F72", "#DE823D", "#5365B1", "#A44674"][:k]),
                                    legend=alt.Legend(orient="bottom", columns=2, symbolOpacity=1)),
                    tooltip=[alt.Tooltip("CustomerID:N", title="Customer"), "Segment:N",
                             alt.Tooltip("PurchaseCount:Q", title="Orders"),
                             alt.Tooltip("TotalSpending:Q", title="Spending (£)", format=",.2f"),
                             alt.Tooltip("ProductVariety:Q", title="Distinct products")])
                chart(scatter, 305)

    if not comparison:
        st.info("At least two distinct customer purchase profiles are needed.")
    elif not scored:
        st.info("No grouping could be evaluated with the silhouette score.")
    else:
        best_k = max(scored, key=scored.get)
        customers, segment_summary, score = comparison[best_k]

        if score is not None:
            score_label = "Sampled silhouette score" if len(customers) > 2000 else "Silhouette score"
            st.metric(score_label, f"{score:.3f}")
            st.caption("A higher score generally indicates groups with clearer separation.")

        st.write(f"Customer groups ({best_k})")
        st.dataframe(
            segment_summary.rename(columns={
                "SharePct": "Customer share (%)",
                "AvgPurchaseCount": "Avg. orders",
                "AvgTotalSpending": "Avg. spending (£)",
                "AvgProductVariety": "Avg. distinct products",
            })[
                ["Segment", "Customers", "Customer share (%)",
                 "Avg. orders", "Avg. spending (£)", "Avg. distinct products"]
            ],
            hide_index=True,
        )
        st.bar_chart(segment_summary.set_index("Segment")["Customers"])

        with st.expander("View customers by group"):
            groups = segment_summary["Segment"].tolist()
            selected_group = st.selectbox("Choose a group", groups)
            selected_customers = customers.loc[customers["Segment"] == selected_group]
            st.dataframe(selected_customers, hide_index=True)

        st.caption(
            "Group numbers are labels, not rankings. "
            "The model log-transforms and standardizes the inputs before clustering. "
            "The groups describe purchases during the dataset period."
        )

