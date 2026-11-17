import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


PLOT_MODE = __name__ == "__main__" and "--plot-clusters" in sys.argv[1:]

if PLOT_MODE:
    # Call the functions directly in local plotting mode without starting Streamlit.
    def cache_data(func):
        return func
else:
    import streamlit as st

    cache_data = st.cache_data


@cache_data
def load_and_clean_data(excel_path, file_modified_time):
    # Use the file's modification time to reload the data when the Excel file changes.
    data = pd.read_excel(
        excel_path,
        dtype={"InvoiceNo": "string", "StockCode": "string", "CustomerID": "string"},
    )
    report = [{"Step": "Original records", "Records": len(data)}]

    # Standardize text, date, and numeric formats.
    for column in ["InvoiceNo", "StockCode", "CustomerID", "Description", "Country"]:
        data[column] = data[column].astype("string").str.strip().replace("", pd.NA)
    data["CustomerID"] = data["CustomerID"].str.replace(r"\.0$", "", regex=True)
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    for column in ["Quantity", "UnitPrice"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").replace(
            [float("inf"), float("-inf")], float("nan")
        )

    # Remove records with missing required fields, exact duplicates, and cancelled or invalid transactions.
    required_columns = [
        "InvoiceNo", "StockCode", "CustomerID", "InvoiceDate", "Quantity", "UnitPrice"
    ]
    before = len(data)
    data = data.dropna(subset=required_columns).copy()
    report.append({
        "Step": "Removed missing/invalid required fields", "Records": before - len(data)
    })

    before = len(data)
    data = data.drop_duplicates().copy()
    report.append({"Step": "Removed exact duplicates", "Records": before - len(data)})

    before = len(data)
    cancelled = data["InvoiceNo"].str.upper().str.startswith("C", na=False)
    data = data.loc[~cancelled].copy()
    report.append({
        "Step": "Removed cancelled transactions", "Records": before - len(data)
    })

    before = len(data)
    data = data.loc[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)].copy()
    report.append({
        "Step": "Removed non-positive quantity or price", "Records": before - len(data)
    })

    data["Description"] = data["Description"].fillna(data["StockCode"])
    data["Country"] = data["Country"].fillna("Unknown")
    data["TotalAmount"] = (data["Quantity"] * data["UnitPrice"]).round(2)
    data = data.sort_values("InvoiceDate").reset_index(drop=True)
    report.append({"Step": "Cleaned records", "Records": len(data)})

    return data, pd.DataFrame(report)


@cache_data
def summarize_customers(data):
    """Aggregate transactions into one row per customer."""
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
    """Use K-means to group customers based on log-transformed and standardized purchase metrics."""
    customers = customer_summary[["CustomerID", *CLUSTER_FEATURES]].copy()

    # Reduce the effect of extreme values and put the three features on a common scale.
    features = np.log1p(customers[CLUSTER_FEATURES].to_numpy(dtype=float))
    features = StandardScaler().fit_transform(features)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(features)
    customers["Segment"] = [f"Group {label + 1}" for label in labels]

    # Summarize results in the original units for easier interpretation and comparison.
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

    # For large datasets, estimate the silhouette score from a sample drawn with a fixed random seed.
    score = None
    if 1 < len(set(labels)) < len(labels):
        try:
            score = silhouette_score(
                features, labels, sample_size=min(len(labels), 2000), random_state=42
            )
        except ValueError:
            # If the groups are highly imbalanced, the sample may contain only one group.
            pass

    return customers, segment_summary, score


def compare_clusters(customer_summary):
    """Compare different numbers of groups using the same data, preprocessing, and sampling settings."""
    max_clusters = min(4, len(customer_summary[CLUSTER_FEATURES].drop_duplicates()))
    return {
        k: segment_customers(customer_summary, k)
        for k in range(2, max_clusters + 1)
    }


def plot_cluster_comparison(file_path):
    import matplotlib.pyplot as plt

    if not file_path.is_file():
        raise SystemExit("Cannot find Online Retail.xlsx. Put it next to app.py.")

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


file_path = Path(__file__).parent / "Online Retail.xlsx"
if PLOT_MODE:
    plot_cluster_comparison(file_path)
    raise SystemExit(0)

st.set_page_config(page_title="Customer Behavior Analysis", layout="wide")


st.title("Customer Behavior Analysis")
st.write(
     "Analyze customer spending, purchase frequency, popular products, "
     "monthly sales trends, and customer segments."
)


if not file_path.exists():
    st.error("Cannot find Online Retail.xlsx. Put it next to this Python file.")
    st.stop()

try:
    df, cleaning_report = load_and_clean_data(str(file_path), file_path.stat().st_mtime_ns)
except Exception as error:
    st.error(f"Failed to load the dataset: {error}")
    st.stop()

if df.empty:
    st.error("No valid purchase records remain after cleaning.")
    st.stop()

with st.expander("Data cleaning summary"):
    st.dataframe(cleaning_report, hide_index=True)
    st.caption(
        "Records without customer IDs, cancelled transactions, "
        "and non-positive quantities or prices are excluded. "
        "Exact duplicate rows are treated as duplicate entries."
    )

st.caption(
    "All results use the full cleaned dataset. "
     "Amounts are in British pounds (£) and exclude return adjustments."
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total purchase amount", f"£{df['TotalAmount'].sum():,.2f}")
col2.metric("Total orders", f"{df['InvoiceNo'].nunique():,}")
col3.metric("Total customers", f"{df['CustomerID'].nunique():,}")
col4.metric("Product records", f"{len(df):,}")

customer_summary = summarize_customers(df)

customer_tab, product_tab, trend_tab, data_tab, segment_tab = st.tabs([
    "Customer Purchase Summary",
    "Popular Products",
    "Monthly Sales",
    "Transaction Records",
    "Customer Segmentation",
])

with customer_tab:
    st.subheader("Customer purchase summary")
    st.dataframe(
        customer_summary[["CustomerID", "TotalSpending", "PurchaseCount", "TotalQuantity"]],
        hide_index=True,
    )
    st.caption(
        "TotalSpending: total purchase amount (£). "
        "PurchaseCount: number of distinct invoices. "
        "TotalQuantity: total units purchased."
    )

    st.write("Top 10 customers by purchase amount (£)")
    top_customers = customer_summary.head(10).copy()
    top_customers["Customer"] = "Customer " + top_customers["CustomerID"]
    st.bar_chart(top_customers.set_index("Customer")["TotalSpending"])

with product_tab:
    st.subheader("Top 10 products by quantity sold")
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
    st.dataframe(top_products, hide_index=True)

    top_products["Product"] = top_products["StockCode"] + " - " + top_products["Description"]
    st.bar_chart(top_products.set_index("Product")["QuantitySold"])
    st.caption(
        "Products are ranked by total units sold. "
        "PurchaseAmount is measured in British pounds (£)."
    )

with trend_tab:
    st.subheader("Monthly purchase sales (£)")
    monthly_sales = df.set_index("InvoiceDate")["TotalAmount"].resample("MS").sum().round(2)
    monthly_sales.index.name = "Month"
    monthly_sales.name = "PurchaseAmount"
    st.line_chart(monthly_sales)

    monthly_table = monthly_sales.reset_index()
    monthly_table["Month"] = monthly_table["Month"].dt.strftime("%Y-%m")
    st.dataframe(monthly_table, hide_index=True)
    st.caption(
        "December 2011 contains data only through December 9. "
        "Its total should not be directly compared with full months."
    )

with data_tab:
    st.subheader("Cleaned transaction records")
    st.write(f"Total records: {len(df):,}")
    st.dataframe(df, hide_index=True)
    st.caption(
        "Each row represents a product entry on an invoice. "
        "One order may contain multiple product entries."
    )

with segment_tab:
    st.subheader("Historical customer segmentation with K-means")
    st.write(
        "Group customers with similar purchase habits using the number of orders, "
        "total spending, and number of distinct products purchased."
    )

    comparison = compare_clusters(customer_summary)
    scored = {k: result[2] for k, result in comparison.items() if result[2] is not None}
    if not comparison:
        st.info("At least two distinct customer purchase profiles are needed.")
    elif not scored:
        st.info("No grouping could be evaluated with the silhouette score.")
    else:
        best_k = max(scored, key=scored.get)
        customers, segment_summary, score = comparison[best_k]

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
        if score is not None:
            score_label = "Sampled silhouette score" if len(customers) > 2000 else "Silhouette score"
            st.metric(score_label, f"{score:.3f}")
            st.caption("A higher score generally indicates groups with clearer separation.")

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
